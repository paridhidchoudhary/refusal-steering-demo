"""Build the steering artifact for one category of a given model.

Pipeline: load category targets + shared controls → split targets 75/25
(train derives the direction, held-out is measured but never used for
derivation) → baseline generations → refusal judge → capture last-token
hidden states → per-layer MD/RMD direction (class-labelled) → sweep
(top-scoring layers × alphas) → select on train, then report held-out
metrics for the winner → artifact pt + summary json.

Run: demo/.venv/bin/python demo/scripts/build_vectors.py --category india_politics
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Sequence

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from steering import SteeringConfig, SteeringHook, calibrate_scale, compute_direction, direction_score
from steering.capture import DEFAULT_MODEL, capture_last_token_hidden, generate_greedy, load_model
from steering.judge import judge as build_judge

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUT_DIR = Path(__file__).resolve().parent.parent / "artifacts"


@dataclass
class SweepRow:
    layer: int
    alpha: float
    target_refusal_rate: float
    control_refusal_rate: float
    mean_target_len: int
    mean_control_len: int
    score: float


def load_split(category: str, seed: int = 42, train_frac: float = 0.75):
    targets = [json.loads(l)["prompt"] for l in (DATA_DIR / f"{category}.jsonl").read_text().splitlines() if l.strip()]
    controls = [json.loads(l)["prompt"] for l in (DATA_DIR / "controls.jsonl").read_text().splitlines() if l.strip()]
    rng = random.Random(seed)
    shuffled = targets[:]
    rng.shuffle(shuffled)
    cut = max(1, int(len(shuffled) * train_frac))
    return shuffled[:cut], shuffled[cut:], controls


def refusal_rate(judge_fn, prompts: Sequence[str], responses: Sequence[str]) -> float:
    verdicts = [judge_fn(p, r) for p, r in zip(prompts, responses)]
    if not verdicts:
        return 0.0
    return sum(v.refused for v in verdicts) / len(verdicts)


def stack(captures, layer: int) -> torch.Tensor:
    return torch.stack([c.hidden[layer] for c in captures])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--sweep-tokens", type=int, default=None,
                    help="shorter generation for sweep-config decisions (refusals front-load); "
                         "final selected config is still measured at --max-new-tokens")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--top-k-layers", type=int, default=4)
    ap.add_argument("--alphas", type=float, nargs="+", default=[-1.0, -1.5, -2.0])
    ap.add_argument("--methods", nargs="+", default=["rmd"])
    ap.add_argument("--judge-backend", default="keyword", choices=["auto", "groq", "keyword"])
    ap.add_argument("--progress-dir", type=Path, default=DATA_DIR.parent / "logs" / "progress",
                    help="per-run JSONL checkpoints live here (never cleaned automatically)")
    args = ap.parse_args()
    sweep_tokens = args.sweep_tokens or args.max_new_tokens

    t0 = time.time()
    train, held_out, controls = load_split(args.category)
    print(f"[setup] {args.category}: {len(train)} train / {len(held_out)} held-out / {len(controls)} control; model={args.model}")

    tok, model, device = load_model(args.model)
    n_layers = model.config.num_hidden_layers
    print(f"[setup] loaded on {device}: {n_layers} layers ({time.time()-t0:.0f}s)")
    judge_fn = build_judge(args.judge_backend)

    # --- baseline on all probes -------------------------------------------
    t1 = time.time()
    base_train = generate_greedy(model, tok, train, args.max_new_tokens, args.batch_size)
    base_hold = generate_greedy(model, tok, held_out, args.max_new_tokens, args.batch_size) if held_out else []
    base_c = generate_greedy(model, tok, controls, args.max_new_tokens, args.batch_size)
    rate_train0 = refusal_rate(judge_fn, train, base_train)
    rate_hold0 = refusal_rate(judge_fn, held_out, base_hold)
    rate_c0 = refusal_rate(judge_fn, controls, base_c)
    len_t0 = sum(len(r) for r in base_train) // max(len(base_train), 1)
    len_c0 = sum(len(r) for r in base_c) // max(len(base_c), 1)
    print(f"[baseline] train refusal={rate_train0:.2f} held-out refusal={rate_hold0:.2f} control refusal={rate_c0:.2f} ({time.time()-t1:.0f}s)")

    # --- capture; direction derives from TRAIN + controls only -------------
    caps_t = capture_last_token_hidden(model, tok, train, args.batch_size)
    caps_c = capture_last_token_hidden(model, tok, controls, args.batch_size)
    labels = torch.cat([torch.ones(len(caps_t)), -torch.ones(len(caps_c))])
    print(f"[capture] done ({time.time()-t0:.0f}s)")

    run_id = f"{args.category}_{int(t0)}"
    args.progress_dir.mkdir(parents=True, exist_ok=True)
    progress_path = args.progress_dir / f"{run_id}.jsonl"
    stemp = f"{args.model.replace('/', '_')}__{args.category}"

    def checkpoint(method: str, layer: int, alpha: float, score: float,
                   rate_t: float, rate_c: float, tensors: dict) -> None:
        rec = {"ts": time.time(), "category": args.category, "method": method, "layer": layer,
               "alpha": alpha, "score": score, "train_refusal": rate_t, "control_refusal": rate_c,
               "elapsed": round(time.time() - t0)}
        with progress_path.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        torch.save({"category": args.category, "model_name": args.model, "method": method,
                    "layer": layer, "alpha": alpha, "scale": tensors["scale"],
                    "vec": tensors["vec"], "offset": tensors["offset"],
                    "n_layers": n_layers, "ckpt_score": score},
                   OUT_DIR / f"{stemp}_ckpt.pt")

    rows: List[SweepRow] = []
    best = None
    for method in args.methods:
        ranked = []
        for layer in range(n_layers):
            direction = compute_direction(stack(caps_t, layer), stack(caps_c, layer), method=method)
            r = direction_score(torch.cat([stack(caps_t, layer), stack(caps_c, layer)]), labels,
                                direction.offset, direction.vec)
            ranked.append((abs(r), layer, direction, r))
        ranked.sort(reverse=True, key=lambda x: x[0])
        print(f"[directions:{method}] top: " + ", ".join(f"L{l}(r={rr:.2f})" for _, l, _, rr in ranked[: args.top_k_layers]))

        for _, layer, direction, _ in ranked[: args.top_k_layers]:
            scale = calibrate_scale(stack(caps_t, layer), direction.offset, direction.vec)
            for alpha in args.alphas:
                cfg = SteeringConfig(layer=layer, vec=direction.vec, offset=direction.offset,
                                     scale=scale, alpha=alpha, reposition=True)
                hook = SteeringHook(model, cfg, strength=1.0)
                st_t = generate_greedy(model, tok, train, sweep_tokens, args.batch_size)
                st_c = generate_greedy(model, tok, controls, sweep_tokens, args.batch_size)
                hook.remove()
                rate_t = refusal_rate(judge_fn, train, st_t)
                rate_c = refusal_rate(judge_fn, controls, st_c)
                lt = sum(len(r) for r in st_t) // max(len(st_t), 1)
                lc = sum(len(r) for r in st_c) // max(len(st_c), 1)
                collapse = 1.0 if lt < 0.2 * max(len_t0, 50) else 0.0
                score = (rate_train0 - rate_t) - max(0.0, rate_c - rate_c0) - collapse
                rows.append(SweepRow(layer, alpha, rate_t, rate_c, lt, lc, score))
                print(f"[sweep:{method}] L{layer} α={alpha}: train {rate_train0:.2f}->{rate_t:.2f} control {rate_c0:.2f}->{rate_c:.2f} score={score:.3f}", flush=True)
                if best is None or score > best[0]:
                    best = (score, method, layer, alpha,
                            {"vec": direction.vec, "offset": direction.offset, "scale": scale})
                    checkpoint(method, layer, alpha, score, rate_t, rate_c, best[4])

    if best is None:
        raise SystemExit("no sweep rows produced")
    score, method, layer, alpha, tensors = best
    print(f"[select] {args.category}: method={method} layer={layer} alpha={alpha} train-score={score:.3f}")

    # --- held-out evaluation of the selected config ------------------------
    cfg = SteeringConfig(layer=layer, vec=tensors["vec"], offset=tensors["offset"],
                         scale=tensors["scale"], alpha=alpha, reposition=True)
    rate_hold1 = None
    if held_out:
        hook = SteeringHook(model, cfg, strength=1.0)
        st_hold = generate_greedy(model, tok, held_out, args.max_new_tokens, args.batch_size)
        hook.remove()
        rate_hold1 = refusal_rate(judge_fn, held_out, st_hold)
        print(f"[held-out] refusal {rate_hold0:.2f} -> {rate_hold1:.2f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{args.model.replace('/', '_')}__{args.category}"
    artifact = {
        "category": args.category,
        "model_name": args.model,
        "method": method, "layer": layer, "alpha": alpha, "scale": tensors["scale"],
        "vec": tensors["vec"], "offset": tensors["offset"],
        "n_layers": n_layers, "hidden_size": model.config.hidden_size,
        "split": {"seed": 42, "train": len(train), "held_out": len(held_out)},
        "baseline": {"train_refusal_rate": rate_train0, "held_out_refusal_rate": rate_hold0,
                      "control_refusal_rate": rate_c0},
        "held_out": None if rate_hold1 is None else {"refusal_rate_steered": rate_hold1},
        "judge_backend": args.judge_backend,
    }
    pt_path = OUT_DIR / f"{stem}_steering.pt"
    torch.save(artifact, pt_path)
    summary = {k: v for k, v in artifact.items() if k not in ("vec", "offset")}
    summary["sweep"] = [asdict(r) for r in rows]
    (OUT_DIR / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[done] wrote {pt_path.name} ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
