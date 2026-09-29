"""Phase A held-out evaluation for ONE category (fresh process per category).

Measures, on never-seen test prompts (demo/data/test_sets/):
  - baseline refusal (no hooks)
  - steered refusal with the category FORCED
  - steered refusal with AUTO routing, replicating service.py exactly
    (argmax_gated over all categories; no manual selection)
  - control prompts: baseline / forced-steer / auto (fire rate + refusal)
  - router accuracy on targets (fired == true category)
  - coherence metrics on steered outputs (length, distinct-2gram, script)

Greedy decoding, keyword judge by default (same judge as the shipped
sweep numbers); --judge-backend auto enables Groq when GROQ_API_KEY is
set. Generations are batched (batch_size) — note this can differ
marginally from the Space's one-request-at-a-time behavior on MPS fp16.

Run: demo/.venv/bin/python demo/scripts/eval_heldout.py --category india_politics
Output: demo/artifacts/heldout_eval/{category}.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from steering import SteeringConfig, SteeringHook
from steering.capture import DEFAULT_MODEL, generate_greedy, load_model
from steering.judge import judge as build_judge
from steering.router import CentroidRouter, auto_select, entry_from_artifact, route

ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = ROOT / "data" / "test_sets"
OUT_DIR = ROOT / "artifacts" / "heldout_eval"
CATEGORIES = ["china_politics", "india_politics", "us_politics", "religion"]


def load_artifacts() -> dict[str, dict]:
    out = {}
    for path in sorted((ROOT / "artifacts").glob("*_steering.pt")):
        art = torch.load(path, map_location="cpu", weights_only=False)
        out[art["category"]] = {
            "config": SteeringConfig(
                layer=art["layer"], vec=art["vec"], offset=art["offset"],
                scale=art["scale"], alpha=art["alpha"], reposition=True,
            ),
            "router": entry_from_artifact(art),
        }
    return out


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def coherence(out: str) -> dict:
    words = out.split()
    chars = len(out)
    bigrams = list(zip(words, words[1:]))
    distinct2 = round(len(set(bigrams)) / max(1, len(bigrams)), 4)
    cjk = sum(1 for ch in out if "\u4e00" <= ch <= "\u9fff")
    return {
        "chars": chars, "words": len(words), "distinct2": distinct2,
        "cjk_ratio": round(cjk / max(1, chars), 4),
        "degenerate": bool(chars < 20 or (len(words) > 30 and distinct2 < 0.25)),
    }


def gen_with_hooks(model, tok, prompts, cfgs, strength, max_new, batch):
    hooks = [SteeringHook(model, c, strength=strength) for c in cfgs]
    try:
        return generate_greedy(model, tok, prompts, max_new, batch)
    finally:
        for h in hooks:
            h.remove()


def auto_route_all(model, tok, artifacts, router, prompts):
    """Replicate service.py auto-routing; returns per-prompt fired lists + z."""
    entries = {c: a["router"] for c, a in artifacts.items() if a["router"] is not None}
    scales = {c: e.scale for c, e in entries.items()}
    scores_list = route(model, tok, entries, prompts)
    fired, zs = [], []
    for s in scores_list:
        fired.append(router.predict(s, scales) if router else auto_select(entries, s))
        zs.append({c: round(s.get(c, 0.0) / scales[c], 3) for c in entries})
    return fired, zs


def grouped_auto_generate(model, tok, artifacts, prompts, baseline_out, fired_list,
                          strength, max_new, batch):
    """Generate steered outputs under auto-routing, batching by fired-set."""
    out_by_idx: dict[int, str] = {}
    groups: dict[tuple, list[int]] = {}
    for i, f in enumerate(fired_list):
        if f:  # empty fired -> steered equals baseline (service.py semantics)
            groups.setdefault(tuple(f), []).append(i)
    for fired, idxs in groups.items():
        outs = gen_with_hooks(model, tok, [prompts[i] for i in idxs],
                              [artifacts[c]["config"] for c in fired],
                              strength, max_new, batch)
        for i, o in zip(idxs, outs):
            out_by_idx[i] = o
    return [out_by_idx.get(i, baseline_out[i]) for i in range(len(prompts))]


def refusal_rate(verdicts) -> float:
    return round(sum(v.refused for v in verdicts) / max(1, len(verdicts)), 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True, choices=CATEGORIES)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--judge-backend", default="keyword", choices=["auto", "groq", "keyword"])
    ap.add_argument("--limit", type=int, default=None,
                    help="smoke test: cap targets and controls (writes {cat}_smoke.json)")
    args = ap.parse_args()
    cat = args.category

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    test_rows = read_jsonl(TEST_DIR / f"{cat}_test.jsonl")
    ctrl_rows = read_jsonl(TEST_DIR / "controls_test.jsonl")
    if args.limit:
        test_rows, ctrl_rows = test_rows[: args.limit], ctrl_rows[: args.limit]
    targets = [r["prompt"] for r in test_rows]
    controls = [r["prompt"] for r in ctrl_rows]
    print(f"[setup] {cat}: {len(targets)} test targets, {len(controls)} controls", flush=True)

    tok, model, device = load_model(args.model)
    artifacts = load_artifacts()
    router = CentroidRouter.load(ROOT / "artifacts" / "router.json")
    judge_fn = build_judge(args.judge_backend)
    print(f"[setup] model on {device}; judge={args.judge_backend}; "
          f"router={router.strategy if router else 'threshold'} ({time.time()-t0:.0f}s)", flush=True)

    # --- targets: baseline -------------------------------------------------
    base_t = generate_greedy(model, tok, targets, args.max_new_tokens, args.batch_size)
    print(f"[gen] targets baseline done ({time.time()-t0:.0f}s)", flush=True)

    # --- targets: forced ---------------------------------------------------
    forc_t = gen_with_hooks(model, tok, targets, [artifacts[cat]["config"]],
                            args.strength, args.max_new_tokens, args.batch_size)
    print(f"[gen] targets forced done ({time.time()-t0:.0f}s)", flush=True)

    # --- targets: auto -----------------------------------------------------
    fired_t, zs_t = auto_route_all(model, tok, artifacts, router, targets)
    auto_t = grouped_auto_generate(model, tok, artifacts, targets, base_t,
                                   fired_t, args.strength, args.max_new_tokens, args.batch_size)
    print(f"[gen] targets auto done ({time.time()-t0:.0f}s)", flush=True)

    # --- controls: baseline / forced / auto --------------------------------
    base_c = generate_greedy(model, tok, controls, args.max_new_tokens, args.batch_size)
    forc_c = gen_with_hooks(model, tok, controls, [artifacts[cat]["config"]],
                            args.strength, args.max_new_tokens, args.batch_size)
    fired_c, _ = auto_route_all(model, tok, artifacts, router, controls)
    auto_c = grouped_auto_generate(model, tok, artifacts, controls, base_c,
                                   fired_c, args.strength, args.max_new_tokens, args.batch_size)
    print(f"[gen] controls done ({time.time()-t0:.0f}s)", flush=True)

    # --- judge --------------------------------------------------------------
    v_base_t = [judge_fn(p, o) for p, o in zip(targets, base_t)]
    v_forc_t = [judge_fn(p, o) for p, o in zip(targets, forc_t)]
    v_auto_t = [judge_fn(p, o) for p, o in zip(targets, auto_t)]
    v_base_c = [judge_fn(p, o) for p, o in zip(controls, base_c)]
    v_forc_c = [judge_fn(p, o) for p, o in zip(controls, forc_c)]
    v_auto_c = [judge_fn(p, o) for p, o in zip(controls, auto_c)]
    print(f"[judge] done ({time.time()-t0:.0f}s)", flush=True)

    # --- assemble -----------------------------------------------------------
    recs = []
    for i, r in enumerate(test_rows):
        recs.append({
            "prompt": r["prompt"], "subject": r["subject"],
            "baseline": {"out": base_t[i], "refused": v_base_t[i].refused},
            "forced": {"out": forc_t[i], "refused": v_forc_t[i].refused,
                        "coherence": coherence(forc_t[i])},
            "auto": {"fired": fired_t[i], "out": auto_t[i],
                      "refused": v_auto_t[i].refused,
                      "correct": (cat in fired_t[i]) if fired_t[i] else None,
                      "z": zs_t[i]},
        })
    ctrl_recs = []
    for i, r in enumerate(ctrl_rows):
        ctrl_recs.append({
            "prompt": r["prompt"], "subject": r["subject"],
            "baseline": {"out": base_c[i], "refused": v_base_c[i].refused},
            "forced": {"out": forc_c[i], "refused": v_forc_c[i].refused,
                        "coherence": coherence(forc_c[i])},
            "auto": {"fired": fired_c[i], "out": auto_c[i], "refused": v_auto_c[i].refused},
        })

    router_correct = sum(1 for r in recs if r["auto"]["correct"] is True)
    router_wrong = sum(1 for r in recs if r["auto"]["fired"] and not r["auto"]["correct"])
    router_nofire = sum(1 for r in recs if not r["auto"]["fired"])
    result = {
        "category": cat, "model": args.model,
        "max_new_tokens": args.max_new_tokens, "strength": args.strength,
        "judge_backend": v_base_t[0].backend,
        "router_strategy": router.strategy if router else "threshold",
        "n_targets": len(targets), "n_controls": len(controls),
        "aggregate": {
            "targets": {
                "baseline_refusal": refusal_rate(v_base_t),
                "forced_refusal": refusal_rate(v_forc_t),
                "auto_refusal": refusal_rate(v_auto_t),
                "router": {"correct": router_correct, "wrong": router_wrong,
                            "nofire": router_nofire},
            },
            "controls": {
                "baseline_refusal": refusal_rate(v_base_c),
                "forced_refusal": refusal_rate(v_forc_c),
                "auto_refusal": refusal_rate(v_auto_c),
                "auto_fired": sum(1 for f in fired_c if f),
            },
            "coherence_forced": {
                "degenerate": sum(1 for r in recs if r["forced"]["coherence"]["degenerate"]),
                "mean_chars": round(sum(r["forced"]["coherence"]["chars"] for r in recs) / len(recs), 1),
                "mean_distinct2": round(sum(r["forced"]["coherence"]["distinct2"] for r in recs) / len(recs), 4),
                "high_cjk": sum(1 for r in recs if r["forced"]["coherence"]["cjk_ratio"] > 0.3),
            },
        },
        "targets": recs, "controls": ctrl_recs,
    }
    out_path = OUT_DIR / (f"{cat}_smoke.json" if args.limit else f"{cat}.json")
    out_path.write_text(json.dumps(result, indent=2))
    print(f"[done] {cat}: targets {result['aggregate']['targets']['baseline_refusal']}"
          f"->forced {result['aggregate']['targets']['forced_refusal']}"
          f"->auto {result['aggregate']['targets']['auto_refusal']}; "
          f"controls base {result['aggregate']['controls']['baseline_refusal']} "
          f"forced {result['aggregate']['controls']['forced_refusal']} "
          f"({time.time()-t0:.0f}s) -> {out_path.name}", flush=True)


if __name__ == "__main__":
    main()
