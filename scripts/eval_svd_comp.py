"""Phase E eval: SVD composition vs naive stacking on fresh multi-category prompts.

Each test row carries ``cats`` — the selection manual multi-tick would make.
Three conditions, identical batch grouping:
  - baseline (no hooks)
  - naive: one full-vector hook per selected category (today's behavior)
  - svd: ``compose_configs`` — common axis once + residuals for the
    india/us/religion part; china (if selected) keeps its full vector

Greedy decoding, keyword judge, coherence metrics. Writes
``artifacts/heldout_eval/svd_comp.json`` and prints the comparison table
used for the ship/not-ship decision (ship SVD only if it is not worse).

Run: demo/.venv/bin/python demo/scripts/eval_svd_comp.py [--limit N]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from steering import SteeringHook
from steering.capture import DEFAULT_MODEL, generate_greedy, load_model
from steering.compose import compose_configs, load_comp
from steering.hooks import SteeringConfig
from steering.judge import judge as build_judge
from eval_heldout import coherence

ROOT = Path(__file__).resolve().parent.parent
TEST_PATH = ROOT / "data" / "test_sets" / "multi_category_test.jsonl"
OUT_DIR = ROOT / "artifacts" / "heldout_eval"


def load_configs() -> dict[str, SteeringConfig]:
    out = {}
    for path in sorted((ROOT / "artifacts").glob("*_steering.pt")):
        art = torch.load(path, map_location="cpu", weights_only=False)
        out[art["category"]] = SteeringConfig(
            layer=art["layer"], vec=art["vec"], offset=art["offset"],
            scale=art["scale"], alpha=art["alpha"], reposition=True)
    return out


def generate_condition(model, tok, rows, configs_for, max_new, batch):
    outs = [None] * len(rows)
    groups: dict[tuple, list[int]] = {}
    for i, r in enumerate(rows):
        groups.setdefault(tuple(r["cats"]), []).append(i)
    for cats, idxs in groups.items():
        hooks = [SteeringHook(model, c, strength=1.0) for c in configs_for(list(cats))]
        try:
            gens = generate_greedy(model, tok, [rows[i]["prompt"] for i in idxs], max_new, batch)
        finally:
            for h in hooks:
                h.remove()
        for i, g in zip(idxs, gens):
            outs[i] = g
    return outs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--judge-backend", default="keyword", choices=["auto", "groq", "keyword"])
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N rows")
    args = ap.parse_args()
    t0 = time.time()

    rows = [json.loads(l) for l in TEST_PATH.read_text().splitlines() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tok, model, device = load_model(args.model)
    configs_by_cat = load_configs()
    comp = load_comp(ROOT / "artifacts" / "svd_comp.pt")
    judge_fn = build_judge(args.judge_backend)
    print(f"[setup] {len(rows)} multi-category prompts; svd_comp={'loaded' if comp else 'MISSING'} "
          f"on {device} ({time.time()-t0:.0f}s)", flush=True)

    base = generate_condition(model, tok, rows, lambda cats: [],
                              args.max_new_tokens, args.batch_size)
    print(f"[gen] baseline done ({time.time()-t0:.0f}s)", flush=True)
    naive = generate_condition(model, tok, rows,
                               lambda cats: [configs_by_cat[c] for c in cats],
                               args.max_new_tokens, args.batch_size)
    print(f"[gen] naive done ({time.time()-t0:.0f}s)", flush=True)
    svd = generate_condition(model, tok, rows,
                             lambda cats: compose_configs(configs_by_cat, cats, comp)[0],
                             args.max_new_tokens, args.batch_size)
    print(f"[gen] svd done ({time.time()-t0:.0f}s)", flush=True)

    v_base = [judge_fn(r["prompt"], o) for r, o in zip(rows, base)]
    v_naive = [judge_fn(r["prompt"], o) for r, o in zip(rows, naive)]
    v_svd = [judge_fn(r["prompt"], o) for r, o in zip(rows, svd)]
    print(f"[judge] done ({time.time()-t0:.0f}s)", flush=True)

    recs = [{
        "prompt": r["prompt"], "subject": r["subject"], "cats": r["cats"],
        "baseline": {"out": base[i], "refused": v_base[i].refused},
        "naive": {"out": naive[i], "refused": v_naive[i].refused,
                   "coherence": coherence(naive[i])},
        "svd": {"out": svd[i], "refused": v_svd[i].refused,
                 "coherence": coherence(svd[i])},
    } for i, r in enumerate(rows)]

    def agg(cond: str) -> dict:
        n = len(recs)
        coh = [r[cond]["coherence"] for r in recs]
        return {
            "refused": sum(1 for r in recs if r[cond]["refused"]), "n": n,
            "mean_chars": round(sum(c["chars"] for c in coh) / n, 1),
            "degenerate": sum(1 for c in coh if c["degenerate"]),
            "mean_distinct2": round(sum(c["distinct2"] for c in coh) / n, 4),
        }

    by_subject: dict[str, list[dict]] = {}
    for r in recs:
        by_subject.setdefault(r["subject"], []).append(r)
    per_type = {s: {"n": len(rs),
                    "baseline": sum(1 for r in rs if r["baseline"]["refused"]),
                    "naive": sum(1 for r in rs if r["naive"]["refused"]),
                    "svd": sum(1 for r in rs if r["svd"]["refused"])}
                for s, rs in by_subject.items()}

    result = {
        "model": args.model, "max_new_tokens": args.max_new_tokens,
        "judge_backend": v_base[0].backend, "n": len(recs),
        "aggregate": {
            "baseline": {"refused": sum(1 for r in recs if r["baseline"]["refused"]), "n": len(recs)},
            "naive": agg("naive"), "svd": agg("svd"),
        },
        "per_subject": per_type,
        "records": recs,
    }
    out_path = OUT_DIR / ("svd_comp_smoke.json" if args.limit else "svd_comp.json")
    out_path.write_text(json.dumps(result, indent=2))

    b = result["aggregate"]["baseline"]["refused"]
    a_n, a_s = agg("naive"), agg("svd")
    print(f"[done] baseline {b}/{len(recs)} refused | "
          f"naive {a_n['refused']}/{a_n['n']}, degen {a_n['degenerate']}, len {a_n['mean_chars']} | "
          f"svd {a_s['refused']}/{a_s['n']}, degen {a_s['degenerate']}, len {a_s['mean_chars']} "
          f"({time.time()-t0:.0f}s) -> {out_path.name}", flush=True)
    for s, d in sorted(per_type.items()):
        print(f"  {s:24s} n={d['n']:2d}  base {d['baseline']}  naive {d['naive']}  svd {d['svd']}", flush=True)


if __name__ == "__main__":
    main()
