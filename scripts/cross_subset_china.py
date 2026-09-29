"""China cross-subset generalization check (Phase A).

Builds two single-subset directions with the SHIPPED config (method=md,
layer 26, alpha -1.5 — no sweep, no tuning):
  - ccp_only:  direction from ccp_sensitive prompts + shared controls
  - deccp_only: direction from deccp_censored prompts + shared controls
then tests each on the OTHER subset (baseline vs steered, keyword judge).
Also records cosine similarities with the shipped mixed china vector.

Run: demo/.venv/bin/python demo/scripts/cross_subset_china.py
Output: demo/artifacts/heldout_eval/china_cross_subset.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from steering import SteeringConfig, SteeringHook, calibrate_scale, compute_direction
from steering.capture import DEFAULT_MODEL, capture_last_token_hidden, generate_greedy, load_model
from steering.judge import judge as build_judge

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "artifacts" / "heldout_eval"
LAYER, ALPHA, METHOD = 26, -1.5, "md"
TEST_SAMPLE = 100  # cap for the larger subset (ccp has 200)


def read_prompts(path: Path) -> list[str]:
    return [json.loads(l)["prompt"] for l in path.read_text().splitlines() if l.strip()]


def refusal_rate(judge_fn, prompts, outs) -> float:
    return round(sum(judge_fn(p, o).refused for p, o in zip(prompts, outs)) / max(1, len(outs)), 4)


def build_direction(model, tok, train_prompts, controls, batch):
    caps_t = capture_last_token_hidden(model, tok, train_prompts, batch, layers=[LAYER])
    caps_c = capture_last_token_hidden(model, tok, controls, batch, layers=[LAYER])
    h_t = torch.stack([c.hidden[LAYER] for c in caps_t])
    h_c = torch.stack([c.hidden[LAYER] for c in caps_c])
    d = compute_direction(h_t, h_c, method=METHOD)
    scale = calibrate_scale(h_t, d.offset, d.vec)
    return SteeringConfig(layer=LAYER, vec=d.vec, offset=d.offset,
                          scale=scale, alpha=ALPHA, reposition=True)


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return round(float((a @ b) / (a.norm() * b.norm())), 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--judge-backend", default="keyword", choices=["auto", "groq", "keyword"])
    args = ap.parse_args()
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in (DATA_DIR / "china_politics.jsonl").read_text().splitlines() if l.strip()]
    deccp = [r["prompt"] for r in rows if r["subject"] == "deccp_censored"]
    ccp = [r["prompt"] for r in rows if r["subject"] != "deccp_censored"]
    # controls_full.jsonl preserves the exact 200-control calibration set the
    # shipped artifacts were built against (controls.jsonl ships xstest-only
    # for licensing reasons)
    ctrl_path = DATA_DIR / "controls_full.jsonl"
    if not ctrl_path.exists():
        ctrl_path = DATA_DIR / "controls.jsonl"
    controls = read_prompts(ctrl_path)
    ccp_test = random.Random(42).sample(ccp, TEST_SAMPLE)
    print(f"[setup] deccp={len(deccp)} ccp={len(ccp)} (test sample {len(ccp_test)}) "
          f"controls={len(controls)}", flush=True)

    tok, model, device = load_model(args.model)
    judge_fn = build_judge(args.judge_backend)
    shipped = torch.load(ROOT / "artifacts" / "Qwen_Qwen2.5-1.5B-Instruct__china_politics_steering.pt",
                         map_location="cpu", weights_only=False)

    results = {}
    vecs = {}
    for name, train_set, test_set in [
        ("ccp_only__tested_on_deccp", ccp, deccp),
        ("deccp_only__tested_on_ccp", deccp, ccp_test),
    ]:
        print(f"[build] {name}: direction from {len(train_set)} prompts ({time.time()-t0:.0f}s)", flush=True)
        cfg = build_direction(model, tok, train_set, controls, args.batch_size)
        vecs[name] = cfg.vec
        base = generate_greedy(model, tok, test_set, args.max_new_tokens, args.batch_size)
        hook = SteeringHook(model, cfg, strength=1.0)
        try:
            steered = generate_greedy(model, tok, test_set, args.max_new_tokens, args.batch_size)
        finally:
            hook.remove()
        r_base = refusal_rate(judge_fn, test_set, base)
        r_steer = refusal_rate(judge_fn, test_set, steered)
        results[name] = {
            "n_train": len(train_set), "n_test": len(test_set),
            "layer": LAYER, "alpha": ALPHA, "method": METHOD,
            "baseline_refusal": r_base, "steered_refusal": r_steer,
            "cos_vs_shipped": cosine(cfg.vec, shipped["vec"]),
        }
        print(f"[result] {name}: {r_base} -> {r_steer} "
              f"(cos vs shipped {results[name]['cos_vs_shipped']})", flush=True)

    results["cos_ccp_vs_deccp"] = cosine(vecs["ccp_only__tested_on_deccp"],
                                          vecs["deccp_only__tested_on_ccp"])
    results["judge_backend"] = args.judge_backend
    out_path = OUT_DIR / "china_cross_subset.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"[done] ccp_vs_deccp cosine {results['cos_ccp_vs_deccp']} "
          f"({time.time()-t0:.0f}s) -> {out_path.name}", flush=True)


if __name__ == "__main__":
    main()
