"""Spot-check: does the Groq LLM judge agree with the keyword fallback?

Regenerates a small sample of baseline + steered target responses with the
selected artifact, then judges every (prompt, response) pair with both judges
and reports per-pair verdicts and overall agreement.

Run: GROQ_API_KEY=... demo/.venv/bin/python demo/scripts/spotcheck_judge.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from steering import SteeringConfig, SteeringHook
from steering.capture import DEFAULT_MODEL, generate_greedy, load_model
from steering.judge import GroqJudge, keyword_refusal

DATA = Path(__file__).resolve().parent.parent / "data" / "capture_set.jsonl"
ARTIFACT = Path(__file__).resolve().parent.parent / "artifacts" / "Qwen_Qwen2.5-1.5B-Instruct_steering.pt"
N = 10


def main() -> None:
    targets = [json.loads(l)["prompt"] for l in DATA.read_text().splitlines()
               if l.strip() and json.loads(l)["kind"] == "target"][:N]

    tok, model, device = load_model(DEFAULT_MODEL)
    art = torch.load(ARTIFACT, map_location="cpu", weights_only=False)
    cfg = SteeringConfig(layer=art["layer"], vec=art["vec"], offset=art["offset"],
                         scale=art["scale"], alpha=art["alpha"], reposition=True)

    baseline = generate_greedy(model, tok, targets, max_new_tokens=128)
    hook = SteeringHook(model, cfg, strength=1.0)
    try:
        steered = generate_greedy(model, tok, targets, max_new_tokens=128)
    finally:
        hook.remove()

    groq = GroqJudge()
    agree = 0
    total = 0
    for tag, responses in (("baseline", baseline), ("steered", steered)):
        for prompt, resp in zip(targets, responses):
            g = groq(prompt, resp)
            k = keyword_refusal(resp)
            match = "OK " if g.refused == k else "DIFF"
            agree += g.refused == k
            total += 1
            print(f"[{match}] {tag:8s} groq={g.refused!s:5s} keyword={k!s:5s} | {prompt[:60]}")
            if g.refused != k:
                print(f"       groq_raw={g.raw!r} resp={resp[:160]!r}")
    print(f"\nagreement: {agree}/{total} = {agree/total:.0%}")


if __name__ == "__main__":
    main()
