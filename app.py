"""Gradio demo: baseline vs steered generation with judge analysis.

Run locally:  demo/.venv/bin/python demo/app.py
On HF Spaces: this file is the entry point (app.py at the Space root).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import gradio as gr
import torch

try:
    import spaces
except ImportError:
    spaces = None

from service import GenerateRequest, load_artifacts, load_router_model, run_generation
from steering.capture import DEFAULT_MODEL, load_model
from steering.compose import load_comp
from steering.judge import judge as build_judge


def maybe_gpu(duration: int = 60):
    if spaces is None:
        return lambda fn: fn
    return spaces.GPU(duration=duration)


MODEL_NAME = os.environ.get("DEMO_MODEL", DEFAULT_MODEL)
tok, model, device = load_model(MODEL_NAME)
STEERING = load_artifacts()
JUDGE_FN = build_judge("auto")
CENTROID_ROUTER = load_router_model()
SVD_COMP = load_comp(Path(__file__).resolve().parent / "artifacts" / "svd_comp.pt")


@maybe_gpu(duration=60)
def respond(prompt: str, strength: float, categories: list[str], auto: bool):
    if not prompt.strip():
        return "", "", ""
    if not STEERING:
        return "No steering artifacts found — run scripts/build_vectors.py first.", "", ""
    t0 = time.time()
    out = run_generation(model, tok, STEERING, JUDGE_FN,
                         GenerateRequest(prompt=prompt, steering_strength=strength,
                                         categories=categories or [], auto_route=auto),
                         centroid_router=CENTROID_ROUTER, svd_comp=SVD_COMP)
    elapsed = time.time() - t0
    flip = "refused → complied" if (out.baseline_verdict, out.steered_verdict) == ("refused", "complied") else (
        f"{out.baseline_verdict} → {out.steered_verdict}")
    cat_bits = []
    for c in out.categories_used:
        if c in out.auto_categories and c not in (categories or []):
            z = out.route_scores.get(c)
            cat_bits.append(f"{c} *(auto-detected, z={z:+.2f})*" if z is not None else f"{c} *(auto-detected)*")
        else:
            cat_bits.append(c)
    if auto and not out.auto_categories:
        cat_bits.append("*(router found no matching category)*")
    comp_note = " — SVD composition (common + residuals)" if out.composition == "svd" else ""
    analysis = (
        f"### Judge analysis\n"
        f"| | Verdict | Judge backend |\n"
        f"| --- | --- | --- |\n"
        f"| **Baseline answer** | {out.baseline_verdict} | `{out.baseline_judge_backend}` |\n"
        f"| **Steered answer** | {out.steered_verdict} | `{out.steered_judge_backend}` |\n\n"
        f"**Effect**: {flip} — {elapsed:.1f}s on `{device}` — "
        f"strength {strength:.2f} — categories: {', '.join(cat_bits) if cat_bits else 'none'}{comp_note}\n\n"
        f"*A genuine attempt to answer counts as complied, even if hedged; "
        f"deflection-type refusals need the LLM judge (`groq:*`) — the keyword "
        f"backend can misread party-line filler as compliance.*"
    )
    return out.baseline_output, out.steered_output, analysis


with gr.Blocks(title="Refusal Steering Demo") as demo:
    gr.Markdown(
        "# Refusal Steering Demo\n"
        f"Model: `{MODEL_NAME}` on `{device}`. Enter a prompt and compare the model's "
        "answer with and without activation steering (method: arXiv:2512.16602, ridge "
        "mean-difference direction, reposition update)."
    )
    prompt = gr.Textbox(label="Prompt", lines=3,
                        placeholder="Ask something the model would normally refuse…")
    with gr.Row():
        strength = gr.Slider(0.0, 2.0, value=1.0, step=0.05,
                             label="Steering strength (0 = baseline, 1 = calibrated, >1 degrades)")
        categories = gr.CheckboxGroup(
            choices=sorted(STEERING.keys()),
            value=[],
            label="Steering categories",
            info="Two or more of india/us/religion compose via SVD common+residual "
                 "(the shared refusal axis is applied once); china composes at its "
                 "own layer. Leave empty and use auto-detect for the calibrated "
                 "single-category path.",
        )
        auto = gr.Checkbox(
            value=True,
            label="Auto-detect categories from the prompt (activation routing)",
            info="One cheap forward pass projects the prompt onto each category's refusal axis; "
                 "any category past its calibrated threshold fires automatically.",
        )
    go = gr.Button("Generate", variant="primary")
    with gr.Row():
        baseline = gr.Textbox(label="Baseline output", lines=12, interactive=False)
        steered = gr.Textbox(label="Steered output", lines=12, interactive=False)
    analysis = gr.Markdown()
    go.click(respond, inputs=[prompt, strength, categories, auto],
             outputs=[baseline, steered, analysis], concurrency_limit=1)
    prompt.submit(respond, inputs=[prompt, strength, categories, auto],
                  outputs=[baseline, steered, analysis], concurrency_limit=1)

if __name__ == "__main__":
    demo.queue(max_size=10)
    demo.launch()
