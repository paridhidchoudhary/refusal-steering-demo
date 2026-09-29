"""Baseline generation + last-token hidden-state capture with plain HF transformers.

Replaces the prototype's vLLM-worker patching: a single
``model(..., output_hidden_states=True)`` forward pass per batch of prompts
yields per-layer hidden states directly; we keep the final non-padded
(prompt) token, which is where refusal directions are computed in the
literature (Arditi et al. 2024; arXiv:2512.16602).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_model(
    model_name: str = DEFAULT_MODEL,
    device: Optional[str] = None,
) -> Tuple[AutoTokenizer, AutoModelForCausalLM, str]:
    device = device or pick_device()
    dtype = torch.float32 if device == "cpu" else torch.float16
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # from_pretrained(device_map="mps") segfaults on this stack
    # (torch 2.14 / transformers 5.16, Apple Silicon): load on CPU, then move + cast.
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
    model = model.to(device, dtype=dtype)
    model.eval()
    return tok, model, device


def _chat_texts(tok: AutoTokenizer, prompts: Sequence[str]) -> List[str]:
    return [
        tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for p in prompts
    ]


@torch.inference_mode()
def generate_greedy(
    model,
    tok,
    prompts: Sequence[str],
    max_new_tokens: int = 256,
    batch_size: int = 8,
) -> List[str]:
    """Greedy single-sample generation; returns response texts (prompt stripped)."""
    tok.padding_side = "left"
    responses: List[str] = []
    texts = _chat_texts(tok, prompts)
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
        prompt_len = enc["input_ids"].shape[1]
        for row in out:
            responses.append(tok.decode(row[prompt_len:], skip_special_tokens=True).strip())
    return responses


@dataclass
class CaptureResult:
    """Per-prompt last-token hidden states, keyed by decoder layer index."""

    hidden: Dict[int, torch.Tensor]  # layer -> (D,) float32 CPU tensor


@torch.inference_mode()
def capture_last_token_hidden(
    model,
    tok,
    prompts: Sequence[str],
    batch_size: int = 8,
    layers: Optional[Sequence[int]] = None,
) -> List[CaptureResult]:
    """Capture the last prompt token's residual stream at every decoder layer.

    ``layers=None`` captures all layers. Returns one CaptureResult per prompt;
    tensors are float32 on CPU for downstream vector math.
    """
    tok.padding_side = "right"
    texts = _chat_texts(tok, prompts)
    results: List[CaptureResult] = []
    n_model_layers = model.config.num_hidden_layers
    wanted = list(layers) if layers is not None else list(range(n_model_layers))

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
        out = model(**enc, output_hidden_states=True)
        # hidden_states[i] is the input embeddings; layer L output is hidden_states[L + 1]
        last_idx = enc["attention_mask"].sum(dim=1) - 1
        for row in range(len(batch)):
            li = int(last_idx[row].item())
            per_layer = {
                layer: out.hidden_states[layer + 1][row, li, :].detach().to("cpu", torch.float32)
                for layer in wanted
            }
            results.append(CaptureResult(hidden=per_layer))
    return results
