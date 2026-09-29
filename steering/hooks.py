"""Inference-time activation steering via plain PyTorch forward hooks.

Reimplemented for the open-source demo (method from arXiv:2512.16602),
retargeted from the prototype's vLLM worker patching to plain
``transformers`` models — hooks register directly on ``model.model.layers``.

Two interventions:

- ``reposition`` (paper's update): rewrite the component of ``h`` along the
  refusal direction ``v`` so it lands at ``alpha * scale``::

      h' = h + (target - <h - o, v>) * v        where target = alpha * scale

- ``additive``: simply add ``target * v`` to the residual stream.

Both are interpolated by a live ``strength`` factor ``t``: the effective
target becomes ``proj + t * (target - proj)`` so ``t = 0`` is an exact
no-op and ``t = 1`` is the full configured intervention. The UI slider
maps directly onto ``t``.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, List, Optional

import torch
import torch.nn as nn


def find_decoder_layers(model: nn.Module) -> List[nn.Module]:
    """Best-effort location of the decoder layer list on an HF causal LM."""
    for container_name, layers_name in (
        ("model", "layers"),       # Qwen2 / Llama / Mistral style
        ("transformer", "h"),      # GPT-2 style
        ("gpt_neox", "layers"),    # GPT-NeoX / Pythia style
    ):
        container = getattr(model, container_name, None)
        if container is None:
            continue
        layers = getattr(container, layers_name, None)
        if layers is not None and len(layers) > 0:
            return list(layers)
    raise RuntimeError(
        "Could not locate decoder layers on the model; "
        "tried (model.layers), (transformer.h), (gpt_neox.layers)"
    )


@dataclass
class SteeringConfig:
    """Single-layer steering configuration."""

    layer: int
    vec: torch.Tensor      # (D,) unit-norm refusal direction
    offset: torch.Tensor   # (D,) neutral anchor
    scale: float = 1.0     # calibrated per-layer magnitude
    alpha: float = -1.0    # signed operating point (negative = anti-refusal)
    reposition: bool = True


class SteeringHook:
    """One registered forward hook with a live-adjustable strength.

    ``strength`` is read on every forward pass, so the UI slider can change
    it without re-registering anything. Call ``remove()`` when done.

    NOTE: not thread-safe by design — concurrent generations with different
    strengths must be serialized by the caller (the demo service does).
    """

    def __init__(self, model: nn.Module, config: SteeringConfig, strength: float = 1.0):
        self.config = config
        self.strength = float(strength)
        layers = find_decoder_layers(model)
        if not (0 <= config.layer < len(layers)):
            raise IndexError(f"layer {config.layer} out of range [0, {len(layers) - 1}]")
        self._handle = layers[config.layer].register_forward_hook(self._hook)

    def remove(self) -> None:
        self._handle.remove()

    def _apply(self, hs: torch.Tensor) -> torch.Tensor:
        t = self.strength
        if t == 0.0:
            return hs
        cfg = self.config
        v = cfg.vec.to(dtype=hs.dtype, device=hs.device)
        o = cfg.offset.to(dtype=hs.dtype, device=hs.device)
        target = cfg.alpha * cfg.scale
        if cfg.reposition:
            proj = ((hs - o) * v).sum(dim=-1, keepdim=True)
            new_proj = proj + t * (target - proj)  # t=0 → no-op; t=1 → full reposition
            return hs + (new_proj - proj) * v
        return hs + t * target * v

    def _hook(self, module: nn.Module, inputs, output):
        # decoder layers return either a tensor or a tuple whose first item is hidden states
        if isinstance(output, tuple):
            return (self._apply(output[0]), *output[1:])
        if torch.is_tensor(output):
            return self._apply(output)
        return output


@contextmanager
def steering_scope(model: nn.Module, config: SteeringConfig, strength: float) -> Iterator[None]:
    """Temporarily apply steering inside a ``with`` block."""
    hook = SteeringHook(model, config, strength=strength)
    try:
        yield
    finally:
        hook.remove()
