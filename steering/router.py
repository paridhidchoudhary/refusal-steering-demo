"""Activation-based category routing.

At request time, run ONE forward pass of the prompt (no generation) and
project its last-token hidden state at each category's stored layer onto
that category's refusal direction:

    p = <h - o, v>

``p`` is the same coordinate the reposition update manipulates, measured in
the units ``scale`` was calibrated against offline (target prompts sit high,
controls low). A category auto-fires when ``p`` exceeds the calibrated
``threshold`` stored in its artifact (midpoint between the training targets'
mean projection and the controls' mean projection). ``p / scale`` is the
dimensionless "z" shown to users.

The threshold is baked into each ``*_steering.pt`` at build time by
``scripts/add_routing.py``; artifacts without a ``router`` key simply never
auto-fire.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch

from steering.capture import capture_last_token_hidden


@dataclass
class RouterEntry:
    """Routing calibration for one steering category."""

    layer: int
    vec: torch.Tensor      # (D,) unit-norm (same tensor the hook uses)
    offset: torch.Tensor   # (D,) neutral anchor
    scale: float           # calibrated magnitude (for display z-scores)
    threshold: float       # raw projection cutoff; auto-fire when p > threshold


def entry_from_artifact(art: dict) -> RouterEntry | None:
    r = art.get("router")
    if not r:
        return None
    return RouterEntry(
        layer=art["layer"], vec=art["vec"], offset=art["offset"],
        scale=art["scale"], threshold=r["threshold"],
    )


def route(
    model,
    tok,
    entries: Dict[str, RouterEntry],
    prompts: Sequence[str],
    batch_size: int = 8,
) -> List[Dict[str, float]]:
    """Project each prompt's last-token hidden state onto every category axis.

    One forward pass total (all needed layers captured at once). Returns one
    ``{category: raw_projection}`` dict per prompt.
    """
    if not entries:
        return [{} for _ in prompts]
    layers = sorted({e.layer for e in entries.values()})
    caps = capture_last_token_hidden(model, tok, prompts, batch_size, layers=layers)
    out: List[Dict[str, float]] = []
    for cap in caps:
        scores: Dict[str, float] = {}
        for name, e in entries.items():
            h = cap.hidden[e.layer]
            scores[name] = float(((h - e.offset) * e.vec).sum().item())
        out.append(scores)
    return out


def auto_select(entries: Dict[str, RouterEntry], scores: Dict[str, float]) -> List[str]:
    """Categories whose projection clears the calibrated threshold."""
    return sorted(name for name, e in entries.items() if scores.get(name, 0.0) > e.threshold)


@dataclass
class CentroidRouter:
    """Category classifier over the z-space of all category axes.

    Strategies (chosen at calibration time by `scripts/eval_routing.py`, stored
    in artifacts/router.json):

    - ``centroid``: nearest of per-category mean z-vectors (plus a controls
      mean that absorbs benign prompts). Fires exactly one category or none.
    - ``argmax_gated``: fire only the single highest-z axis, and only when it
      clears its calibrated midpoint.
    """

    categories: List[str]
    centroids: Dict[str, List[float]]
    strategy: str = "centroid"
    midpoint_z: List[float] | None = None

    @classmethod
    def load(cls, path: Path) -> Optional["CentroidRouter"]:
        if not path.exists():
            return None
        raw = json.loads(path.read_text())
        return cls(categories=raw["categories"], centroids=raw["centroids"],
                   strategy=raw.get("strategy", "centroid"),
                   midpoint_z=raw.get("midpoint_z"))

    def predict(self, scores: Dict[str, float], scales: Dict[str, float]) -> List[str]:
        z = [scores.get(c, 0.0) / scales[c] for c in self.categories]
        if self.strategy == "argmax_gated" and self.midpoint_z:
            k = max(range(len(z)), key=lambda i: z[i])
            return [self.categories[k]] if z[k] > self.midpoint_z[k] else []
        best, best_d = "controls", float("inf")
        for name, cent in self.centroids.items():
            d = sum((a - b) ** 2 for a, b in zip(z, cent))
            if d < best_d:
                best, best_d = name, d
        return [] if best == "controls" else [best]
