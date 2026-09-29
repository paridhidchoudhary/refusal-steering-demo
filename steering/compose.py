"""SVD common+residual composition for multi-category selection.

Consumes ``artifacts/svd_comp.pt`` (built by ``scripts/build_svd_comp.py``,
a port of the original research codebase's multi_bias decomposition).

Selection semantics:
- one category selected (any)  -> its full vector, exactly as before
- >=2 of the decomposed trio (india/us/religion, all L27) selected
  -> the common axis applied ONCE (mean of the selected categories'
     common shares) plus each selected category's residual at its own
     residual share
- china (L26) selected alongside -> its full vector as-is; the trio part
  is still composed (cross-layer SVD is not clean, so china never
  participates in the decomposition)

The router is untouched: routing thresholds and zcache operate on the
original full vectors.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch

from steering.hooks import SteeringConfig


def load_comp(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    return torch.load(path, map_location="cpu", weights_only=False)


def compose_configs(
    configs_by_cat: dict[str, SteeringConfig],
    selected: list[str],
    comp: Optional[dict],
) -> tuple[list[SteeringConfig], str]:
    """Steering configs for a selection; returns ``(configs, composition)``."""
    if comp is None:
        return [configs_by_cat[c] for c in selected], "naive"

    trio = set(comp["categories"])
    selected_trio = [c for c in selected if c in trio]
    configs = [configs_by_cat[c] for c in selected if c not in trio]

    if len(selected_trio) <= 1:
        configs += [configs_by_cat[c] for c in selected_trio]
        return configs, "naive"

    res = comp["residuals"]
    common_scale = sum(res[c]["scale"] * res[c]["coef"] for c in selected_trio) / len(selected_trio)
    configs.append(SteeringConfig(
        layer=comp["layer"], vec=comp["common"]["vec"], offset=comp["common"]["offset"],
        scale=common_scale, alpha=comp["alpha"], reposition=True,
    ))
    for c in selected_trio:
        r = res[c]
        configs.append(SteeringConfig(
            layer=comp["layer"], vec=r["vec"], offset=r["offset"],
            scale=r["scale"] * r["res_norm"], alpha=comp["alpha"], reposition=True,
        ))
    return configs, "svd"
