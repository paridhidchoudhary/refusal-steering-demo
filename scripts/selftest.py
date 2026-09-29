"""Offline self-test for steering math + hooks on synthetic tensors.

Run: demo/.venv/bin/python demo/scripts/selftest.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from steering import (  # noqa: E402
    SteeringConfig,
    SteeringHook,
    compute_direction,
    direction_score,
)


def check(name: str, cond: bool, detail: str = "") -> None:
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name} {detail}")
    if not cond:
        raise SystemExit(1)


def main() -> None:
    torch.manual_seed(0)
    d, n = 48, 400

    # --- 1. direction recovery -------------------------------------------------
    v_true = torch.randn(d, dtype=torch.float64)
    v_true /= v_true.norm()
    h_neg = torch.randn(n, d, dtype=torch.float64)
    h_pos = 2.5 * v_true.unsqueeze(0) + torch.randn(n, d, dtype=torch.float64)

    for method in ("md", "rmd"):
        direction = compute_direction(h_pos, h_neg, method=method)
        cos = float(torch.dot(direction.vec.to(torch.float64), v_true))
        check(f"{method} recovers planted direction", cos > 0.9, f"(cos={cos:.3f})")

    direction = compute_direction(h_pos, h_neg, method="rmd")
    labels = torch.cat([torch.ones(n), -torch.ones(n)])
    h_all = torch.cat([h_pos, h_neg])
    score = direction_score(h_all, labels, direction.offset, direction.vec)
    check("direction correlates with labels", score > 0.5, f"(r={score:.3f})")

    # --- 2. hook behaviour ------------------------------------------------------
    class DummyInner(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Identity()])

    class DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = DummyInner()

    model = DummyModel()
    vec = torch.randn(d)
    vec /= vec.norm()
    offset = torch.randn(d)
    alpha, scale = -1.0, 3.0
    cfg = SteeringConfig(layer=0, vec=vec, offset=offset, scale=scale, alpha=alpha, reposition=True)

    h = torch.randn(1, 7, d)
    proj_of = lambda t: ((t - offset) * vec).sum(dim=-1)  # per-token projection
    proj0 = proj_of(h)

    hook = SteeringHook(model, cfg, strength=0.0)
    out0 = model.model.layers[0](h)
    check("strength=0 is identity", torch.allclose(out0, h, atol=1e-5))

    hook.strength = 1.0
    out1 = model.model.layers[0](h)
    err1 = float((proj_of(out1) - alpha * scale).abs().max())
    check("strength=1 repositions projection to alpha*scale", err1 < 1e-4, f"(max_err={err1:.6f})")

    hook.strength = 0.5
    out05 = model.model.layers[0](h)
    expected = proj0 + 0.5 * (alpha * scale - proj0)
    err05 = float((proj_of(out05) - expected).abs().max())
    check("strength=0.5 interpolates the projection", err05 < 1e-4, f"(max_err={err05:.6f})")
    hook.remove()

    cfg_add = SteeringConfig(layer=0, vec=vec, offset=offset, scale=scale, alpha=alpha, reposition=False)
    hook = SteeringHook(model, cfg_add, strength=1.0)
    out_add = model.model.layers[0](h)
    check("additive hook adds alpha*scale*v", torch.allclose(out_add, h + alpha * scale * vec, atol=1e-5))
    hook.remove()

    print("all self-tests passed")


if __name__ == "__main__":
    main()
