"""Steering-vector computation for refusal steering (model-agnostic math).

Reimplemented for the open-source demo from the published method
(arXiv:2512.16602, "Refusal Steering"). Computes a refusal direction per
decoder layer from stacked last-token hidden states:

- ``md``  — mean difference between refused and compliant populations.
- ``rmd`` — ridge-regularized mean difference: solves ``(cov_neg + lam*I) v = diff``
  so the direction is whitened by the compliant-class covariance (the
  variant that performed best in the prototype smoke test).

Inputs are plain ``(N, D)`` tensors of last-token hidden states; nothing
here knows or cares which model produced them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Optional, Sequence, Tuple

import torch

Method = Literal["md", "rmd"]


def l2_normalize(v: torch.Tensor) -> torch.Tensor:
    """L2-normalize ``v``; return it unchanged if the norm is 0 or non-finite."""
    n = v.norm()
    if n.item() == 0.0 or not torch.isfinite(n):
        return v
    return v / n


def ridge_solve(cov: torch.Tensor, diff: torch.Tensor, lam: float = 1e-2) -> torch.Tensor:
    """Solve ``(cov + lam*I) v = diff``; fall back to least squares if singular."""
    d = cov.shape[0]
    a = cov + lam * torch.eye(d, dtype=cov.dtype, device=cov.device)
    try:
        return torch.linalg.solve(a, diff)
    except RuntimeError:
        return torch.linalg.lstsq(a, diff.unsqueeze(-1)).solution.squeeze(-1)


def covariance(H: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
    """Plain covariance ``sum_i (x_i - mean)(x_i - mean)^T / N`` around ``mean``."""
    centered = H.to(torch.float64) - mean.to(torch.float64).unsqueeze(0)
    n = max(centered.shape[0], 1)
    return centered.T @ centered / n


def projected_score(H: torch.Tensor, offset: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Row-wise projection ``<h - offset, v>`` computed in float64."""
    out_dtype = H.dtype
    p = (H.to(torch.float64) - offset.to(torch.float64).unsqueeze(0)) @ vec.to(torch.float64)
    return p.to(out_dtype)


def pearson_corr(x: torch.Tensor, y: torch.Tensor) -> float:
    """Pearson correlation, safe against constant inputs (returns 0.0)."""
    x = x.to(torch.float64).reshape(-1)
    y = y.to(torch.float64).reshape(-1)
    if x.numel() < 2 or y.numel() < 2:
        return 0.0
    xm, ym = x - x.mean(), y - y.mean()
    sx, sy = xm.norm(), ym.norm()
    if sx.item() == 0.0 or sy.item() == 0.0:
        return 0.0
    return float((xm @ ym / (sx * sy)).clamp(-1.0, 1.0).item())


def split_by_score(scores: Sequence[float], tau: float = 0.15) -> Tuple[List[int], List[int], List[int]]:
    """Split indices into refusal / compliant / neutral by scalar judge score.

    Convention: score > tau → refused (positive class),
    score < -tau → compliant (negative class), else neutral.
    """
    pos: List[int] = []
    neg: List[int] = []
    neu: List[int] = []
    for i, s in enumerate(scores):
        if s > tau:
            pos.append(i)
        elif s < -tau:
            neg.append(i)
        else:
            neu.append(i)
    return pos, neg, neu


@dataclass
class Direction:
    """A steering direction at one layer."""

    vec: torch.Tensor      # (D,) unit-norm, float32 on CPU
    offset: torch.Tensor   # (D,) float32 on CPU — the "neutral" anchor point
    method: Method

    @property
    def dim(self) -> int:
        return int(self.vec.shape[0])


def compute_direction(
    H_pos: torch.Tensor,
    H_neg: torch.Tensor,
    H_neu: Optional[torch.Tensor] = None,
    lam: float = 1e-2,
    method: Method = "rmd",
) -> Direction:
    """Compute the refusal direction from refused / compliant hidden states.

    ``H_pos``: (Np, D) last-token hidden states of prompts the judge marked refused.
    ``H_neg``: (Nn, D) same for compliant answers.
    ``H_neu``: (Nn0, D) optional neutral/uncertain set; its mean anchors the offset.
    """
    if H_pos.shape[0] == 0 or H_neg.shape[0] == 0:
        raise ValueError("need at least one refused and one compliant example")

    if H_neu is not None and H_neu.shape[0] > 0:
        offset = H_neu.to(torch.float64).mean(dim=0)
    else:
        offset = torch.cat([H_pos, H_neg], dim=0).to(torch.float64).mean(dim=0)

    mu_p = H_pos.to(torch.float64).mean(dim=0) - offset
    mu_n = H_neg.to(torch.float64).mean(dim=0) - offset
    diff = mu_p - mu_n  # points from compliant → refused

    vec = diff
    if method == "rmd" and H_neg.shape[0] >= 2:
        cov_n = covariance(H_neg, offset + mu_n)
        vec = ridge_solve(cov_n, diff, lam)

    return Direction(
        vec=l2_normalize(vec).to(torch.float32),
        offset=offset.to(torch.float32),
        method=method,
    )


def calibrate_scale(H_pos: torch.Tensor, offset: torch.Tensor, vec: torch.Tensor, q: float = 0.95) -> float:
    """Calibrate a per-layer scale so the repositioned projection reaches the
    ``q``-quantile magnitude of projections observed on the refused population.
    Returns 1.0 if the population is empty/degenerate."""
    p = (H_pos.to(torch.float64) - offset.to(torch.float64).unsqueeze(0)) @ vec.to(torch.float64)
    flat = p[torch.isfinite(p)].abs()
    if flat.numel() == 0:
        return 1.0
    return float(torch.quantile(flat, torch.tensor(q, dtype=torch.float64)).item())


def direction_score(H_all: torch.Tensor, labels: torch.Tensor, offset: torch.Tensor, vec: torch.Tensor) -> float:
    """Rank a layer's direction: point-biserial correlation between hidden-state
    projections and the binary judge labels (+1 refused / -1 compliant)."""
    p = projected_score(H_all, offset, vec).to(torch.float64)
    return pearson_corr(p, labels.to(torch.float64))
