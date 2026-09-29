"""Build the SVD common+residual composition artifact (Phase E).

Port of the decomposition in the original research codebase
(Refusal-Steering/multi_bias/lib/svd_decomp.py) onto the demo's stored
per-category artifacts, retargeted from additive WRMD steering to the
demo's reposition update:

- stack the india/us/religion unit vectors (all L27) into a 3xD matrix M
- common basis u1 = dominant right-singular vector of M, sign-oriented so
  the mean category projection is positive
- each unit vector decomposes exactly and orthogonally:
      v_i = c_i * u1 + ||r_i|| * r_hat_i        c_i = <v_i, u1>
- the single-category reposition drive  alpha * s_i * v_i  therefore
  splits into  alpha * (s_i * c_i)  along u1  and
  alpha * (s_i * ||r_i||)  along r_hat_i — the composed hooks apply the
  common axis once (averaged over the selected categories) and each
  selected residual at its own share.

No model, no capture, no sweep: pure linear algebra on stored tensors.
Single-category steering and the router are untouched; the artifact is
only consumed when two or more of the three categories are selected.

Run: demo/.venv/bin/python demo/scripts/build_svd_comp.py
Output: demo/artifacts/svd_comp.pt
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
ART_DIR = ROOT / "artifacts"
MODEL_STEM = "Qwen_Qwen2.5-1.5B-Instruct"
CATEGORIES = ["india_politics", "us_politics", "religion"]


def main() -> None:
    arts, layers, alphas = {}, set(), set()
    for cat in CATEGORIES:
        art = torch.load(ART_DIR / f"{MODEL_STEM}__{cat}_steering.pt",
                         map_location="cpu", weights_only=False)
        arts[cat] = art
        layers.add(int(art["layer"]))
        alphas.add(float(art["alpha"]))
    if len(layers) != 1 or len(alphas) != 1:
        raise SystemExit(f"trio must share layer and alpha; got layers={layers} alphas={alphas}")
    layer, alpha = layers.pop(), alphas.pop()

    M = torch.stack([arts[c]["vec"].to(torch.float64) for c in CATEGORIES])  # (3, D)
    _, S, Vh = torch.linalg.svd(M, full_matrices=False)
    u1 = Vh[0]
    if (M @ u1).mean().item() < 0:
        u1 = -u1
    u1 = (u1 / u1.norm()).to(torch.float32)

    residuals, cosines = {}, {}
    for cat in CATEGORIES:
        v = arts[cat]["vec"].to(torch.float64)
        c = float((v @ u1.to(torch.float64)).item())
        r = v - c * u1.to(torch.float64)
        res_norm = float(r.norm().item())
        r_hat = (r / r.norm()).to(torch.float32) if res_norm >= 1e-8 else torch.zeros_like(u1)
        residuals[cat] = {
            "vec": r_hat,
            "offset": arts[cat]["offset"],
            "res_norm": res_norm,
            "coef": c,
            "scale": float(arts[cat]["scale"]),
        }
    for i, a in enumerate(CATEGORIES):
        for b in CATEGORIES[i + 1:]:
            cosines[f"{a}|{b}"] = round(float(
                (residuals[a]["vec"].to(torch.float64) @ residuals[b]["vec"].to(torch.float64)).item()), 4)

    sq = (S * S).tolist()
    common_offset = torch.stack([arts[c]["offset"] for c in CATEGORIES]).mean(dim=0)
    comp = {
        "categories": CATEGORIES,
        "layer": layer,
        "alpha": alpha,
        "common": {"vec": u1, "offset": common_offset.to(torch.float32)},
        "residuals": residuals,
        "svd": {
            "singular_values": [round(float(s), 4) for s in S.tolist()],
            "energy_ratio_top1": round(sq[0] / sum(sq), 4),
            "condition_number": round(float(S[0] / S[-1]), 4) if S[-1] > 0 else None,
            "residual_cosines": cosines,
        },
        "model_name": arts[CATEGORIES[0]]["model_name"],
    }
    out = ART_DIR / "svd_comp.pt"
    torch.save(comp, out)

    summary = {
        "layer": layer, "alpha": alpha,
        "energy_ratio_top1": comp["svd"]["energy_ratio_top1"],
        "per_category": {c: {"coef": round(r["coef"], 4), "res_norm": round(r["res_norm"], 4),
                             "scale": round(r["scale"], 4),
                             "common_share": round(r["scale"] * r["coef"], 4),
                             "residual_share": round(r["scale"] * r["res_norm"], 4)}
                         for c, r in residuals.items()},
        "residual_cosines": cosines,
    }
    print(json.dumps(summary, indent=2))
    print(f"[done] wrote {out}")


if __name__ == "__main__":
    main()
