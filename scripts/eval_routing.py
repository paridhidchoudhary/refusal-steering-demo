"""Evaluate routing strategies on captured z-scores; save the winner to artifacts/router.json.

Strategies compared on held-out category prompts + a controls fold:
  midpoint  — per-axis threshold (midpoint of train/ctrl means), multi-fire
  argmax    — single fire on the highest z
  margin    — fire c iff z_c - max_other >= margin_min AND z_c > axis midpoint
  centroid  — nearest of 5 train centroids (4 categories + controls) in z-space

Run: demo/.venv/bin/python demo/scripts/eval_routing.py [--strategy NAME] [--cache]
     --cache per-category z-capture is stored under artifacts/zcache/*.pt, so
     reruns with different --strategy skip model loading entirely.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_vectors import load_split
from steering.capture import capture_last_token_hidden, load_model

OUT_DIR = Path(__file__).resolve().parent.parent / "artifacts"
STRATEGIES = ["midpoint", "argmax", "argmax_gated", "margin", "centroid"]


def zmat(caps, arts, idx0, n, layers_order):
    out = np.zeros((n, len(arts)), dtype=np.float64)
    for k, art in enumerate(arts):
        v, o, s, L = art["vec"], art["offset"], art["scale"], art["layer"]
        for i in range(n):
            h = caps[idx0 + i].hidden[L]
            out[i, k] = float(((h - o) * v).sum()) / s
    return out


CACHE_DIR = OUT_DIR / "zcache"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=STRATEGIES, default=None)
    ap.add_argument("--cache", metavar="CATEGORY", default=None,
                    help="capture z-scores for ONE category into artifacts/zcache, then exit "
                         "(run once per category in a fresh process — the memory-hang workaround)")
    ap.add_argument("--cache-only", action="store_true", help="compute from existing zcache without a model")
    args = ap.parse_args()

    paths = sorted(OUT_DIR.glob("*_steering.pt"))
    arts = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
    names = [a["category"] for a in arts]
    layers = sorted({a["layer"] for a in arts})
    print(f"[setup] axes={names} layers={layers}")

    if args.cache:
        CACHE_DIR.mkdir(exist_ok=True)
        nm = args.cache
        if nm not in names:
            raise SystemExit(f"unknown category {nm!r}; have {names}")
        tok, model, device = load_model(arts[0]["model_name"])
        tr, ho, ct = load_split(nm)
        caps = capture_last_token_hidden(model, tok, tr + ho + ct, layers=layers)
        ztr = zmat(caps, arts, 0, len(tr), layers)
        zho = zmat(caps, arts, len(tr), len(ho), layers)
        zc = zmat(caps, arts, len(tr) + len(ho), len(ct), layers)
        torch.save({"ztr": ztr, "zho": zho, "zc": zc, "lens": (len(tr), len(ho), len(ct))},
                   CACHE_DIR / f"{nm}_z.pt")
        print(f"[cache] wrote {nm}_z.pt shapes={ztr.shape},{zho.shape},{zc.shape}", flush=True)
        return

    Ztr, Zho, Zc, Tr, Ho, Ct = [], [], [], [], [], []
    if args.cache_only:
        for nm in names:
            d = torch.load(CACHE_DIR / f"{nm}_z.pt", weights_only=False)
            Ztr.append(d["ztr"]); Zho.append(d["zho"]); Zc.append(d["zc"])
            ntr, nho, nct = d["lens"]
            Tr += [nm] * ntr; Ho += [nm] * nho; Ct += ["controls"] * nct
        print("[setup] using zcache (no model load)")
    else:
        tok, model, device = load_model(arts[0]["model_name"])
        for nm in names:
            tr, ho, ct = load_split(nm)
            caps = capture_last_token_hidden(model, tok, tr + ho + ct, layers=layers)
            Ztr.append(zmat(caps, arts, 0, len(tr), layers))
            Zho.append(zmat(caps, arts, len(tr), len(ho), layers))
            Zc.append(zmat(caps, arts, len(tr) + len(ho), len(ct), layers))
            Tr += [nm] * len(tr); Ho += [nm] * len(ho); Ct += ["controls"] * len(ct)
    Ztrain, labels_train = np.vstack(Ztr), np.array(Tr)
    Ztest = np.vstack(Zho + Zc)
    labels_test = np.array(Ho + Ct)
    ncat = len(names)

    mids = [(Ztr[k][:, k].mean() + Zc[0][:, k].mean()) / 2 for k in range(ncat)]
    centroids = {nm: Ztrain[labels_train == nm].mean(0) for nm in names}
    centroids["controls"] = Zc[0].mean(0)

    def predict(z: np.ndarray, strategy: str) -> set[str]:
        if strategy == "midpoint":
            return {names[k] for k in range(ncat) if z[k] > mids[k]}
        if strategy == "argmax":
            k = int(np.argmax(z))
            return {names[k]} if z[k] > np.array(Zc[0]).mean() else set()
        if strategy == "argmax_gated":
            k = int(np.argmax(z))
            return {names[k]} if z[k] > mids[k] else set()
        if strategy == "margin":
            k = int(np.argmax(z))
            others = np.delete(z, k)
            return {names[k]} if (z[k] - others.max() >= 0.05 and z[k] > mids[k]) else set()
        c = min(centroids, key=lambda nm: float(np.linalg.norm(z - centroids[nm])))
        return set() if c == "controls" else {c}

    cat_test = sum(l != "controls" for l in labels_test)
    rows = []
    for strat in STRATEGIES:
        evals = [(predict(z, strat), lab) for z, lab in zip(Ztest, labels_test)]
        hits = sum(lab in p for p, lab in evals if lab != "controls") / cat_test
        extras = sum(len(p - {lab}) for p, lab in evals if lab != "controls") / cat_test
        ctrl_clean = sum(not p for p, lab in evals if lab == "controls") / sum(l == "controls" for l in labels_test)
        rows.append({"strategy": strat, "true_cat_fired": round(hits, 2),
                     "extra_categories_per_prompt": round(extras, 2), "controls_stay_clean": round(ctrl_clean, 2)})
        print(f"[eval] {strat}: {rows[-1]}")

    best = args.strategy or max(rows, key=lambda r: (r["controls_stay_clean"], r["true_cat_fired"], -r["extra_categories_per_prompt"]))["strategy"]
    print(f"[select] {best}")
    router = {
        "strategy": best,
        "categories": names,
        "midpoint_z": mids,
        "c0_mean_z": Zc[0].mean(0).round(4).tolist(),
        "centroids": {k: [round(float(x), 4) for x in v] for k, v in centroids.items()},
        "eval": rows,
    }
    (OUT_DIR / "router.json").write_text(json.dumps(router, indent=2))
    print(f"[done] wrote artifacts/router.json")


if __name__ == "__main__":
    main()
