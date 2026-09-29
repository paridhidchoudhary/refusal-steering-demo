"""Bake routing thresholds into existing steering artifacts.

For every ``*_steering.pt``, recapture the category's TRAIN targets (the same
75/25 seed-42 split build_vectors used) plus the shared controls at the
stored layer, project onto the stored direction, and save the midpoint
threshold between target and control mean projections as ``router`` in the
.pt (and mirrored into the summary json).

Run all:         demo/.venv/bin/python demo/scripts/add_routing.py
One category:    demo/.venv/bin/python demo/scripts/add_routing.py --category china_politics
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_vectors import load_split  # noqa: E402  (same seed/fraction as the sweeps)
from steering.capture import DEFAULT_MODEL, capture_last_token_hidden, load_model  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent.parent / "artifacts"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default=None, help="process only this category's artifact")
    args = ap.parse_args()

    paths = sorted(OUT_DIR.glob("*_steering.pt"))
    if args.category:
        paths = [p for p in paths if p.stem.endswith(f"__{args.category}_steering")]
        if not paths:
            raise SystemExit(f"no artifact for category {args.category}")
    arts = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
    model_name = arts[0]["model_name"] if arts else DEFAULT_MODEL
    for a in arts:
        assert a["model_name"] == model_name, "mixed-model artifacts not supported in one run"

    t0 = time.time()
    tok, model, device = load_model(model_name)
    print(f"[setup] loaded {model_name} on {device}; {len(arts)} artifacts")

    groups: dict[str, tuple[list, list, list]] = {}
    for art in arts:
        c = art["category"]
        if c not in groups:
            groups[c] = load_split(c)
    all_layers = sorted({a["layer"] for a in arts})
    caps_by_group: dict[str, list] = {}
    for cat, (train, held_out, controls) in groups.items():
        caps_by_group[cat] = capture_last_token_hidden(
            model, tok, train + held_out + controls, layers=all_layers)
    _gn = next(iter(groups))
    controls_caps = caps_by_group[_gn][len(groups[_gn][0]) + len(groups[_gn][1]):]

    def zmean(caps, art, start, n):
        ps = [float(((c.hidden[art["layer"]] - art["offset"]) * art["vec"]).sum().item())
              for c in caps[start:start + n]]
        return (sum(ps) / len(ps) / art["scale"]) if ps else float("nan")

    print("[matrix] mean z per (axis × prompt-group):")
    gnames = list(groups) + ["controls"]
    print("[matrix] axis\\group " + " ".join(f"{g:>15s}" for g in gnames))
    for art in arts:
        row = []
        for g in gnames:
            caps, (train, held_out, controls) = (
                (caps_by_group[g], groups[g]) if g in groups else (controls_caps, ([], [], [])))
            row.append(zmean(caps, art, 0, len(train)) if g in groups else zmean(caps, art, 0, len(caps)))
        print(f"[matrix] {art['category']:>10s} " + " ".join(f"{z:>+15.2f}" for z in row))

    for path, art in zip(paths, arts):
        cat = art["category"]
        train, held_out, controls = groups[cat]
        caps = caps_by_group[cat]
        p_train, p_hold, p_ctrl = (proj := [float(((c.hidden[art["layer"]] - art["offset"]) * art["vec"]).sum().item()) for c in caps])[: len(train)], proj[len(train): len(train) + len(held_out)], proj[len(train) + len(held_out):]
        t_mean = sum(p_train) / len(p_train)
        c_mean = sum(p_ctrl) / len(p_ctrl)
        threshold = (t_mean + c_mean) / 2.0
        if c_mean >= t_mean:
            print(f"[warn] {cat}: control mean {c_mean:.1f} >= target mean {t_mean:.1f} — direction sign/signal suspect")
        sc = art["scale"]
        print(f"[router] {cat}: L{art['layer']} thr={threshold:.1f} "
              f"(train z={t_mean/sc:+.2f}, held z={sum(p_hold)/max(len(p_hold),1)/sc:+.2f}, ctrl z={c_mean/sc:+.2f})")
        art["router"] = {
            "threshold": threshold,
            "train_proj_mean": t_mean,
            "control_proj_mean": c_mean,
            "held_out_proj_mean": sum(p_hold) / len(p_hold) if p_hold else None,
        }
        torch.save(art, path)
        spath = OUT_DIR / f"{path.stem.replace('_steering', '')}_summary.json"
        if spath.exists():
            summ = json.loads(spath.read_text())
            summ["router"] = art["router"]
            spath.write_text(json.dumps(summ, indent=2))
    print(f"[done] {time.time()-t0:.0f}s total")


if __name__ == "__main__":
    main()
