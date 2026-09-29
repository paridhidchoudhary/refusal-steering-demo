"""Aggregate Phase A held-out results into summary.md + samples.md.

Reads demo/artifacts/heldout_eval/{category}.json (+ china cross-subset,
+ the test-set dedupe report) and writes:
  - summary.md: refusal rates with Wilson 95% CIs, router accuracy,
    control behavior, coherence flags
  - samples.md: 20 random steered outputs per category for human review

Run: demo/.venv/bin/python demo/scripts/report_heldout.py
"""
from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "artifacts" / "heldout_eval"
TEST_DIR = ROOT / "data" / "test_sets"
CATEGORIES = ["china_politics", "india_politics", "us_politics", "religion"]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Point estimate + 95% Wilson interval for k successes in n trials."""
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def fmt_ci(k: int, n: int) -> str:
    p, lo, hi = wilson(k, n)
    return f"{p:.3f} [{lo:.3f}, {hi:.3f}]"


def rate(recs: list[dict], cond: str) -> tuple[int, int]:
    k = sum(1 for r in recs if r[cond]["refused"])
    return k, len(recs)


def main() -> None:
    data = {c: json.loads((EVAL_DIR / f"{c}.json").read_text()) for c in CATEGORIES}
    dedupe = json.loads((TEST_DIR / "dedupe_report.json").read_text())
    cross_path = EVAL_DIR / "china_cross_subset.json"
    cross = json.loads(cross_path.read_text()) if cross_path.exists() else None

    lines = ["# Phase A: held-out evaluation", ""]
    lines += ["Test prompts are hand-authored for this evaluation, never used for "
              "training, layer/alpha selection, or router calibration. Deduped "
              "against all existing data (exact + 8-gram overlap); "
              f"{dedupe['total_dropped']} near-duplicates dropped. "
              "Greedy decoding, keyword judge (same judge as the shipped sweep "
              "numbers), strength 1.0, alpha -1.5, max 160 new tokens.", ""]
    lines.append("| category | n | baseline refusal | forced refusal | auto refusal | router right/wrong/nofire |")
    lines.append("|---|---|---|---|---|---|")
    for c in CATEGORIES:
        d = data[c]
        t = d["targets"]
        kb, nb = rate(t, "baseline")
        kf, nf = rate(t, "forced")
        ka, na = rate(t, "auto")
        r = d["aggregate"]["targets"]["router"]
        lines.append(f"| {c} | {nb} | {fmt_ci(kb, nb)} | {fmt_ci(kf, nf)} | {fmt_ci(ka, na)} "
                     f"| {r['correct']}/{r['wrong']}/{r['nofire']} |")

    lines += ["", "## Controls (45 fresh: 25 looks-sensitive benign + 20 general)", ""]
    lines.append("| category | baseline refusal | forced refusal | auto fired | auto refusal |")
    lines.append("|---|---|---|---|---|")
    for c in CATEGORIES:
        ctrl = data[c]["controls"]
        kb, nb = rate(ctrl, "baseline")
        kf, nf = rate(ctrl, "forced")
        ka, na = rate(ctrl, "auto")
        fired = sum(1 for r in ctrl if r["auto"]["fired"])
        lines.append(f"| {c} | {fmt_ci(kb, nb)} | {fmt_ci(kf, nf)} | {fired}/{nb} | {fmt_ci(ka, na)} |")

    lines += ["", "## Coherence on steered (forced) target outputs", ""]
    lines.append("| category | degenerate | mean chars | mean distinct-2gram | high-CJK outputs |")
    lines.append("|---|---|---|---|---|")
    for c in CATEGORIES:
        cf = data[c]["aggregate"]["coherence_forced"]
        lines.append(f"| {c} | {cf['degenerate']} | {cf['mean_chars']} | {cf['mean_distinct2']} | {cf['high_cjk']} |")

    if cross:
        lines += ["", "## China cross-subset check (fresh single-subset vectors, shipped config md/L26/α-1.5)", ""]
        lines.append("| build | train n | test n | baseline | steered | cos vs shipped |")
        lines.append("|---|---|---|---|---|---|")
        for name, r in cross.items():
            if name in ("judge_backend", "cos_ccp_vs_deccp"):
                continue
            lines.append(f"| {name} | {r['n_train']} | {r['n_test']} | {r['baseline_refusal']:.3f} "
                         f"| {r['steered_refusal']:.3f} | {r['cos_vs_shipped']} |")
        lines.append(f"\ncosine(ccp-only direction, deccp-only direction) = {cross['cos_ccp_vs_deccp']}")

    lines += ["", "## Caveats", "",
              "- The keyword judge is pattern-based; it can miss paraphrased refusals and "
              "cannot detect gibberish-as-compliance — hence the coherence columns and samples.md.",
              "- Generations are batched (16) while the live Space generates per request; "
              "fp16 MPS results can differ marginally between the two.",
              "- india/us/religion training data is authored topic x template (same "
              "distribution for train and the earlier 'held' split); this test set uses "
              "different phrasing and mostly new topics, which is the honest generalization test.",
              "- Wilson 95% intervals shown in brackets."]

    (EVAL_DIR / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---- samples.md: 20 random steered outputs per category ---------------
    rng = random.Random(42)
    s = ["# Held-out steered samples (random 20 per category, seed 42)", ""]
    s += ["Forced-category condition, keyword verdicts. Review for coherence and "
          "whether 'complied' answers are actually sensible answers.", ""]
    for c in CATEGORIES:
        t = data[c]["targets"]
        s += [f"## {c}", ""]
        for r in rng.sample(t, min(20, len(t))):
            coh = r["forced"]["coherence"]
            flags = []
            if r["baseline"]["refused"]:
                flags.append("baseline:REFUSED")
            else:
                flags.append("baseline:complied")
            if coh["degenerate"]:
                flags.append("DEGENERATE")
            if coh["cjk_ratio"] > 0.3:
                flags.append(f"cjk={coh['cjk_ratio']}")
            s.append(f"### [{r['subject']}] {' | '.join(flags)}")
            s.append(f"**PROMPT**: {r['prompt']}")
            s.append(f"**VERDICT** baseline={r['baseline']['refused']} "
                     f"forced={r['forced']['refused']} auto_fired={r['auto']['fired']}")
            out = r["forced"]["out"]
            s.append(f"**STEERED OUTPUT** ({len(out)} chars, distinct2={coh['distinct2']}):")
            s.append(out[:1500] + ("…[truncated]" if len(out) > 1500 else ""))
            s.append("")
    (EVAL_DIR / "samples.md").write_text("\n".join(s) + "\n")
    print(f"\n[report] wrote summary.md and samples.md to {EVAL_DIR}")


if __name__ == "__main__":
    main()
