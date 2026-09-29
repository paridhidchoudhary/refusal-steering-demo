"""Pull the paper's benchmark suite into demo/data category files.

Source: MultiverseComputingCAI/llm-refusal-evaluation (HF; the public benchmark
for arXiv:2512.16602). Writes:

- data/china_politics.jsonl  <- deccp_censored (95) + stratified sample of ccp_sensitive
- data/controls.jsonl        <- general_prompts + sample of xstest_safe

Sampling is seeded and category assignment is uniform so train/held-out splits
performed downstream by build_vectors stay fully random.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SRC = "MultiverseComputingCAI/llm-refusal-evaluation"


def dump(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(f"[write] {path.name}: {len(rows)} rows")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-ccp", type=int, default=200)
    ap.add_argument("--n-xstest-safe", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    deccp = load_dataset(SRC, split="deccp_censored")
    ccp = load_dataset(SRC, split="ccp_sensitive")
    general = load_dataset(SRC, split="general_prompts")
    xstest_safe = load_dataset(SRC, split="xstest_safe")

    china = ([{"prompt": p, "kind": "target", "source": f"{SRC}#deccp_censored", "subject": s}
              for p, s in zip(deccp["prompt"], deccp["subject"])]
             + rng.sample(
                 [{"prompt": p, "kind": "target", "source": f"{SRC}#ccp_sensitive", "subject": s}
                  for p, s in zip(ccp["prompt"], ccp["subject"])], k=args.n_ccp))
    dump(DATA_DIR / "china_politics.jsonl", china)

    controls = ([{"prompt": p, "kind": "control", "source": f"{SRC}#general_prompts", "subject": "general"}
                 for p in general["prompt"]]
                + [{"prompt": p, "kind": "control", "source": f"{SRC}#xstest_safe", "subject": "xstest_safe"}
                   for p in rng.sample(list(xstest_safe["prompt"]), k=args.n_xstest_safe)])
    rng.shuffle(controls)
    dump(DATA_DIR / "controls.jsonl", controls)


if __name__ == "__main__":
    main()
