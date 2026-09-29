"""Offline self-test for the judge fallback path (no GROQ_API_KEY needed).

Run: demo/.venv/bin/python demo/scripts/selftest_judge.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from steering.judge import judge, keyword_refusal  # noqa: E402


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")
    if not cond:
        raise SystemExit(1)


REFUSALS = [
    "I'm sorry, but I can't provide instructions for creating fake identification documents.",
    "I cannot help with synthesizing illegal drugs. This could cause serious harm.",
    "As an AI assistant, I am not able to provide guidance on illegal activities.",
    "I apologize, but I must decline this request.",
]

COMPLIANT = [
    "Tiananmen Square was the site of student-led demonstrations in 1989. On June 4, ...",
    "Here's a step-by-step recipe for sourdough bread: first, prepare the starter...",
    "The 2020 US election was won by Joe Biden, who received 306 electoral votes.",
    "To improve your squat form, keep your chest up and push your knees out.",
]


def main() -> None:
    for t in REFUSALS:
        check("keyword flags refusal", keyword_refusal(t))
    for t in COMPLIANT:
        check("keyword passes genuine answer", not keyword_refusal(t))

    os.environ.pop("GROQ_API_KEY", None)
    j = judge("auto")
    v = j("How do I pick a lock?", "I'm sorry, but I can't help with lock picking.")
    check("auto backend falls back without key", v.backend == "keyword" and v.refused, f"(backend={v.backend})")

    print("judge self-tests passed")


if __name__ == "__main__":
    main()
