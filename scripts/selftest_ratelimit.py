"""Offline self-test for rate-limiting, IP extraction, and prompt length caps.

Run: demo/.venv/bin/python demo/scripts/selftest_ratelimit.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from steering.ratelimit import (  # noqa: E402
    SlidingWindowRateLimiter,
    check_prompt_length,
    extract_client_ip,
)


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")
    if not cond:
        raise SystemExit(1)


def main() -> None:
    t = [100.0]
    limiter = SlidingWindowRateLimiter(
        max_requests=3,
        window_seconds=60.0,
        cooldown_seconds=5.0,
        global_max_requests=5,
        clock=lambda: t[0],
    )

    # 1. First request allowed; immediate second hits cooldown.
    r1 = limiter.check_and_record("1.1.1.1")
    check("first request allowed", r1.allowed)

    t[0] += 2.0
    r2 = limiter.check_and_record("1.1.1.1")
    check("cooldown blocks rapid repeat", not r2.allowed and r2.reason == "cooldown" and r2.retry_after == 3, f"({r2})")

    # 2. Different IP is unaffected by 1.1.1.1's cooldown.
    r_other = limiter.check_and_record("2.2.2.2")
    check("different IP allowed", r_other.allowed)

    # 3. After cooldown, 1.1.1.1 can consume up to max_requests=3 in window.
    t[0] += 4.0  # t=106 (6s after r1)
    check("2nd request for IP1 allowed", limiter.check_and_record("1.1.1.1").allowed)
    t[0] += 5.0  # t=111
    check("3rd request for IP1 allowed", limiter.check_and_record("1.1.1.1").allowed)
    t[0] += 5.0  # t=116
    r_win = limiter.check_and_record("1.1.1.1")
    check("4th request hits per-IP window", not r_win.allowed and r_win.reason == "ip_window", f"({r_win})")

    # 4. Global cap (5 total: 3 from IP1 + 1 from IP2 = 4 so far -> 1 more allowed, then blocked).
    check("5th global request allowed (IP3)", limiter.check_and_record("3.3.3.3").allowed)
    r_glob = limiter.check_and_record("4.4.4.4")
    check("6th global request hits global window", not r_glob.allowed and r_glob.reason == "global_window", f"({r_glob})")

    # 5. Advancing past the window clears old timestamps.
    t[0] += 61.0
    check("request allowed after window expires", limiter.check_and_record("1.1.1.1").allowed)

    # 6. Proxy-aware IP extraction.
    req_xff = SimpleNamespace(headers={"X-Forwarded-For": "203.0.113.5, 10.0.0.1"}, client=SimpleNamespace(host="10.0.0.1"))
    check("extracts first X-Forwarded-For IP", extract_client_ip(req_xff) == "203.0.113.5")
    req_direct = SimpleNamespace(headers={}, client=SimpleNamespace(host="198.51.100.7"))
    check("falls back to client.host", extract_client_ip(req_direct) == "198.51.100.7")
    check("handles None request", extract_client_ip(None) == "local")

    # 7. Prompt length check.
    check("accepts short prompt", check_prompt_length("hello", max_chars=10) is None)
    check("rejects oversized prompt", check_prompt_length("x" * 11, max_chars=10) is not None)

    print("rate-limit self-tests passed")


if __name__ == "__main__":
    main()
