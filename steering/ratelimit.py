"""Lightweight in-memory rate limiting for the public demo and API.

Protects ZeroGPU / CPU workers and Groq judge quota against accidental
button-mashing or automated abuse:
- per-IP minimum cooldown between requests
- per-IP sliding-window request cap
- optional global sliding-window cap across all visitors
- prompt length cap

All thresholds are configurable via environment variables:
  RATE_LIMIT_MAX_REQUESTS        default 10   (per IP per window)
  RATE_LIMIT_WINDOW_SECONDS      default 600  (10 minutes)
  RATE_LIMIT_COOLDOWN_SECONDS    default 5    (seconds between requests per IP)
  GLOBAL_RATE_LIMIT_MAX_REQUESTS default 60   (across all IPs per window; 0 disables)
  MAX_PROMPT_CHARS               default 1000
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Optional

MAX_PROMPT_CHARS = int(os.environ.get("MAX_PROMPT_CHARS", "1000"))


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    retry_after: int = 0
    reason: str = "ok"

    def message(self) -> str:
        if self.allowed:
            return ""
        if self.reason == "cooldown":
            return f"Please wait {self.retry_after}s between requests."
        if self.reason == "global_window":
            return (
                f"The public demo is currently busy — please try again in "
                f"{self.retry_after}s."
            )
        return (
            f"Rate limit reached for your session — please wait "
            f"{self.retry_after}s before trying again."
        )


class SlidingWindowRateLimiter:
    """Thread-safe, memory-bounded per-key + global sliding-window limiter."""

    def __init__(
        self,
        max_requests: Optional[int] = None,
        window_seconds: Optional[float] = None,
        cooldown_seconds: Optional[float] = None,
        global_max_requests: Optional[int] = None,
        max_tracked_keys: int = 4096,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_requests = (
            max_requests
            if max_requests is not None
            else int(os.environ.get("RATE_LIMIT_MAX_REQUESTS", "10"))
        )
        self.window_seconds = (
            window_seconds
            if window_seconds is not None
            else float(os.environ.get("RATE_LIMIT_WINDOW_SECONDS", "600"))
        )
        self.cooldown_seconds = (
            cooldown_seconds
            if cooldown_seconds is not None
            else float(os.environ.get("RATE_LIMIT_COOLDOWN_SECONDS", "5"))
        )
        self.global_max_requests = (
            global_max_requests
            if global_max_requests is not None
            else int(os.environ.get("GLOBAL_RATE_LIMIT_MAX_REQUESTS", "60"))
        )
        self.max_tracked_keys = max_tracked_keys
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: dict[str, Deque[float]] = {}
        self._global: Deque[float] = deque()

    def _prune(self, bucket: Deque[float], cutoff: float) -> None:
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

    def _evict_stale(self, cutoff: float) -> None:
        stale = [k for k, b in self._buckets.items() if not b or b[-1] <= cutoff]
        for k in stale:
            del self._buckets[k]
        # If still over cap under a flood of unique IPs, drop oldest-seen buckets.
        if len(self._buckets) > self.max_tracked_keys:
            oldest = sorted(self._buckets.items(), key=lambda kv: kv[1][-1] if kv[1] else 0.0)
            for k, _ in oldest[: len(self._buckets) - self.max_tracked_keys]:
                del self._buckets[k]

    def check_and_record(self, key: str) -> RateLimitResult:
        now = self._clock()
        cutoff = now - self.window_seconds
        with self._lock:
            self._prune(self._global, cutoff)
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = deque()
                self._buckets[key] = bucket
            else:
                self._prune(bucket, cutoff)

            if self.cooldown_seconds > 0 and bucket:
                since_last = now - bucket[-1]
                if since_last < self.cooldown_seconds:
                    wait = max(1, math.ceil(self.cooldown_seconds - since_last))
                    return RateLimitResult(False, retry_after=wait, reason="cooldown")

            if self.max_requests > 0 and len(bucket) >= self.max_requests:
                wait = max(1, math.ceil(self.window_seconds - (now - bucket[0])))
                return RateLimitResult(False, retry_after=wait, reason="ip_window")

            if self.global_max_requests > 0 and len(self._global) >= self.global_max_requests:
                wait = max(1, math.ceil(self.window_seconds - (now - self._global[0])))
                return RateLimitResult(False, retry_after=wait, reason="global_window")

            bucket.append(now)
            self._global.append(now)
            if len(self._buckets) > self.max_tracked_keys:
                self._evict_stale(cutoff)
            return RateLimitResult(True)


def extract_client_ip(request: object) -> str:
    """Extract client IP from a FastAPI or Gradio Request, proxy-aware."""
    if request is None:
        return "local"
    headers = getattr(request, "headers", None)
    if headers is not None:
        # Handle both Starlette Headers (case-insensitive) and plain dicts.
        lower = {str(k).lower(): str(v) for k, v in headers.items()}
        xff = lower.get("x-forwarded-for", "")
        if xff:
            first = xff.split(",")[0].strip()
            if first:
                return first
        real_ip = lower.get("x-real-ip", "").strip()
        if real_ip:
            return real_ip
    client = getattr(request, "client", None)
    host = getattr(client, "host", None)
    if host:
        return str(host)
    return "unknown"


def check_prompt_length(prompt: str, max_chars: int = MAX_PROMPT_CHARS) -> Optional[str]:
    """Return an error string if the prompt exceeds max_chars, else None."""
    n = len(prompt.strip())
    if n > max_chars:
        return f"Prompt is too long ({n} chars). Please keep prompts under {max_chars} characters."
    return None
