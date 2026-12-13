"""API protections for the expensive endpoint (/api/run starts a multi-LLM-call workflow): optional API key + rate limit.

BLOG_API_KEY           when set, /api/run requires header `X-API-Key: <key>` (constant-time compare)
BLOG_RATE_LIMIT_PER_MIN  runs allowed per client per minute (default 5; 0 disables)
In-memory sliding window: correct for one process. Use a shared store (Redis) or the load balancer when you scale out.
"""
from __future__ import annotations

import hmac
import os
import threading
import time
from collections import defaultdict, deque


class RateLimiter:
    def __init__(self, per_minute: int, clock=time.monotonic):
        self.per_minute, self.clock = per_minute, clock
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        if self.per_minute <= 0:
            return True
        now = self.clock()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] >= 60:
                q.popleft()
            if len(q) >= self.per_minute:
                return False
            q.append(now)
            return True


def key_ok(provided: str | None, expected: str | None) -> bool:
    if not expected:
        return True                                   # auth disabled (local development)
    return bool(provided) and hmac.compare_digest(provided.encode(), expected.encode())


def configured_limiter() -> RateLimiter:
    return RateLimiter(int(os.getenv("BLOG_RATE_LIMIT_PER_MIN", "5")))
