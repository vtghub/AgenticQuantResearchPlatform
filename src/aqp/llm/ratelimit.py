"""Thread-safe token-bucket rate limiter per provider (free API tiers are RPM-capped)."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable


class TokenBucket:
    def __init__(self, rate_per_minute: float, burst: int | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        if rate_per_minute <= 0:
            raise ValueError("rate must be positive")
        self.rate = rate_per_minute / 60.0
        self.capacity = float(burst if burst is not None else max(1, int(rate_per_minute // 6)))
        self.tokens = self.capacity
        self._clock = clock
        self._sleep = sleep
        self._last = clock()
        self._lock = threading.Lock()

    def acquire(self, timeout: float = 120.0) -> bool:
        deadline = self._clock() + timeout
        while True:
            with self._lock:
                now = self._clock()
                self.tokens = min(self.capacity, self.tokens + (now - self._last) * self.rate)
                self._last = now
                if self.tokens >= 1.0:
                    self.tokens -= 1.0
                    return True
                wait = (1.0 - self.tokens) / self.rate
            if self._clock() + wait > deadline:
                return False
            self._sleep(wait)


class RateLimiter:
    def __init__(self, rpm_by_provider: dict[str, float]) -> None:
        self._buckets = {p: TokenBucket(r) for p, r in rpm_by_provider.items() if r > 0}

    def acquire(self, provider: str, timeout: float = 120.0) -> bool:
        bucket = self._buckets.get(provider)
        return True if bucket is None else bucket.acquire(timeout)
