"""Per-tenant token buckets.

A bucket holds up to `burst` tokens and refills at `rate` tokens per second.
A request takes one token (or N for the token-per-minute bucket). The gateway
runs on one asyncio event loop, so check-and-take is atomic without locks.
With several worker processes each would need a shared store (for example a
Redis Lua script); that is not implemented here.
"""

from __future__ import annotations

import time
from collections.abc import Callable


class TokenBucket:
    __slots__ = ("rate", "burst", "tokens", "_last", "_clock")

    def __init__(self, rate: float, burst: float, clock: Callable[[], float] = time.monotonic):
        if rate <= 0 or burst <= 0:
            raise ValueError("rate and burst must be positive")
        self.rate = rate
        self.burst = burst
        self.tokens = burst
        self._clock = clock
        self._last = clock()

    def _refill(self) -> None:
        now = self._clock()
        if now > self._last:
            self.tokens = min(self.burst, self.tokens + (now - self._last) * self.rate)
            self._last = now

    def try_take(self, n: float = 1.0) -> tuple[bool, float]:
        """Take n tokens. Returns (allowed, seconds until n tokens would be available)."""
        self._refill()
        if n > self.burst:
            return False, float("inf")
        if self.tokens >= n:
            self.tokens -= n
            return True, 0.0
        return False, (n - self.tokens) / self.rate

    @property
    def remaining(self) -> float:
        self._refill()
        return self.tokens


class TenantLimiter:
    def __init__(self, rps: float, burst: float, input_tpm: float = 0.0,
                 clock: Callable[[], float] = time.monotonic):
        self.requests = TokenBucket(rps, burst, clock)
        self.tokens = TokenBucket(input_tpm / 60.0, input_tpm, clock) if input_tpm > 0 else None

    def check(self, est_input_tokens: int) -> tuple[bool, float, str]:
        """Returns (allowed, retry_after_s, which_limit)."""
        if self.tokens is not None:
            # Peek the token bucket first so a request rejected for tokens does not
            # also burn a request token.
            self.tokens._refill()
            if self.tokens.tokens < est_input_tokens:
                ok, wait = self.tokens.try_take(est_input_tokens)
                return False, wait, "input_tokens"
        ok, wait = self.requests.try_take(1.0)
        if not ok:
            return False, wait, "requests"
        if self.tokens is not None:
            self.tokens.try_take(est_input_tokens)
        return True, 0.0, ""
