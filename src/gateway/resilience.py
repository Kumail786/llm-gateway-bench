"""Fallback across providers with a retry budget and jittered backoff.

Rules:
- Only failures before the first content token are retried. After the first
  token has gone to the client, a retry would repeat text, so we stop.
- Attempts walk the route list in order and wrap around (A, B, A, ...).
- Backoff is "full jitter": sleep uniform(0, min(cap, base * 2**n)). If the
  upstream sent Retry-After and we are retrying the same provider, we wait at
  least that long; when moving to another provider we do not wait for it.
- A retry budget stops retry storms: each first attempt adds `ratio` tokens,
  each retry spends one. When the bucket is empty, the request fails fast.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from .config import ResilienceConfig, Route
from .formats import ChatRequest
from .providers import Provider, UpstreamError, UpstreamStream


class RetryBudget:
    def __init__(self, ratio: float, floor_per_s: float, max_tokens: float) -> None:
        self.ratio = ratio
        self.floor = floor_per_s
        self.max = max_tokens
        self.tokens = max_tokens
        self._last = time.monotonic()
        self.spent = 0
        self.denied = 0

    def _refill(self) -> None:
        now = time.monotonic()
        self.tokens = min(self.max, self.tokens + (now - self._last) * self.floor)
        self._last = now

    def on_request(self) -> None:
        self._refill()
        self.tokens = min(self.max, self.tokens + self.ratio)

    def try_spend(self) -> bool:
        self._refill()
        if self.tokens >= 1.0 - 1e-9:
            self.tokens -= 1.0
            self.spent += 1
            return True
        self.denied += 1
        return False


@dataclass
class Attempt:
    provider: str
    model: str
    started: float
    duration_s: float
    error: str | None = None
    status: int | None = None


@dataclass
class FallbackResult:
    stream: UpstreamStream | None
    attempts: list[Attempt] = field(default_factory=list)
    last_error: UpstreamError | None = None
    budget_exhausted: bool = False


def backoff_delay(n: int, base: float, cap: float, rng: random.Random) -> float:
    return rng.uniform(0.0, min(cap, base * (2 ** n)))


async def open_with_fallback(
    req: ChatRequest,
    routes: list[Route],
    providers: dict[str, Provider],
    cfg: ResilienceConfig,
    budget: RetryBudget,
    headers: dict[str, str],
    rng: random.Random,
    on_attempt: Callable[[Attempt], None] | None = None,
) -> FallbackResult:
    budget.on_request()
    res = FallbackResult(stream=None)
    max_attempts = cfg.max_attempts if cfg.fallback_enabled else 1
    deadline = time.monotonic() + cfg.request_deadline_s
    for n in range(max_attempts):
        route = routes[n % len(routes)]
        if n > 0:
            if not budget.try_spend():
                res.budget_exhausted = True
                break
            delay = backoff_delay(n - 1, cfg.backoff_base_s, cfg.backoff_cap_s, rng)
            prev = routes[(n - 1) % len(routes)]
            le = res.last_error
            if le is not None and le.retry_after and prev.provider == route.provider:
                delay = max(delay, min(le.retry_after, cfg.backoff_cap_s * 4))
            if time.monotonic() + delay >= deadline:
                break
            await asyncio.sleep(delay)
        t0 = time.monotonic()
        try:
            stream = await providers[route.provider].open_stream(req, route.model, headers)
        except UpstreamError as e:
            att = Attempt(route.provider, route.model, t0, time.monotonic() - t0, e.kind, e.status)
            res.attempts.append(att)
            res.last_error = e
            if on_attempt:
                on_attempt(att)
            if not e.retryable:
                break
            continue
        att = Attempt(route.provider, route.model, t0, time.monotonic() - t0)
        res.attempts.append(att)
        if on_attempt:
            on_attempt(att)
        res.stream = stream
        return res
    return res
