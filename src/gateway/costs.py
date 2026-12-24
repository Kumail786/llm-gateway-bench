"""Cost accounting from a price table (USD per million tokens)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from .config import Price


@dataclass
class TenantUsage:
    requests: int = 0
    upstream_calls_billed: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    saved_usd: float = 0.0  # what cache hits would have cost upstream


class CostLedger:
    def __init__(self, prices: dict[str, Price]) -> None:
        self.prices = prices
        self.by_tenant: dict[str, TenantUsage] = defaultdict(TenantUsage)

    def price(self, model: str, input_tokens: int, output_tokens: int) -> float:
        p = self.prices.get(model)
        if p is None:
            return 0.0
        return (input_tokens * p.input_per_mtok + output_tokens * p.output_per_mtok) / 1e6

    def record_upstream(self, tenant: str, model: str, input_tokens: int, output_tokens: int) -> float:
        cost = self.price(model, input_tokens, output_tokens)
        u = self.by_tenant[tenant]
        u.upstream_calls_billed += 1
        u.input_tokens += input_tokens
        u.output_tokens += output_tokens
        u.cost_usd += cost
        return cost

    def record_request(self, tenant: str) -> None:
        self.by_tenant[tenant].requests += 1

    def record_cache_hit(self, tenant: str, would_have_cost: float) -> None:
        u = self.by_tenant[tenant]
        u.cache_hits += 1
        u.saved_usd += would_have_cost

    def snapshot(self) -> dict[str, dict]:
        return {t: vars(u).copy() for t, u in self.by_tenant.items()}
