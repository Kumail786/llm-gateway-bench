"""Gateway configuration.

Everything the gateway does is driven by one YAML file. The schema is plain
pydantic so a bad config fails at start-up, not under load.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class _Strict(BaseModel):
    """Unknown keys are errors, so a typo in the YAML fails at start-up."""

    model_config = {"extra": "forbid"}


class ProviderConfig(_Strict):
    """One upstream. `api` is the wire format the upstream speaks."""

    type: Literal["http", "claude_cli"] = "http"
    base_url: str = ""
    api: Literal["openai", "anthropic"] = "openai"
    api_key_env: str | None = None
    connect_timeout_s: float = 1.0
    # No first content token within this time counts as a timeout and is retryable.
    ttft_timeout_s: float = 10.0
    # Gap between two chunks after the first one.
    idle_timeout_s: float = 30.0
    # Only for type=claude_cli.
    binary: str = "~/.local/bin/claude"
    cli_model: str = "haiku"


class Route(_Strict):
    provider: str
    model: str


class RoutingRules(_Strict):
    """Rules for the `auto` model alias: cheap by default, strong when a rule fires."""

    auto_alias: str = "auto"
    default: str = "cheap"
    strong: str = "strong"
    strong_if_prompt_tokens_over: int = 2000
    strong_if_tools: bool = True
    strong_keywords: list[str] = Field(default_factory=list)


class TenantConfig(_Strict):
    api_keys: list[str] = Field(default_factory=list)
    # Token bucket on requests.
    requests_per_s: float = Field(default=100.0, gt=0)
    burst: float = Field(default=200.0, ge=1)
    # Optional token bucket on estimated input tokens per minute (0 = off).
    input_tokens_per_min: float = Field(default=0.0, ge=0)
    # Per-tenant overrides.
    model_override: str | None = None  # force every request onto this logical model
    route_override: list[Route] | None = None  # force this provider order
    cache_enabled: bool = True


class Price(_Strict):
    input_per_mtok: float = Field(ge=0)
    output_per_mtok: float = Field(ge=0)


class ResilienceConfig(_Strict):
    fallback_enabled: bool = True
    max_attempts: int = Field(default=3, ge=1, le=10)
    backoff_base_s: float = 0.05
    backoff_cap_s: float = 1.0
    # Retry budget: each first attempt deposits `ratio` tokens, each retry spends 1.
    # The floor lets a quiet gateway still retry a few times per second.
    retry_budget_ratio: float = 0.2
    retry_budget_floor_per_s: float = 10.0
    retry_budget_max: float = 100.0
    request_deadline_s: float = 60.0


class CacheConfig(_Strict):
    exact_enabled: bool = True
    semantic_enabled: bool = False
    semantic_threshold: float = Field(default=0.92, gt=0, le=1)
    # Cheap pre-filter before the token check in SemanticCache.embed_if_fits().
    semantic_max_prompt_chars: int = 1000
    embedder: Literal["auto", "fastembed", "hashing"] = "auto"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    ttl_s: float = 3600.0
    max_entries: int = 200_000
    replay_chunk_chars: int = 16
    # Single-flight: identical cacheable requests that arrive while the first is
    # still running share its upstream call. Per worker. Off by default.
    coalesce: bool = False


class IdempotencyConfig(_Strict):
    enabled: bool = True
    ttl_s: float = 3600.0
    # Redis mode: how often a running job's new events are appended to its stream.
    mirror_interval_s: float = Field(default=0.05, gt=0, le=1.0)


class TelemetryConfig(_Strict):
    exporter: Literal["none", "console", "otlp", "counting", "memory"] = "none"
    service_name: str = "llm-gateway"
    metric_interval_s: float = 10.0
    # Also expose the OpenTelemetry metrics at GET /metrics (Prometheus text format).
    # Per worker: with several workers each scrape hits one of them; use OTLP to aggregate.
    prometheus: bool = False


class StateConfig(_Strict):
    """memory: one process only (default). redis: shared by all workers."""

    backend: Literal["memory", "redis"] = "memory"
    redis_url: str = "redis://127.0.0.1:6379/0"
    key_prefix: str = "gw:"


class AuthConfig(_Strict):
    # When false, the tenant comes from the X-Tenant header (or "default").
    required: bool = False


class GatewayConfig(_Strict):
    providers: dict[str, ProviderConfig]
    models: dict[str, list[Route]]
    routing: RoutingRules = Field(default_factory=RoutingRules)
    tenants: dict[str, TenantConfig] = Field(default_factory=lambda: {"default": TenantConfig()})
    prices: dict[str, Price] = Field(default_factory=dict)
    prices_source: str = ""
    resilience: ResilienceConfig = Field(default_factory=ResilienceConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    idempotency: IdempotencyConfig = Field(default_factory=IdempotencyConfig)
    telemetry: TelemetryConfig = Field(default_factory=TelemetryConfig)
    auth: AuthConfig = Field(default_factory=AuthConfig)
    state: StateConfig = Field(default_factory=StateConfig)
    # Request headers copied to the upstream (lower-case). Used by the benchmark
    # to pass seeds and client request ids to the mock provider.
    forward_headers: list[str] = Field(
        default_factory=lambda: ["x-client-request-id", "x-mock-seed"]
    )

    @model_validator(mode="after")
    def _check_refs(self) -> GatewayConfig:
        for name, routes in self.models.items():
            if not routes:
                raise ValueError(f"model {name!r} has no routes")
            for r in routes:
                if r.provider not in self.providers:
                    raise ValueError(f"model {name!r} routes to unknown provider {r.provider!r}")
        for name in (self.routing.default, self.routing.strong):
            if name not in self.models:
                raise ValueError(f"routing refers to unknown model {name!r}")
        if "default" not in self.tenants:
            self.tenants["default"] = TenantConfig()
        for name, p in self.providers.items():
            if p.type == "http" and not p.base_url.startswith(("http://", "https://")):
                raise ValueError(f"provider {name!r}: base_url must start with http:// or https://")
            if p.ttft_timeout_s > self.resilience.request_deadline_s:
                raise ValueError(f"provider {name!r}: ttft_timeout_s must not exceed "
                                 "resilience.request_deadline_s")
        keys = [k for t in self.tenants.values() for k in t.api_keys]
        if len(keys) != len(set(keys)):
            raise ValueError("the same API key is listed for more than one tenant")
        if self.auth.required and not keys:
            raise ValueError("auth.required is true but no tenant has api_keys")
        if self.state.backend == "redis" and not self.state.redis_url.startswith(
                ("redis://", "rediss://", "unix://")):
            raise ValueError("state.redis_url must be a redis://, rediss:// or unix:// URL")
        return self


def load_config(path: str | os.PathLike[str] | None = None) -> GatewayConfig:
    path = path or os.environ.get("GATEWAY_CONFIG", "configs/gateway.yaml")
    data = yaml.safe_load(Path(path).read_text())
    return GatewayConfig.model_validate(data)
