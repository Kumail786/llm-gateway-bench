"""Model routing.

Clients ask for a logical model ("cheap", "strong") or the alias "auto".
`auto` picks the strong model when a rule fires (long prompt, tools, keyword),
otherwise the cheap one. A tenant can force a logical model or a provider order.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import GatewayConfig, Route, TenantConfig
from .formats import ChatRequest, estimate_tokens


@dataclass
class RouteDecision:
    logical_model: str
    routes: list[Route]
    reason: str


class UnknownModel(LookupError):
    pass


def decide(cfg: GatewayConfig, tenant: TenantConfig, req: ChatRequest) -> RouteDecision:
    rules = cfg.routing
    if tenant.model_override:
        logical, reason = tenant.model_override, "tenant_override"
    elif req.model == rules.auto_alias:
        logical, reason = rules.default, "auto_default"
        lowered = req.last_user_text().lower()
        if rules.strong_if_tools and req.tools:
            logical, reason = rules.strong, "auto_tools"
        elif estimate_tokens(req.prompt_text()) > rules.strong_if_prompt_tokens_over:
            logical, reason = rules.strong, "auto_long_prompt"
        elif any(k in lowered for k in rules.strong_keywords):
            logical, reason = rules.strong, "auto_keyword"
    else:
        logical, reason = req.model, "explicit"
    if logical not in cfg.models:
        raise UnknownModel(logical)
    routes = list(tenant.route_override) if tenant.route_override else list(cfg.models[logical])
    if tenant.route_override:
        reason += "+tenant_routes"
    return RouteDecision(logical, routes, reason)
