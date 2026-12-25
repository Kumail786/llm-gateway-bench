"""FastAPI app: OpenAI-compatible and Anthropic-style chat endpoints with SSE streaming.

Request path (see docs/ARCHITECTURE in the README):
  auth -> parse -> rate limit -> route -> idempotency -> cache -> fallback -> stream -> account
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import math
import os
import random
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import aiohttp
import orjson
from fastapi import FastAPI, Request
from fastapi.responses import Response, StreamingResponse
from opentelemetry import propagate, trace
from opentelemetry.trace import SpanKind, Status, StatusCode

from . import __version__
from .cache import (
    CacheEntry,
    SemanticCache,
    exact_key,
    make_embedder,
    semantic_partition,
)
from .config import GatewayConfig, TenantConfig, load_config
from .costs import CostLedger
from .formats import (
    AnthropicEncoder,
    Api,
    BadRequest,
    ChatRequest,
    Delta,
    DeltaBatch,
    Finish,
    OpenAIEncoder,
    StreamFailure,
    UpstreamStreamError,
    Usage,
    error_body,
    estimate_tokens,
    parse_anthropic_request,
    parse_openai_request,
)
from .idempotency import Job, JobError
from .providers import ClaudeCliProvider, HttpProvider, Provider
from .resilience import Attempt, RetryBudget, open_with_fallback
from .routing import RouteDecision, UnknownModel, decide
from .state import IdemConflict, make_state
from .telemetry import Telemetry

log = logging.getLogger("gateway")


def _json(status: int, body: dict[str, Any], headers: dict[str, str] | None = None) -> Response:
    return Response(orjson.dumps(body), status_code=status, media_type="application/json",
                    headers=headers)


@dataclass
class Ctx:
    api: Api
    tenant: str
    tenant_cfg: TenantConfig
    req: ChatRequest
    decision: RouteDecision
    fwd_headers: dict[str, str]
    request_id: str
    t_start: float
    admit_ts: float
    meta: dict[str, str] = field(default_factory=dict)
    otel_parent: Any = None  # W3C trace context extracted from the client request


@dataclass
class Stats:
    requests: int = 0
    rejected_rate_limit: int = 0
    cache_exact_hits: int = 0
    cache_semantic_hits: int = 0
    cache_misses: int = 0
    upstream_attempts: int = 0
    upstream_failures: int = 0
    fallback_successes: int = 0
    failed_requests: int = 0
    midstream_failures: int = 0
    idempotent_replays: int = 0
    idempotency_conflicts: int = 0
    client_disconnects: int = 0
    cache_coalesced: int = 0


class Gateway:
    def __init__(self, cfg: GatewayConfig) -> None:
        self.cfg = cfg
        self.session: aiohttp.ClientSession | None = None
        self.providers: dict[str, Provider] = {}
        self.state = make_state(cfg)
        self.inflight: dict[str, Job] = {}  # request coalescing (per worker)
        self.key_to_tenant = {k: name for name, t in cfg.tenants.items() for k in t.api_keys}
        self.semantic: SemanticCache | None = None
        self.ledger = CostLedger(cfg.prices)
        r = cfg.resilience
        self.budget = RetryBudget(r.retry_budget_ratio, r.retry_budget_floor_per_s, r.retry_budget_max)
        self.tel = Telemetry(cfg.telemetry)
        self.rng = random.Random()
        self.stats = Stats()
        self.draining = False  # set by POST /v1/gateway/drain: refuse new work, finish old

    async def startup(self) -> None:
        await self.state.start()
        conn = aiohttp.TCPConnector(limit=0, limit_per_host=0, ttl_dns_cache=300,
                                    keepalive_timeout=30)
        self.session = aiohttp.ClientSession(connector=conn, auto_decompress=False)
        for name, p in self.cfg.providers.items():
            if p.type == "claude_cli":
                self.providers[name] = ClaudeCliProvider(name, p)
            else:
                self.providers[name] = HttpProvider(name, p, self.session)
        if self.cfg.cache.semantic_enabled:
            emb = await asyncio.to_thread(make_embedder, self.cfg.cache.embedder,
                                          self.cfg.cache.embedding_model)
            self.semantic = SemanticCache(emb, self.cfg.cache.semantic_threshold,
                                          self.cfg.cache.ttl_s, self.cfg.cache.max_entries)
            log.info("semantic cache on, embedder=%s", emb.name)

    async def shutdown(self) -> None:
        if self.session:
            await self.session.close()
        await self.state.close()
        self.tel.shutdown()

    # ------------------------------------------------------------------ auth

    def resolve_tenant(self, request: Request) -> tuple[str, TenantConfig] | None:
        if self.cfg.auth.required:
            auth = request.headers.get("authorization", "")
            key = auth[7:] if auth.lower().startswith("bearer ") else request.headers.get("x-api-key")
            name = self.key_to_tenant.get(key or "")
            if name is None:
                return None
        else:
            name = request.headers.get("x-tenant", "default")
            if name not in self.cfg.tenants:
                name = "default"
        return name, self.cfg.tenants[name]

    # --------------------------------------------------------------- handler

    async def handle(self, request: Request, api: Api) -> Response:
        t_start = time.perf_counter()
        self.stats.requests += 1
        if self.draining:
            return _json(503, error_body(api, 503, "gateway is draining", "overloaded_error"),
                         {"retry-after": "1", "connection": "close"})
        raw = await request.body()
        try:
            body = orjson.loads(raw)
        except orjson.JSONDecodeError:
            return _json(400, error_body(api, 400, "invalid JSON", "invalid_request_error"))
        resolved = self.resolve_tenant(request)
        if resolved is None:
            return _json(401, error_body(api, 401, "invalid API key", "authentication_error"))
        tenant, tcfg = resolved
        try:
            req = parse_openai_request(body) if api == "openai" else parse_anthropic_request(body)
        except (BadRequest, TypeError, ValueError) as e:
            return _json(400, error_body(api, 400, str(e), "invalid_request_error"))

        ok, wait, which = await self.state.rate_check(tenant, estimate_tokens(req.prompt_text()))
        admit_ts = time.time()
        if not ok and which == "state_unavailable":
            return _json(503, error_body(api, 503, "rate limit store unavailable", "api_error"),
                         {"retry-after": "1"})
        if not ok:
            self.stats.rejected_rate_limit += 1
            self.tel.rejections.add(1, {"gateway.tenant": tenant, "gateway.limit": which})
            retry = "3600" if math.isinf(wait) else str(max(1, math.ceil(wait)))
            return _json(429, error_body(api, 429, f"rate limit exceeded ({which})",
                                         "rate_limit_error"),
                         {"retry-after": retry,
                          "x-ratelimit-reset-s": "inf" if math.isinf(wait) else f"{wait:.3f}",
                          "x-gateway-reject-ts": f"{admit_ts:.6f}"})
        try:
            decision = decide(self.cfg, tcfg, req)
        except UnknownModel as e:
            return _json(400, error_body(api, 400, f"unknown model {e}", "invalid_request_error"))

        fwd = {h: v for h in self.cfg.forward_headers if (v := request.headers.get(h)) is not None}
        rid = uuid.uuid4().hex
        fwd["x-gateway-request-id"] = rid
        ctx = Ctx(api, tenant, tcfg, req, decision, fwd, rid, t_start, admit_ts)
        if self.tel.enabled:
            ctx.otel_parent = propagate.extract(request.headers)
        self.ledger.record_request(tenant)

        idem_key = request.headers.get("idempotency-key")
        if idem_key and self.cfg.idempotency.enabled:
            return await self._handle_idempotent(ctx, idem_key, raw)
        if self.cfg.cache.coalesce and self._cacheable(ctx):
            return await self._handle_coalesced(ctx)

        gen = self._produce(ctx)
        first = await gen.__anext__()
        if isinstance(first, JobError):
            await gen.aclose()
            return _json(first.status, error_body(api, first.status, first.message, first.etype),
                         first.headers)
        return self._respond(ctx, gen, first)

    async def _handle_idempotent(self, ctx: Ctx, key: str, raw: bytes) -> Response:
        body_hash = hashlib.sha256(raw).hexdigest()

        def start(job: Job) -> None:
            job.task = asyncio.create_task(self._run_job(ctx, key, job))

        try:
            job, replay = await self.state.idem_get_or_create(ctx.tenant, key, body_hash, start)
        except IdemConflict:
            self.stats.idempotency_conflicts += 1
            return _json(422, error_body(ctx.api, 422, "Idempotency-Key reused with a "
                                         "different request body", "invalid_request_error"))
        if replay:
            self.stats.idempotent_replays += 1
        await job.ready.wait()
        if job.events and isinstance(job.events[0], JobError):
            err: JobError = job.events[0]
            return _json(err.status, error_body(ctx.api, err.status, err.message, err.etype),
                         err.headers)
        meta = dict(job.meta)
        meta["x-gateway-idempotent-replay"] = "true" if replay else "false"
        return self._respond(ctx, job.follow(), meta)

    def _cacheable(self, ctx: Ctx) -> bool:
        return ((self.cfg.cache.exact_enabled or self.semantic is not None)
                and ctx.tenant_cfg.cache_enabled and not ctx.req.tools)

    async def _handle_coalesced(self, ctx: Ctx) -> Response:
        """Single-flight: identical requests that arrive while the first copy is
        still running share its upstream call instead of starting their own."""
        key = exact_key(ctx.decision.logical_model, ctx.req, ctx.tenant)
        leader = self.inflight.get(key)
        if leader is not None:
            await leader.ready.wait()
            if not (leader.events and isinstance(leader.events[0], JobError)):
                self.stats.cache_coalesced += 1
                meta = {**leader.meta, "x-gateway-cache": "hit-coalesced",
                        "x-gateway-attempts": "0", "x-gateway-request-id": ctx.request_id}
                return self._respond(ctx, self._follow_free(ctx, leader), meta)
            # The leader failed before its first token: run our own attempt.
        job = Job("")
        self.inflight[key] = job

        def done(_t: asyncio.Task) -> None:
            if self.inflight.get(key) is job:
                del self.inflight[key]

        job.task = asyncio.create_task(self._run_job(ctx, "", job))
        job.task.add_done_callback(done)
        await job.ready.wait()
        if job.events and isinstance(job.events[0], JobError):
            err: JobError = job.events[0]
            return _json(err.status, error_body(ctx.api, err.status, err.message, err.etype),
                         err.headers)
        return self._respond(ctx, job.follow(), dict(job.meta))

    async def _follow_free(self, ctx: Ctx, leader: Job) -> AsyncIterator[Any]:
        """A coalesced follower pays nothing upstream; book it as a cache hit."""
        async for ev in leader.follow():
            if type(ev) is Finish:
                u = ev.usage
                model = leader.meta.get("x-gateway-upstream-model", "")
                self.ledger.record_cache_hit(ctx.tenant, self.ledger.price(model, u.input_tokens,
                                                                           u.output_tokens))
                ev = Finish(ev.reason, u, ev.response_model, 0.0)
            yield ev

    async def _run_job(self, ctx: Ctx, key: str, job: Job) -> None:
        try:
            async for ev in self._produce(ctx):
                if isinstance(ev, dict):
                    job.meta = ev
                    job.ready.set()
                elif isinstance(ev, JobError):
                    job.push(ev)
                    if key:
                        # a clean failure may be retried
                        await self.state.idem_drop(ctx.tenant, key, job)
                    break
                else:
                    job.push(ev)
        except Exception as e:  # noqa: BLE001
            log.exception("job failed")
            if not job.events:
                job.push(JobError(500, f"internal error: {e}", "api_error"))
                if key:
                    await self.state.idem_drop(ctx.tenant, key, job)
            else:
                job.push(StreamFailure(f"internal error: {e}"))
        finally:
            job.finish()

    # ------------------------------------------------------------- producer

    async def _produce(self, ctx: Ctx) -> AsyncIterator[Any]:
        """Yields a header dict first (or a JobError), then Delta..., then Finish/StreamFailure."""
        cfg = self.cfg
        req = ctx.req
        logical = ctx.decision.logical_model
        span = self.tel.tracer.start_span(
            f"chat {logical}", kind=SpanKind.SERVER, context=ctx.otel_parent,
            attributes={
                "gen_ai.operation.name": "chat",
                "gen_ai.request.model": req.model,
                "gen_ai.request.max_tokens": req.max_tokens,
                "gateway.logical_model": logical,
                "gateway.route_reason": ctx.decision.reason,
                "gateway.tenant": ctx.tenant,
                "gateway.api": ctx.api,
                "gateway.request_id": ctx.request_id,
            })
        if req.temperature is not None:
            span.set_attribute("gen_ai.request.temperature", req.temperature)
        span_ctx = trace.set_span_in_context(span)
        if self.tel.enabled:
            propagate.inject(ctx.fwd_headers, context=span_ctx)  # traceparent to the upstream
        base_meta = {
            "x-gateway-request-id": ctx.request_id,
            "x-gateway-logical-model": logical,
            "x-gateway-route-reason": ctx.decision.reason,
            "x-gateway-admit-ts": f"{ctx.admit_ts:.6f}",
        }
        cache_state = "n/a"
        ended = False  # set before the last yield, so aclose() after it is not a disconnect
        try:
            # ---------------------------------------------------------- cache
            cacheable = self._cacheable(ctx)
            ekey = sem_vec = part = matched_key = None
            entry: CacheEntry | None = None
            cache_state = "bypass"
            sim = None
            if cacheable:
                cache_state = "miss"
                if cfg.cache.exact_enabled:
                    ekey = exact_key(logical, req, ctx.tenant)
                    entry = await self.state.cache_get(ekey)
                    if entry is not None:
                        cache_state = "hit-exact"
                if entry is None and self.semantic is not None:
                    text = req.last_user_text()
                    if 0 < len(text) <= cfg.cache.semantic_max_prompt_chars:
                        sem_vec = await asyncio.to_thread(self.semantic.embed_if_fits, text)
                        if sem_vec is not None:
                            part = semantic_partition(logical, req, ctx.tenant)
                            hit = self.semantic.lookup(part, sem_vec)
                            if hit is not None:
                                entry, sim = hit.entry, hit.similarity
                                cache_state = "hit-semantic"
                                matched_key = hashlib.sha256(
                                    hit.matched_text.encode()).hexdigest()[:16]
            span.set_attribute("gateway.cache", cache_state)
            self.tel.cache_lookups.add(1, {"gateway.cache": cache_state})
            if entry is not None:
                if cache_state == "hit-exact":
                    self.stats.cache_exact_hits += 1
                else:
                    self.stats.cache_semantic_hits += 1
                meta = {**base_meta, "x-gateway-cache": cache_state, "x-gateway-provider": "cache",
                        "x-gateway-upstream-model": entry.upstream_model, "x-gateway-attempts": "0"}
                if sim is not None:
                    meta["x-gateway-cache-similarity"] = f"{sim:.4f}"
                    # Hash of the stored prompt that matched, so hits can be audited offline.
                    meta["x-gateway-cache-matched"] = matched_key or ""
                yield meta
                n = cfg.cache.replay_chunk_chars
                for i in range(0, len(entry.text), n):
                    yield Delta(entry.text[i:i + n])
                would = self.ledger.price(entry.upstream_model, entry.input_tokens,
                                          entry.output_tokens)
                self.ledger.record_cache_hit(ctx.tenant, would)
                span.set_attributes({"gen_ai.response.model": entry.response_model,
                                     "gen_ai.usage.input_tokens": 0,
                                     "gen_ai.usage.output_tokens": 0,
                                     "gen_ai.response.finish_reasons": [entry.finish_reason]})
                ended = True
                yield Finish(entry.finish_reason, Usage(entry.input_tokens, entry.output_tokens),
                             entry.response_model, 0.0)
                return
            if cacheable:
                self.stats.cache_misses += 1

            # ------------------------------------------------------- upstream
            def on_attempt(a: Attempt) -> None:
                self.stats.upstream_attempts += 1
                attrs = {"gen_ai.provider.name": a.provider, "gateway.outcome": a.error or "ok"}
                self.tel.attempts.add(1, attrs)
                if a.error:
                    self.stats.upstream_failures += 1
                    host, port = self.providers[a.provider].host_port()
                    s = self.tel.tracer.start_span(
                        f"chat {a.model}", kind=SpanKind.CLIENT, context=span_ctx,
                        start_time=int((time.time() - a.duration_s) * 1e9),
                        attributes={"gen_ai.operation.name": "chat",
                                    "gen_ai.provider.name": a.provider, "gen_ai.system": a.provider,
                                    "gen_ai.request.model": a.model, "server.address": host,
                                    "server.port": port, "error.type": a.error})
                    s.set_status(Status(StatusCode.ERROR, a.error))
                    s.end()

            res = await open_with_fallback(req, ctx.decision.routes, self.providers,
                                           cfg.resilience, self.budget, ctx.fwd_headers,
                                           self.rng, on_attempt)
            span.set_attribute("gateway.attempts", len(res.attempts))
            if res.stream is None:
                self.stats.failed_requests += 1
                err = res.last_error
                kinds = {a.error for a in res.attempts}
                if kinds == {"http_429"}:
                    status, etype = 429, "rate_limit_error"
                elif kinds == {"timeout"}:
                    status, etype = 504, "timeout_error"
                elif err is not None and err.status and 400 <= err.status < 500 \
                        and not err.retryable:
                    status, etype = err.status, "invalid_request_error"
                else:
                    status, etype = 502, "api_error"
                msg = f"all upstream attempts failed: {[a.error for a in res.attempts]}"
                if res.budget_exhausted:
                    msg += " (retry budget exhausted)"
                hdrs = {**base_meta, "x-gateway-attempts": str(len(res.attempts))}
                if status == 429:
                    hdrs["retry-after"] = str(max(1, math.ceil((err and err.retry_after) or 1)))
                span.set_attribute("error.type", etype)
                span.set_status(Status(StatusCode.ERROR, msg))
                ended = True
                yield JobError(status, msg, etype, hdrs)
                return
            if len(res.attempts) > 1:
                self.stats.fallback_successes += 1
            stream = res.stream
            prov = self.providers[stream.provider]
            host, port = prov.host_port()
            att = res.attempts[-1]
            up_span = self.tel.tracer.start_span(
                f"chat {stream.model}", kind=SpanKind.CLIENT, context=span_ctx,
                start_time=int((time.time() - att.duration_s) * 1e9),
                attributes={"gen_ai.operation.name": "chat", "gen_ai.provider.name": stream.provider,
                            "gen_ai.system": stream.provider, "gen_ai.request.model": stream.model,
                            "server.address": host, "server.port": port})
            yield {**base_meta, "x-gateway-cache": cache_state, "x-gateway-provider": stream.provider,
                   "x-gateway-upstream-model": stream.model,
                   "x-gateway-attempts": str(len(res.attempts))}
            parts: list[str] = []
            fin: Finish | None = None
            n_deltas = 0
            t_up = att.started
            try:
                try:
                    for ev in stream.first:
                        if isinstance(ev, Delta):
                            parts.append(ev.text)
                            n_deltas += 1
                            yield ev
                        else:
                            fin = ev
                    if fin is None:
                        async for ev in stream.rest:
                            if type(ev) is Delta:
                                parts.append(ev.text)
                                n_deltas += 1
                                yield ev
                            elif type(ev) is DeltaBatch:
                                parts.extend(ev.texts)
                                n_deltas += len(ev.texts)
                                yield ev
                            else:
                                fin = ev
                except (UpstreamStreamError, aiohttp.ClientError, TimeoutError, OSError) as e:
                    self.stats.midstream_failures += 1
                    up_span.set_attribute("error.type", type(e).__name__)
                    up_span.set_status(Status(StatusCode.ERROR, str(e)))
                    yield StreamFailure(f"upstream failed mid-stream: {e}")
            finally:
                await stream.aclose()
                dur = time.monotonic() - t_up
                pattrs = {"gen_ai.operation.name": "chat", "gen_ai.provider.name": stream.provider,
                          "gen_ai.request.model": stream.model}
                self.tel.op_duration.record(dur, pattrs)
                if fin is not None:
                    u = fin.usage
                    cost = self.ledger.record_upstream(ctx.tenant, stream.model, u.input_tokens,
                                                       u.output_tokens)
                    fin.cost_usd = cost
                    self.tel.token_usage.record(u.input_tokens, {**pattrs, "gen_ai.token.type": "input"})
                    self.tel.token_usage.record(u.output_tokens,
                                                {**pattrs, "gen_ai.token.type": "output"})
                    self.tel.cost.add(cost, {"gateway.tenant": ctx.tenant})
                    attrs = {"gen_ai.response.model": fin.response_model or stream.model,
                             "gen_ai.usage.input_tokens": u.input_tokens,
                             "gen_ai.usage.output_tokens": u.output_tokens,
                             "gen_ai.response.finish_reasons": [fin.reason],
                             "gateway.cost_usd": cost}
                    up_span.set_attributes(attrs)
                    span.set_attributes(attrs)
                elif n_deltas:
                    # Stream cut short (client left or upstream died). The provider still
                    # bills what it generated; we only know an estimate.
                    est_in = estimate_tokens(req.prompt_text())
                    cost = self.ledger.record_upstream(ctx.tenant, stream.model, est_in, n_deltas)
                    span.set_attribute("gateway.partial_cost_usd_estimate", cost)
                up_span.end()
            if fin is not None:
                if cacheable and fin.reason in ("stop", "length"):
                    e = CacheEntry("".join(parts), fin.reason, fin.usage.input_tokens,
                                   fin.usage.output_tokens, fin.response_model, stream.model,
                                   time.time())
                    if ekey is not None:
                        await self.state.cache_put(ekey, e)
                    if self.semantic is not None and sem_vec is not None and part is not None:
                        self.semantic.put(part, sem_vec, req.last_user_text(), e)
                ended = True
                yield fin
        except (asyncio.CancelledError, GeneratorExit):
            if not ended:
                self.stats.client_disconnects += 1
                span.set_attribute("gateway.client_disconnected", True)
            raise
        finally:
            self.tel.requests.add(1, {"gateway.tenant": ctx.tenant, "gateway.cache": cache_state})
            span.end()

    # -------------------------------------------------------------- response

    def _respond(self, ctx: Ctx, source: AsyncIterator[Any], meta: dict[str, str]) -> Response:
        req = ctx.req
        model_name = req.model
        enc = OpenAIEncoder(model_name, req.include_usage) if ctx.api == "openai" \
            else AnthropicEncoder(model_name)
        tel = self.tel
        t_start = ctx.t_start

        if not req.stream:
            async def collect() -> Response:
                parts: list[str] = []
                fin: Finish | None = None
                async for ev in source:
                    if isinstance(ev, Delta):
                        parts.append(ev.text)
                    elif isinstance(ev, DeltaBatch):
                        parts.extend(ev.texts)
                    elif isinstance(ev, Finish):
                        fin = ev
                    elif isinstance(ev, StreamFailure | JobError):
                        return _json(502, error_body(ctx.api, 502, getattr(ev, "message", ""),
                                                     "api_error"), meta)
                fin = fin or Finish("stop")
                hdrs = {**meta, "x-gateway-cost-usd": f"{fin.cost_usd:.8f}"}
                return _json(200, enc.full_response("".join(parts), fin), hdrs)
            return _Deferred(collect)

        async def body() -> AsyncIterator[bytes]:
            first = True
            if ctx.api == "anthropic":
                yield enc.start(estimate_tokens(req.prompt_text()))
            else:
                yield enc.start()
            async for ev in source:
                if type(ev) is Delta:
                    if first:
                        first = False
                        tel.ttft.record(time.perf_counter() - t_start,
                                        {"gateway.cache": meta.get("x-gateway-cache", "")})
                    yield enc.delta(ev.text)
                elif type(ev) is DeltaBatch:
                    if first:
                        first = False
                        tel.ttft.record(time.perf_counter() - t_start,
                                        {"gateway.cache": meta.get("x-gateway-cache", "")})
                    yield b"".join([enc.delta(t) for t in ev.texts])
                elif type(ev) is Finish:
                    yield enc.finish(ev, f"x-gateway-cost-usd={ev.cost_usd:.8f}")
                elif isinstance(ev, StreamFailure):
                    yield enc.error(ev.message)
        return StreamingResponse(body(), media_type="text/event-stream",
                                 headers={**meta, "cache-control": "no-cache"})


class _Deferred(Response):
    """A Response whose content is produced by an async function at send time."""

    def __init__(self, fn) -> None:
        super().__init__()
        self._fn = fn

    async def __call__(self, scope, receive, send) -> None:
        resp = await self._fn()
        await resp(scope, receive, send)


def create_app(cfg: GatewayConfig | None = None) -> FastAPI:
    cfg = cfg or load_config()
    gw = Gateway(cfg)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        await gw.startup()
        sweeper = asyncio.create_task(_sweep(gw))
        yield
        sweeper.cancel()
        await gw.shutdown()

    app = FastAPI(title="llm-gateway", version=__version__, lifespan=lifespan)
    app.state.gw = gw

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        return await gw.handle(request, "openai")

    @app.post("/v1/messages")
    async def messages(request: Request) -> Response:
        return await gw.handle(request, "anthropic")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        """Liveness: the process is up and the event loop answers."""
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> Response:
        """Readiness: not draining, and the shared state store answers (redis mode)."""
        checks: dict[str, str] = {"draining": "yes" if gw.draining else "no"}
        ok = not gw.draining
        if gw.cfg.state.backend == "redis":
            try:
                await asyncio.wait_for(gw.state.r.ping(), 1.0)
                checks["redis"] = "ok"
            except Exception as e:  # noqa: BLE001
                checks["redis"] = f"error: {type(e).__name__}"
                ok = False
        checks["providers"] = str(len(gw.providers))
        return _json(200 if ok else 503, {"status": "ready" if ok else "not_ready", **checks})

    @app.post("/v1/gateway/drain")
    async def drain(request: Request) -> Response:
        """Stop taking new chat requests (503 + Retry-After); streams in flight finish.
        Requires the GATEWAY_ADMIN_TOKEN environment variable and a matching bearer token.
        In multi-worker mode this drains only the worker that receives the call; send
        SIGTERM to the server to drain all of them (uvicorn waits for open streams)."""
        token = os.environ.get("GATEWAY_ADMIN_TOKEN")
        auth = request.headers.get("authorization", "")
        if not token or auth != f"Bearer {token}":
            return _json(403, {"error": "forbidden"})
        gw.draining = True
        return _json(200, {"status": "draining", "worker_pid": os.getpid()})

    @app.get("/metrics")
    async def prometheus_metrics() -> Response:
        """Prometheus text format: gateway counters (always) plus the OpenTelemetry
        metrics when telemetry.prometheus is true. Per worker."""
        lines = []
        for k, v in vars(gw.stats).items():
            lines.append(f"# TYPE llm_gateway_{k}_total counter")
            lines.append(f"llm_gateway_{k}_total {v}")
        lines.append("# TYPE llm_gateway_draining gauge")
        lines.append(f"llm_gateway_draining {int(gw.draining)}")
        for tenant, u in gw.ledger.snapshot().items():
            t = tenant.replace('"', "")
            lines.append(f'llm_gateway_cost_usd_total{{tenant="{t}"}} {u["cost_usd"]}')
            lines.append(f'llm_gateway_cache_saved_usd_total{{tenant="{t}"}} {u["saved_usd"]}')
        body = "\n".join(lines) + "\n"
        if gw.cfg.telemetry.prometheus:
            from prometheus_client import REGISTRY, generate_latest

            body += generate_latest(REGISTRY).decode()
        return Response(body, media_type="text/plain; version=0.0.4")

    @app.get("/v1/gateway/stats")
    async def stats() -> Response:
        return _json(200, {
            "stats": vars(gw.stats),
            "usage": gw.ledger.snapshot(),
            "retry_budget": {"tokens": gw.budget.tokens, "spent": gw.budget.spent,
                             "denied": gw.budget.denied},
            "version": __version__,
            "state_backend": gw.cfg.state.backend,
            "worker_pid": os.getpid(),
            "cache": {"exact_entries": gw.state.cache_size(),
                      "semantic_entries": len(gw.semantic) if gw.semantic else 0,
                      "embedder": gw.semantic.embedder.name if gw.semantic else None},
            "idempotency_jobs": gw.state.idem_size(),
            "spans_exported": gw.tel.counting.count if gw.tel.counting else None,
        })

    return app


async def _sweep(gw: Gateway) -> None:
    while True:
        await asyncio.sleep(30)
        gw.state.sweep()


def app_from_env() -> FastAPI:
    """Factory for `uvicorn --factory` and multi-worker runs (reads GATEWAY_CONFIG)."""
    return create_app(load_config())
