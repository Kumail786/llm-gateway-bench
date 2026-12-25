# Architecture

One Python process by default, or N uvicorn workers sharing state in Redis. FastAPI on uvicorn (uvloop, httptools) for the client side,
one shared aiohttp `ClientSession` for upstream calls.

```
client ──HTTP/SSE──▶ gateway ──HTTP/SSE──▶ provider A (OpenAI format)
                       │      └─fallback─▶ provider B (Anthropic format)
                       │
   auth ─ parse ─ rate limit ─ route ─ idempotency ─ cache ─ fallback ─ stream ─ account
                       │
                       └── OpenTelemetry spans + metrics (GenAI semantic conventions)
```

## Request path

1. **Auth.** API key to tenant (`auth.required: true`), or the `X-Tenant`
   header in benchmark mode.
2. **Parse.** `/v1/chat/completions` (OpenAI) or `/v1/messages` (Anthropic) into
   one internal `ChatRequest`. Text content only.
3. **Rate limit.** Per-tenant token bucket on requests, plus an optional bucket
   on estimated input tokens per minute. Rejections are `429` with
   `Retry-After` (whole seconds, as HTTP requires) and `x-ratelimit-reset-s`
   (fractional).
4. **Route.** A logical model (`cheap`, `strong`) or `auto`. `auto` picks
   `strong` when the prompt is long, has tools, or contains a keyword. A tenant
   can force a model or a provider order.
5. **Idempotency.** With an `Idempotency-Key` header the upstream call runs in
   a background task that writes into a buffer. The client only reads the
   buffer. A retry with the same key and body reads the same buffer from the
   start, so it never triggers a second upstream call. Same key with another
   body gets `422`. A job that failed before the first token is dropped so it
   can be retried.
6. **Cache.** Exact match on a SHA-256 of the canonical request. Optional
   semantic cache: embed the last user message, look for cosine similarity at
   or above a threshold inside a partition (model, system prompt, earlier turns,
   max_tokens). A prompt is embedded only if the embedder sees all of it
   (MiniLM truncates at 128 tokens); otherwise two long prompts with the same
   opening would look identical. Semantic hits carry
   `x-gateway-cache-similarity` and `x-gateway-cache-matched` (a hash of the
   stored prompt) so they can be audited.
7. **Fallback.** Walk the route list (A, B, A). Retry only failures before the
   first content token: 429, 5xx, connect errors and "no first token within
   `ttft_timeout_s`". Full-jitter backoff. A retry budget (each request adds 0.2
   tokens, each retry spends 1, floor of 10 per second) stops retry storms.
8. **Stream.** Response headers are sent together with the first token, so a
   request that fails on every provider gets a real HTTP error code, not a
   broken stream. Upstream bytes are read in whatever chunks the socket gives;
   all SSE events in one read go out in one write. Under light load that is one
   event per write; under heavy load it saves per-write overhead.
9. **Account.** Usage from the upstream's final event, priced from the config
   price table. Cost goes in a final SSE comment (`: x-gateway-cost-usd=…`), in
   the `x-gateway-cost-usd` header for non-streaming responses, and in a
   per-tenant ledger at `/v1/gateway/stats`. If a stream is cut short the
   gateway records an estimate (deltas seen), because providers bill partial
   output.

## Telemetry

- SERVER span per request: `chat {logical_model}`.
- CLIENT span per upstream attempt: `chat {upstream_model}`, with
  `gen_ai.provider.name`, `server.address`, `error.type` on failures.
- Attributes: `gen_ai.operation.name`, `gen_ai.request.model`,
  `gen_ai.response.model`, `gen_ai.request.max_tokens`,
  `gen_ai.request.temperature`, `gen_ai.usage.input_tokens`,
  `gen_ai.usage.output_tokens`, `gen_ai.response.finish_reasons`. The older
  `gen_ai.system` is set too.
- Metrics: `gen_ai.client.operation.duration`, `gen_ai.client.token.usage`,
  `gateway.time_to_first_token`, `gateway.requests`, `gateway.cache.lookups`,
  `gateway.upstream.attempts`, `gateway.ratelimit.rejections`, `gateway.cost`.
- Exporters: `console`, `otlp` (OTLP/HTTP; point `OTEL_EXPORTER_OTLP_ENDPOINT`
  at a collector or Jaeger), `counting` (used in load tests), `none`.

The GenAI conventions are still marked "Development" upstream, so names may
change.

## State and workers

Two state backends with the same behaviour (`state.backend` in the config):

| | `memory` (default) | `redis` |
|---|---|---|
| Workers | 1 only (`--workers > 1` refuses to start) | any number (`--workers N`) |
| Token buckets | Python objects; atomic because one event loop | one Lua script per request: refill, check and take in a single atomic step, on Redis's clock (`TIME`), so all workers share one clock |
| Exact cache | in-process LRU with TTL | `GET`/`SET EX`; eviction by Redis (`allkeys-lru` in the study) |
| Idempotency | in-process job buffer | claim key `SET NX` = "body hash:job id"; the winning worker runs the call and mirrors events to a Redis stream in batches (every `idempotency.mirror_interval_s`, 50 ms by default, 100 ms in the soak); finished jobs stay in worker memory for at most 30 s; a retry on another worker reads the stream from the start, then follows it live; a retry on the same worker reads the in-memory job |
| Stays per worker | everything | semantic cache, retry budget, request coalescing, cost ledger and `/v1/gateway/stats` counters |

Failure handling in `redis` mode: if the rate-limit script cannot run, the
request gets `503` (fail closed); a cache read or write error counts as a miss.
The connection pool blocks (up to 5 s) for a free connection instead of
failing: a 1,000-request burst exhausted the default pool in the first test
run and produced 380 `500`s; that run was discarded and the pool changed.

If an idempotent job's owner dies mid-stream, followers on other workers give
up after 120 s without new events. There is no takeover by another worker.

**Request coalescing** (`cache.coalesce: true`, off by default): identical
cacheable requests that arrive while the first copy is still running attach to
its job instead of starting their own upstream call (`x-gateway-cache:
hit-coalesced`). If the first copy fails before its first token, the waiting
requests run their own attempts. It is per worker. With coalescing on, the
upstream call is detached from the first client's connection, so it keeps
running if that client leaves.

## Operations (0.2.0)

| Endpoint / flag | What it does |
|---|---|
| `GET /healthz` | liveness: the process and its event loop answer |
| `GET /readyz` | readiness: 503 while draining or when Redis does not answer a ping within 1 s (redis mode) |
| `GET /metrics` | Prometheus text: gateway counters and per-tenant cost always; OpenTelemetry metrics (`gen_ai_*`, `gateway_*`) with `telemetry.prometheus: true`. Per worker. |
| `POST /v1/gateway/drain` | with `Authorization: Bearer $GATEWAY_ADMIN_TOKEN`: this worker answers new chat requests with 503 + `Retry-After: 1` and `/readyz` turns 503; open streams finish |
| `SIGTERM` | uvicorn stops accepting, waits up to `--graceful-timeout` (30 s) for open streams, then exits. Tested with a real process (`tests/test_ops.py`) and in Docker (`results/compose/graceful_stop.txt`) |
| `--check-config` | validates the YAML and exits; unknown keys, bad URLs, zero rates, empty routes, duplicate API keys and auth without keys are errors |

Docker: `Dockerfile` (python:3.12-slim, non-root user, health check) and
`docker-compose.yml` (gateway with 2 workers, Redis 8, two mocks). The compose
stack was built and smoke-tested locally (`results/compose/smoke.txt`).

## Files

| Path | What |
|---|---|
| `src/gateway/app.py` | request path, streaming, idempotent jobs |
| `src/gateway/providers.py` | upstream adapters (HTTP OpenAI/Anthropic, Claude Code CLI) |
| `src/gateway/resilience.py` | fallback loop, backoff, retry budget |
| `src/gateway/ratelimit.py` | token buckets |
| `src/gateway/cache.py` | exact and semantic caches, embedders |
| `src/gateway/idempotency.py` | job buffer and store |
| `src/gateway/state.py` | memory and Redis state backends |
| `src/bench/soak.py`, `cache1m.py` | round 3: soak test, million-scale cache replay |
| `scripts/label_semantic.py` | semantic-hit labelling with a rubric (Claude Haiku via the CLI) |
| `src/gateway/costs.py` | price table and ledger |
| `src/gateway/telemetry.py` | OpenTelemetry setup |
| `src/gateway/formats.py` | wire formats, SSE parsers and encoders |
| `src/mockllm/server.py` | mock provider with timing and fault injection |
| `src/bench/loadgen.py` | multi-process async load generator |
| `src/bench/study.py`, `cache_study.py`, `study2.py` | study runners (round 2: workers, repeats, open loop) |
