# Architecture

One Python process. FastAPI on uvicorn (uvloop, httptools) for the client side,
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

## State

All state is in process memory: token buckets, caches, idempotency jobs, cost
ledger. That is why the gateway runs as one uvicorn worker. Running several
workers needs a shared store (for example Redis with a Lua token bucket, and a
Redis stream per idempotency job). This repo does not implement that.

## Files

| Path | What |
|---|---|
| `src/gateway/app.py` | request path, streaming, idempotent jobs |
| `src/gateway/providers.py` | upstream adapters (HTTP OpenAI/Anthropic, Claude Code CLI) |
| `src/gateway/resilience.py` | fallback loop, backoff, retry budget |
| `src/gateway/ratelimit.py` | token buckets |
| `src/gateway/cache.py` | exact and semantic caches, embedders |
| `src/gateway/idempotency.py` | job buffer and store |
| `src/gateway/costs.py` | price table and ledger |
| `src/gateway/telemetry.py` | OpenTelemetry setup |
| `src/gateway/formats.py` | wire formats, SSE parsers and encoders |
| `src/mockllm/server.py` | mock provider with timing and fault injection |
| `src/bench/loadgen.py` | multi-process async load generator |
| `src/bench/study.py`, `cache_study.py` | study runners |
