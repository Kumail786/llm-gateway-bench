# llm-gateway-bench

A streaming LLM gateway in Python (OpenAI and Anthropic APIs, SSE), and a load and
failure study you can rerun on a laptop. Version 0.2.0.

The gateway streams tokens, routes requests, falls back to another provider when
one fails, limits each tenant, keeps a retried request from being billed twice,
caches responses, counts cost and emits OpenTelemetry traces. It runs as one
process or as several workers that share state in Redis.

**These are benchmark results against a mock LLM provider on one shared laptop
(Apple M2 Pro, 16 GB), not production measurements.** Method, settings, raw-file
paths and caveats: [docs/STUDY.md](docs/STUDY.md). Every table there is printed by
`scripts/make_tables.py` from the raw files in `results/`. Numbers are truncated,
never rounded up.

## Headline results

| Question | Result | Source |
|---|---|---|
| Overhead, 4 workers, 1,000 concurrent streams | p99 time-to-first-token overhead 10.3 ms (9.3 to 11.7 over 3 runs), median 1.8 ms, throughput equal to direct within 0.05% | A2 repeats |
| Overhead, 1 process, 500 / 750 streams | p99 24.7 ms / 180.8 ms (means of 3 runs); one process saturates one core at about 750 streams | A2 repeats |
| 2,000 streams, 4 workers | p99 overhead 247.3 ms (3 runs); the whole 10-core machine was at 98% CPU, so this is a machine limit as much as a gateway one | A2 repeats |
| Soak, 3 h 15 min, 4 workers, 10% upstream faults, idempotency on | 1,051,296 requests, 99.98% success, 0 requests billed twice, no memory growth; TTFT overhead p50 2.25 ms, p99 128.8 ms (tail cause not isolated) | Round 3 soak |
| Fallback with 10% upstream errors | success 90.50% without fallback, 99.91% with it (3 runs each); p99 TTFT 1.1 s to 2.6 s | B repeats |
| Double billing on client retries | 125 of 2,337 requests billed more than once without idempotency keys, 0 with them | B |
| Exact cache on the full public WildChat-1M (831,263 first prompts) | 13.15% hit rate; 15.26% with request coalescing; modelled cost saving 10.95% / 13.46% | C1M |
| Semantic cache (threshold 0.98) | 48.6% of near-duplicate hits judged wrong (95% CI 45.5 to 51.6%, 1,000 hits labelled by Claude Haiku with a rubric, 56 of 60 agreed in a blind spot check). Not safe to turn on as built. | Round 3 labels |
| Rate limit under a 1,000-request burst | never above the token-bucket bound in any window, with 1 process and with 4 workers sharing Redis | D |

## What it does

| Feature | How |
|---|---|
| APIs | `POST /v1/chat/completions` (OpenAI-compatible) and `POST /v1/messages` (Anthropic-style), streaming or not; either client format can use either upstream format |
| Routing | logical models (`cheap`, `strong`) and `auto` (strong for long prompts, tools or keywords); per-tenant model or provider-order override |
| Fallback | retries only failures before the first token (429, 5xx, connect errors, no first token within a timeout); providers A, B, A; full-jitter backoff; retry budget |
| Rate limits | per-tenant token buckets (requests, optional input tokens per minute); `429` with `Retry-After`; atomic across workers via a Redis Lua script |
| Idempotency | `Idempotency-Key`: the upstream call runs detached from the client; a retry with the same key, on any worker, replays the same stream; same key with another body gets `422` |
| Caching | exact match per tenant; request coalescing for identical in-flight requests; optional semantic cache (fastembed) that the study shows is not safe as configured |
| Workers | `--workers N` with `state.backend: redis`; memory state for a single process is the default |
| Cost | price table in config; cost per request in the stream and a header; per-tenant ledger |
| Telemetry | OpenTelemetry traces and metrics with the GenAI semantic conventions; console, OTLP/HTTP or Prometheus `/metrics`; W3C trace context in and out |
| Operations | `/healthz`, `/readyz`, `/metrics`, drain endpoint, graceful shutdown on SIGTERM, `--check-config`, Dockerfile and docker-compose |

Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Changes:
[CHANGELOG.md](CHANGELOG.md). Security notes: [SECURITY.md](SECURITY.md).

## Use cases

Examples of where a gateway like this fits. They are scenarios, not existing users.

1. **Staying up when an AI provider goes down.** A product's "ask AI" button depends on one
   provider. When that provider returns errors or stops responding, the gateway sends the
   request to a backup before the customer sees a failure.
2. **Not paying twice for the same answer.** When customers send the same question word for
   word, the gateway can return the saved answer instead of calling the model again. How much
   that saves depends on the traffic: on 831,263 public chat prompts, caching plus merging
   identical in-flight requests gave a modelled saving of 13.46%.
3. **Sharing one AI account between many customers.** Each customer gets a request limit, so
   one heavy user cannot slow the service for the rest. Costs are recorded per customer, and
   a request retried with the same idempotency key is not billed twice.

## Quickstart

With Docker (gateway with 2 workers, Redis, two mock providers):

```bash
docker compose up --build
curl -N localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"cheap","stream":true,"messages":[{"role":"user","content":"hi"}]}'
```

Without Docker (Python 3.11+, [uv](https://github.com/astral-sh/uv)):

```bash
make install            # venv + dependencies
make test               # 62 tests; the shared-state tests start a local redis-server
make mocks              # mock providers on :9001 (OpenAI format) and :9002 (Anthropic format)
make gateway            # one process on :8080, configs/gateway.yaml
```

Response headers say what happened: `x-gateway-provider`, `x-gateway-attempts`,
`x-gateway-cache`, `x-gateway-idempotent-replay`. Streams end with
`: x-gateway-cost-usd=…`.

Rerun the studies: `make env study-a study-b study-c study-d`, then
`python -m bench.study a2 --round N`, `open`, `soak`, `c1m-prepare`/`c1m-run`
(see docs/STUDY.md). Timed runs refuse to start on battery power.

## Limitations

- **Mock upstream.** All load numbers come from a mock with assumed timing (TTFT
  median 0.5 s, 65 tokens/s, one token per SSE event). Real providers chunk
  differently, add network jitter and fail in correlated ways.
- **One shared laptop.** Load generator, mock, Redis and gateway ran on the same
  machine as other agents' jobs; loopback networking hides network cost. Round 1
  ran on battery power; rounds 2 and 3 on AC.
- **Per-worker parts.** In multi-worker mode the semantic cache, coalescing, retry
  budget and stats stay per worker. An idempotent job whose owner dies is not
  taken over.
- **Semantic cache.** Not usable as configured (see the headline table).
- **Not a hardened product.** See [SECURITY.md](SECURITY.md).

## Licence

Apache-2.0. Author: Kumail Raza.
