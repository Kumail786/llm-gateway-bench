# Changelog

All notable changes. Dates are local (PKT).

## 0.2.0 (2026-12-25)

### Added
- Multi-worker mode: `--workers N` with `state.backend: redis`. Token buckets run in
  one Lua script on Redis time; the exact cache uses `GET`/`SET EX`; idempotent jobs
  are claimed with `SET NX` and mirrored to Redis streams so a retry on another worker
  replays the same stream. Memory stays the default and refuses `--workers > 1`.
- Request coalescing (`cache.coalesce`): identical in-flight requests share one
  upstream call. Per worker. Off by default.
- `/readyz` (draining flag and Redis ping), `/metrics` (Prometheus text: gateway
  counters, plus OpenTelemetry metrics with `telemetry.prometheus: true`),
  `POST /v1/gateway/drain` (admin token), `--check-config`, `--graceful-timeout`.
- Stricter config validation: unknown keys, bad URLs, non-positive rates, empty
  route lists, duplicate API keys and auth without keys are start-up errors.
- Dockerfile (non-root, health check) and docker-compose (gateway, Redis, two mocks).
- CI workflow: ruff, pytest (with a local redis-server), config validation.
- Load generator: open-loop Poisson mode, idempotent retries and client drops in
  open loop, streaming output to disk for multi-hour runs.
- Bench: power-source guard (no load tests on battery), CPU probe and other-process
  CPU per run, shared CPU lock for timed runs on a shared machine.

### Security
- Cache keys now include the tenant. In 0.1.0 two tenants sending the same request
  could be served each other's cached answer (exact and semantic caches). The
  study's cache replays used one tenant, so their hit rates are unaffected.

### Changed
- Redis connection pool blocks for a free connection instead of failing (a
  1,000-request burst exhausted the default pool).
- A Redis error in the rate limiter returns 503 (fail closed); a cache error is a miss.
- Idempotent jobs are mirrored every 50 ms by default (`idempotency.mirror_interval_s`)
  and finished jobs stay in worker memory for at most 30 s.

## 0.1.0 (2026-12-24)

First version: OpenAI and Anthropic endpoints with SSE, routing, fallback with retry
budget, token-bucket rate limits, idempotency keys, exact and semantic caches, cost
accounting, OpenTelemetry, mock provider, load generator and studies A to D.
