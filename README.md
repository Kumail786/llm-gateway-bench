# llm-gateway-bench

A streaming LLM gateway in Python, and a load and failure study you can rerun
on a laptop. The gateway sits between apps and LLM providers. It streams tokens
over SSE, routes requests, falls back to a second provider when the first one
fails, limits each tenant, avoids double billing on retries, caches responses,
counts cost, and emits OpenTelemetry traces.

The study asks four questions and answers each with numbers from real runs.
Raw output is in `results/`. Method and caveats are in
[docs/STUDY.md](docs/STUDY.md).

All load tests use a mock provider, not a real LLM. The mock's timing is based
on public measurements where we could find them and labelled as an assumption
where we could not. A real upstream (Claude Haiku through the Claude Code CLI)
was used only for a 10-call smoke test.

## What it does

| Feature | How |
|---|---|
| APIs | `POST /v1/chat/completions` (OpenAI-compatible) and `POST /v1/messages` (Anthropic-style), streaming or not. Either client format can be served by either upstream format. |
| Routing | Logical models (`cheap`, `strong`) and an `auto` alias: strong when the prompt is long, has tools, or has a keyword. Per-tenant model or provider-order override. |
| Fallback | Retries only failures before the first token (429, 5xx, connect errors, no first token within a timeout). Walks providers A, B, A. Full-jitter backoff. A retry budget caps retries at about 20% of traffic plus 10 per second. |
| Rate limits | Per-tenant token bucket on requests, optional bucket on input tokens per minute. `429` with `Retry-After`. |
| Idempotency | `Idempotency-Key` header. The upstream call runs detached from the client connection; a retry with the same key replays the same stream. Same key with another body gets `422`. |
| Caching | Exact match (SHA-256 of the canonical request). Optional semantic cache with a local embedding model (fastembed, `paraphrase-multilingual-MiniLM-L12-v2`) or a hashing fallback. |
| Cost | Price table in config. Cost per request in a final SSE comment and a header; per-tenant ledger at `/v1/gateway/stats`. |
| Telemetry | OpenTelemetry traces and metrics with the GenAI semantic conventions. Console, OTLP/HTTP, or a counting exporter. W3C `traceparent` is continued and forwarded. |

Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quickstart

Python 3.11+ and [uv](https://github.com/astral-sh/uv).

```bash
make install                 # venv + deps (fastapi, uvicorn, aiohttp, otel, fastembed, ...)
make test                    # 39 tests
make mocks                   # mock providers on :9001 (OpenAI format) and :9002 (Anthropic format)
make gateway                 # gateway on :8080, config in configs/gateway.yaml
```

```bash
curl -N localhost:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"auto","stream":true,"messages":[{"role":"user","content":"hi"}]}'

curl -N localhost:8080/v1/messages \
  -H 'content-type: application/json' -H 'idempotency-key: order-42' \
  -d '{"model":"cheap","max_tokens":100,"stream":true,"messages":[{"role":"user","content":"hi"}]}'
```

Response headers tell you what happened: `x-gateway-provider`,
`x-gateway-attempts`, `x-gateway-cache`, `x-gateway-route-reason`,
`x-gateway-idempotent-replay`. The stream ends with
`: x-gateway-cost-usd=…`.

To see traces, set `telemetry.exporter: console` in the config, or `otlp` and
`OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318` for a collector or Jaeger.
A sample trace (with one failed attempt and a fallback) is in
`results/telemetry/console_sample.txt`.

Rerun the study: `make env study-a study-b study-c study-d`, then
`.venv/bin/python scripts/make_tables.py` prints every table below from
`results/`.

## Results

Numbers are truncated to the shown precision, never rounded up.

Machine: Apple M2 Pro (6 performance + 4 efficiency cores), 16 GB RAM,
macOS 15.7.4, Python 3.12.11. The machine was shared with other agents' builds
during all runs; other processes used between 0.34 and 1.58 cores at the start of
each run (logged per run). Round 1 (the tables below) ran on battery power with
Low Power Mode off; round 2 (workers, repeats, open loop) ran on AC.

### A. Overhead

Closed-loop clients, each with one stream open at a time. 60 s per run, first
15 s dropped. Mock: TTFT median 0.5 s, 65 tokens/s, mean about 215 tokens, one
token per SSE event. "Overhead" is per request: the same mock seed in both runs,
gateway time minus direct time.

| Streams | Req/s direct / gateway | TTFT p50 / p95 / p99 overhead (ms) | Gateway CPU (one core = 100%) |
|---|---|---|---|
| 100 | 24.9 / 24.9 | 1.0 / 2.7 / 5.3 | 19.6% |
| 250 | 65.3 / 65.3 | 0.7 / 2.3 / 4.3 | 35.1% |
| 500 | 129.6 / 129.4 | 1.4 / 12.4 / 31.3 | 70.7% |
| 750 | 193.0 / 192.0 | 32.0 / 134.2 / 180.9 | 97.3% |
| 1,000 | 259.5 / 251.4 | 126.9 / 312.6 / 435.1 | 98.0% |

Up to 500 streams (27,207 tokens/s through the gateway) the gateway adds
0.7 to 1.4 ms at the median and at most 31.3 ms at p99. At 750 streams the single
process hits 97% of one core and the tail grows. At 1,000 streams it is
saturated: median TTFT overhead is 126.9 ms and throughput is 3.09% lower than
direct. The bottleneck is per-event Python work in one process. The full table
with p50/p95/p99 TTFT, total latency, memory and load-generator CPU is in
[docs/STUDY.md](docs/STUDY.md#a-overhead).

### B. Resilience

Two mock providers, each failing 10% of requests before the first byte (429,
500 and a 60 s hang in equal parts). Gateway gives up on an attempt after 2 s
without a first token. 100 streams, 90 s per scenario.

| Scenario | Success | TTFT p50 / p95 / p99 (ms) | Logical requests billed more than once |
|---|---|---|---|
| No faults (baseline) | 100.00% of 2,407 | 501.9 / 896.7 / 1,135.2 | 0 |
| 10% faults, fallback off | 89.06% of 2,615 | 503.0 / 894.6 / 1,135.5 | 0 |
| 10% faults, fallback on | 99.91% of 2,351 | 519.5 / 1,166.8 / 2,607.6 | 0 |
| 10% faults + clients drop 5% of streams and retry, idempotency off | 100.00% of 2,337 | 513.8 / 1,047.7 / 2,659.2 | 125 (5.34%) |
| Same, idempotency on | 100.00% of 2,356 | 508.6 / 1,067.8 / 2,699.0 | 0 |

Fallback lifts success from 89.06% to 99.91%. The price is in the tail: p99
TTFT goes from 1.1 s to 2.6 s, mostly because a hung provider costs the full
2 s timeout before the retry. Without idempotency, 125 of 2,337 logical
requests were billed by the provider more than once (134 extra billed calls).
With idempotency keys, none were.

### C. Caching

Replay of 59,385 real first prompts from WildChat-1M (shard 0, 25 days of
2023 traffic, ODC-BY) through the gateway. Cost modelled with Claude list
prices read on 2026-12-24 (Haiku 5.5: $0.10 / $0.50 per million input / output
tokens) and tiktoken counts of the logged prompts and responses.

| Cache | Hit rate | Haiku 5.5 cost per 1k requests (before / after) | Saving |
|---|---|---|---|
| Exact only | 12.10% | $0.1787 / $0.1598 | 10.58% |
| Exact + semantic (threshold 0.98) | 16.04% | $0.1787 / $0.1523 | 14.75% (upper bound) |

Semantic false hits were measured on labelled Quora question pairs (test half,
2,500 pairs). At 0.98, 7 of 90 hits were wrong (7.7%) and only 9.0% of true
duplicates were caught. No threshold kept wrong hits under 5% on the tuning
half. In the WildChat replay, 770 of 4,147 near-duplicate hits matched a prompt
in a different script (for example "你好" matched "merhaba"), because the
embedder is multilingual. The exact cache is worth having; the semantic cache
is not safe to switch on as built. Details, the 10k-sample run and the
ablation are in [docs/STUDY.md](docs/STUDY.md#c-caching).

### D. Rate limiting

Tenant limit: 50 requests/s, burst 100. 1,000 requests at once, then 200
requests/s for 10 s, while a second tenant sends 10 requests/s.

- Admitted 605 of 3,001; the token-bucket maximum for that time span was 610.2.
- In every sliding window (0.1, 0.5, 1, 2 and 5 s) admissions stayed at or under
  burst + rate × window. Example: at most 149 in any 1 s window, bound 150.
- The other tenant: 0 of 119 requests rejected.
- A client that waited the `Retry-After` it was given got a 200.

### Real upstream smoke test

10 calls through the gateway to Claude Haiku via the Claude Code CLI, alternating
the OpenAI and Anthropic endpoints: 10 of 10 returned 200 with sensible
answers. TTFT was 3.1 to 3.5 s, which is mostly CLI start-up, so it says
nothing about the gateway. Raw: `results/smoke/main/smoke.json`.

## Limitations

- **Mock upstream.** Overhead and resilience numbers come from a mock. Real
  providers add network jitter, larger SSE chunks, and failures that are not
  independent (a bad prompt fails everywhere; a 429 storm hits every key).
- **One process.** All state (buckets, caches, idempotency jobs) is in memory, so
  the gateway runs as one worker. It saturates one core at about 750 streams on
  this machine. Scaling out needs a shared store (for example Redis); not built.
- **Laptop, shared.** Load generator, mock and gateway ran on the same machine,
  next to other agents' builds. Numbers are for this setup, not for a server.
- **Semantic cache quality.** See C: on hard labelled pairs, no threshold gave a
  false-hit share of hits under 5% on the tuning split.
- **Not production-hardened.** No admin auth on `/v1/gateway/stats`, no
  persistence, text-only messages, no tool-call streaming, no circuit breaker.

## Licence

Apache-2.0. Author: Kumail Raza.
