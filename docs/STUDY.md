# Study: overhead, resilience, caching and rate limiting

Every number here comes from runs on 2026-12-24. Raw files are under
`results/`. `scripts/make_tables.py` prints all tables from those files.
Displayed numbers are truncated to the shown precision, never rounded up.

## Machine and software

| Item | Value |
|---|---|
| CPU | Apple M2 Pro, 10 cores (6 performance, 4 efficiency) |
| RAM | 16 GB |
| OS | macOS 15.7.4 (Darwin 24.6.0) |
| Python | 3.12.11 (uv venv) |
| Key packages | fastapi 0.168.4, starlette 1.11.2, uvicorn 0.58.0 (uvloop 0.24.0, httptools 0.9.0), aiohttp 3.14.5, orjson 3.13.0, opentelemetry-sdk 1.46.2, fastembed 0.10.0, onnxruntime 1.32.0, numpy 2.5.5, tiktoken 0.14.0 |
| Full list | `results/env/pip-freeze.txt`, machine facts in `results/env/machine.json` |
| Power | Round 1 (studies A to D and the smoke test, 2026-12-24 about 22:00 to 23:55 PKT) ran on **battery**, Low Power Mode off; the charge per run was not recorded. Round 2 ran on AC power; the runner now refuses to start a load test on battery and records the power state per run. |
| Load generator | our own (`src/bench/loadgen.py`): aiohttp + uvloop, split across processes. k6 and locust were not installed; k6 has no built-in SSE client. |

**Contention.** Other agents were building on the same machine during every
run. Before each Study A run we sampled CPU use of all non-benchmark processes
for one second: it ranged from 34.9% to 158.3% of one core (field
`contention_before` in `results/A/main/summary.json`). During runs we sampled
system CPU, the gateway, the mock and the load generator once a second
(`*.samples.json`). Heavy runs were done one at a time.

**Code versions.** Study A ran at commit `51102ec`. Studies B, C, D and the
smoke test ran on later commits. The changes in between: the mock draws faults
from an unseeded RNG (only matters when faults are on, which they were not in
A), the gateway no longer counts a failed request as a client disconnect,
spans got parent links and trace propagation, and the semantic cache got a
token-length guard. None of these touch the streaming path measured in A.

## Mock provider timing

`configs/mock-realistic.yaml`. Each request draws its own values.

| Parameter | Value | Basis |
|---|---|---|
| Time to first token | lognormal, median 0.5 s, sigma 0.35 | **Assumption.** Informed by the LLMPerf leaderboard (github.com/ray-project/llmperf-leaderboard, data of 2023-12-19): median TTFT for Llama-2-70B across 8 hosted providers was 0.21 to 1.19 s (550 input tokens, concurrency 5). Old data, open models. |
| Output speed | normal, mean 65 tokens/s, sd 10, min 10 | **Assumption.** Same leaderboard: median output throughput for Llama-2-70B was 66 (Anyscale) and 65 (Together) tokens/s, range 10 to 185. |
| Output length | lognormal, median 150 tokens, sigma 0.85 (mean about 215) | Mean matches the 214.5 average tokens per response in LMSYS-Chat-1M (Zheng et al., arXiv:2309.11998, Table 1). The lognormal shape is an assumption. |
| Tokens per SSE event | 1 | **Assumption.** OpenAI-style. The real Claude stream seen in the smoke test sent several words per event, so 1 is the hard case for a proxy. |
| Faults (Study B only) | 10% of requests: 429, 500 and a 60 s hang before any byte, 1:1:1 | Set by the study, not measured. |

The mock writes a billing ledger (one JSONL per worker) with the tokens it
actually sent. A stream cut by the client is billed for what was sent; faults
are not billed. This mimics how hosted providers bill and is an assumption.

## A. Overhead

**Question.** How much latency does the gateway add to time to first token
(TTFT) and total time, at 100 to 1,000 concurrent streams, and where does it
break?

**Setup.**
- Direct run: load generator to mock (`:9001`, OpenAI format).
- Gateway run: load generator to gateway (`:8080`, model `cheap`) to the same
  mock. Gateway features on: tenant rate limit (set high), routing, exact cache
  lookup (every prompt is unique, so every request misses and pays the hashing
  cost), cost accounting, OpenTelemetry with the counting exporter (spans are
  built and batched, then dropped). No idempotency keys.
- Mock: 4 worker processes. Gateway: 1 worker. Load generator: 4 processes.
- Closed loop: N clients, each runs one stream at a time, back to back.
- 60 s per run, 5 s ramp, the first 15 s dropped. A request counts if it
  completed inside [15 s, 60 s].
- Every request sends `x-mock-seed`. Direct and gateway runs use the same
  seeds, so the mock draws the same TTFT, speed and length for request k in both
  runs. "Paired overhead" is gateway minus direct for each seed present in both.
- Concurrency levels: 100, 250, 500, 750, 1,000. Order: direct then gateway at
  each level, ascending.

Settings: `results/A/main/settings.json`. Raw: `results/A/main/{direct,gateway}-c{N}.jsonl`.

**Results.**

| Streams | Mode | Req/s | Tokens/s | TTFT p50 / p95 / p99 (ms) | Total p50 / p95 / p99 (s) | Gateway CPU mean / max (%) | Gateway RSS max (MB) |
|---|---|---|---|---|---|---|---|
| 100 | direct | 24.9 | 5501 | 508.9 / 892.5 / 1078.4 | 2.853 / 10.774 / 16.006 | - | - |
| 100 | gateway | 24.9 | 5501 | 509.9 / 893.5 / 1079.3 | 2.852 / 10.776 / 16.007 | 19.6 / 29.0 | 79 |
| 250 | direct | 65.3 | 13773 | 503.1 / 882.0 / 1111.6 | 2.812 / 10.432 / 15.471 | - | - |
| 250 | gateway | 65.3 | 13766 | 503.4 / 884.0 / 1112.0 | 2.815 / 10.441 / 15.472 | 35.1 / 40.0 | 93 |
| 500 | direct | 129.6 | 27249 | 499.7 / 883.6 / 1147.7 | 2.846 / 10.152 / 15.969 | - | - |
| 500 | gateway | 129.4 | 27207 | 502.5 / 886.3 / 1149.9 | 2.848 / 10.155 / 15.974 | 70.7 / 82.2 | 116 |
| 750 | direct | 193.0 | 41156 | 502.3 / 893.2 / 1143.9 | 2.880 / 10.244 / 16.046 | - | - |
| 750 | gateway | 192.0 | 40944 | 543.2 / 943.9 / 1189.3 | 2.910 / 10.271 / 16.109 | 97.3 / 99.0 | 151 |
| 1000 | direct | 259.5 | 54967 | 501.4 / 890.8 / 1124.3 | 2.866 / 10.257 / 16.037 | - | - |
| 1000 | gateway | 251.4 | 53190 | 667.9 / 1075.8 / 1340.5 | 2.990 / 10.383 / 16.138 | 98.0 / 99.3 | 183 |

Paired per-request overhead (gateway minus direct, same seed):

| Streams | Pairs | TTFT overhead p50 / p95 / p99 (ms) | Total-time overhead p50 / p95 / p99 (ms) |
|---|---|---|---|
| 100 | 1121 | 1.0 / 2.7 / 5.3 | 0.7 / 2.8 / 5.0 |
| 250 | 2938 | 0.7 / 2.3 / 4.3 | 0.6 / 2.5 / 4.0 |
| 500 | 5825 | 1.4 / 12.4 / 31.3 | 1.3 / 10.3 / 22.7 |
| 750 | 8618 | 32.0 / 134.2 / 180.9 | 24.5 / 104.2 / 157.7 |
| 1000 | 11100 | 126.9 / 312.6 / 435.1 | 91.6 / 253.9 / 358.1 |

Resources (mean / max, 100% = one core):

| Streams | Mode | System CPU % (all cores) | Mock CPU % | Load generator CPU % | Other processes before run |
|---|---|---|---|---|---|
| 100 | direct | 26.2 / 46.5 | 12.7 / 16.9 | 22.6 / 30.2 | 44.5 |
| 100 | gateway | 28.4 / 75.4 | 11.4 / 17.1 | 25.2 / 35.8 | 63.8 |
| 250 | direct | 24.0 / 69.5 | 26.1 / 40.9 | 52.1 / 77.0 | 47.4 |
| 250 | gateway | 30.4 / 50.7 | 19.7 / 24.2 | 47.2 / 57.4 | 55.3 |
| 500 | direct | 33.7 / 63.8 | 39.6 / 48.6 | 79.1 / 103.4 | 73.6 |
| 500 | gateway | 44.8 / 83.7 | 45.5 / 73.6 | 94.0 / 117.4 | 69.8 |
| 750 | direct | 37.5 / 71.9 | 54.3 / 83.4 | 106.6 / 141.4 | 60.6 |
| 750 | gateway | 55.1 / 74.4 | 68.8 / 82.9 | 121.9 / 137.1 | 34.9 |
| 1000 | direct | 46.8 / 78.2 | 73.9 / 102.4 | 139.2 / 185.1 | 158.3 |
| 1000 | gateway | 56.7 / 80.4 | 88.1 / 112.9 | 99.8 / 112.1 | 56.9 |

**Reading.**
- Up to 500 streams the gateway adds 0.7 to 1.4 ms at the median. At 500 the
  p99 overhead is 31.3 ms while the gateway uses 70.7% of a core.
- At 750 streams the gateway process sits at 97% to 99% of one core. Median
  TTFT overhead jumps to 32.0 ms and p99 to 180.9 ms. This is where it degrades.
- At 1,000 streams the gateway is saturated: median overhead 126.9 ms, p99
  435.1 ms, throughput 251.4 vs 259.5 req/s direct (3.09% lower).
- The limit is CPU in one Python process. The work per SSE event (read, parse
  JSON, re-encode, write) is the cost; at 750 streams (40,944 tokens/s) it is at 97% of a core.
  Neither the mock (at most 112.9% across 4 processes) nor the load generator
  (at most 185.1% across 4 processes) was saturated, so the direct runs were not
  limited by the test harness.
- Memory grew with open streams, from 79 MB at 100 streams to 183 MB at 1,000 (peak RSS).

**Profiling note.** An early profile (cProfile, 100 streams) showed most Python
time in reading the upstream line by line. We changed the reader to take all
buffered bytes at once and write all events from one read in one write. That
change is in the measured version.

## B. Resilience

**Question.** With 10% of upstream requests failing, how much does fallback
help, what does it cost in latency, and does idempotency stop double billing?

**Setup.**
- Two mock providers: mock-a (OpenAI format) and mock-b (Anthropic format),
  same timing profile, 2 workers each. Both fail 10% of requests before any
  byte: 429, 500 or a 60 s hang, 1:1:1.
- Gateway: TTFT timeout 2 s, up to 3 attempts (A, B, A), full-jitter backoff
  (base 50 ms, cap 1 s), retry budget (0.2 per request, floor 10/s, max 100).
  Exact cache off, so every request goes upstream.
- 100 concurrent streams, closed loop, 90 s per scenario.
- Scenarios:
  1. baseline: 0% faults, fallback on.
  2. 10% faults, fallback off (one attempt).
  3. 10% faults, fallback on.
  4. 10% faults, fallback on, and clients hang up mid-stream on 5% of
     requests (after 1 to 40 tokens) and retry up to 2 times. Idempotency off.
  5. Same as 4 with idempotency on (clients send `Idempotency-Key`).
- "Success" is per logical request: any attempt by the client completed the
  stream. Billing is counted at the mock, from its ledger, grouped by the
  client's request id. "Billed twice" means the provider billed more than one
  response for the same logical request.

Raw: `results/B/main/<scenario>.jsonl` (client), `<scenario>.ledger/` (provider),
`summary.json`.

**Results.**

| Scenario | Logical requests | Success | Observed upstream fault rate | TTFT p50 / p95 / p99 (ms) | Logical requests billed more than once | Extra billed upstream calls |
|---|---|---|---|---|---|---|
| baseline_0pct_fallback_on | 2407 | 100.00% | 0.0% | 501.9 / 896.7 / 1135.2 | 0 | 0 |
| err10_fallback_off | 2615 | 89.06% | 10.9% | 503.0 / 894.6 / 1135.5 | 0 | 0 |
| err10_fallback_on | 2351 | 99.91% | 10.3% | 519.5 / 1166.8 / 2607.6 | 0 | 0 |
| err10_drop5_retry_idem_off | 2337 | 100.00% | 9.1% | 513.8 / 1047.7 / 2659.2 | 125 | 134 |
| err10_drop5_retry_idem_on | 2356 | 100.00% | 10.7% | 508.6 / 1067.8 / 2699.0 | 0 | 0 |

TTFT by number of attempts (scenario 3):

| Attempts | Requests | TTFT p50 / p95 / p99 (ms) |
|---|---|---|
| 1 | 2105 | 504.2 / 896.4 / 1143.3 |
| 2 | 224 | 885.0 / 2689.6 / 2850.9 |
| 3 | 20 | 1697.8 / 3145.3 / 4453.8 |

**Reading.**
- Fallback lifted success from 89.06% to 99.91%. The 2 failures in scenario 3
  failed all 3 attempts; with independent 10% faults one expects about 0.1%.
- Added latency: median TTFT +17.5 ms over baseline, p95 +270.1 ms, p99
  +1,472.4 ms. Requests that needed a second attempt had median TTFT 885 ms;
  a hang costs the full 2 s timeout first.
- The retry budget never ran out (0 denials in all scenarios).
- Without idempotency, 125 logical requests (5.34% of 2,337) were billed more
  than once: 134 extra billed calls, 2,004 extra input tokens and 2,719 extra
  output tokens at the mock. Each is a stream the client dropped (billed for
  the tokens sent) followed by a retry that was billed in full.
- With idempotency, 0 duplicates. 137 retries were served by replaying the
  stream the gateway had kept running after the client left.

**A discarded first run.** The first run of scenario 3 showed fallback not
helping at all (90.2% success). Cause: the gateway forwards `x-mock-seed` to
the mock, and the mock drew faults from the seeded RNG, so a retry hit the
same fault on every attempt and every provider. We changed the mock to draw
faults from an unseeded RNG and reran all five scenarios. A second attempt was
stopped because worker processes left over from the killed run were still
sending traffic; the runner now refuses to start if a port is busy and the
load generator stops when its parent dies. The numbers above are from the
third, clean run. The bug is a useful reminder: correlated failures (the same
request failing everywhere) defeat fallback.

## C. Caching

**Questions.** On a real public query log, how often do exact and semantic
caches hit? How often is a semantic hit wrong? What does that do to cost?

**Data.**

| | Replay log | Labelled pairs |
|---|---|---|
| Source | WildChat-1M (allenai/WildChat-1M), file `data/train-00000-of-00014.parquet` | GLUE QQP validation split (nyu-mll/glue, `qqp/validation-00000-of-00001.parquet`) |
| Version | Hugging Face revision `f12f35c1a0a6084770f68fa40a6167d36b1984e1` | revision `bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c` |
| SHA-256 of file | `26f20268b34238aa38fe898eed618232c1f6be52371ea398e1bbd983f15c1882` | `efd86a539c412d74874ee451573d7bd142f56c47fe36de033b9f367d8bb0fa71` |
| Licence | ODC-BY 1.0 (dataset card) | Quora's original release: non-commercial use under Quora's terms (the GLUE card defers to it) |
| What we used | First user message of each of the 59,855 conversations in shard 0 (59,385 with a non-empty first message), in timestamp order, 2023-04-09 to 2023-05-04. 49.7% English, 25.5% Chinese. 7,734 rows repeat an earlier prompt exactly. | 5,000 pairs sampled with `random.Random(20261224)`, split into 2,500 for choosing a threshold (tune) and 2,500 for reporting (test). 36.6% and 36.7% are duplicates. |
| Sensitivity sample | 10,000 rows sampled from the 59,385 with seed 20261224, replayed in timestamp order | |

`data/` is not committed. `python -m bench.study c-prepare` rebuilds it and
writes `results/C/data_manifest.json`.

**Setup.**
- Replay through the gateway, non-streaming, model `cheap`, 4 requests in
  flight, in log order. Mock with near-zero latency. Cache TTL and size set
  high enough that nothing expired.
- Semantic cache: fastembed 0.10.0 with `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
  (fastembed downloads a quantised ONNX build, `Qdrant/paraphrase-multilingual-MiniLM-L12-v2-onnx-Q`).
  384 dimensions, cosine similarity, brute-force search. A prompt is embedded
  only if it is at most 1,000 characters and shorter than the model's
  128-token input limit. Lookup runs only after an exact miss. Only upstream
  responses are stored; a semantic hit is not written back under its own key.
- Threshold: chosen on the QQP tune split only. The rule we set first was
  "lowest threshold whose false-hit share of hits is at most 5%". No threshold
  met it (sweep in steps of 0.01; the lowest share on tune was 10.9%, at 0.99). We then used "lowest threshold
  whose false-hit rate on non-duplicates is at most 1%", which gave 0.98. We
  also ran 0.95 to show the trade-off.
- Cost model: token counts from tiktoken `o200k_base` on the logged prompt and
  the logged first response (not Claude's tokenizer). Prices from
  platform.claude.com/docs/en/about-claude/pricing, read 2026-12-24: Claude
  Haiku 5.5 $0.10 input / $0.50 output per million tokens (prompts up to
  100,000 tokens), Claude Sonnet 5.5 $2 / $10. A hit costs zero; embedding
  compute is not priced. Each request's counterfactual cost uses its own logged
  prompt and response.

**Semantic false hits on labelled pairs (QQP test split).**

| Embedder | Threshold | Hits | False hits | False-hit share of hits | False-hit rate on non-duplicates | Recall on duplicates |
|---|---|---|---|---|---|---|
| multilingual MiniLM | 0.90 | 587 | 143 | 24.3% | 9.04% | 48.3% |
| multilingual MiniLM | 0.95 | 282 | 48 | 17.0% | 3.03% | 25.4% |
| multilingual MiniLM | 0.98 | 90 | 7 | 7.7% | 0.44% | 9.0% |
| hashing fallback | 0.90 | 104 | 61 | 58.6% | 3.85% | 4.6% |
| hashing fallback | 0.95 | 14 | 6 | 42.8% | 0.37% | 0.8% |

Full sweep 0.70 to 1.00: `results/C/qqp_false_hits.json`. QQP non-duplicates
are often near-paraphrases with one changed detail, so this is a hard test.
The "share of hits" depends on how many duplicates are in the traffic (36.7% here);
the "rate on non-duplicates" does not.

**Replay hit rates.**

| Run | Requests | Exact hit rate | Semantic hit rate | Total hit rate |
|---|---|---|---|---|
| exact only | 59,385 | 12.10% | n/a | 12.10% |
| exact + semantic, 0.98 | 59,385 | 8.40% | 7.64% | 16.04% |
| exact + semantic, 0.95 | 59,385 | 7.85% | 10.58% | 18.43% |
| exact only, 10k sample | 10,000 | 5.56% | n/a | 5.56% |
| exact + semantic 0.98, 10k sample | 10,000 | 3.96% | 3.84% | 7.80% |

The exact rate drops when the semantic cache is on because a prompt first
served by a semantic hit is never stored under its own exact key, so its later
exact repeats show up as semantic hits. Compare total hit rates: the semantic
cache at 0.98 adds 3.945 percentage points over exact-only (16.048% vs 12.102%).

**What the semantic cache matched** (`results/C/main/semantic_hit_audit.json`).
Each hit records a hash of the stored prompt it matched, so hits can be
checked offline.

| Run | Semantic hits | Matched an identical prompt | Near duplicate | Near duplicates in a different script | Median length of near-duplicate prompts (chars) |
|---|---|---|---|---|---|
| full, 0.98 | 4,540 | 393 | 4,147 | 770 | 16 |
| full, 0.95 | 6,286 | 359 | 5,927 | 917 | 40 |
| 10k sample, 0.98 | 384 | 55 | 329 | 45 | 6 |

"Different script" compares the dominant Unicode script of the two prompts
(Latin, CJK, Cyrillic and so on). Example: "你好" (Chinese) matched "merhaba"
(Turkish). The multilingual model puts translations close together, so the
cached answer comes back in the wrong language. This count is a lower bound on
language mismatches, since two Latin-script languages are not told apart.
Near-duplicate prompts are short: median 16 characters at 0.98 (for example
"hi" matched "Hi"). A random sample of 50
near-duplicate pairs per run, skipping conversations WildChat flags as toxic
or redacted, is written to `data/review/*.pairs_for_review.jsonl` (not
committed, since it is raw user text) with an empty `label` field. **These have not been labelled.** We do not report a
false-hit rate for WildChat.

**Ablation: character limit only.** The first full semantic run (0.98) had
only the 1,000-character limit, no token check. Total hit rate 17.62%. Its
near-duplicate hits had a median length of 297 characters: long prompts that
share an opening and differ after the model's 128-token cut. That run is kept
in `results/C/main/ablation_char_guard/`. The token check was added because of it.

**Modelled cost per 1,000 requests (USD).**

| Run | Claude Haiku 5.5 before / after | Claude Sonnet 5.5 before / after | Saving |
|---|---|---|---|
| exact only | 0.1787 / 0.1598 | 3.5743 / 3.1961 | 10.58% |
| exact + semantic, 0.98 | 0.1787 / 0.1523 | 3.5743 / 3.0470 | 14.75% |
| exact + semantic, 0.95 | 0.1787 / 0.1477 | 3.5743 / 2.9543 | 17.34% |
| exact only, 10k sample | 0.1777 / 0.1728 | 3.5550 / 3.4564 | 2.77% |
| exact + semantic 0.98, 10k sample | 0.1777 / 0.1690 | 3.5550 / 3.3816 | 4.87% |

The saving in percent is the same for both models because both price output at
five times input. Saving is lower than hit rate because repeated prompts are
shorter and cheaper than average. The semantic rows count wrong hits as
savings; they are an upper bound.

**Reading.**
- Exact caching is safe and saved 10.58% on this log. Volume matters: the 10k
  sample of the same 25 days hit only 5.56%, because repeats are rarer when
  there is less traffic.
- 3,937 of 7,187 exact hits (54.7%) repeated a prompt first sent from the same
  hashed IP. Many may be users asking again because they wanted a different
  answer. A cache would give them the same one.
- 547 exact repeats missed. 523 of them arrived within 3 positions of the
  first copy in the log, so with 4 requests in flight the first copy had most
  likely not finished. Request coalescing (attach to the in-flight request)
  would catch these; not implemented.
- The semantic cache adds hits, but with this embedder we could not find a
  threshold with a false-hit share under 5% on labelled data, and it matches
  across languages. We would not turn it on without a language partition and
  a labelled sample of the target traffic.

## D. Rate limiting under burst

**Setup.** Tenant `burst-tenant`: 50 requests/s, burst 100. At t = 0.5 s,
1,000 non-streaming requests at once; then 200 requests/s for 10 s (open loop).
At the same time `quiet-tenant` (same limits) sends 10 requests/s. Mock with
near-zero latency. The gateway stamps each decision with its own clock
(`x-gateway-admit-ts` or `x-gateway-reject-ts`). Raw: `results/D/main/raw.json`.

**Results.**

| Phase | Sent | Admitted | Rejected (429) | Other |
|---|---|---|---|---|
| Burst: 1000 at once (0.21 s) | 1000 | 105 | 895 | 0 |
| Sustained: 200 req/s for 10.0 s | 2001 | 500 | 1501 | 0 |
| Other tenant at 10 req/s, same time | 119 | 119 | 0 | 0 |

Total admitted 605 vs theoretical maximum 610.2 (burst + rate × 10.20 s
between the first and last decision).

| Window (s) | Max admitted in any window | Bound (burst + rate × window) |
|---|---|---|
| 0.1 | 104 | 105 |
| 0.5 | 124 | 125 |
| 1.0 | 149 | 150 |
| 2.0 | 199 | 200 |
| 5.0 | 349 | 350 |

**Reading.** The limiter never admitted more than the bucket allows, in any
window, and admitted 99.13% of the theoretical maximum. The other tenant was
not affected. Every rejection carried `Retry-After: 1`, and a client that
waited that long was admitted. This is one process on one event loop, so
check-and-take is atomic by construction. It says nothing about a distributed
limiter.

## Real upstream smoke test

10 calls to Claude Haiku through the Claude Code CLI (`claude -p --model
haiku`), via the gateway, alternating OpenAI and Anthropic endpoints. One
extra direct CLI call was made first to check the CLI's stream format, so 11
real calls in total (cap was 20). Results: 10 of 10 returned 200 with correct
short answers. TTFT 3.122 to 3.546 s, total 3.212 to 3.672 s. Most of that is
CLI process start-up and its own agent context: the CLI reported 660,746 input
tokens over the 10 calls (66,075 per call on average, mostly its own system prompt
and tool definitions). The gateway's price-table estimate was $0.0044134 to
$0.0069657 per call, $0.0662966 in total, using the Haiku 5.5 list price for
all input tokens. That is not a real bill: the CLI reports prompt-cache reads and
writes, which are priced differently from plain input. Raw: `results/smoke/main/smoke.json`.

# Round 2 (2026-12-24/25): workers, repeats, open loop, coalescing

Round 1 above is kept as it ran. Round 2 adds a multi-worker mode, repeats,
an open-loop test and request coalescing. Code: commit `9a87ded` and later
(sampler and report additions only after that). Redis 8.0.3 (Homebrew,
already installed), redis-py 8.2.1. Settings changed from round 1: 6 load
generator processes and 6 mock workers (was 4 and 4), so the client and mock
have more headroom at 2,000 streams.

## Multi-worker mode

`--workers N` runs N uvicorn workers. It requires `state.backend: redis`;
memory stays the default and refuses to start with more than one worker. What
moves to Redis and what stays per worker is in
[ARCHITECTURE.md](ARCHITECTURE.md#state-and-workers).

**Tests** (`tests/test_shared_state.py`, a throwaway `redis-server` per test
session, two gateway instances sharing only Redis):
rate limit shared across workers; a 40-request burst split over two workers
admits exactly the bucket size (10); an idempotent retry on the other worker
is replayed and billed once; three joins on the other worker while the first
call is still waiting for its first token share one upstream call; a key
reused with another body gets 422 across workers; a clean failure can be
retried on the other worker; the exact cache is shared; and the same request
sequence gives the same status codes on memory and Redis backends.

**Rate limiting across real worker processes** (Study D rerun with 4 workers
and Redis, `results/D/workers4/`): 611 admitted vs a theoretical maximum of
615.3; at most 150 admitted in any 1 s window (bound 150) and at most 350 in
any 5 s window (bound 350); the other tenant had 0 of 119 rejected; 0 errors.
The first attempt of this run returned 380 HTTP 500s in the burst phase:
redis-py's default connection pool raised "Too many connections". We switched
to a blocking pool, made a store error return 503 instead of 500, and reran.
The failed run was not kept.

## A2. Workers sweep and repeats (AC power)

**Setup.** Same mock profile, method and pairing as study A (60 s runs, first 15 s
dropped, same seeds in direct and gateway runs of the same round). Changes: 6 load
generator processes, 6 mock workers, a fresh Redis per gateway run (no
persistence). Modes: `mem1` is the default single process with in-memory state;
`redisN` is N workers with Redis state. Round 1 ran the sweep and the repeat set;
rounds 2 and 3 ran the repeat set only. Order inside a round: by stream count, the
direct run first. Raw: `results/A2/main/` (`report.json` holds every number below).
Before every run we sampled other processes for 1 s (`contention_before`); during
runs we estimate CPU used by everything outside the measured processes
(`other_cpu_during_mean`): 89 to 265% of one core across the 31 runs.

**Sweep (round 1).** Overhead is gateway minus direct per seed; "Errors" counts
failed client requests in the window.

| Streams | Gateway | Req/s (direct) | TTFT overhead p50 / p95 / p99 (ms) | Gateway CPU mean (%) | Redis CPU mean (%) | Load gen CPU mean (%) | System CPU mean (%) | Errors |
|---|---|---|---|---|---|---|---|---|
| 500 | mem1 | 129.6 (129.7) | 1.1 / 11.4 / 44.4 | 68.6 | - | 100.6 | 38.7 | 0 |
| 500 | redis1 | 129.5 (129.7) | 2.0 / 33.0 / 96.0 | 74.4 | 0.9 | 105.4 | 36.4 | 0 |
| 500 | redis2 | 129.6 (129.7) | 1.2 / 2.8 / 6.4 | 81.9 | 1.1 | 102.3 | 37.9 | 0 |
| 500 | redis4 | 130.4 (129.7) | 1.1 / 2.4 / 3.1 | 100.3 | 1.2 | 106.4 | 51.6 | 0 |
| 750 | mem1 | 192.1 (193.1) | 23.4 / 114.7 / 161.2 | 97.4 | - | 157.2 | 53.9 | 0 |
| 1000 | redis1 | 246.3 (259.4) | 159.9 / 331.5 / 453.7 | 99.3 | 1.4 | 105.2 | 47.3 | 0 |
| 1000 | redis2 | 259.2 (259.4) | 2.3 / 11.5 / 43.9 | 158.9 | 2.3 | 220.4 | 68.3 | 0 |
| 1000 | redis4 | 259.2 (259.4) | 1.8 / 4.0 / 9.3 | 208.1 | 2.6 | 229.2 | 66.2 | 0 |
| 2000 | redis1 | 289.8 (516.5) | 514.7 / 3280.6 / 12042.0 | 96.6 | 1.6 | 71.7 | 34.5 | 1872 |
| 2000 | redis2 | 484.3 (516.5) | 212.3 / 406.1 / 544.9 | 192.1 | 3.7 | 199.4 | 79.1 | 1 |
| 2000 | redis4 | 507.5 (516.5) | 43.5 / 141.9 / 240.3 | 307.1 | 3.4 | 296.1 | 98.4 | 1 |

**Repeats.** Mean, then min to max over 3 rounds.

| Config | Runs | Req/s | Req/s vs direct (%) | TTFT overhead p50 (ms) | TTFT overhead p95 (ms) | TTFT overhead p99 (ms) | Gateway CPU mean (%) | System CPU mean (%) |
|---|---|---|---|---|---|---|---|---|
| mem1-c500 | 3 | 129.6 (129.6 to 129.6) | -0.03 (-0.06 to 0.00) | 1.0 (0.9 to 1.1) | 6.2 (3.4 to 11.4) | 24.7 (14.4 to 44.4) | 65.3 (63.5 to 68.6) | 36.1 (31.0 to 38.7) |
| mem1-c750 | 3 | 191.3 (191.0 to 192.1) | -0.93 (-1.18 to -0.54) | 42.3 (23.4 to 54.0) | 150.1 (114.7 to 173.2) | 180.8 (161.2 to 196.4) | 98.8 (97.4 to 99.5) | 49.0 (45.7 to 53.9) |
| redis4-c1000 | 3 | 259.3 (259.2 to 259.4) | -0.03 (-0.05 to 0.00) | 1.8 (1.8 to 1.8) | 4.1 (4.0 to 4.1) | 10.3 (9.3 to 11.7) | 209.9 (205.2 to 216.6) | 70.5 (66.2 to 73.5) |
| redis4-c2000 | 3 | 506.8 (504.4 to 508.4) | -1.87 (-2.33 to -1.55) | 46.1 (41.8 to 53.0) | 150.0 (135.9 to 172.3) | 247.3 (228.0 to 273.4) | 310.7 (305.8 to 319.2) | 98.0 (97.7 to 98.4) |
| direct-c500 | 3 | 129.7 (129.6 to 129.7) | n/a | n/a | n/a | n/a | n/a | 30.3 (24.9 to 37.3) |
| direct-c750 | 3 | 193.1 (193.1 to 193.2) | n/a | n/a | n/a | n/a | n/a | 36.9 (33.3 to 40.9) |
| direct-c1000 | 3 | 259.4 (259.3 to 259.4) | n/a | n/a | n/a | n/a | n/a | 42.2 (39.5 to 45.8) |
| direct-c2000 | 3 | 516.5 (516.4 to 516.5) | n/a | n/a | n/a | n/a | n/a | 63.6 (60.7 to 65.1) |

**Reading.**
- The load generator was not the bottleneck: the direct runs held 516.5 req/s at
  2,000 streams in all 3 rounds with TTFT matching the profile, and the load
  generator used 316.9 to 319.8% of a core on average (peak 343.9%) across 6
  processes, so no process was near a full core. We did not stop any sweep.
- **4 workers at 1,000 streams:** p99 TTFT overhead 10.3 ms (9.3 to 11.7 over 3
  runs), median 1.8 ms, throughput equal to direct within 0.05%. Gateway CPU about
  2.1 cores, Redis 2.6% of a core.
- **4 workers at 2,000 streams:** the whole machine is saturated (system CPU 97.7 to
  98.4% of all 10 cores; gateway, mock, load generator and other agents compete).
  p99 overhead 247.3 ms (228.0 to 273.4), throughput 1.87% below direct. This is a
  machine limit as much as a gateway limit; we cannot separate the two here.
- **1 worker, Redis vs memory:** at 500 streams Redis mode costs CPU (74.4% vs
  68.6% of a core in round 1) and its p99 was higher in that run (96.0 vs 44.4 ms).
  At 1,000 streams one Redis-mode worker saturates (99.3% CPU, p50 overhead
  159.9 ms); at 2,000 it falls over: 1,872 client errors (connection errors and
  503s from the rate-limit store timing out on the overloaded loop).
- **2 workers** hold 1,000 streams (p99 43.9 ms) but not 2,000 (p99 544.9 ms).
- **Single process (memory, the round-1 configuration):** 500 streams p99 24.7 ms
  mean (14.4 to 44.4); 750 streams p99 180.8 ms (161.2 to 196.4) at 98.8% of a core.
  Round 1 measured 31.3 and 180.9 ms on battery with 4 load-generator processes.

## B repeats (AC power)

Scenarios 2 and 3 of study B, 3 more runs each (`results/B/rep1` to `rep3`):

| Scenario | Runs | Success (%) | TTFT p50 (ms) | TTFT p99 (ms) | Observed fault rate (%) |
|---|---|---|---|---|---|
| err10_fallback_off | 3 | 90.50 (90.08 to 90.86) | 503.4 (501.2 to 505.8) | 1143.5 (1137.4 to 1152.0) | 9.49 (9.13 to 9.91) |
| err10_fallback_on | 3 | 99.91 (99.91 to 99.91) | 517.4 (516.1 to 518.9) | 2615.5 (2585.7 to 2630.6) | 9.31 (9.13 to 9.56) |

Fallback raised success from 90.50% to 99.91% (mean of 3 runs each). The round-1
run (89.06% and 99.91%) falls inside or close to these ranges.

## Open loop: just past saturation (AC power)

**Setup.** Poisson arrivals at a fixed offered rate for 60 s (first 15 s dropped);
a request is sent at its arrival time whether or not earlier ones finished. Cap of
6,000 requests in flight on the client (never reached). Same mock profile; a
request needs about 3.8 s on average, so 150 req/s is about 570 streams open at
once. Modes: direct, `mem1` (1 worker, memory) and `redis4` (4 workers, Redis).
The third-of-window column shows whether TTFT grows during the run (a queue
building up). Raw: `results/OPEN/main/`.

| Offered req/s | Mode | Completed req/s | Success | TTFT p50 / p99 (ms) | TTFT p50 by third of window (ms) | Peak in flight | Errors | Gateway CPU mean (%) |
|---|---|---|---|---|---|---|---|---|
| 150 | direct | 149.4 | 100.00% | 499.4 / 1133.6 | 496.0 / 500.1 / 503.1 | 695 | 0 | - |
| 150 | mem1 | 149.4 | 100.00% | 504.2 / 1136.4 | 499.1 / 507.2 / 506.5 | 696 | 0 | 81.3 |
| 150 | redis4 | 149.4 | 100.00% | 501.7 / 1135.6 | 497.4 / 502.5 / 504.9 | 697 | 0 | 98.9 |
| 200 | direct | 197.0 | 100.00% | 502.6 / 1134.0 | 499.0 / 503.3 / 504.8 | 905 | 0 | - |
| 200 | mem1 | 197.0 | 100.00% | 593.9 / 1249.6 | 581.3 / 610.7 / 586.7 | 928 | 0 | 99.2 |
| 200 | redis4 | 197.0 | 100.00% | 507.3 / 1138.2 | 503.3 / 510.6 / 507.5 | 907 | 0 | 179.7 |
| 250 | direct | 246.1 | 100.00% | 500.1 / 1130.1 | 498.9 / 502.3 / 497.7 | 1122 | 0 | - |
| 250 | mem1 | 246.1 | 100.00% | 671.1 / 1411.4 | 692.4 / 661.8 / 659.7 | 1190 | 0 | 98.1 |
| 250 | redis4 | 246.1 | 100.00% | 510.5 / 1137.9 | 503.8 / 515.7 / 511.5 | 1129 | 0 | 221.9 |
| 400 | direct | 398.8 | 100.00% | 502.5 / 1136.9 | 505.1 / 501.7 / 500.6 | 1748 | 0 | - |
| 400 | mem1 | 336.1 | 84.27% | 1000.3 / 13014.0 | 852.3 / 995.2 / 1143.4 | 2859 | conn:ClientConnectorError: 2822, http_504: 1 | 90.7 |
| 400 | redis4 | 398.8 | 100.00% | 542.3 / 1191.4 | 538.0 / 539.6 / 548.9 | 1763 | 0 | 278.7 |

**Reading.**
- Below its limit (150 req/s) one worker adds 4.8 ms at the median (504.2 vs 499.4 ms).
- At 200 and 250 req/s one worker runs at 98 to 99% of a core. It still serves
  everything, but median TTFT rises by 91.3 ms and 171.0 ms over direct; the
  third-by-third medians stay flat, so the queue is not growing without bound yet.
- At 400 req/s one worker breaks: completed rate 336.1 of 398.8 offered, 15.7%
  of requests fail (2,822 connection errors: the single process cannot accept
  connections fast enough), p99 TTFT 13.0 s, and the median rises through the run
  (852, 995, 1,143 ms), which is a growing queue.
- 4 workers take 400 req/s with no errors: median TTFT 542.3 ms vs 502.5 ms
  direct, p99 1,191.4 vs 1,136.9 ms, gateway at 2.8 cores.
- These are single runs, not repeated.



# Round 3 (2026-12-25): soak, million-scale cache replay, labelled semantic hits

Repository note: to keep the repository small, raw per-request files are committed
gzipped, and the uncompressed copies were removed from git history (commit hashes
changed on 2026-12-25; the round-1 study A commit `51102ec` is unchanged).
Two unused fields were dropped from the A, A2 and OPEN raw files
(`results/RAW_FILES_SLIMMED.json` lists the original SHA-256 of each).

Timed runs in round 3 hold the shared CPU lock (`~/Development/.cpu-bench.lock`,
see `scripts/with_cpu_lock.sh`): other agents run benchmarks on this machine too.
Round-2 runs started before 15:50 PKT did not use the lock (it did not exist yet);
their contention is logged per run as before. All round-3 runs were on AC power.

## Soak: 3 h 15 min, 1,051,296 requests, 10% upstream faults

**Setup** (`python -m bench.study soak --rate 90 --duration 11700 --calibrate 600`).
- Open loop, Poisson arrivals at 90 requests/s for 11,700 s, 6 load generator
  processes. With about 3.8 s per request that is about 340 streams open at once
  (peak 570 in flight).
- Gateway: 4 workers, Redis state (fresh `redis-server`, `noeviction`, 3 GB cap),
  idempotency on (TTL 600 s, events mirrored to Redis every 100 ms), exact cache off.
- Upstream: two mock providers (6 and 3 workers), each failing 10% of requests
  before the first byte (429, 500, 60 s hang, 1:1:1). Gateway TTFT timeout 2 s,
  fallback A, B, A.
- Clients: an `Idempotency-Key` per logical request; 5% of streams are dropped by
  the client after 1 to 40 tokens and retried (up to 2 retries).
- Held the shared CPU lock for the whole run; AC power, battery 100%.
- **Overhead method without a paired run:** the mock's time to first token is a pure
  function of the request seed, so we recompute the intended TTFT offline and
  subtract it from the measured one. Only first client attempts that needed a
  single upstream attempt count (945,643 requests), so fallback time is excluded.
  A 10-minute direct run (no gateway) at the same rate measures what this method
  reports with no gateway in the path.

**Results** (`results/SOAK/main/`; the 540 MB raw client file and the provider
ledgers are not committed: checksums in `raw_files_not_committed.txt`, a 1% sample
in `soak-4workers.sample1pct.jsonl.gz`).

| | Value |
|---|---|
| Logical requests | 1,051,296 |
| HTTP requests (with client retries) | 1,106,349 |
| Logical success | 99.98% (159 failed after all client retries) |
| Upstream faults injected | 117,427 (10.04% of upstream attempts) |
| Client drops, then retried | 54,010; 53,885 retries were served as idempotent replays |
| Billed upstream responses | 1,051,265, every one for a different logical request |
| **Logical requests billed more than once** | **0** |
| TTFT overhead p50 / p95 / p99 / p99.9 | 2.25 / 5.74 / 128.8 / 232.7 ms |
| Same method, direct (no gateway), 54,068 requests | 0.71 / 1.72 / 2.30 / 5.11 ms |
| Gateway memory (master + 4 workers, max per 10 min) | 454.0 and 438.3 MB in the first two windows, then 391.4 to 412.8 MB to the end |
| Redis used memory | 330.7 MB after 10 min, then 374.1 to 392.1 MB; 0 keys evicted |
| Gateway CPU (10-min means) | 95.7% to 131.0% of one core |
| CPU of everything outside the measured processes (10-min means) | 198.7% to 302.1% of one core |

Per-10-minute series (overhead percentiles, success, CPU, memory, Redis):
`soak-4workers.timeseries.json`.

**Reading.**
- No leak: gateway memory did not grow after the first 20 minutes, and Redis used
  memory stayed flat once the 600 s idempotency TTL reached steady state. Redis's
  RSS did grow (118.7 to 404.5 MB) while its used memory stayed flat, which looks
  like allocator fragmentation; it would need watching in a longer run.
- No drift: the p99 overhead moved between 92.9 and 157.6 ms from window to window
  with no upward trend.
- Zero duplicate billing over 1.05 million requests and 54,010 client drops.
- The p99 overhead (128.8 ms) is much higher than in the closed-loop 4-worker runs
  without idempotency or faults (10.3 ms at 1,000 streams), while the median is
  close (2.25 ms). This run differs in idempotency (a Redis claim per request and
  stream mirroring), fault handling and background load (2 to 3 cores of other
  processes). We did not isolate which one causes the tail. It should not be
  quoted as the gateway's overhead without that caveat.


## C1M. Cache replay of the full public WildChat-1M

**Data.** All 14 shards of `allenai/WildChat-1M` at revision
`f12f35c1a0a6084770f68fa40a6167d36b1984e1` (ODC-BY 1.0). The public dataset has
837,987 conversations, not a million; 831,263 have a non-empty first user message.
Rows are already in timestamp order (0 out of order). 126,868 rows (15.26%) repeat
an earlier prompt exactly; 704,395 prompts are distinct. 57.3% English, 14.2%
Chinese, 10.4% Russian. Per-shard SHA-256: `results/C1M/data_manifest.json`.

**Setup.** Non-streaming replay through one gateway worker, 4 requests in flight,
mock with near-zero latency, no TTL or size limit hit. Two runs: exact cache only,
and exact cache plus request coalescing. Cost: same method and price table as
study C (tiktoken counts of the logged prompt and first response; Claude Haiku 5.5
$0.10 / $0.50 and Sonnet 5.5 $2 / $10 per million tokens, read 2026-12-24).
Per-request cache states: `results/C1M/*.states.txt.gz`.

| Run | Requests | Exact hits | Coalesced hits | Total hit rate | Haiku 5.5 USD per 1k, before / after | Sonnet 5.5 USD per 1k, before / after | Saving |
|---|---|---|---|---|---|---|---|
| exact only | 831,263 | 109,355 | n/a | 13.15% | 0.2182 / 0.1943 | 4.3654 / 3.8872 | 10.95% |
| exact + coalescing | 831,263 | 106,338 | 20,530 | 15.26% | 0.2182 / 0.1888 | 4.3654 / 3.7774 | 13.46% |

**Reading.**
- With coalescing, the cache served every repeat in the log (126,868 hits = the
  126,868 repeated rows). Without it, 17,513 repeats (2.10% of requests) arrived
  while the first copy was still in flight and missed.
- In money: over the 831,263 requests, modelled Haiku 5.5 spend falls from
  $181.44 to $157.00 with coalescing, and Sonnet 5.5 spend from $3,628.86 to
  $3,140.09. Modelled, not billed.
- 56,534 of the 109,355 exact-only hits (51.6%) repeated a prompt first sent from
  the same hashed IP. Users re-asking may want a different answer.
- At shard scale (59,385 rows, round 1) the exact hit rate was 12.10%; over all
  831,263 rows it is 13.15%: more traffic, more repeats.

## Semantic hits labelled (≥1,000)

**Sample.** 1,000 hits drawn uniformly (seed 20261224) from the 4,147
near-duplicate semantic hits of the shard-0 replay at threshold 0.98 (the
configured threshold from study C). Identical-prompt semantic hits (393) need no
label. The 1,000 hits contain 541 distinct pairs; each pair was labelled once.

**Labeller and rubric.** Claude Haiku via the Claude Code CLI (`claude -p --model
haiku`), 20 pairs per call, 28 calls, at most 2 at a time, no rate-limit backoffs.
The rubric is in `scripts/label_semantic.py`: a cached answer is ACCEPTABLE only if
the language, task, entities, numbers, constraints and format are the same and the
prompts differ only in case, punctuation, spacing, typos or wording that does not
change the request; same-language greetings count as acceptable. Each prompt was
cut to 700 characters for the labeller (prompts that reach the semantic cache are
shorter than the embedder's 128-token limit, so this rarely cuts anything).

**Spot check.** The agent that built the study labelled 60 random distinct pairs
blind (without seeing Haiku's label), using the same rubric: 56 of 60 agree. In 3
disagreements Haiku was stricter (it rejected small wording changes the agent
accepted); in 1 the agent could not see the difference and marked it unsure. This
is not a human check. Kumail should label a sample himself before quoting it.

**Result** (`results/C/labels/semantic_false_hits.json`).

| | Value |
|---|---|
| Hits labelled | 1,000 (541 distinct pairs) |
| NOT_ACCEPTABLE | 486 |
| ACCEPTABLE | 514 |
| UNSURE or unlabelled | 0 |
| False-hit share of near-duplicate hits | 48.6% (95% Wilson interval 45.5% to 51.6%) |
| Near-duplicate share of all semantic hits | 91.3% |
| Estimated false-hit share of all semantic hits | 44.3% (41.5% to 47.2%) |

**Reading.** Almost half of the semantic cache's near-duplicate answers at 0.98
would be wrong for the new prompt by this rubric: other languages ("你好" vs
"merhaba"), filled-in templates with different parts, added or dropped
constraints. On WildChat traffic this embedder and threshold are not usable for a
semantic cache. The QQP test (7.7% false share at 0.98) understated the problem
because QQP pairs are all English questions.

## Production polish (0.2.0)

Readiness and drain endpoints, Prometheus `/metrics`, strict config validation,
graceful shutdown, Docker image and compose stack, CI workflow (not run remotely),
CHANGELOG and SECURITY files. While writing SECURITY.md we found that cache keys
did not include the tenant, so two tenants could be served each other's cached
answer; fixed in 0.2.0 with a test (`test_cache_is_not_shared_across_tenants`).
The study's cache replays used one tenant, so their numbers are unaffected.
Details in [ARCHITECTURE.md](ARCHITECTURE.md#operations-020).

## Threats to validity

- **Mock, not a model.** The upstream is a mock with assumed timing. Real
  providers chunk differently (often several tokens per event, which is
  easier for the gateway), have network jitter, and fail in correlated ways.
  Overhead in milliseconds is the robust part; absolute TTFT is not.
- **Same machine.** Client, gateway and mock shared 10 cores with each other
  and with other agents' builds (0.34 to 1.58 cores of other load before runs).
  Loopback networking hides real network cost.
- **Single runs.** Each configuration ran once. We did not compute confidence
  intervals. The paired design (same seeds) removes most of the mock's
  randomness from the overhead numbers, but run-to-run noise from the shared
  machine is not measured.
- **Closed loop.** Clients wait for one response before sending the next, so
  when the gateway slows down, offered load drops too. An open-loop test
  (fixed arrival rate) would show worse tails past saturation.
- **Billing model.** "Billed twice" assumes providers bill partial streams for
  the tokens sent and do not bill pre-first-byte errors. That matches public
  docs in spirit but is an assumption.
- **Cache study.** See C.
- **Author bias.** The gateway and the benchmark were written by the same
  people (one engineer with AI help). The mock was not designed to favour the
  gateway, but no outside party checked it.
