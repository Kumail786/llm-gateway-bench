import asyncio

import orjson

from conftest import read_ledger

OA = {"model": "cheap", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 50,
      "stream": True, "stream_options": {"include_usage": True}}
AN = {"model": "cheap", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 50,
      "stream": True}


def oa_text(body: bytes) -> str:
    out = []
    for ln in body.split(b"\n"):
        if ln.startswith(b"data: {"):
            obj = orjson.loads(ln[6:])
            for ch in obj.get("choices") or ():
                out.append((ch.get("delta") or {}).get("content") or "")
    return "".join(out)


def an_text(body: bytes) -> str:
    out = []
    for ln in body.split(b"\n"):
        if ln.startswith(b"data: {"):
            obj = orjson.loads(ln[6:])
            if obj.get("type") == "content_block_delta":
                out.append(obj["delta"]["text"])
    return "".join(out)


async def test_openai_stream_through_openai_upstream(stack):
    c, gw, ledger = await stack()
    r = await c.post("/v1/chat/completions", json=OA)
    assert r.status_code == 200
    assert r.headers["x-gateway-provider"] == "mock-a"
    assert len(oa_text(r.content).split()) == 8
    assert b'"usage"' in r.content and r.content.endswith(b"data: [DONE]\n\n")
    assert b"x-gateway-cost-usd=" in r.content


async def test_anthropic_client_served_by_anthropic_upstream_after_fallback(stack):
    c, gw, ledger = await stack(mock_a={"error_rate": 1.0, "error_mix": {"500": 1}})
    r = await c.post("/v1/messages", json=AN)
    assert r.status_code == 200
    assert r.headers["x-gateway-provider"] == "mock-b"
    assert r.headers["x-gateway-attempts"] == "2"
    assert len(an_text(r.content).split()) == 8
    assert b"message_stop" in r.content




async def test_fallback_on_timeout_short_ttft(stack):
    c, gw, _ = await stack(mock_a={"error_rate": 1.0, "error_mix": {"timeout": 1}, "hang_s": 5})
    gw.providers["mock-a"].cfg.ttft_timeout_s = 0.2
    r = await c.post("/v1/chat/completions", json=OA)
    assert r.status_code == 200 and r.headers["x-gateway-provider"] == "mock-b"
    assert gw.stats.upstream_failures == 1


async def test_fallback_off_returns_error(stack):
    c, gw, _ = await stack(mock_a={"error_rate": 1.0, "error_mix": {"429": 1}},
                           cfg={"resilience": {"fallback_enabled": False}})
    r = await c.post("/v1/chat/completions", json=OA)
    assert r.status_code == 429
    assert "retry-after" in r.headers


async def test_all_providers_down_gives_502(stack):
    bad = {"error_rate": 1.0, "error_mix": {"500": 1}}
    c, gw, _ = await stack(mock_a=bad, mock_b=bad)
    r = await c.post("/v1/chat/completions", json=OA)
    assert r.status_code == 502
    assert r.headers["x-gateway-attempts"] == "3"


async def test_retry_budget_exhaustion_fails_fast(stack):
    bad = {"error_rate": 1.0, "error_mix": {"500": 1}}
    c, gw, _ = await stack(mock_a=bad, mock_b=bad,
                           cfg={"resilience": {"retry_budget_max": 1, "retry_budget_ratio": 0.0,
                                               "retry_budget_floor_per_s": 0.0}})
    r1 = await c.post("/v1/chat/completions", json=OA)
    r2 = await c.post("/v1/chat/completions", json=OA)
    assert r1.headers["x-gateway-attempts"] == "2"  # one retry allowed by the budget
    assert r2.headers["x-gateway-attempts"] == "1"  # budget empty: no retry
    assert gw.budget.denied >= 1


async def test_rate_limit_rejects_with_retry_after(stack):
    c, gw, _ = await stack()
    codes = [(await c.post("/v1/chat/completions", json=OA, headers={"x-tenant": "tight"}))
             for _ in range(4)]
    assert [r.status_code for r in codes[:2]] == [200, 200]
    assert codes[2].status_code == 429
    assert int(codes[2].headers["retry-after"]) >= 1
    # Another tenant is not affected.
    r = await c.post("/v1/chat/completions", json=OA)
    assert r.status_code == 200


async def test_exact_cache_hit_costs_nothing(stack):
    c, gw, ledger = await stack()
    r1 = await c.post("/v1/chat/completions", json=OA)
    r2 = await c.post("/v1/chat/completions", json=OA)
    assert r1.headers["x-gateway-cache"] == "miss"
    assert r2.headers["x-gateway-cache"] == "hit-exact"
    assert oa_text(r1.content) == oa_text(r2.content)
    assert b"x-gateway-cost-usd=0.00000000" in r2.content
    assert len([x for x in read_ledger(ledger) if x.get("billed")]) == 1
    u = gw.ledger.snapshot()["default"]
    assert u["cache_hits"] == 1 and u["upstream_calls_billed"] == 1 and u["saved_usd"] > 0


async def test_semantic_cache_with_hashing_embedder(stack):
    c, gw, _ = await stack(cfg={"cache": {"semantic_enabled": True, "embedder": "hashing",
                                          "semantic_threshold": 0.8}})
    body = {**OA, "messages": [{"role": "user", "content": "how do I reverse a list in python"}]}
    near = {**OA, "messages": [{"role": "user", "content": "How do I reverse a list in Python?"}]}
    far = {**OA, "messages": [{"role": "user", "content": "what is the capital of peru"}]}
    assert (await c.post("/v1/chat/completions", json=body)).headers["x-gateway-cache"] == "miss"
    r = await c.post("/v1/chat/completions", json=near)
    assert r.headers["x-gateway-cache"] == "hit-semantic"
    assert float(r.headers["x-gateway-cache-similarity"]) >= 0.8
    assert (await c.post("/v1/chat/completions", json=far)).headers["x-gateway-cache"] == "miss"


async def test_idempotent_retry_is_billed_once(stack):
    c, gw, ledger = await stack(cfg={"cache": {"exact_enabled": False}})
    h = {"idempotency-key": "k1", "x-client-request-id": "L1"}
    r1 = await c.post("/v1/chat/completions", json=OA, headers=h)
    r2 = await c.post("/v1/chat/completions", json=OA, headers=h)
    assert r1.status_code == r2.status_code == 200
    assert r2.headers["x-gateway-idempotent-replay"] == "true"
    assert oa_text(r1.content) == oa_text(r2.content)
    billed = [x for x in read_ledger(ledger) if x.get("billed")]
    assert len(billed) == 1


async def test_idempotency_concurrent_same_key_one_upstream_call(stack):
    c, gw, ledger = await stack(mock_a={"ttft_median_s": 0.2},
                                cfg={"cache": {"exact_enabled": False}})
    h = {"idempotency-key": "k2"}
    rs = await asyncio.gather(*[c.post("/v1/chat/completions", json=OA, headers=h)
                                for _ in range(5)])
    assert all(r.status_code == 200 for r in rs)
    assert len({oa_text(r.content) for r in rs}) == 1
    assert len([x for x in read_ledger(ledger) if x.get("billed")]) == 1


async def test_without_idempotency_retries_bill_twice(stack):
    c, gw, ledger = await stack(cfg={"cache": {"exact_enabled": False}})
    for _ in range(2):
        await c.post("/v1/chat/completions", json=OA)
    assert len([x for x in read_ledger(ledger) if x.get("billed")]) == 2


async def test_idempotency_key_reuse_with_other_body_is_422(stack):
    c, gw, _ = await stack()
    h = {"idempotency-key": "k3"}
    assert (await c.post("/v1/chat/completions", json=OA, headers=h)).status_code == 200
    other = {**OA, "max_tokens": 7}
    assert (await c.post("/v1/chat/completions", json=other, headers=h)).status_code == 422


async def test_failed_idempotent_request_can_be_retried(stack):
    bad = {"error_rate": 1.0, "error_mix": {"500": 1}}
    c, gw, _ = await stack(mock_a=bad, mock_b=bad)
    h = {"idempotency-key": "k4"}
    assert (await c.post("/v1/chat/completions", json=OA, headers=h)).status_code == 502
    assert gw.state.idem.get("default", "k4") is None


async def test_non_streaming_both_apis(stack):
    c, gw, _ = await stack()
    r = await c.post("/v1/chat/completions", json={**OA, "stream": False})
    j = r.json()
    assert j["object"] == "chat.completion" and len(j["choices"][0]["message"]["content"]) > 0
    assert j["usage"]["completion_tokens"] == 8
    other = {**AN, "stream": False, "messages": [{"role": "user", "content": "different"}]}
    r = await c.post("/v1/messages", json=other)
    j = r.json()
    assert j["type"] == "message" and j["content"][0]["text"]
    assert float(r.headers["x-gateway-cost-usd"]) > 0


async def test_bad_requests(stack):
    c, gw, _ = await stack()
    assert (await c.post("/v1/chat/completions", content=b"{nope")).status_code == 400
    assert (await c.post("/v1/chat/completions", json={"model": "cheap"})).status_code == 400
    r = await c.post("/v1/chat/completions", json={**OA, "model": "unknown"})
    assert r.status_code == 400
    r = await c.post("/v1/messages", json={"model": "cheap", "messages": [{"role": "user",
                                                                           "content": "x"}]})
    assert r.status_code == 400 and r.json()["type"] == "error"


async def test_auth_required(stack):
    c, gw, _ = await stack(cfg={"auth": {"required": True},
                                "tenants": {"default": {}, "t1": {"api_keys": ["sk-1"]}}})
    assert (await c.post("/v1/chat/completions", json=OA)).status_code == 401
    r = await c.post("/v1/chat/completions", json=OA, headers={"authorization": "Bearer sk-1"})
    assert r.status_code == 200


async def test_genai_semconv_spans(stack):
    c, gw, _ = await stack()
    await c.post("/v1/chat/completions", json=OA)
    spans = gw.tel.memory.get_finished_spans()
    server = [s for s in spans if s.name == "chat cheap"]
    client = [s for s in spans if s.name == "chat claude-haiku-5-5"]
    assert server and client
    assert client[0].parent is not None
    assert client[0].parent.span_id == server[0].context.span_id
    assert client[0].context.trace_id == server[0].context.trace_id
    a = dict(client[0].attributes)
    assert a["gen_ai.operation.name"] == "chat"
    assert a["gen_ai.provider.name"] == "mock-a"
    assert a["gen_ai.usage.output_tokens"] == 8
    assert a["gen_ai.response.finish_reasons"] == ("stop",)
    md = gw.tel.metric_reader.get_metrics_data()
    names = {m.name for rm in md.resource_metrics for sm in rm.scope_metrics for m in sm.metrics}
    assert {"gen_ai.client.token.usage", "gen_ai.client.operation.duration",
            "gateway.time_to_first_token"} <= names


async def test_midstream_failure_is_reported_not_retried(stack):
    c, gw, ledger = await stack(mock_a={"midstream_error_rate": 1.0, "out_median_tokens": 20})
    r = await c.post("/v1/chat/completions", json=OA)
    assert r.status_code == 200  # headers were sent with the first token
    assert b'"error"' in r.content
    assert gw.stats.midstream_failures == 1
    assert r.headers["x-gateway-attempts"] == "1"


async def test_seeded_requests_get_independent_faults_per_attempt(stack):
    # Same x-mock-seed on every attempt must not mean the same fault on every attempt.
    flaky = {"error_rate": 0.5, "error_mix": {"500": 1}}
    c, gw, _ = await stack(mock_a=flaky, mock_b=flaky,
                           cfg={"cache": {"exact_enabled": False},
                                "resilience": {"max_attempts": 6}})
    oks = 0
    for i in range(20):
        r = await c.post("/v1/chat/completions", json=OA, headers={"x-mock-seed": f"s{i}"})
        oks += r.status_code == 200
    assert oks >= 18  # P(6 failures in a row) = 1/64 per request
    assert gw.stats.client_disconnects == 0


async def test_incoming_traceparent_is_continued(stack):
    c, gw, _ = await stack()
    tp = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
    await c.post("/v1/chat/completions", json=OA, headers={"traceparent": tp})
    server = [s for s in gw.tel.memory.get_finished_spans() if s.name == "chat cheap"][0]
    assert format(server.context.trace_id, "032x") == "0af7651916cd43dd8448eb211c80319c"


async def test_coalescing_shares_one_upstream_call(stack):
    c, gw, ledger = await stack(mock_a={"ttft_median_s": 0.2},
                                cfg={"cache": {"coalesce": True}})
    rs = await asyncio.gather(*[c.post("/v1/chat/completions", json=OA) for _ in range(5)])
    assert all(r.status_code == 200 for r in rs)
    states = sorted(r.headers["x-gateway-cache"] for r in rs)
    assert states == ["hit-coalesced"] * 4 + ["miss"]
    assert len({oa_text(r.content) for r in rs}) == 1
    assert len([x for x in read_ledger(ledger) if x.get("billed")]) == 1
    assert gw.stats.cache_coalesced == 4
    r = await c.post("/v1/chat/completions", json=OA)  # after it finished: plain cache hit
    assert r.headers["x-gateway-cache"] == "hit-exact"


async def test_coalesced_follower_runs_its_own_attempt_if_leader_fails(stack):
    c, gw, _ = await stack(mock_a={"error_rate": 1.0, "error_mix": {"500": 1}},
                           cfg={"cache": {"coalesce": True},
                                "resilience": {"fallback_enabled": False}})
    rs = await asyncio.gather(*[c.post("/v1/chat/completions", json=OA) for _ in range(3)])
    assert all(r.status_code == 502 for r in rs)
    assert gw.stats.cache_coalesced == 0


async def test_cache_is_not_shared_across_tenants(stack):
    c, gw, ledger = await stack(cfg={"tenants": {"default": {}, "t1": {}, "t2": {}}})
    r1 = await c.post("/v1/chat/completions", json=OA, headers={"x-tenant": "t1"})
    r2 = await c.post("/v1/chat/completions", json=OA, headers={"x-tenant": "t2"})
    r3 = await c.post("/v1/chat/completions", json=OA, headers={"x-tenant": "t1"})
    assert r1.headers["x-gateway-cache"] == "miss"
    assert r2.headers["x-gateway-cache"] == "miss"
    assert r3.headers["x-gateway-cache"] == "hit-exact"
