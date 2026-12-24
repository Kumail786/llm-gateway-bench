"""Rate limits, idempotency and the exact cache must hold across workers.

Each test starts two Gateway instances (what two uvicorn workers would be) that
share only Redis, and sends requests to both."""

import asyncio

from conftest import read_ledger
from test_gateway_e2e import OA, oa_text


async def test_rate_limit_is_shared_across_workers(stack, redis_cfg):
    (c1, c2), _, _ = await stack(cfg=redis_cfg, workers=2)
    h = {"x-tenant": "tight"}  # 1 req/s, burst 2
    codes = []
    for c in (c1, c2, c1, c2):
        codes.append((await c.post("/v1/chat/completions", json=OA, headers=h)).status_code)
    assert codes[:2] == [200, 200]
    assert codes[2:] == [429, 429]


async def test_rate_limit_burst_across_workers_never_exceeds_bucket(stack, redis_cfg):
    cfg = {**redis_cfg, "tenants": {"default": {"requests_per_s": 1000, "burst": 1000},
                                    "b": {"requests_per_s": 0.001, "burst": 10}},
           "cache": {"exact_enabled": False}}
    clients, _, _ = await stack(cfg=cfg, workers=2)
    rs = await asyncio.gather(*[clients[i % 2].post("/v1/chat/completions", json=OA,
                                                    headers={"x-tenant": "b"})
                                for i in range(40)])
    assert sum(r.status_code == 200 for r in rs) == 10
    assert sum(r.status_code == 429 for r in rs) == 30


async def test_idempotent_retry_on_other_worker_is_billed_once(stack, redis_cfg):
    (c1, c2), _, ledger = await stack(cfg={**redis_cfg, "cache": {"exact_enabled": False}},
                                      workers=2)
    h = {"idempotency-key": "x1"}
    r1 = await c1.post("/v1/chat/completions", json=OA, headers=h)
    r2 = await c2.post("/v1/chat/completions", json=OA, headers=h)
    assert r1.status_code == r2.status_code == 200
    assert r2.headers["x-gateway-idempotent-replay"] == "true"
    assert oa_text(r1.content) == oa_text(r2.content)
    assert len([x for x in read_ledger(ledger) if x.get("billed")]) == 1


async def test_idempotent_join_while_in_flight_on_other_worker(stack, redis_cfg):
    (c1, c2), _, ledger = await stack(mock_a={"ttft_median_s": 0.3, "tps_mean": 50.0,
                                              "tps_min": 10.0, "out_median_tokens": 20},
                                      cfg={**redis_cfg, "cache": {"exact_enabled": False}},
                                      workers=2)
    h = {"idempotency-key": "x2"}
    t1 = asyncio.create_task(c1.post("/v1/chat/completions", json=OA, headers=h))
    await asyncio.sleep(0.1)  # the first one is still waiting for its first token
    rs = await asyncio.gather(t1, *[c2.post("/v1/chat/completions", json=OA, headers=h)
                                    for _ in range(3)])
    assert all(r.status_code == 200 for r in rs)
    assert len({oa_text(r.content) for r in rs}) == 1
    assert len(oa_text(rs[0].content).split()) == 20
    assert len([x for x in read_ledger(ledger) if x.get("billed")]) == 1


async def test_idempotency_conflict_across_workers(stack, redis_cfg):
    (c1, c2), _, _ = await stack(cfg=redis_cfg, workers=2)
    h = {"idempotency-key": "x3"}
    assert (await c1.post("/v1/chat/completions", json=OA, headers=h)).status_code == 200
    other = {**OA, "max_tokens": 7}
    assert (await c2.post("/v1/chat/completions", json=other, headers=h)).status_code == 422


async def test_failed_idempotent_request_can_be_retried_on_other_worker(stack, redis_cfg):
    bad = {"error_rate": 1.0, "error_mix": {"500": 1}}
    (c1, c2), _, _ = await stack(mock_a=bad, mock_b=bad, cfg=redis_cfg, workers=2)
    h = {"idempotency-key": "x4"}
    assert (await c1.post("/v1/chat/completions", json=OA, headers=h)).status_code == 502
    await asyncio.sleep(0.1)
    r = await c2.post("/v1/chat/completions", json=OA, headers=h)
    assert r.status_code == 502
    assert r.headers.get("x-gateway-idempotent-replay") is None  # it ran again


async def test_exact_cache_shared_across_workers(stack, redis_cfg):
    (c1, c2), _, ledger = await stack(cfg=redis_cfg, workers=2)
    r1 = await c1.post("/v1/chat/completions", json=OA)
    r2 = await c2.post("/v1/chat/completions", json=OA)
    assert r1.headers["x-gateway-cache"] == "miss"
    assert r2.headers["x-gateway-cache"] == "hit-exact"
    assert oa_text(r1.content) == oa_text(r2.content)
    assert len([x for x in read_ledger(ledger) if x.get("billed")]) == 1


async def test_single_worker_redis_mode_matches_memory_mode(stack, redis_cfg):
    """The same request sequence gives the same status codes in both backends."""
    async def run(cfg):
        c, _, _ = await stack(cfg=cfg)
        out = []
        for i in range(5):
            r = await c.post("/v1/chat/completions", json=OA,
                             headers={"x-tenant": "tight", "idempotency-key": f"k{i % 2}"})
            out.append((r.status_code, r.headers.get("x-gateway-idempotent-replay")))
        return out

    mem = await run({})
    red = await run(redis_cfg)
    assert mem == red
