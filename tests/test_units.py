import random

import numpy as np
import orjson
import pytest

from gateway.cache import (
    CacheEntry,
    ExactCache,
    HashingEmbedder,
    SemanticCache,
    exact_key,
    semantic_partition,
)
from gateway.config import GatewayConfig, Route, TenantConfig
from gateway.formats import (
    AnthropicEncoder,
    AnthropicStreamParser,
    BadRequest,
    Delta,
    Finish,
    OpenAIEncoder,
    OpenAIStreamParser,
    Usage,
    parse_anthropic_request,
    parse_openai_request,
)
from gateway.ratelimit import TenantLimiter, TokenBucket
from gateway.resilience import RetryBudget, backoff_delay
from gateway.routing import UnknownModel, decide


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


# ---------------------------------------------------------------- formats


def test_parse_openai_request_moves_system_out():
    r = parse_openai_request({
        "model": "cheap", "stream": True, "max_tokens": 50,
        "messages": [{"role": "system", "content": "be brief"},
                     {"role": "user", "content": [{"type": "text", "text": "hi"}]}],
    })
    assert r.system == "be brief"
    assert r.messages == [{"role": "user", "content": "hi"}]
    assert r.stream and r.max_tokens == 50


def test_parse_anthropic_requires_max_tokens():
    with pytest.raises(BadRequest):
        parse_anthropic_request({"model": "x", "messages": [{"role": "user", "content": "a"}]})


def _sse_lines(blob: bytes):
    return [ln for ln in blob.split(b"\n") if ln]


@pytest.mark.parametrize("enc_cls,parser_cls", [(OpenAIEncoder, OpenAIStreamParser),
                                                (AnthropicEncoder, AnthropicStreamParser)])
def test_encoder_parser_round_trip(enc_cls, parser_cls):
    enc = enc_cls("m", True)
    blob = enc.start() + enc.delta('he said "hi"\n') + enc.delta(" ünï") + \
        enc.finish(Finish("length", Usage(7, 2)))
    p = parser_cls()
    events = []
    for ln in _sse_lines(blob):
        events.extend(p.feed(ln))
    texts = [e.text for e in events if isinstance(e, Delta)]
    assert texts == ['he said "hi"\n', " ünï"]
    fin = events[-1]
    assert isinstance(fin, Finish) and fin.reason == "length"
    assert fin.usage.output_tokens == 2
    # Every data line is valid JSON.
    for ln in _sse_lines(blob):
        if ln.startswith(b"data:") and ln != b"data: [DONE]":
            orjson.loads(ln[5:])


# --------------------------------------------------------------- rate limit


def test_token_bucket_burst_then_refill():
    clk = FakeClock()
    b = TokenBucket(rate=10, burst=5, clock=clk)
    assert all(b.try_take()[0] for _ in range(5))
    ok, wait = b.try_take()
    assert not ok and wait == pytest.approx(0.1)
    clk.t += 0.1
    assert b.try_take()[0]
    assert not b.try_take()[0]
    clk.t += 100
    assert b.remaining == 5  # capped at burst


def test_token_bucket_never_admits_more_than_burst_plus_rate_t():
    clk = FakeClock()
    b = TokenBucket(rate=50, burst=100, clock=clk)
    admitted = 0
    for _ in range(10_000):  # 10 s of attempts every 1 ms
        clk.t += 0.001
        admitted += b.try_take()[0]
    assert admitted <= 100 + 50 * 10 + 1
    assert admitted >= 100 + 50 * 10 - 1


def test_tenant_limiter_token_bucket():
    clk = FakeClock()
    lim = TenantLimiter(rps=100, burst=100, input_tpm=600, clock=clk)  # 10 tokens/s, cap 600
    assert lim.check(500)[0]
    ok, wait, which = lim.check(200)
    assert not ok and which == "input_tokens" and wait == pytest.approx(10.0)
    ok, wait, which = lim.check(10_000)
    assert not ok and wait == float("inf")


# ----------------------------------------------------------------- routing


def _cfg(**kw):
    base = {
        "providers": {"a": {"base_url": "http://x"}},
        "models": {"cheap": [{"provider": "a", "model": "c"}],
                   "strong": [{"provider": "a", "model": "s"}]},
        "routing": {"strong_if_prompt_tokens_over": 10, "strong_keywords": ["prove"]},
    }
    base.update(kw)
    return GatewayConfig.model_validate(base)


def _req(text, model="auto", tools=None):
    return parse_openai_request({"model": model, "tools": tools,
                                 "messages": [{"role": "user", "content": text}]})


def test_auto_routing_rules():
    cfg, t = _cfg(), TenantConfig()
    assert decide(cfg, t, _req("hi")).logical_model == "cheap"
    assert decide(cfg, t, _req("x" * 100)).reason == "auto_long_prompt"
    assert decide(cfg, t, _req("please prove it")).reason == "auto_keyword"
    assert decide(cfg, t, _req("hi", tools=[{"type": "function"}])).reason == "auto_tools"
    assert decide(cfg, t, _req("hi", model="strong")).logical_model == "strong"


def test_tenant_overrides():
    cfg = _cfg()
    t = TenantConfig(model_override="strong", route_override=[Route(provider="a", model="z")])
    d = decide(cfg, t, _req("hi"))
    assert d.logical_model == "strong" and d.routes[0].model == "z"
    with pytest.raises(UnknownModel):
        decide(cfg, TenantConfig(), _req("hi", model="nope"))


def test_config_rejects_unknown_provider():
    with pytest.raises(ValueError):
        _cfg(models={"cheap": [{"provider": "zzz", "model": "c"}],
                     "strong": [{"provider": "a", "model": "s"}]})


# -------------------------------------------------------------- resilience


def test_backoff_is_bounded_full_jitter():
    rng = random.Random(0)
    for n in range(10):
        d = backoff_delay(n, 0.05, 1.0, rng)
        assert 0 <= d <= min(1.0, 0.05 * 2 ** n)


def test_retry_budget_limits_retries():
    b = RetryBudget(ratio=0.1, floor_per_s=0.0, max_tokens=2)
    assert b.try_spend() and b.try_spend()
    assert not b.try_spend()
    for _ in range(10):
        b.on_request()
    assert b.try_spend()
    assert not b.try_spend()


# ------------------------------------------------------------------- cache


def _entry(text="x"):
    return CacheEntry(text, "stop", 1, 1, "m", "m", 1e12)


def test_exact_key_depends_on_everything_that_matters():
    a = _req("hello", model="cheap")
    b = _req("hello", model="cheap")
    assert exact_key("cheap", a) == exact_key("cheap", b)
    b.max_tokens = 5
    assert exact_key("cheap", a) != exact_key("cheap", b)
    assert exact_key("cheap", a) != exact_key("strong", a)


def test_exact_cache_lru_and_ttl():
    c = ExactCache(ttl_s=3600, max_entries=2)
    c.put("a", _entry())
    c.put("b", _entry())
    c.get("a")
    c.put("c", _entry())
    assert c.get("b") is None and c.get("a") is not None
    old = CacheEntry("x", "stop", 1, 1, "m", "m", 0.0)
    c.put("d", old)
    assert c.get("d") is None


def test_semantic_cache_threshold_and_partition():
    emb = HashingEmbedder()
    sc = SemanticCache(emb, threshold=0.8, ttl_s=3600, max_entries=100)
    p1 = semantic_partition("cheap", _req("how do I reverse a list in python"))
    sc.put(p1, sc.embed("how do I reverse a list in python"), "q", _entry("A"))
    hit = sc.lookup(p1, sc.embed("how do I reverse a list in python?"))
    assert hit is not None and hit.entry.text == "A" and hit.similarity > 0.9
    assert sc.lookup(p1, sc.embed("best pizza in naples")) is None
    p2 = semantic_partition("strong", _req("how do I reverse a list in python"))
    assert sc.lookup(p2, sc.embed("how do I reverse a list in python?")) is None


def test_hashing_embedder_is_normalised():
    v = HashingEmbedder().embed(["abc def", ""])
    assert np.isclose(np.linalg.norm(v[0]), 1.0)
    assert np.linalg.norm(v[1]) == 0.0


def test_semantic_cache_skips_prompts_the_embedder_would_truncate():
    class Short(HashingEmbedder):
        def fits(self, text):
            return len(text) < 20

    sc = SemanticCache(Short(), threshold=0.5, ttl_s=3600, max_entries=10)
    assert sc.embed_if_fits("short prompt") is not None
    assert sc.embed_if_fits("a much longer prompt that would be cut") is None
