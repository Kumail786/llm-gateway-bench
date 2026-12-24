import contextlib
import json
from pathlib import Path

import httpx
import pytest
from aiohttp.test_utils import TestServer

from gateway.app import create_app
from gateway.config import GatewayConfig
from mockllm.server import Profile, build_app

INSTANT = dict(ttft_median_s=0.001, ttft_sigma=0.0, tps_mean=100000.0, tps_sd=0.0,
               tps_min=1000.0, out_median_tokens=8, out_sigma=0.0, tokens_per_chunk=1)


def read_ledger(d: Path) -> list[dict]:
    out = []
    for f in sorted(Path(d).glob("*.jsonl")):
        out += [json.loads(x) for x in f.read_text().splitlines() if x]
    return out


@pytest.fixture
async def stack(tmp_path):
    """Factory: stack(mock_a={...profile}, mock_b={...}, cfg={...overrides}) -> (client, gw, ledger_dir)."""
    servers = []
    clients = []
    ledger = tmp_path / "ledger"

    async def start(mock_a=None, mock_b=None, cfg=None):
        urls = {}
        for name, prof in (("mock-a", mock_a or {}), ("mock-b", mock_b or {})):
            srv = TestServer(build_app(Profile(**{**INSTANT, **prof}), name, str(ledger)), port=0)
            await srv.start_server()
            servers.append(srv)
            urls[name] = f"http://127.0.0.1:{srv.port}"
        base = {
            "providers": {
                "mock-a": {"base_url": urls["mock-a"], "api": "openai", "ttft_timeout_s": 1.0},
                "mock-b": {"base_url": urls["mock-b"], "api": "anthropic", "ttft_timeout_s": 1.0},
            },
            "models": {
                "cheap": [{"provider": "mock-a", "model": "claude-haiku-5-5"},
                          {"provider": "mock-b", "model": "claude-haiku-5-5"}],
                "strong": [{"provider": "mock-a", "model": "claude-sonnet-5-5"},
                           {"provider": "mock-b", "model": "claude-sonnet-5-5"}],
            },
            "tenants": {"default": {"requests_per_s": 1000, "burst": 1000},
                        "tight": {"requests_per_s": 1, "burst": 2}},
            "prices": {"claude-haiku-5-5": {"input_per_mtok": 1.0, "output_per_mtok": 2.0}},
            "resilience": {"backoff_base_s": 0.001, "backoff_cap_s": 0.01},
            "telemetry": {"exporter": "memory"},
        }
        for k, v in (cfg or {}).items():
            if isinstance(v, dict) and isinstance(base.get(k), dict):
                base[k] = {**base[k], **v}
            else:
                base[k] = v
        app = create_app(GatewayConfig.model_validate(base))
        gw = app.state.gw
        await gw.startup()
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                   base_url="http://gw", timeout=30)
        clients.append((client, gw))
        return client, gw, ledger

    yield start
    for client, gw in clients:
        await client.aclose()
        await gw.shutdown()
    for s in servers:
        with contextlib.suppress(Exception):
            await s.close()
