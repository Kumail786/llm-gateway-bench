"""Operational endpoints, config validation and graceful shutdown."""

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
import yaml

from gateway.config import GatewayConfig
from test_gateway_e2e import OA

ROOT = Path(__file__).resolve().parents[1]


async def test_health_ready_and_metrics(stack):
    c, gw, _ = await stack()
    assert (await c.get("/healthz")).json() == {"status": "ok"}
    r = await c.get("/readyz")
    assert r.status_code == 200 and r.json()["status"] == "ready"
    await c.post("/v1/chat/completions", json=OA)
    m = (await c.get("/metrics")).text
    assert "llm_gateway_requests_total 1" in m
    assert 'llm_gateway_cost_usd_total{tenant="default"}' in m


async def test_readyz_checks_redis(stack, redis_cfg):
    c, gw, _ = await stack(cfg=redis_cfg)
    r = await c.get("/readyz")
    assert r.status_code == 200 and r.json()["redis"] == "ok"


async def test_drain_refuses_new_requests(stack, monkeypatch):
    c, gw, _ = await stack()
    assert (await c.post("/v1/gateway/drain")).status_code == 403
    monkeypatch.setenv("GATEWAY_ADMIN_TOKEN", "t0ken")
    r = await c.post("/v1/gateway/drain", headers={"authorization": "Bearer t0ken"})
    assert r.status_code == 200
    assert (await c.get("/readyz")).status_code == 503
    r = await c.post("/v1/chat/completions", json=OA)
    assert r.status_code == 503 and r.headers["retry-after"] == "1"


def _base(**kw):
    cfg = {"providers": {"a": {"base_url": "http://x"}},
           "models": {"cheap": [{"provider": "a", "model": "c"}],
                      "strong": [{"provider": "a", "model": "s"}]}}
    cfg.update(kw)
    return cfg


@pytest.mark.parametrize("bad", [
    {"cahce": {}},                                                   # typo: unknown key
    {"providers": {"a": {"base_url": "x"}}},                         # not a URL
    {"tenants": {"default": {"requests_per_s": 0}}},                 # zero rate
    {"models": {"cheap": [], "strong": [{"provider": "a", "model": "s"}]}},  # no routes
    {"auth": {"required": True}},                                    # auth without keys
    {"tenants": {"default": {}, "x": {"api_keys": ["k"]}, "y": {"api_keys": ["k"]}}},
    {"prices": {"m": {"input_per_mtok": -1, "output_per_mtok": 1}}},
])
def test_config_validation_rejects(bad):
    with pytest.raises(ValueError):
        GatewayConfig.model_validate(_base(**bad))


def test_repo_configs_are_valid():
    for f in (ROOT / "configs").glob("*.yaml"):
        data = yaml.safe_load(f.read_text())
        if "providers" in data:
            GatewayConfig.model_validate(data)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait(port: int, path: str = "/healthz") -> None:
    for _ in range(100):
        try:
            if httpx.get(f"http://127.0.0.1:{port}{path}", timeout=0.5).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    raise RuntimeError("server did not start")


def test_sigterm_lets_open_streams_finish(tmp_path):
    """Real processes: a slow stream is in flight when the gateway gets SIGTERM; the
    stream still completes, and the process then exits."""
    mport, gport = _free_port(), _free_port()
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    mock = subprocess.Popen([sys.executable, "-m", "mockllm.server", "--port", str(mport),
                             "--profile", str(ROOT / "configs/mock-instant.yaml")], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cfg = yaml.safe_load((ROOT / "configs/gateway.yaml").read_text())
    for p in ("mock-a", "mock-b"):
        cfg["providers"][p]["base_url"] = f"http://127.0.0.1:{mport}"
    cfg["forward_headers"] = ["x-mock-tokens", "x-mock-tps"]  # make the mock stream slowly
    cfg["cache"]["exact_enabled"] = False
    cfgf = tmp_path / "g.yaml"
    cfgf.write_text(yaml.safe_dump(cfg))
    gw = subprocess.Popen([sys.executable, "-m", "gateway", "--config", str(cfgf), "--port",
                           str(gport), "--graceful-timeout", "20"], env=env,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        _wait(mport)
        _wait(gport)
        body = {**OA, "max_tokens": 1000}
        chunks = []
        with httpx.stream("POST", f"http://127.0.0.1:{gport}/v1/chat/completions", json=body,
                          headers={"x-mock-tokens": "60", "x-mock-tps": "20"}, timeout=30) as r:
            for i, line in enumerate(r.iter_lines()):
                if i == 2:
                    gw.send_signal(signal.SIGTERM)
                if line:
                    chunks.append(line)
        assert chunks[-1] == "data: [DONE]"
        usage = [json.loads(c[6:]) for c in chunks if '"usage"' in c]
        assert usage and usage[-1]["usage"]["completion_tokens"] == 60  # whole answer arrived
        # uvicorn finishes open streams, then re-raises the signal: exit code -15.
        assert gw.wait(timeout=25) in (0, -signal.SIGTERM)
    finally:
        for p in (gw, mock):
            if p.poll() is None:
                p.kill()
