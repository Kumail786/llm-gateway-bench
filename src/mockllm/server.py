"""Mock LLM provider with configurable streaming behaviour and fault injection.

Speaks two wire formats:
  POST /v1/chat/completions   OpenAI Chat Completions (SSE when stream=true)
  POST /v1/messages           Anthropic Messages (SSE when stream=true)

Per request it draws, from the profile:
  - time to first token (lognormal),
  - output speed in tokens/s (normal, clipped),
  - output length in tokens (lognormal, capped by max_tokens),
  - whether to inject a fault (429, 500 or a hang before any byte).
A request can send `x-mock-seed` so the same draws happen every run, which lets
the benchmark compare direct and gateway runs request by request.

Billing ledger: every response that started streaming is written to a JSONL
file (one per worker process) with the tokens it actually sent. A stream cut
short by the client is billed for what was sent so far. Faults are logged but
not billed. This mimics how hosted providers bill and is an assumption.

Run several workers with --workers N: the parent binds the socket and forks;
children share it and accept connections.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import math
import os
import random
import signal
import socket
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

import orjson
import yaml
from aiohttp import web

WORDS = ["the", "of", "and", "to", "in", "is", "that", "for", "it", "as", "with", "was", "on", "be", "by", "this", "are", "or", "at", "from", "an", "have", "not", "but", "which", "one", "can", "all", "their", "has", "will", "more", "about", "there", "when", "what", "so", "if", "out", "up", "into", "some", "time", "than", "them", "other", "only", "new", "could", "these", "two", "may", "first", "then", "do", "any", "like", "my", "now", "over", "such", "our", "man", "even", "most", "made", "after", "also", "did", "many", "before", "must", "through", "back", "years", "where", "much", "your", "way", "well", "down", "should", "because", "each", "just", "those", "people", "how", "too", "little", "state", "good", "very", "make", "world", "still", "own", "see", "men", "work", "long", "get", "here", "between", "both", "life", "being", "under", "never", "day", "same", "another", "know", "while", "last", "might", "us", "great", "old", "year", "off", "come", "since", "against", "go", "came", "right", "used", "take", "three"]


@dataclass
class Profile:
    # Time to first token, lognormal: median and sigma of log.
    ttft_median_s: float = 0.5
    ttft_sigma: float = 0.35
    ttft_min_s: float = 0.0
    # Output speed, tokens per second, normal then clipped.
    tps_mean: float = 65.0
    tps_sd: float = 10.0
    tps_min: float = 10.0
    # Output length in tokens, lognormal: median and sigma of log.
    out_median_tokens: float = 150.0
    out_sigma: float = 0.85
    out_min_tokens: int = 1
    tokens_per_chunk: int = 1
    # Faults before the first byte.
    error_rate: float = 0.0
    error_mix: dict[str, float] = field(default_factory=lambda: {"429": 1, "500": 1, "timeout": 1})
    hang_s: float = 60.0
    retry_after_s: float = 1.0
    # Fault after some tokens: the connection is dropped mid-stream.
    midstream_error_rate: float = 0.0


@dataclass
class Draw:
    ttft: float
    tps: float
    n_tokens: int
    fault: str | None  # "429" | "500" | "timeout" | "midstream" | None
    cut_at: int


def draw(p: Profile, rng: random.Random, max_tokens: int, overrides: dict[str, str],
         fault_rng: random.Random | None = None) -> Draw:
    """Timing and length come from `rng` (seeded per request when the client sends
    x-mock-seed). Faults come from `fault_rng`, which is never seeded per request:
    otherwise a retry of the same request would hit the same fault on every
    attempt and every provider."""
    fault_rng = fault_rng or rng
    ttft = max(p.ttft_min_s, p.ttft_median_s * math.exp(rng.gauss(0.0, p.ttft_sigma)))
    tps = max(p.tps_min, rng.gauss(p.tps_mean, p.tps_sd))
    n = int(round(p.out_median_tokens * math.exp(rng.gauss(0.0, p.out_sigma))))
    n = max(p.out_min_tokens, min(max_tokens, n))
    fault = None
    u = fault_rng.random()
    if u < p.error_rate:
        kinds = list(p.error_mix)
        fault = fault_rng.choices(kinds, weights=[p.error_mix[k] for k in kinds])[0]
    elif u < p.error_rate + p.midstream_error_rate:
        fault = "midstream"
    cut_at = rng.randint(1, max(1, n - 1))
    if "x-mock-ttft-ms" in overrides:
        ttft = float(overrides["x-mock-ttft-ms"]) / 1000.0
    if "x-mock-tokens" in overrides:
        n = int(overrides["x-mock-tokens"])
    if "x-mock-tps" in overrides:
        tps = float(overrides["x-mock-tps"])
    if "x-mock-error" in overrides:
        fault = None if overrides["x-mock-error"] == "none" else overrides["x-mock-error"]
    return Draw(ttft, tps, n, fault, cut_at)


class Ledger:
    def __init__(self, directory: str | None, name: str) -> None:
        self.f = None
        if directory:
            Path(directory).mkdir(parents=True, exist_ok=True)
            self.f = open(Path(directory) / f"{name}-{os.getpid()}.jsonl", "ab", buffering=0)  # noqa: SIM115

    def write(self, rec: dict) -> None:
        if self.f:
            self.f.write(orjson.dumps(rec) + b"\n")


def _prompt_tokens(body: dict) -> int:
    chars = 0
    for m in body.get("messages") or ():
        c = m.get("content")
        if isinstance(c, str):
            chars += len(c)
        elif isinstance(c, list):
            chars += sum(len(x.get("text", "")) for x in c if isinstance(x, dict))
    s = body.get("system")
    if isinstance(s, str):
        chars += len(s)
    return max(1, chars // 4)


class MockProvider:
    def __init__(self, profile: Profile, name: str, ledger_dir: str | None) -> None:
        self.p = profile
        self.name = name
        self.ledger = Ledger(ledger_dir, name)
        self.rng = random.Random()

    def _rng(self, request: web.Request) -> random.Random:
        seed = request.headers.get("x-mock-seed")
        return random.Random(seed) if seed is not None else self.rng

    async def handle(self, request: web.Request, api: str) -> web.StreamResponse:
        body = orjson.loads(await request.read())
        rng = self._rng(request)
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 4096)
        ov = {k: v for k, v in request.headers.items() if k.lower().startswith("x-mock-")}
        ov = {k.lower(): v for k, v in ov.items()}
        d = draw(self.p, rng, max_tokens, ov, fault_rng=self.rng)
        model = body.get("model", "mock")
        in_tok = _prompt_tokens(body)
        rec = {"ts": time.time(), "provider": self.name, "pid": os.getpid(),
               "client_request_id": request.headers.get("x-client-request-id"),
               "gateway_request_id": request.headers.get("x-gateway-request-id"),
               "model": model}
        if d.fault in ("429", "500"):
            await asyncio.sleep(min(d.ttft, 0.2) * self.rng.random())  # errors come back fast
            self.ledger.write({**rec, "fault": d.fault, "billed": False})
            status = int(d.fault)
            headers = {"retry-after": str(self.p.retry_after_s)} if status == 429 else {}
            msg = {"error": {"type": "rate_limit_error" if status == 429 else "api_error",
                             "message": f"injected {d.fault}"}}
            return web.json_response(msg, status=status, headers=headers)
        if d.fault == "timeout":
            self.ledger.write({**rec, "fault": "timeout", "billed": False})
            await asyncio.sleep(self.p.hang_s)
            return web.json_response({"error": {"message": "late"}}, status=504)

        tokens = [" " + WORDS[rng.randrange(len(WORDS))] for _ in range(d.n_tokens)]
        if not body.get("stream"):
            await asyncio.sleep(d.ttft + d.n_tokens / d.tps)
            text = "".join(tokens)
            self.ledger.write({**rec, "fault": None, "billed": True, "input_tokens": in_tok,
                               "output_tokens": d.n_tokens, "completed": True})
            return web.json_response(_full(api, model, text, in_tok, d.n_tokens))

        resp = web.StreamResponse(headers={"content-type": "text/event-stream",
                                           "cache-control": "no-cache"})
        sent = 0
        completed = False
        try:
            await asyncio.sleep(d.ttft)
            await resp.prepare(request)
            enc = _Enc(api, model, in_tok)
            await resp.write(enc.start())
            t0 = time.monotonic()
            gap_scale = 1.0 / d.tps
            k = self.p.tokens_per_chunk
            i = 0
            target = t0
            while i < d.n_tokens:
                if d.fault == "midstream" and i >= d.cut_at:
                    raise _Cut()
                chunk = "".join(tokens[i:i + k])
                await resp.write(enc.delta(chunk))
                i += k
                sent = min(i, d.n_tokens)
                target += gap_scale * k * rng.uniform(0.7, 1.3)
                delay = target - time.monotonic()
                if delay > 0 and i < d.n_tokens:
                    await asyncio.sleep(delay)
            await resp.write(enc.finish(d.n_tokens))
            completed = True
            await resp.write_eof()
        except _Cut:
            self.ledger.write({**rec, "fault": "midstream", "billed": True, "input_tokens": in_tok,
                               "output_tokens": sent, "completed": False})
            if request.transport is not None:
                request.transport.close()
            return resp
        except (ConnectionResetError, ConnectionError, asyncio.CancelledError):
            pass
        finally:
            if (d.fault != "midstream" or completed) and resp.prepared:
                self.ledger.write({**rec, "fault": None, "billed": True,
                                   "input_tokens": in_tok, "output_tokens": sent,
                                   "planned_output_tokens": d.n_tokens,
                                   "completed": completed})
        return resp


class _Cut(Exception):
    pass


class _Enc:
    def __init__(self, api: str, model: str, in_tok: int) -> None:
        self.api = api
        self.model = model
        self.in_tok = in_tok
        self.id = uuid.uuid4().hex[:24]
        self.created = int(time.time())
        if api == "openai":
            self._pre = (b'data: {"id":"chatcmpl-' + self.id.encode()
                         + b'","object":"chat.completion.chunk","created":'
                         + str(self.created).encode() + b',"model":' + orjson.dumps(model)
                         + b',"choices":[{"index":0,"delta":{"content":')
            self._suf = b'},"finish_reason":null}]}\n\n'
        else:
            self._pre = (b'event: content_block_delta\ndata: {"type":"content_block_delta",'
                         b'"index":0,"delta":{"type":"text_delta","text":')
            self._suf = b"}}\n\n"

    def start(self) -> bytes:
        if self.api == "openai":
            return (b'data: {"id":"chatcmpl-' + self.id.encode()
                    + b'","object":"chat.completion.chunk","created":' + str(self.created).encode()
                    + b',"model":' + orjson.dumps(self.model)
                    + b',"choices":[{"index":0,"delta":{"role":"assistant","content":""},'
                      b'"finish_reason":null}]}\n\n')
        msg = {"type": "message_start", "message": {
            "id": "msg_" + self.id, "type": "message", "role": "assistant", "model": self.model,
            "content": [], "stop_reason": None, "usage": {"input_tokens": self.in_tok,
                                                          "output_tokens": 0}}}
        return (b"event: message_start\ndata: " + orjson.dumps(msg) + b"\n\n"
                b'event: content_block_start\ndata: {"type":"content_block_start","index":0,'
                b'"content_block":{"type":"text","text":""}}\n\n')

    def delta(self, text: str) -> bytes:
        return self._pre + orjson.dumps(text) + self._suf

    def finish(self, n_out: int) -> bytes:
        if self.api == "openai":
            fin = {"id": "chatcmpl-" + self.id, "object": "chat.completion.chunk",
                   "created": self.created, "model": self.model,
                   "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            usage = {"id": "chatcmpl-" + self.id, "object": "chat.completion.chunk",
                     "created": self.created, "model": self.model, "choices": [],
                     "usage": {"prompt_tokens": self.in_tok, "completion_tokens": n_out,
                               "total_tokens": self.in_tok + n_out}}
            return (b"data: " + orjson.dumps(fin) + b"\n\ndata: " + orjson.dumps(usage)
                    + b"\n\ndata: [DONE]\n\n")
        return (b'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
                b"event: message_delta\ndata: "
                + orjson.dumps({"type": "message_delta",
                                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                                "usage": {"output_tokens": n_out}})
                + b'\n\nevent: message_stop\ndata: {"type":"message_stop"}\n\n')


def _full(api: str, model: str, text: str, in_tok: int, out_tok: int) -> dict:
    if api == "openai":
        return {"id": "chatcmpl-" + uuid.uuid4().hex[:24], "object": "chat.completion",
                "created": int(time.time()), "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": in_tok, "completion_tokens": out_tok,
                          "total_tokens": in_tok + out_tok}}
    return {"id": "msg_" + uuid.uuid4().hex[:24], "type": "message", "role": "assistant",
            "model": model, "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn", "usage": {"input_tokens": in_tok, "output_tokens": out_tok}}


def build_app(profile: Profile, name: str, ledger_dir: str | None) -> web.Application:
    mock = MockProvider(profile, name, ledger_dir)
    app = web.Application(client_max_size=64 * 1024 * 1024)

    async def oa(r: web.Request) -> web.StreamResponse:
        return await mock.handle(r, "openai")

    async def an(r: web.Request) -> web.StreamResponse:
        return await mock.handle(r, "anthropic")

    async def health(r: web.Request) -> web.Response:
        return web.json_response({"status": "ok", "profile": asdict(profile)})

    app.router.add_post("/v1/chat/completions", oa)
    app.router.add_post("/v1/messages", an)
    app.router.add_get("/healthz", health)
    return app


def load_profile(path: str | None, overrides: dict) -> Profile:
    data = yaml.safe_load(Path(path).read_text()) if path else {}
    data = (data or {}).get("profile", data or {})
    data.update({k: v for k, v in overrides.items() if v is not None})
    return Profile(**data)


def _serve(sock: socket.socket, profile: Profile, name: str, ledger_dir: str | None) -> None:
    try:
        import uvloop

        uvloop.install()
    except ImportError:
        pass

    async def run() -> None:
        runner = web.AppRunner(build_app(profile, name, ledger_dir), access_log=None,
                               handler_cancellation=True)
        await runner.setup()
        site = web.SockSite(runner, sock)
        await site.start()
        await asyncio.Event().wait()

    asyncio.run(run())


def main() -> None:
    ap = argparse.ArgumentParser(prog="mockllm")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9001)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--profile", help="YAML file with a Profile")
    ap.add_argument("--name", default="mock")
    ap.add_argument("--ledger-dir")
    ap.add_argument("--error-rate", type=float)
    ap.add_argument("--midstream-error-rate", type=float)
    ap.add_argument("--hang-s", type=float)
    args = ap.parse_args()
    profile = load_profile(args.profile, {"error_rate": args.error_rate,
                                          "midstream_error_rate": args.midstream_error_rate,
                                          "hang_s": args.hang_s})
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((args.host, args.port))
    sock.listen(8192)
    sock.setblocking(False)
    print(f"mockllm {args.name} on {args.host}:{args.port} workers={args.workers} "
          f"profile={asdict(profile)}", file=sys.stderr, flush=True)
    if args.workers <= 1:
        _serve(sock, profile, args.name, args.ledger_dir)
        return
    children = []
    for _ in range(args.workers):
        pid = os.fork()
        if pid == 0:
            _serve(sock, profile, args.name, args.ledger_dir)
            os._exit(0)
        children.append(pid)

    def stop(*_a) -> None:
        for c in children:
            with contextlib.suppress(ProcessLookupError):
                os.kill(c, signal.SIGTERM)
        sys.exit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    for c in children:
        os.waitpid(c, 0)


if __name__ == "__main__":
    main()
