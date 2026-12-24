"""Upstream adapters.

`open_stream()` does the risky part of an upstream call: connect, send, check
the status and wait for the first content token, all under the TTFT timeout.
It returns an `UpstreamStream` that already holds the first events, so the
fallback loop knows the attempt worked before anything is sent to the client.
"""

from __future__ import annotations

import asyncio
import os
import shutil
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import aiohttp
import orjson

from .config import ProviderConfig
from .formats import (
    AnthropicStreamParser,
    ChatRequest,
    Delta,
    DeltaBatch,
    Finish,
    OpenAIStreamParser,
    StreamEvent,
    UpstreamStreamError,
    Usage,
    anthropic_upstream_body,
    openai_upstream_body,
)

RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})


class UpstreamError(Exception):
    """An attempt that failed before the first content token."""

    def __init__(self, kind: str, status: int | None = None, retry_after: float | None = None,
                 message: str = "") -> None:
        super().__init__(message or kind)
        self.kind = kind  # "http_429" | "http_5xx" | "http_4xx" | "timeout" | "connect" | "protocol"
        self.status = status
        self.retry_after = retry_after

    @property
    def retryable(self) -> bool:
        if self.kind in ("timeout", "connect", "protocol"):
            return True
        return self.status in RETRYABLE_STATUS


@dataclass
class UpstreamStream:
    first: list[StreamEvent]
    rest: AsyncIterator[StreamEvent]
    provider: str
    model: str
    _closers: list = field(default_factory=list)

    async def aclose(self) -> None:
        for c in self._closers:
            try:
                r = c()
                if asyncio.iscoroutine(r):
                    await r
            except Exception:  # noqa: BLE001 - closing must never raise
                pass


def _retry_after(headers) -> float | None:
    v = headers.get("retry-after")
    if v is None:
        return None
    try:
        return float(v)
    except ValueError:
        return None


class HttpProvider:
    def __init__(self, name: str, cfg: ProviderConfig, session: aiohttp.ClientSession) -> None:
        self.name = name
        self.cfg = cfg
        self.session = session
        self._path = "/v1/chat/completions" if cfg.api == "openai" else "/v1/messages"
        self._url = cfg.base_url.rstrip("/") + self._path
        self._timeout = aiohttp.ClientTimeout(
            total=None, sock_connect=cfg.connect_timeout_s, sock_read=cfg.idle_timeout_s
        )
        key = os.environ.get(cfg.api_key_env) if cfg.api_key_env else None
        self._auth: dict[str, str] = {}
        if key:
            if cfg.api == "openai":
                self._auth = {"authorization": f"Bearer {key}"}
            else:
                self._auth = {"x-api-key": key, "anthropic-version": "2023-06-01"}

    def host_port(self) -> tuple[str, int]:
        u = aiohttp.client.URL(self.cfg.base_url)
        return u.host or "", u.port or 0

    async def open_stream(self, req: ChatRequest, model: str,
                          headers: dict[str, str]) -> UpstreamStream:
        if self.cfg.api == "openai":
            body = openai_upstream_body(req, model)
            parser: OpenAIStreamParser | AnthropicStreamParser = OpenAIStreamParser()
        else:
            body = anthropic_upstream_body(req, model)
            parser = AnthropicStreamParser()
        hdrs = {"content-type": "application/json", **self._auth, **headers}
        resp: aiohttp.ClientResponse | None = None
        try:
            async with asyncio.timeout(self.cfg.ttft_timeout_s):
                resp = await self.session.post(self._url, data=orjson.dumps(body), headers=hdrs,
                                               timeout=self._timeout)
                if resp.status >= 400:
                    text = (await resp.read())[:300].decode(errors="replace")
                    st = resp.status
                    kind = "http_429" if st == 429 else ("http_5xx" if st >= 500 else "http_4xx")
                    raise UpstreamError(kind, st, _retry_after(resp.headers), text)
                first: list[StreamEvent] = []
                while not first:
                    line = await resp.content.readline()
                    if not line:
                        raise UpstreamError("protocol", message="stream ended before first token")
                    evs = parser.feed(line.rstrip(b"\r\n"))
                    first.extend(evs)
        except TimeoutError as e:
            if resp is not None:
                resp.close()
            raise UpstreamError("timeout", message="no first token in time") from e
        except UpstreamError:
            if resp is not None:
                resp.release()
            raise
        except (aiohttp.ClientError, OSError, UpstreamStreamError) as e:
            if resp is not None:
                resp.close()
            raise UpstreamError("connect", message=f"{type(e).__name__}: {e}") from e

        assert resp is not None
        r = resp

        async def rest() -> AsyncIterator[StreamEvent | DeltaBatch]:
            if isinstance(first[-1], Finish):
                return
            buf = b""
            # Read whatever bytes are buffered, not line by line: one read can hold
            # many SSE events when the gateway is busy.
            async for data in r.content.iter_any():
                buf += data
                if b"\n" not in data:
                    continue
                *lines, buf = buf.split(b"\n")
                texts: list[str] = []
                for line in lines:
                    if not line or line == b"\r":
                        continue
                    for ev in parser.feed(line.rstrip(b"\r")):
                        if type(ev) is Delta:
                            texts.append(ev.text)
                            continue
                        if texts:
                            yield DeltaBatch(texts) if len(texts) > 1 else Delta(texts[0])
                            texts = []
                        yield ev
                        if isinstance(ev, Finish):
                            return
                if texts:
                    yield DeltaBatch(texts) if len(texts) > 1 else Delta(texts[0])
            if not parser.done:
                raise UpstreamStreamError("upstream closed the stream early")

        return UpstreamStream(first, rest(), self.name, model, [r.close])


class ClaudeCliProvider:
    """Real upstream through the Claude Code CLI (`claude -p`). Smoke tests only.

    It does not support concurrency well and each call starts a process, so its
    latency includes CLI start-up. Usage numbers come from the CLI's result event.
    """

    def __init__(self, name: str, cfg: ProviderConfig) -> None:
        self.name = name
        self.cfg = cfg
        self.binary = os.path.expanduser(cfg.binary)

    def host_port(self) -> tuple[str, int]:
        return "claude-cli", 0

    async def open_stream(self, req: ChatRequest, model: str,
                          headers: dict[str, str]) -> UpstreamStream:
        if not shutil.which(self.binary):
            raise UpstreamError("connect", message=f"{self.binary} not found")
        prompt = req.prompt_text() if len(req.messages) > 1 else req.last_user_text()
        args = [self.binary, "-p", "--model", self.cfg.cli_model, "--output-format",
                "stream-json", "--verbose", "--include-partial-messages"]
        if req.system:
            args += ["--system-prompt", req.system]
        proc = await asyncio.create_subprocess_exec(
            *args, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL, limit=1 << 22)
        assert proc.stdin and proc.stdout
        proc.stdin.write(prompt.encode())
        await proc.stdin.drain()
        proc.stdin.close()
        state = {"usage": Usage(), "model": model}

        def parse(line: bytes) -> list[StreamEvent]:
            try:
                obj = orjson.loads(line)
            except orjson.JSONDecodeError:
                return []
            if obj.get("type") == "stream_event":
                ev = obj.get("event") or {}
                if ev.get("type") == "content_block_delta":
                    d = ev.get("delta") or {}
                    if d.get("type") == "text_delta" and d.get("text"):
                        return [Delta(d["text"])]
                elif ev.get("type") == "message_start":
                    state["model"] = (ev.get("message") or {}).get("model", model)
            elif obj.get("type") == "result":
                u = obj.get("usage") or {}
                inp = (u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0)
                       + u.get("cache_creation_input_tokens", 0))
                usage = Usage(inp, u.get("output_tokens", 0))
                if obj.get("is_error"):
                    raise UpstreamStreamError(str(obj.get("result"))[:200])
                return [Finish("stop", usage, state["model"])]
            return []

        try:
            async with asyncio.timeout(self.cfg.ttft_timeout_s):
                first: list[StreamEvent] = []
                while not first:
                    line = await proc.stdout.readline()
                    if not line:
                        raise UpstreamError("protocol", message="CLI exited before first token")
                    first.extend(parse(line))
        except TimeoutError as e:
            proc.kill()
            raise UpstreamError("timeout", message="no first token in time") from e
        except UpstreamStreamError as e:
            proc.kill()
            raise UpstreamError("http_5xx", 500, message=str(e)) from e

        async def rest() -> AsyncIterator[StreamEvent]:
            if isinstance(first[-1], Finish):
                return
            while True:
                line = await proc.stdout.readline()
                if not line:
                    raise UpstreamStreamError("CLI exited early")
                for ev in parse(line):
                    yield ev
                    if isinstance(ev, Finish):
                        return

        def close() -> None:
            if proc.returncode is None:
                proc.kill()

        return UpstreamStream(first, rest(), self.name, model, [close])


Provider = HttpProvider | ClaudeCliProvider
