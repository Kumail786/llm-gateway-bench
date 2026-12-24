"""Wire formats: OpenAI Chat Completions and Anthropic Messages.

The gateway turns either request format into one internal `ChatRequest`, and
turns internal stream events back into either response format. Upstreams can
speak either format too, so a client on the OpenAI API can be served by an
Anthropic-style upstream and the other way round.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

import orjson

Api = Literal["openai", "anthropic"]


class BadRequest(ValueError):
    pass


@dataclass(slots=True)
class ChatRequest:
    model: str
    messages: list[dict[str, str]]  # [{"role": "user"|"assistant", "content": str}]
    system: str | None = None
    max_tokens: int = 1024
    temperature: float | None = None
    stream: bool = False
    tools: list[Any] | None = None
    include_usage: bool = False

    def prompt_text(self) -> str:
        parts = [self.system or ""]
        parts.extend(m["content"] for m in self.messages)
        return "\n".join(parts)

    def last_user_text(self) -> str:
        for m in reversed(self.messages):
            if m["role"] == "user":
                return m["content"]
        return ""


@dataclass(slots=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(slots=True)
class Delta:
    text: str


@dataclass(slots=True)
class DeltaBatch:
    """Several deltas that arrived in one network read. They are written to the
    client as separate SSE events but in one write, which saves per-write cost
    when the gateway is busy. Under light load each read holds one event."""

    texts: list[str]


@dataclass(slots=True)
class Finish:
    reason: str  # "stop" | "length"
    usage: Usage = field(default_factory=Usage)
    response_model: str = ""
    cost_usd: float = 0.0


@dataclass(slots=True)
class StreamFailure:
    """The upstream failed after the first token. The client gets an error event."""

    message: str


StreamEvent = Delta | Finish


def estimate_tokens(text: str) -> int:
    """Cheap estimate used for routing and token rate limits (about 4 chars per token)."""
    return max(1, len(text) // 4)


def _flatten_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, dict) and part.get("type") in ("text", "input_text"):
                out.append(part.get("text", ""))
            elif isinstance(part, str):
                out.append(part)
        return "".join(out)
    raise BadRequest("unsupported content type")


# ---------------------------------------------------------------------------
# Request parsing
# ---------------------------------------------------------------------------


def parse_openai_request(body: dict[str, Any]) -> ChatRequest:
    if not isinstance(body.get("messages"), list) or not body["messages"]:
        raise BadRequest("messages must be a non-empty list")
    if not body.get("model"):
        raise BadRequest("model is required")
    system_parts: list[str] = []
    messages: list[dict[str, str]] = []
    for m in body["messages"]:
        role = m.get("role")
        text = _flatten_content(m.get("content"))
        if role in ("system", "developer"):
            system_parts.append(text)
        elif role in ("user", "assistant", "tool"):
            messages.append({"role": "assistant" if role == "assistant" else "user", "content": text})
        else:
            raise BadRequest(f"unknown role {role!r}")
    max_tokens = body.get("max_completion_tokens") or body.get("max_tokens") or 1024
    so = body.get("stream_options") or {}
    return ChatRequest(
        model=str(body["model"]),
        messages=messages,
        system="\n".join(system_parts) or None,
        max_tokens=int(max_tokens),
        temperature=body.get("temperature"),
        stream=bool(body.get("stream", False)),
        tools=body.get("tools") or None,
        include_usage=bool(so.get("include_usage", False)),
    )


def parse_anthropic_request(body: dict[str, Any]) -> ChatRequest:
    if not isinstance(body.get("messages"), list) or not body["messages"]:
        raise BadRequest("messages must be a non-empty list")
    if not body.get("model"):
        raise BadRequest("model is required")
    if "max_tokens" not in body:
        raise BadRequest("max_tokens is required")
    messages = []
    for m in body["messages"]:
        role = m.get("role")
        if role not in ("user", "assistant"):
            raise BadRequest(f"unknown role {role!r}")
        messages.append({"role": role, "content": _flatten_content(m.get("content"))})
    system = body.get("system")
    return ChatRequest(
        model=str(body["model"]),
        messages=messages,
        system=_flatten_content(system) if system else None,
        max_tokens=int(body["max_tokens"]),
        temperature=body.get("temperature"),
        stream=bool(body.get("stream", False)),
        tools=body.get("tools") or None,
        include_usage=True,
    )


# ---------------------------------------------------------------------------
# Upstream request bodies
# ---------------------------------------------------------------------------


def openai_upstream_body(req: ChatRequest, model: str) -> dict[str, Any]:
    msgs: list[dict[str, Any]] = []
    if req.system:
        msgs.append({"role": "system", "content": req.system})
    msgs.extend(req.messages)
    body: dict[str, Any] = {
        "model": model,
        "messages": msgs,
        "max_tokens": req.max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if req.temperature is not None:
        body["temperature"] = req.temperature
    if req.tools:
        body["tools"] = req.tools
    return body


def anthropic_upstream_body(req: ChatRequest, model: str) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": req.messages,
        "max_tokens": req.max_tokens,
        "stream": True,
    }
    if req.system:
        body["system"] = req.system
    if req.temperature is not None:
        body["temperature"] = req.temperature
    if req.tools:
        body["tools"] = req.tools
    return body


# ---------------------------------------------------------------------------
# Upstream SSE parsing. Each parser is fed one line at a time (bytes, no newline)
# and returns a list of internal events.
# ---------------------------------------------------------------------------

_OPENAI_FINISH = {"stop": "stop", "length": "length", "tool_calls": "stop", "content_filter": "stop"}
_ANTHROPIC_FINISH = {"end_turn": "stop", "max_tokens": "length", "stop_sequence": "stop",
                     "tool_use": "stop"}


class OpenAIStreamParser:
    def __init__(self) -> None:
        self.usage = Usage()
        self.finish_reason: str | None = None
        self.model = ""
        self.done = False

    def feed(self, line: bytes) -> list[StreamEvent]:
        if not line.startswith(b"data:"):
            return []
        payload = line[5:].strip()
        if payload == b"[DONE]":
            self.done = True
            return [Finish(self.finish_reason or "stop", self.usage, self.model)]
        obj = orjson.loads(payload)
        self.model = obj.get("model") or self.model
        out: list[StreamEvent] = []
        for ch in obj.get("choices") or ():
            text = (ch.get("delta") or {}).get("content")
            if text:
                out.append(Delta(text))
            fr = ch.get("finish_reason")
            if fr:
                self.finish_reason = _OPENAI_FINISH.get(fr, "stop")
        u = obj.get("usage")
        if u:
            self.usage = Usage(u.get("prompt_tokens", 0), u.get("completion_tokens", 0))
        return out


class AnthropicStreamParser:
    def __init__(self) -> None:
        self.usage = Usage()
        self.finish_reason: str | None = None
        self.model = ""
        self.done = False

    def feed(self, line: bytes) -> list[StreamEvent]:
        if not line.startswith(b"data:"):
            return []
        obj = orjson.loads(line[5:].strip())
        t = obj.get("type")
        if t == "content_block_delta":
            d = obj.get("delta") or {}
            if d.get("type") == "text_delta" and d.get("text"):
                return [Delta(d["text"])]
        elif t == "message_start":
            msg = obj.get("message") or {}
            self.model = msg.get("model", "")
            self.usage.input_tokens = (msg.get("usage") or {}).get("input_tokens", 0)
        elif t == "message_delta":
            sr = (obj.get("delta") or {}).get("stop_reason")
            if sr:
                self.finish_reason = _ANTHROPIC_FINISH.get(sr, "stop")
            self.usage.output_tokens = (obj.get("usage") or {}).get("output_tokens", 0)
        elif t == "message_stop":
            self.done = True
            return [Finish(self.finish_reason or "stop", self.usage, self.model)]
        elif t == "error":
            raise UpstreamStreamError(str(obj.get("error")))
        return []


class UpstreamStreamError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Client-facing SSE encoders. Hot path: per-token output uses pre-built byte
# prefixes and suffixes, so each token costs one orjson.dumps of a string.
# ---------------------------------------------------------------------------


class OpenAIEncoder:
    content_type = "text/event-stream"

    def __init__(self, model: str, include_usage: bool) -> None:
        self.id = "chatcmpl-" + uuid.uuid4().hex[:24]
        self.created = int(time.time())
        self.model = model
        self.include_usage = include_usage
        head = (
            b'data: {"id":"' + self.id.encode() + b'","object":"chat.completion.chunk","created":'
            + str(self.created).encode() + b',"model":' + orjson.dumps(model) + b',"choices":[{"index":0,'
        )
        self._delta_prefix = head + b'"delta":{"content":'
        self._delta_suffix = b'},"finish_reason":null}]}\n\n'
        self._head = head

    def start(self) -> bytes:
        return self._head + b'"delta":{"role":"assistant","content":""},"finish_reason":null}]}\n\n'

    def delta(self, text: str) -> bytes:
        return self._delta_prefix + orjson.dumps(text) + self._delta_suffix

    def finish(self, fin: Finish, extra_comment: str = "") -> bytes:
        reason = "length" if fin.reason == "length" else "stop"
        out = self._head + b'"delta":{},"finish_reason":"' + reason.encode() + b'"}]}\n\n'
        if self.include_usage:
            u = fin.usage
            out += b"data: " + orjson.dumps({
                "id": self.id, "object": "chat.completion.chunk", "created": self.created,
                "model": self.model, "choices": [],
                "usage": {"prompt_tokens": u.input_tokens, "completion_tokens": u.output_tokens,
                          "total_tokens": u.input_tokens + u.output_tokens},
            }) + b"\n\n"
        if extra_comment:
            out += b": " + extra_comment.encode() + b"\n\n"
        return out + b"data: [DONE]\n\n"

    def error(self, message: str) -> bytes:
        return b"data: " + orjson.dumps({"error": {"message": message, "type": "upstream_error"}}) + \
            b"\n\ndata: [DONE]\n\n"

    def full_response(self, text: str, fin: Finish) -> dict[str, Any]:
        u = fin.usage
        return {
            "id": self.id, "object": "chat.completion", "created": self.created, "model": self.model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": "length" if fin.reason == "length" else "stop"}],
            "usage": {"prompt_tokens": u.input_tokens, "completion_tokens": u.output_tokens,
                      "total_tokens": u.input_tokens + u.output_tokens},
        }


class AnthropicEncoder:
    content_type = "text/event-stream"

    def __init__(self, model: str, include_usage: bool = True) -> None:
        self.id = "msg_" + uuid.uuid4().hex[:24]
        self.model = model
        self._delta_prefix = (
            b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
            b'"delta":{"type":"text_delta","text":'
        )
        self._delta_suffix = b"}}\n\n"

    def start(self, input_tokens: int = 0) -> bytes:
        msg = {
            "type": "message_start",
            "message": {"id": self.id, "type": "message", "role": "assistant", "model": self.model,
                        "content": [], "stop_reason": None, "stop_sequence": None,
                        "usage": {"input_tokens": input_tokens, "output_tokens": 0}},
        }
        return (
            b"event: message_start\ndata: " + orjson.dumps(msg) + b"\n\n"
            b'event: content_block_start\ndata: {"type":"content_block_start","index":0,'
            b'"content_block":{"type":"text","text":""}}\n\n'
        )

    def delta(self, text: str) -> bytes:
        return self._delta_prefix + orjson.dumps(text) + self._delta_suffix

    def finish(self, fin: Finish, extra_comment: str = "") -> bytes:
        stop = "max_tokens" if fin.reason == "length" else "end_turn"
        out = (
            b'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
            b"event: message_delta\ndata: "
            + orjson.dumps({"type": "message_delta",
                            "delta": {"stop_reason": stop, "stop_sequence": None},
                            "usage": {"input_tokens": fin.usage.input_tokens,
                                      "output_tokens": fin.usage.output_tokens}})
            + b"\n\n"
        )
        if extra_comment:
            out += b": " + extra_comment.encode() + b"\n\n"
        return out + b'event: message_stop\ndata: {"type":"message_stop"}\n\n'

    def error(self, message: str) -> bytes:
        return b"event: error\ndata: " + orjson.dumps(
            {"type": "error", "error": {"type": "api_error", "message": message}}) + b"\n\n"

    def full_response(self, text: str, fin: Finish) -> dict[str, Any]:
        return {
            "id": self.id, "type": "message", "role": "assistant", "model": self.model,
            "content": [{"type": "text", "text": text}],
            "stop_reason": "max_tokens" if fin.reason == "length" else "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": fin.usage.input_tokens,
                      "output_tokens": fin.usage.output_tokens},
        }


def error_body(api: Api, status: int, message: str, etype: str) -> dict[str, Any]:
    if api == "anthropic":
        return {"type": "error", "error": {"type": etype, "message": message}}
    return {"error": {"message": message, "type": etype, "code": status}}
