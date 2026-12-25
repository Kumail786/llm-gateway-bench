"""Exact-match and semantic response caches.

Exact cache: key is a SHA-256 of the canonical request (logical model, system,
messages, temperature, max_tokens, tools). Byte-identical prompts hit.

Semantic cache: embeds the last user message and looks for a stored prompt
with cosine similarity >= threshold, inside a partition made of everything
else (logical model, system prompt, earlier turns, max_tokens). A prompt is
embedded only if the embedder sees all of it: the MiniLM model truncates at 128
tokens, and two long prompts with the same opening would otherwise look
identical. A cheap character limit (`semantic_max_prompt_chars`) runs first.
An earlier version only had the character limit (1,000); see docs/STUDY.md.

Both caches are in-process (one worker). Entries expire after `ttl_s` and the
oldest are dropped past `max_entries`.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import orjson

from .formats import ChatRequest

log = logging.getLogger("gateway.cache")


@dataclass(slots=True)
class CacheEntry:
    text: str
    finish_reason: str
    input_tokens: int
    output_tokens: int
    response_model: str
    upstream_model: str
    created: float


def exact_key(logical_model: str, req: ChatRequest, tenant: str = "") -> str:
    # The tenant is part of the key: one tenant must never be served another's answer.
    payload = orjson.dumps(
        [tenant, logical_model, req.system, req.messages, req.temperature, req.max_tokens,
         req.tools],
        option=orjson.OPT_SORT_KEYS,
    )
    return hashlib.sha256(payload).hexdigest()


def semantic_partition(logical_model: str, req: ChatRequest, tenant: str = "") -> str:
    history = req.messages[:-1]
    payload = orjson.dumps([tenant, logical_model, req.system, history, req.max_tokens,
                            req.tools],
                           option=orjson.OPT_SORT_KEYS)
    return hashlib.sha256(payload).hexdigest()


class ExactCache:
    def __init__(self, ttl_s: float, max_entries: int) -> None:
        self.ttl = ttl_s
        self.max = max_entries
        self._d: OrderedDict[str, CacheEntry] = OrderedDict()

    def get(self, key: str) -> CacheEntry | None:
        e = self._d.get(key)
        if e is None:
            return None
        if time.time() - e.created > self.ttl:
            del self._d[key]
            return None
        self._d.move_to_end(key)
        return e

    def put(self, key: str, entry: CacheEntry) -> None:
        self._d[key] = entry
        self._d.move_to_end(key)
        while len(self._d) > self.max:
            self._d.popitem(last=False)

    def __len__(self) -> int:
        return len(self._d)


# ---------------------------------------------------------------------------
# Embedders
# ---------------------------------------------------------------------------


class HashingEmbedder:
    """Fallback with no model download: hashed character 3-grams and word
    unigrams, L2-normalised. It captures surface overlap, not meaning."""

    name = "hashing-ngram-512"

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def fits(self, text: str) -> bool:
        return True  # no truncation

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            t = " ".join(t.lower().split())
            feats = t.split() + [t[j:j + 3] for j in range(max(0, len(t) - 2))]
            for f in feats:
                h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
                out[i, h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class FastEmbedEmbedder:
    def __init__(self, model: str, threads: int = 2) -> None:
        from fastembed import TextEmbedding  # optional dependency

        self.name = model
        self._m = TextEmbedding(model_name=model, threads=threads)
        self._lock = threading.Lock()
        self._tok = None
        self.max_tokens = None
        try:  # fastembed internals; if they change we fall back to the char limit only
            self._tok = self._m.model.tokenizer
            self.max_tokens = self._tok.truncation["max_length"]
        except Exception:  # noqa: BLE001
            log.warning("cannot read embedder tokenizer; semantic cache relies on the char limit")

    def fits(self, text: str) -> bool:
        """True if the text is not truncated by the embedder (128 tokens for MiniLM)."""
        if self._tok is None:
            return True
        with self._lock:
            n = len(self._tok.encode(text).ids)
        return n < self.max_tokens

    def embed(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            vecs = np.asarray(list(self._m.embed(texts)), dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms


def make_embedder(kind: str, model: str):
    if kind in ("auto", "fastembed"):
        try:
            return FastEmbedEmbedder(model)
        except Exception as e:  # noqa: BLE001
            if kind == "fastembed":
                raise
            log.warning("fastembed unavailable (%s); using hashing embedder", e)
    return HashingEmbedder()


class _Partition:
    __slots__ = ("vecs", "n", "entries", "texts")

    def __init__(self, dim: int) -> None:
        self.vecs = np.zeros((16, dim), dtype=np.float32)
        self.n = 0
        self.entries: list[CacheEntry] = []
        self.texts: list[str] = []


@dataclass(slots=True)
class SemanticHit:
    entry: CacheEntry
    similarity: float
    matched_text: str


class SemanticCache:
    def __init__(self, embedder, threshold: float, ttl_s: float, max_entries: int) -> None:
        self.embedder = embedder
        self.threshold = threshold
        self.ttl = ttl_s
        self.max = max_entries
        self._parts: dict[str, _Partition] = {}
        self._count = 0

    def embed(self, text: str) -> np.ndarray:
        return self.embedder.embed([text])[0]

    def embed_if_fits(self, text: str) -> np.ndarray | None:
        """Embed only text the embedder sees in full. A truncated prompt could match
        another prompt that shares its opening but asks something else."""
        if not self.embedder.fits(text):
            return None
        return self.embedder.embed([text])[0]

    def lookup(self, partition: str, vec: np.ndarray) -> SemanticHit | None:
        p = self._parts.get(partition)
        if p is None or p.n == 0:
            return None
        sims = p.vecs[: p.n] @ vec
        i = int(np.argmax(sims))
        s = float(sims[i])
        if s < self.threshold:
            return None
        e = p.entries[i]
        if time.time() - e.created > self.ttl:
            return None
        return SemanticHit(e, s, p.texts[i])

    def put(self, partition: str, vec: np.ndarray, text: str, entry: CacheEntry) -> None:
        if self._count >= self.max:
            return  # simple cap; a production cache would evict
        p = self._parts.get(partition)
        if p is None:
            p = self._parts[partition] = _Partition(vec.shape[0])
        if p.n == p.vecs.shape[0]:
            grown = np.zeros((p.vecs.shape[0] * 2, p.vecs.shape[1]), dtype=np.float32)
            grown[: p.n] = p.vecs[: p.n]
            p.vecs = grown
        p.vecs[p.n] = vec
        p.n += 1
        p.entries.append(entry)
        p.texts.append(text)
        self._count += 1

    def __len__(self) -> int:
        return self._count
