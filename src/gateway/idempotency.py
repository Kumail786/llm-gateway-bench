"""Idempotency keys.

A request with an `Idempotency-Key` header becomes a `Job` stored under
(tenant, key). The upstream call runs in a background task that writes events
into the job's buffer. The client connection only reads the buffer, so:

- if the client disconnects, the upstream call keeps going and its result is kept;
- a retry with the same key and the same body attaches to the same job and
  replays the buffer from the start, then follows it live. No second upstream
  call is made, so nothing is billed twice;
- the same key with a different body is rejected with 422 (as Stripe does).

A job that failed before the first token is removed, so a retry after a clean
failure runs again. Jobs expire after `ttl_s`.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any


@dataclass
class JobError:
    status: int
    message: str
    etype: str
    headers: dict[str, str] = field(default_factory=dict)


class Job:
    def __init__(self, body_hash: str) -> None:
        self.body_hash = body_hash
        self.created = time.time()
        self.events: list[Any] = []  # Delta | Finish | JobError
        self.done = False
        self.meta: dict[str, str] = {}  # response headers known once the first token arrives
        self.ready = asyncio.Event()  # set when meta is known or the job failed
        self.task: asyncio.Task | None = None
        self.subscribers = 0
        self._waiters: list[asyncio.Future] = []

    def _wake(self) -> None:
        ws, self._waiters = self._waiters, []
        for w in ws:
            if not w.done():
                w.set_result(None)

    def push(self, ev: Any) -> None:
        self.events.append(ev)
        self._wake()

    def finish(self) -> None:
        self.done = True
        self.ready.set()
        self._wake()

    async def follow(self) -> AsyncIterator[Any]:
        i = 0
        loop = asyncio.get_running_loop()
        while True:
            while i < len(self.events):
                yield self.events[i]
                i += 1
            if self.done:
                return
            fut = loop.create_future()
            self._waiters.append(fut)
            await fut


class IdempotencyStore:
    def __init__(self, ttl_s: float) -> None:
        self.ttl = ttl_s
        self._jobs: dict[tuple[str, str], Job] = {}
        self.replays = 0
        self.conflicts = 0

    def get(self, tenant: str, key: str) -> Job | None:
        j = self._jobs.get((tenant, key))
        if j is not None and time.time() - j.created > self.ttl:
            del self._jobs[(tenant, key)]
            return None
        return j

    def put(self, tenant: str, key: str, job: Job) -> None:
        self._jobs[(tenant, key)] = job

    def drop(self, tenant: str, key: str, job: Job) -> None:
        if self._jobs.get((tenant, key)) is job:
            del self._jobs[(tenant, key)]

    def sweep(self) -> None:
        now = time.time()
        for k in [k for k, j in self._jobs.items() if j.done and now - j.created > self.ttl]:
            del self._jobs[k]

    def __len__(self) -> int:
        return len(self._jobs)
