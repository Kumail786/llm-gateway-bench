"""Where shared state lives: rate-limit buckets, the exact cache and idempotency claims.

Two backends with the same behaviour:

- `MemoryState` (default): plain Python objects in one process. Correct only with
  one worker.
- `RedisState`: everything every worker must agree on goes to Redis.
  * Token buckets: one Lua script per request does refill, check and take
    atomically, using Redis's own clock (TIME), so all workers share one clock.
  * Exact cache: GET/SET with a TTL.
  * Idempotency: a claim key `SET NX` holds "<body hash>:<job id>". The worker
    that wins the claim runs the upstream call and mirrors the job's events
    into a Redis stream (batched, every `idempotency.mirror_interval_s`). A retry that lands on
    another worker reads that stream from the start and then follows it live.
    A retry that lands on the same worker follows the in-memory job directly.

What stays per worker in both modes: the semantic cache, the retry budget,
request coalescing and the cost ledger / stats counters.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import time
import uuid
from typing import Any

import orjson

from .cache import CacheEntry, ExactCache
from .config import GatewayConfig
from .formats import Delta, DeltaBatch, Finish, StreamFailure, Usage
from .idempotency import IdempotencyStore, Job, JobError
from .ratelimit import TenantLimiter

log = logging.getLogger("gateway.state")


class MemoryState:
    shared = False

    def __init__(self, cfg: GatewayConfig) -> None:
        self.limiters = {name: TenantLimiter(t.requests_per_s, t.burst, t.input_tokens_per_min)
                         for name, t in cfg.tenants.items()}
        self.exact = ExactCache(cfg.cache.ttl_s, cfg.cache.max_entries)
        self.idem = IdempotencyStore(cfg.idempotency.ttl_s)

    async def start(self) -> None:
        pass

    async def close(self) -> None:
        pass

    async def rate_check(self, tenant: str, est_tokens: int) -> tuple[bool, float, str]:
        return self.limiters[tenant].check(est_tokens)

    async def cache_get(self, key: str) -> CacheEntry | None:
        return self.exact.get(key)

    async def cache_put(self, key: str, entry: CacheEntry) -> None:
        self.exact.put(key, entry)

    def cache_size(self) -> int:
        return len(self.exact)

    # Idempotency: returns (job, replay) or raises IdemConflict.
    async def idem_get_or_create(self, tenant: str, key: str, body_hash: str,
                                 start_job) -> tuple[Job, bool]:
        job = self.idem.get(tenant, key)
        if job is not None:
            if job.body_hash != body_hash:
                raise IdemConflict()
            return job, True
        job = Job(body_hash)
        self.idem.put(tenant, key, job)
        start_job(job)
        return job, False

    async def idem_drop(self, tenant: str, key: str, job: Job) -> None:
        self.idem.drop(tenant, key, job)

    def idem_size(self) -> int:
        return len(self.idem)

    def sweep(self) -> None:
        self.idem.sweep()


class IdemConflict(Exception):
    pass


# Two token buckets in one atomic step. Same logic as TenantLimiter.check().
# Returns {ok, wait (string, "inf" or seconds), which}.
RATE_LUA = """
local t = redis.call('TIME')
local now = tonumber(t[1]) + tonumber(t[2]) / 1000000
local rr, rb = tonumber(ARGV[1]), tonumber(ARGV[2])
local tr, tb = tonumber(ARGV[3]), tonumber(ARGV[4])
local est, ttl = tonumber(ARGV[5]), tonumber(ARGV[6])

local function load(key, rate, burst)
  local v = redis.call('HMGET', key, 'tokens', 'ts')
  local tokens = tonumber(v[1]) or burst
  local ts = tonumber(v[2]) or now
  if now > ts then
    tokens = math.min(burst, tokens + (now - ts) * rate)
    ts = now
  end
  return tokens, ts
end

local function save(key, tokens, ts)
  redis.call('HSET', key, 'tokens', tostring(tokens), 'ts', tostring(ts))
  redis.call('EXPIRE', key, ttl)
end

local ttok, tts
if tb > 0 then
  ttok, tts = load(KEYS[2], tr, tb)
  if ttok < est then
    save(KEYS[2], ttok, tts)
    if est > tb then return {0, 'inf', 'input_tokens'} end
    return {0, tostring((est - ttok) / tr), 'input_tokens'}
  end
end
local rtok, rts = load(KEYS[1], rr, rb)
if rtok < 1 then
  save(KEYS[1], rtok, rts)
  return {0, tostring((1 - rtok) / rr), 'requests'}
end
save(KEYS[1], rtok - 1, rts)
if tb > 0 then save(KEYS[2], ttok - est, tts) end
return {1, '0', ''}
"""

# Delete the claim only if it is still ours.
DROP_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then return redis.call('DEL', KEYS[1]) end
return 0
"""


def _enc(ev: Any) -> Any:
    if type(ev) is Delta:
        return {"d": ev.text}
    if type(ev) is DeltaBatch:
        return {"b": ev.texts}
    if type(ev) is Finish:
        return {"f": [ev.reason, ev.usage.input_tokens, ev.usage.output_tokens,
                      ev.response_model, ev.cost_usd]}
    if isinstance(ev, StreamFailure):
        return {"x": ev.message}
    if isinstance(ev, JobError):
        return {"e": [ev.status, ev.message, ev.etype, ev.headers]}
    raise TypeError(type(ev))


def _dec(obj: dict) -> Any:
    if "d" in obj:
        return Delta(obj["d"])
    if "b" in obj:
        return DeltaBatch(obj["b"])
    if "f" in obj:
        r, i, o, m, c = obj["f"]
        return Finish(r, Usage(i, o), m, c)
    if "x" in obj:
        return StreamFailure(obj["x"])
    if "e" in obj:
        s, msg, et, h = obj["e"]
        return JobError(s, msg, et, h)
    raise ValueError(obj)


class RedisState:
    shared = True

    def __init__(self, cfg: GatewayConfig) -> None:
        self.cfg = cfg
        self.url = cfg.state.redis_url
        self.p = cfg.state.key_prefix
        self.r = None
        self._rate = None
        self._drop = None
        self.local_jobs: dict[str, Job] = {}  # job id -> job owned or followed here
        self._tasks: set[asyncio.Task] = set()
        self.tenants = cfg.tenants
        self.cache_ttl = int(max(1, cfg.cache.ttl_s))
        self.idem_ttl = int(max(1, cfg.idempotency.ttl_s))
        self.follow_idle_s = 120.0
        self.mirror_interval_s = cfg.idempotency.mirror_interval_s
        self.local_retention_s = 30.0

    async def start(self) -> None:
        import redis.asyncio as aioredis

        # Blocking pool: under a burst, wait for a free connection instead of failing.
        pool = aioredis.BlockingConnectionPool.from_url(self.url, max_connections=128,
                                                        timeout=5)
        self.r = aioredis.Redis(connection_pool=pool)
        await self.r.ping()
        self._rate = self.r.register_script(RATE_LUA)
        self._drop = self.r.register_script(DROP_LUA)

    async def close(self) -> None:
        for t in list(self._tasks):
            t.cancel()
        if self.r is not None:
            await self.r.aclose()

    def _spawn(self, coro) -> asyncio.Task:
        t = asyncio.create_task(coro)
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)
        return t

    # ------------------------------------------------------------ rate limit

    async def rate_check(self, tenant: str, est_tokens: int) -> tuple[bool, float, str]:
        t = self.tenants[tenant]
        tpm = t.input_tokens_per_min
        ttl = int(t.burst / t.requests_per_s + 120)  # an idle bucket is full again by then
        try:
            ok, wait, which = await self._rate(
                keys=[f"{self.p}rl:{tenant}:req", f"{self.p}rl:{tenant}:tok"],
                args=[t.requests_per_s, t.burst, tpm / 60.0, tpm, est_tokens, ttl])
        except Exception as e:  # noqa: BLE001 - fail closed, but with a clear 503
            log.warning("rate limit store unavailable: %s", e)
            return False, 1.0, "state_unavailable"
        wait = wait.decode() if isinstance(wait, bytes) else str(wait)
        which = which.decode() if isinstance(which, bytes) else str(which)
        return bool(int(ok)), (math.inf if wait == "inf" else float(wait)), which

    # ------------------------------------------------------------ exact cache

    async def cache_get(self, key: str) -> CacheEntry | None:
        try:
            raw = await self.r.get(f"{self.p}c:{key}")
        except Exception as e:  # noqa: BLE001 - a cache outage is a miss
            log.warning("cache get failed: %s", e)
            return None
        if raw is None:
            return None
        return CacheEntry(*orjson.loads(raw))

    async def cache_put(self, key: str, e: CacheEntry) -> None:
        val = orjson.dumps([e.text, e.finish_reason, e.input_tokens, e.output_tokens,
                            e.response_model, e.upstream_model, e.created])
        try:
            await self.r.set(f"{self.p}c:{key}", val, ex=self.cache_ttl)
        except Exception as e:  # noqa: BLE001
            log.warning("cache put failed: %s", e)

    def cache_size(self) -> int:
        return -1  # lives in Redis; see `redis-cli dbsize`

    # ------------------------------------------------------------ idempotency

    def _claim_key(self, tenant: str, key: str) -> str:
        return f"{self.p}idem:{tenant}:{key}"

    def _stream_key(self, job_id: str) -> str:
        return f"{self.p}job:{job_id}"

    async def idem_get_or_create(self, tenant: str, key: str, body_hash: str,
                                 start_job) -> tuple[Job, bool]:
        ck = self._claim_key(tenant, key)
        job_id = uuid.uuid4().hex
        val = f"{body_hash}:{job_id}"
        if await self.r.set(ck, val, nx=True, ex=self.idem_ttl):
            job = Job(body_hash)
            job.job_id = job_id
            job.claim = (ck, val)
            self.local_jobs[job_id] = job
            start_job(job)
            self._spawn(self._mirror(job, self._stream_key(job_id)))
            return job, False
        existing = await self.r.get(ck)
        if existing is None:  # claim expired or dropped between SET and GET: try again
            return await self.idem_get_or_create(tenant, key, body_hash, start_job)
        other_hash, other_id = existing.decode().split(":", 1)
        if other_hash != body_hash:
            raise IdemConflict()
        job = self.local_jobs.get(other_id)
        if job is not None:
            return job, True
        job = Job(body_hash)
        job.job_id = other_id
        self.local_jobs[other_id] = job
        self._spawn(self._follow(job, self._stream_key(other_id)))
        return job, True

    async def idem_drop(self, tenant: str, key: str, job: Job) -> None:
        claim = getattr(job, "claim", None)
        if claim:
            await self._drop(keys=[claim[0]], args=[claim[1]])

    async def _mirror(self, job: Job, skey: str) -> None:
        """Copy a local job's events into a Redis stream, in batches."""
        try:
            await job.ready.wait()
            entries: list[Any] = []
            if job.meta:
                entries.append({"m": job.meta})
            i = 0
            loop = asyncio.get_running_loop()
            while True:
                if i < len(job.events):
                    entries.extend(_enc(e) for e in job.events[i:])
                    i = len(job.events)
                if entries:
                    await self.r.xadd(skey, {"v": orjson.dumps(entries)})
                    entries = []
                if job.done and i >= len(job.events):
                    await self.r.xadd(skey, {"v": orjson.dumps([{"end": 1}])})
                    await self.r.expire(skey, self.idem_ttl)
                    break
                fut = loop.create_future()
                job._waiters.append(fut)
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(fut, 1.0)
                await asyncio.sleep(self.mirror_interval_s)  # batch whatever else arrives
        except Exception:  # noqa: BLE001
            log.exception("mirror failed for %s", skey)
        finally:
            # Keep the finished job in memory briefly for same-worker retries; after
            # that, retries read the Redis stream. Holding every job for the full TTL
            # made worker memory grow with traffic.
            self._spawn(self._forget(job, min(self.idem_ttl, self.local_retention_s)))

    async def _follow(self, job: Job, skey: str) -> None:
        """Rebuild a job owned by another worker from its Redis stream."""
        last = "0-0"
        idle_since = time.monotonic()
        try:
            while not job.done:
                res = await self.r.xread({skey: last}, count=200, block=1000)
                if not res:
                    if time.monotonic() - idle_since > self.follow_idle_s:
                        if not job.ready.is_set():
                            job.push(JobError(504, "idempotent job owner went silent",
                                              "timeout_error"))
                        else:
                            job.push(StreamFailure("idempotent job owner went silent"))
                        job.finish()
                    continue
                idle_since = time.monotonic()
                for _stream, items in res:
                    for entry_id, fields in items:
                        last = entry_id
                        for obj in orjson.loads(fields[b"v"]):
                            if "m" in obj:
                                job.meta = obj["m"]
                                job.ready.set()
                            elif "end" in obj:
                                job.finish()
                            else:
                                ev = _dec(obj)
                                job.push(ev)
                                if isinstance(ev, JobError):
                                    job.ready.set()
        except Exception as e:  # noqa: BLE001
            log.exception("follow failed for %s", skey)
            if not job.done:
                job.push(JobError(502, f"cannot follow idempotent job: {e}", "api_error")
                         if not job.events else StreamFailure(str(e)))
                job.finish()
        finally:
            self._spawn(self._forget(job, 5.0))

    async def _forget(self, job: Job, after: float) -> None:
        await asyncio.sleep(after)
        jid = getattr(job, "job_id", None)
        if jid and self.local_jobs.get(jid) is job:
            del self.local_jobs[jid]

    def idem_size(self) -> int:
        return len(self.local_jobs)

    def sweep(self) -> None:
        pass


def make_state(cfg: GatewayConfig):
    return RedisState(cfg) if cfg.state.backend == "redis" else MemoryState(cfg)
