"""Async load generator for streaming chat endpoints.

Closed loop: C workers each send a request, read the whole SSE stream, then
send the next one. Work is split across P processes (aiohttp + uvloop each) so
the client is not the bottleneck. Every request carries:
  x-mock-seed          the same sequence in every run, so direct and gateway
                       runs see identical mock draws, request by request;
  x-client-request-id  one id per logical request (kept across client retries).

Per request we record: send time, TTFT (first content token), total time,
HTTP status, content chunk count, gateway headers, and the error if any.

Optional client behaviours for the resilience study:
  --client-retries N        retry failed requests (5xx/429/timeouts/drops) up to N times
  --idempotency             send an Idempotency-Key that stays the same across retries
  --drop-rate p             with probability p, hang up mid-stream and retry
                            (models a flaky client network)
  --client-timeout s        give up on a request after s seconds and retry
"""

from __future__ import annotations

import argparse
import asyncio
import multiprocessing as mp
import os
import random
import sys
import time
import uuid
from pathlib import Path

import aiohttp
import orjson

GW_HEADERS = ("x-gateway-cache", "x-gateway-attempts", "x-gateway-provider",
              "x-gateway-admit-ts", "x-gateway-reject-ts", "x-gateway-idempotent-replay",
              "x-gateway-cache-similarity", "retry-after")


def build_body(fmt: str, prompt: str, max_tokens: int, model: str, stream: bool) -> bytes:
    if fmt == "openai":
        return orjson.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                             "max_tokens": max_tokens, "stream": stream,
                             "stream_options": {"include_usage": True}})
    return orjson.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                         "max_tokens": max_tokens, "stream": stream})


async def one_request(session: aiohttp.ClientSession, url: str, fmt: str, body: bytes,
                      headers: dict, timeout_s: float, drop_after: int | None) -> dict:
    t0 = time.perf_counter()
    rec: dict = {"t_send": time.time(), "status": None, "ttft": None, "total": None,
                 "chunks": 0, "error": None, "complete": False}
    marker = b'"content":"' if fmt == "openai" else b"content_block_delta"
    done_marker = b"[DONE]" if fmt == "openai" else b"message_stop"
    try:
        async with asyncio.timeout(timeout_s):
            async with session.post(url, data=body, headers=headers) as resp:
                rec["status"] = resp.status
                for h in GW_HEADERS:
                    v = resp.headers.get(h)
                    if v is not None:
                        rec[h] = v
                if resp.status != 200:
                    await resp.read()
                    rec["error"] = f"http_{resp.status}"
                    rec["total"] = time.perf_counter() - t0
                    return rec
                async for line in resp.content:
                    if line.startswith(b"data:") and marker in line:
                        if fmt == "openai" and b'"content":""' in line:
                            continue
                        if rec["ttft"] is None:
                            rec["ttft"] = time.perf_counter() - t0
                        rec["chunks"] += 1
                        if drop_after is not None and rec["chunks"] >= drop_after:
                            rec["error"] = "client_drop"
                            rec["total"] = time.perf_counter() - t0
                            resp.close()
                            return rec
                    elif done_marker in line:
                        rec["complete"] = True
                    elif b'"error"' in line or line.startswith(b"event: error"):
                        rec["error"] = "stream_error"
                rec["total"] = time.perf_counter() - t0
                if not rec["complete"] and rec["error"] is None:
                    rec["error"] = "incomplete"
    except TimeoutError:
        rec["error"] = "client_timeout"
        rec["total"] = time.perf_counter() - t0
    except (aiohttp.ClientError, OSError) as e:
        rec["error"] = f"conn:{type(e).__name__}"
        rec["total"] = time.perf_counter() - t0
    return rec


class Sink:
    """Append-only record sink that writes to disk every `every` records, so a
    multi-hour run does not keep a million records in memory."""

    def __init__(self, path: str, every: int = 2000) -> None:
        self.f = open(path, "wb")  # noqa: SIM115
        self.buf: list = []
        self.every = every

    def append(self, rec: dict) -> None:
        self.buf.append(rec)
        if len(self.buf) >= self.every:
            self.flush()

    def flush(self) -> None:
        if self.buf:
            self.f.write(b"".join(orjson.dumps(r) + b"\n" for r in self.buf))
            self.buf = []

    def close(self) -> None:
        self.flush()
        self.f.close()


def _retryable(rec: dict) -> bool:
    e = rec["error"]
    return e is not None and (
        e in ("client_drop", "client_timeout", "incomplete", "stream_error")
        or e.startswith("conn:") or rec["status"] in (429, 500, 502, 503, 504))


async def worker(wid: int, args, session: aiohttp.ClientSession, stop_at: float, out,
                 prompts: list[str] | None) -> None:
    rng = random.Random(f"{args.seed}-{wid}")
    n = 0
    parent = os.getppid()
    while time.time() < stop_at and (args.requests_per_worker <= 0 or n < args.requests_per_worker):
        if os.getppid() != parent:  # the parent died: stop instead of loading the next run
            break
        seed = f"{args.seed}-{wid}-{n}"
        prompt = prompts[(wid * 7919 + n) % len(prompts)] if prompts else f"[{seed}] {args.prompt}"
        logical_id = uuid.uuid4().hex
        body = build_body(args.format, prompt, args.max_tokens, args.model, not args.no_stream)
        base_h = {"content-type": "application/json", "x-mock-seed": seed,
                  "x-client-request-id": logical_id}
        if args.tenant:
            base_h["x-tenant"] = args.tenant
        for kv in args.header or ():
            k, v = kv.split("=", 1)
            base_h[k.lower()] = v
        if args.idempotency:
            base_h["idempotency-key"] = logical_id
        attempt = 0
        while True:
            drop_after = None
            if args.drop_rate > 0 and rng.random() < args.drop_rate:
                drop_after = rng.randint(1, 40)
            rec = await one_request(session, args.url, args.format, body, base_h,
                                    args.client_timeout, drop_after)
            rec.update({"worker": wid, "n": n, "seed": seed, "logical_id": logical_id,
                        "client_attempt": attempt})
            out.append(rec)
            if _retryable(rec) and attempt < args.client_retries:
                attempt += 1
                await asyncio.sleep(rng.uniform(0, 0.1 * 2 ** attempt))
                continue
            break
        n += 1
        if args.think_time > 0:
            await asyncio.sleep(args.think_time)


async def run_proc(proc_idx: int, args, start_at: float, out_path: str) -> None:
    try:
        import uvloop

        uvloop.install()
    except ImportError:
        pass
    await _run(proc_idx, args, start_at, out_path)


async def _run(proc_idx: int, args, start_at: float, out_path: str) -> None:
    prompts = None
    if args.prompt_file:
        prompts = [orjson.loads(x)["prompt"] for x in Path(args.prompt_file).read_text().split("\n")
                   if x.strip()]
    conn = aiohttp.TCPConnector(limit=0, force_close=False, keepalive_timeout=60)
    timeout = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=None)
    async with aiohttp.ClientSession(connector=conn, timeout=timeout,
                                     auto_decompress=False) as session:
        workers_here = [w for w in range(args.concurrency) if w % args.procs == proc_idx]
        delay = start_at - time.time()
        if delay > 0:
            await asyncio.sleep(delay)
        stop_at = start_at + args.duration
        out = Sink(out_path)
        if args.rate > 0:
            try:
                await open_loop(proc_idx, args, session, start_at, stop_at, out)
            finally:
                out.close()
            return
        # Ramp: spread worker starts over ramp seconds to avoid a connect storm.
        tasks = []
        for i, w in enumerate(workers_here):
            async def go(w=w, i=i) -> None:
                if args.ramp > 0:
                    await asyncio.sleep(args.ramp * i / max(1, len(workers_here)))
                await worker(w, args, session, stop_at, out, prompts)
            tasks.append(asyncio.create_task(go()))
        await asyncio.gather(*tasks)
    out.close()


async def open_loop(proc_idx: int, args, session: aiohttp.ClientSession, start_at: float,
                    stop_at: float, out) -> None:
    """Poisson arrivals at args.rate req/s in total (split evenly across processes).
    A request is sent at its arrival time whether or not earlier ones finished.
    In-flight requests above --max-inflight (per process) are not sent and are
    recorded as client_overflow, so an overloaded server cannot exhaust the client."""
    rng = random.Random(f"{args.seed}-open-{proc_idx}")
    rate = args.rate / args.procs
    cap = max(1, args.max_inflight // args.procs)
    inflight = 0
    peak = 0
    tasks: set[asyncio.Task] = set()
    t_next = start_at
    n = 0
    parent = os.getppid()

    async def one(seed: str, scheduled: float, depth: int) -> None:
        """One logical request; with --client-retries / --drop-rate / --idempotency it
        behaves like the closed-loop worker (same key on every retry)."""
        nonlocal inflight
        body = build_body(args.format, f"[{seed}] {args.prompt}", args.max_tokens, args.model,
                          not args.no_stream)
        logical_id = uuid.uuid4().hex
        h = {"content-type": "application/json", "x-mock-seed": seed,
             "x-client-request-id": logical_id}
        if args.tenant:
            h["x-tenant"] = args.tenant
        if args.idempotency:
            h["idempotency-key"] = logical_id
        rrng = random.Random(seed)
        attempt = 0
        try:
            while True:
                drop_after = None
                if args.drop_rate > 0 and rrng.random() < args.drop_rate:
                    drop_after = rrng.randint(1, 40)
                rec = await one_request(session, args.url, args.format, body, h,
                                        args.client_timeout, drop_after)
                rec.update({"seed": seed, "scheduled": scheduled, "inflight_at_send": depth,
                            "send_lag": rec["t_send"] - scheduled, "logical_id": logical_id,
                            "client_attempt": attempt})
                out.append(rec)
                if _retryable(rec) and attempt < args.client_retries:
                    attempt += 1
                    await asyncio.sleep(rrng.uniform(0, 0.1 * 2 ** attempt))
                    continue
                break
        finally:
            inflight -= 1

    while True:
        t_next += rng.expovariate(rate)
        if t_next >= stop_at or os.getppid() != parent:
            break
        d = t_next - time.time()
        if d > 0:
            await asyncio.sleep(d)
        seed = f"{args.seed}-p{proc_idx}-{n}"
        n += 1
        if inflight >= cap:
            out.append({"seed": seed, "scheduled": t_next, "t_send": time.time(), "status": None,
                        "ttft": None, "total": None, "chunks": 0, "error": "client_overflow",
                        "complete": False, "inflight_at_send": inflight})
            continue
        inflight += 1
        peak = max(peak, inflight)
        t = asyncio.create_task(one(seed, t_next, inflight))
        tasks.add(t)
        t.add_done_callback(tasks.discard)
    if tasks:
        await asyncio.gather(*list(tasks))
    out.append({"_meta": True, "proc": proc_idx, "peak_inflight": peak, "arrivals": n})


def _proc_entry(proc_idx: int, args, start_at: float, out_path: str) -> None:
    asyncio.run(run_proc(proc_idx, args, start_at, out_path))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="loadgen")
    ap.add_argument("--url", required=True)
    ap.add_argument("--format", choices=["openai", "anthropic"], default="openai")
    ap.add_argument("--model", default="cheap")
    ap.add_argument("--concurrency", type=int, default=100)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--ramp", type=float, default=5.0)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--prompt", default="Explain how a token bucket rate limiter works.")
    ap.add_argument("--prompt-file", help="JSONL with {'prompt': ...} per line")
    ap.add_argument("--seed", default="s0")
    ap.add_argument("--tenant")
    ap.add_argument("--header", action="append")
    ap.add_argument("--no-stream", action="store_true")
    ap.add_argument("--requests-per-worker", type=int, default=0)
    ap.add_argument("--think-time", type=float, default=0.0)
    ap.add_argument("--client-retries", type=int, default=0)
    ap.add_argument("--client-timeout", type=float, default=120.0)
    ap.add_argument("--idempotency", action="store_true")
    ap.add_argument("--drop-rate", type=float, default=0.0)
    ap.add_argument("--rate", type=float, default=0.0,
                    help="open loop: Poisson arrivals at this many requests/s in total "
                         "(ignores --concurrency)")
    ap.add_argument("--max-inflight", type=int, default=6000,
                    help="open loop: cap on requests in flight across all processes")
    ap.add_argument("--out", required=True, help="output JSONL (merged)")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    start_at = time.time() + 1.5
    parts = [f"{args.out}.part{i}" for i in range(args.procs)]
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_proc_entry, args=(i, args, start_at, parts[i]))
             for i in range(args.procs)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    with open(args.out, "wb") as out:
        for pth in parts:
            if os.path.exists(pth):
                out.write(Path(pth).read_bytes())
                os.remove(pth)
    meta = {"args": vars(args), "start_at": start_at, "exit_codes": [p.exitcode for p in procs]}
    Path(args.out + ".meta.json").write_bytes(orjson.dumps(meta, option=orjson.OPT_INDENT_2))
    if any(p.exitcode for p in procs):
        print("loadgen: a worker process failed", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
