"""Soak test: hours of open-loop traffic through 4 workers with upstream faults.

  python -m bench.study soak --rate 90 --duration 11700 [--calibrate 600]

Setup: two mock providers failing 10% of requests (429/500/hang, 1:1:1), the
gateway with 4 workers and Redis state, clients with idempotency keys that drop
5% of streams mid-way and retry up to 2 times.

TTFT overhead without a paired direct run: every request carries a seed, and the
mock's time to first token is a pure function of that seed, so we recompute the
mock's intended TTFT offline and subtract it from the measured TTFT. A short
direct (no gateway) run at the same rate measures what that method gives with no
gateway in the path (the harness baseline).

Raw files are large; they go to results_raw/soak/<tag>/ (not committed). The
committed results are the summary, per-10-minute time series and a 1% sample.
"""

from __future__ import annotations

import gzip
import json
import subprocess
import threading
import time
from collections import Counter, defaultdict

import numpy as np
import yaml

from .stack import ROOT, Stack, contention_snapshot, machine_info, power_source, raise_fd_limit, require_ac

RES = ROOT / "results" / "SOAK"
RAW = ROOT / "results_raw" / "soak"
PROFILE = ROOT / "configs" / "mock-realistic.yaml"
QS = (50, 95, 99, 99.9)


def _redis_sampler(port: int, out: list, stop: threading.Event, every: float = 30.0) -> None:
    while not stop.wait(every):
        try:
            info = subprocess.run(["redis-cli", "-p", str(port), "info"], capture_output=True,
                                  text=True, timeout=10).stdout
            d = dict(x.split(":", 1) for x in info.splitlines() if ":" in x and not x.startswith("#"))
            out.append({"t": time.time(), "used_memory_mb": int(d["used_memory"]) / 2**20,
                        "keys": sum(int(v.split(",")[0].split("=")[1]) for k, v in d.items()
                                    if k.startswith("db")),
                        "evicted_keys": int(d.get("evicted_keys", 0)),
                        "rejected_connections": int(d.get("rejected_connections", 0))})
        except Exception as e:  # noqa: BLE001
            out.append({"t": time.time(), "error": str(e)})


def _intended_ttft(seeds: list[str]) -> dict[str, float]:
    from mockllm.server import Profile, draw

    prof = Profile(**yaml.safe_load(PROFILE.read_text())["profile"])
    import random

    return {s: draw(prof, random.Random(s), 1024, {}).ttft for s in seeds}


def _run(tag: str, label: str, rate: float, duration: float, gateway: bool) -> dict:
    from .study import gw_config, gw_stats, run_loadgen

    raise_fd_limit(65536)
    power_before = require_ac()
    raw = RAW / tag
    raw.mkdir(parents=True, exist_ok=True)
    ledger = raw / f"{label}.ledger"
    stack = Stack(raw / "logs" / label)
    redis_samples: list = []
    stop = threading.Event()
    try:
        err = "0.1" if gateway else "0.0"
        stack.mock("mock-a", 9001, str(PROFILE), 6, ledger, ["--error-rate", err, "--hang-s", "60"])
        groups = {"mock": lambda: stack.pids("mock-a") + stack.pids("mock-b")}
        if gateway:
            stack.mock("mock-b", 9002, str(PROFILE), 3, ledger, ["--error-rate", err, "--hang-s", "60"])
            stack.redis(6390, maxmemory="3gb", policy="noeviction")
            cfg = gw_config(raw / f"{label}.gateway.yaml",
                            state={"backend": "redis", "redis_url": "redis://127.0.0.1:6390/0"},
                            idempotency={"enabled": True, "ttl_s": 600, "mirror_interval_s": 0.1},
                            cache={"exact_enabled": False}, telemetry={"exporter": "counting"})
            stack.gateway(cfg, workers=4)
            groups["gateway"] = lambda: stack.pids("gateway")
            groups["redis"] = lambda: stack.pids("redis")
            threading.Thread(target=_redis_sampler, args=(6390, redis_samples, stop),
                             daemon=True).start()
            url, model = "http://127.0.0.1:8080/v1/chat/completions", "cheap"
            client = ["--idempotency", "--drop-rate", "0.05", "--client-retries", "2"]
        else:
            url, model = "http://127.0.0.1:9001/v1/chat/completions", "claude-haiku-5-5"
            client = []
        time.sleep(1.0)
        cont = contention_snapshot(set(sum((stack.pids(n) for n in stack.procs), [])))
        out = raw / f"{label}.jsonl"
        print(f"[soak] {label} rate={rate} duration={duration}s gateway={gateway} "
              f"other_cpu={cont['other_cpu_pct_total']}% power={power_before}", flush=True)
        meta, samples = run_loadgen(
            ["--url", url, "--model", model, "--rate", str(rate), "--duration", str(duration),
             "--procs", "6", "--seed", f"soak-{label}", "--client-timeout", "60",
             "--max-inflight", "6000", *client], stack, groups, out)
        stats = gw_stats() if gateway else None
    finally:
        stop.set()
        stack.stop()
    (raw / f"{label}.samples.json").write_text(json.dumps(samples))
    (raw / f"{label}.redis.json").write_text(json.dumps(redis_samples))
    return {"label": label, "meta": meta, "contention_before": cont, "gateway_stats_one_worker": stats,
            "power_before": power_before, "power_after": power_source()}


def analyze(tag: str, label: str, run_info: dict, window_s: float = 600.0) -> dict:
    raw = RAW / tag
    meta = run_info["meta"]
    start = meta["start_at"]
    recs = []
    metas = []
    with open(raw / f"{label}.jsonl") as f:
        for line in f:
            r = json.loads(line)
            (metas if r.get("_meta") else recs).append(r)
    seeds = sorted({r["seed"] for r in recs})
    intended = _intended_ttft(seeds)
    by_logical = defaultdict(list)
    for r in recs:
        by_logical[r.get("logical_id") or r["seed"]].append(r)
    logical_ok = sum(1 for rs in by_logical.values()
                     if any(x.get("status") == 200 and x.get("complete") and not x.get("error") for x in rs))
    ok_first = [r for r in recs if r.get("client_attempt", 0) == 0 and r.get("status") == 200
                and r.get("ttft") is not None and r.get("x-gateway-attempts", "1") == "1"]
    over = np.array([r["ttft"] - intended[r["seed"]] for r in ok_first])
    win = defaultdict(list)
    win_n = Counter()
    win_ok = Counter()
    for r in recs:
        k = int((r["scheduled"] - start) // window_s)
        win_n[k] += 1
        win_ok[k] += bool(r.get("status") == 200 and r.get("complete") and not r.get("error"))
    for r in ok_first:
        win[int((r["scheduled"] - start) // window_s)].append(r["ttft"] - intended[r["seed"]])
    samples = json.loads((raw / f"{label}.samples.json").read_text())
    redis_s = json.loads((raw / f"{label}.redis.json").read_text())
    series = []
    for k in sorted(win_n):
        a, b = start + k * window_s, start + (k + 1) * window_s
        ss = [x for x in samples if a <= x["t"] < b]
        rr = [x for x in redis_s if a <= x["t"] < b and "used_memory_mb" in x]
        o = np.array(win.get(k, []))
        row = {"window": k, "t_start_s": k * window_s, "http_requests": win_n[k],
               "http_success_rate": win_ok[k] / win_n[k] if win_n[k] else None}
        for q in QS:
            row[f"overhead_p{q}_ms"] = float(np.percentile(o, q)) * 1000 if o.size else None
        for g in ("gateway", "mock", "loadgen", "redis"):
            v = [x.get(f"{g}_cpu_pct") for x in ss if f"{g}_cpu_pct" in x]
            m = [x.get(f"{g}_rss_mb") for x in ss if f"{g}_rss_mb" in x]
            if v:
                row[f"{g}_cpu_mean"] = float(np.mean(v))
                row[f"{g}_rss_mb_mean"] = float(np.mean(m))
                row[f"{g}_rss_mb_max"] = float(np.max(m))
        row["system_cpu_mean"] = float(np.mean([x["system_cpu_pct"] for x in ss])) if ss else None
        row["other_cpu_est_mean"] = float(np.mean([x["other_cpu_pct_est"] for x in ss
                                                   if "other_cpu_pct_est" in x])) if ss else None
        if rr:
            row["redis_used_memory_mb_max"] = max(x["used_memory_mb"] for x in rr)
            row["redis_keys_max"] = max(x["keys"] for x in rr)
        series.append(row)
    # Billing at the providers.
    billed = Counter()
    faults = Counter()
    billed_recs = 0
    ledger = raw / f"{label}.ledger"
    if ledger.exists():
        for fp in ledger.glob("*.jsonl"):
            with open(fp) as f:
                for line in f:
                    x = json.loads(line)
                    if x.get("billed"):
                        billed[x["client_request_id"]] += 1
                        billed_recs += 1
                    elif x.get("fault"):
                        faults[x["fault"]] += 1
    dup = sum(1 for v in billed.values() if v > 1)
    errors = Counter(r["error"] for r in recs if r.get("error"))
    summary = {
        "label": label, "rate": meta["args"]["rate"], "duration_s": meta["args"]["duration"],
        "logical_requests": len(by_logical), "http_requests": len(recs),
        "logical_success_rate": logical_ok / len(by_logical) if by_logical else None,
        "client_errors_all_attempts": dict(errors),
        "client_retries": sum(1 for r in recs if r.get("client_attempt", 0) > 0),
        "idempotent_replays_seen": sum(1 for r in recs if r.get("x-gateway-idempotent-replay") == "true"),
        "overhead_first_attempt_single_upstream_attempt": {
            "n": int(over.size), **{f"p{q}_ms": float(np.percentile(over, q)) * 1000 for q in QS},
            "mean_ms": float(over.mean()) * 1000} if over.size else None,
        "upstream_faults_injected": dict(faults),
        "upstream_billed_records": billed_recs,
        "billed_logical_ids": len(billed),
        "duplicate_billed_logical_ids": dup,
        "peak_inflight": sum(m["peak_inflight"] for m in metas),
        "redis_used_memory_mb_max": max((x["used_memory_mb"] for x in redis_s if "used_memory_mb" in x),
                                        default=None),
        "redis_evicted_keys_max": max((x["evicted_keys"] for x in redis_s if "evicted_keys" in x),
                                      default=None),
        "series_window_s": window_s,
        **{k: v for k, v in run_info.items() if k != "meta"},
        "loadgen_args": meta["args"],
    }
    RES.mkdir(parents=True, exist_ok=True)
    (RES / tag).mkdir(exist_ok=True)
    (RES / tag / f"{label}.summary.json").write_text(json.dumps(summary, indent=2))
    (RES / tag / f"{label}.timeseries.json").write_text(json.dumps(series, indent=2))
    # 1% deterministic sample of raw client records, compressed, for anyone re-checking.
    with gzip.open(RES / tag / f"{label}.sample1pct.jsonl.gz", "wt") as g:
        for r in recs:
            if hash_mod(r["seed"]) == 0:
                g.write(json.dumps(r) + "\n")
    return summary


def hash_mod(seed: str, m: int = 100) -> int:
    import zlib

    return zlib.crc32(seed.encode()) % m


def cmd_soak(a) -> None:
    (RES / a.tag).mkdir(parents=True, exist_ok=True)
    (RES / a.tag / "machine.json").write_text(json.dumps(machine_info(), indent=2))
    if a.calibrate > 0:
        info = _run(a.tag, "direct-calibration", a.rate, a.calibrate, gateway=False)
        s = analyze(a.tag, "direct-calibration", info)
        print(json.dumps(s["overhead_first_attempt_single_upstream_attempt"]), flush=True)
    if a.duration > 0:
        info = _run(a.tag, "soak-4workers", a.rate, a.duration, gateway=True)
        s = analyze(a.tag, "soak-4workers", info)
        print(json.dumps({k: s[k] for k in ("logical_requests", "http_requests", "logical_success_rate",
                                            "duplicate_billed_logical_ids")}), flush=True)


def cmd_soak_analyze(a) -> None:
    raw = RAW / a.tag
    for label in a.labels.split(","):
        meta = json.loads((raw / f"{label}.jsonl.meta.json").read_text())
        prev = RES / a.tag / f"{label}.summary.json"
        info = {"meta": meta}
        if prev.exists():
            old = json.loads(prev.read_text())
            info.update({k: old[k] for k in ("contention_before", "gateway_stats_one_worker",
                                             "power_before", "power_after") if k in old})
        s = analyze(a.tag, label, info)
        print(label, s["logical_requests"], s["logical_success_rate"])


def add_parsers(sub) -> None:
    p = sub.add_parser("soak")
    p.add_argument("--rate", type=float, default=90.0)
    p.add_argument("--duration", type=float, default=11700.0)
    p.add_argument("--calibrate", type=float, default=600.0)
    p.add_argument("--tag", default="main")
    p = sub.add_parser("soak-analyze")
    p.add_argument("--labels", default="direct-calibration,soak-4workers")
    p.add_argument("--tag", default="main")


def dispatch(a) -> bool:
    fn = {"soak": cmd_soak, "soak-analyze": cmd_soak_analyze}.get(a.cmd)
    if fn is None:
        return False
    fn(a)
    return True
