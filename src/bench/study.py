"""Study runner. Each subcommand writes raw output and a summary under results/.

  python -m bench.study env
  python -m bench.study a [--levels 100,500,1000] [--duration 60]
  python -m bench.study b
  python -m bench.study c-prepare | c-run | c-qqp | c-cost
  python -m bench.study d
  python -m bench.study smoke   (Claude Code CLI, <= 20 real calls)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import yaml

from . import analyze
from .stack import PY, ROOT, Sampler, Stack, contention_snapshot, machine_info, raise_fd_limit

RESULTS = ROOT / "results"
BASE_CFG = ROOT / "configs" / "gateway.yaml"


def stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))


def gw_config(out: Path, **overrides) -> Path:
    cfg = yaml.safe_load(BASE_CFG.read_text())
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            for kk, vv in v.items():
                if isinstance(vv, dict) and isinstance(cfg[k].get(kk), dict):
                    cfg[k][kk] = {**cfg[k][kk], **vv}
                else:
                    cfg[k][kk] = vv
        else:
            cfg[k] = v
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


def run_loadgen(args: list[str], stack: Stack | None, groups: dict, out: Path) -> tuple[dict, list]:
    proc = subprocess.Popen([PY, "-m", "bench.loadgen", *args, "--out", str(out)], cwd=ROOT)
    sampler = Sampler({**groups, "loadgen": lambda: _tree(proc.pid)})
    sampler.start()
    rc = proc.wait()
    samples = sampler.stop()
    if rc != 0:
        raise RuntimeError(f"loadgen failed rc={rc}")
    meta = json.loads(Path(str(out) + ".meta.json").read_text())
    return meta, samples


def _tree(pid: int) -> list[int]:
    import psutil

    try:
        p = psutil.Process(pid)
        return [pid] + [c.pid for c in p.children(recursive=True)]
    except psutil.NoSuchProcess:
        return []



def gw_stats(port: int = 8080) -> dict:
    import urllib.request

    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/gateway/stats", timeout=10) as r:
        return json.loads(r.read())


# ---------------------------------------------------------------------- env


def cmd_env(a) -> None:
    out = RESULTS / "env"
    info = machine_info()
    info["captured_at"] = datetime.now(UTC).isoformat()
    info["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                        text=True).stdout.strip()
    write_json(out / "machine.json", info)
    freeze = subprocess.run(["uv", "pip", "freeze", "--python", PY], capture_output=True,
                            text=True).stdout
    (out / "pip-freeze.txt").write_text(freeze)
    print(json.dumps(info, indent=2))


# ------------------------------------------------------------------ study A


def cmd_a(a) -> None:
    raise_fd_limit()
    levels = [int(x) for x in a.levels.split(",")]
    run_dir = RESULTS / "A" / (a.tag or stamp())
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = gw_config(run_dir / "gateway.yaml", telemetry={"exporter": a.telemetry})
    settings = {"levels": levels, "duration_s": a.duration, "warmup_s": a.warmup, "ramp_s": a.ramp,
                "loadgen_procs": a.procs, "mock_workers": a.mock_workers,
                "gateway_workers": 1, "telemetry": a.telemetry, "max_tokens": 1024,
                "mock_profile": "configs/mock-realistic.yaml", "modes": a.modes.split(",")}
    write_json(run_dir / "settings.json", settings)
    summary = {"settings": settings, "machine": machine_info(), "runs": []}
    for level in levels:
        for mode in settings["modes"]:
            stack = Stack(run_dir / "logs" / f"{mode}-{level}")
            try:
                stack.mock("mock-a", 9001, "configs/mock-realistic.yaml", a.mock_workers)
                groups = {"mock": lambda s=stack: s.pids("mock-a")}
                if mode == "gateway":
                    stack.mock("mock-b", 9002, "configs/mock-realistic.yaml", 1)
                    stack.gateway(cfg)
                    groups["gateway"] = lambda s=stack: s.pids("gateway")
                    url, model = "http://127.0.0.1:8080/v1/chat/completions", "cheap"
                else:
                    url, model = "http://127.0.0.1:9001/v1/chat/completions", "claude-haiku-5-5"
                time.sleep(1.0)
                ours = set(sum((stack.pids(n) for n in stack.procs), []))
                cont = contention_snapshot(ours)
                out = run_dir / f"{mode}-c{level}.jsonl"
                print(f"[A] {mode} c={level} other_cpu={cont['other_cpu_pct_total']}%", flush=True)
                meta, samples = run_loadgen(
                    ["--url", url, "--model", model, "--concurrency", str(level),
                     "--duration", str(a.duration), "--ramp", str(a.ramp), "--procs", str(a.procs),
                     "--seed", "studyA"], stack, groups, out)
                write_json(run_dir / f"{mode}-c{level}.samples.json", samples)
                s = analyze.summarize_load(out, a.warmup)
                s["mode"] = mode
                s["resources"] = analyze.summarize_samples(samples, meta["start_at"], a.warmup,
                                                           a.duration)
                s["contention_before"] = cont
                if mode == "gateway":
                    s["gateway_stats"] = gw_stats()
                summary["runs"].append(s)
                print(f"    rps={s['rps_completed']:.1f} ttft_p50={s['ttft_s']['p50']} "
                      f"p99={s['ttft_s']['p99']} errors={s['errors']}", flush=True)
            finally:
                stack.stop()
            time.sleep(3)
        d = run_dir / f"direct-c{level}.jsonl"
        g = run_dir / f"gateway-c{level}.jsonl"
        if d.exists() and g.exists():
            summary.setdefault("paired", {})[str(level)] = analyze.paired_overhead(d, g, a.warmup)
        write_json(run_dir / "summary.json", summary)
    print(f"[A] done: {run_dir}")


# ------------------------------------------------------------------ study B


def cmd_b(a) -> None:
    raise_fd_limit()
    from .stack import require_ac

    power = require_ac()
    run_dir = RESULTS / "B" / (a.tag or stamp())
    run_dir.mkdir(parents=True, exist_ok=True)
    scenarios = [
        # name, error_rate, fallback, idempotency(server), client flags
        ("baseline_0pct_fallback_on", 0.0, True, True, []),
        ("err10_fallback_off", 0.10, False, True, []),
        ("err10_fallback_on", 0.10, True, True, []),
        ("err10_drop5_retry_idem_off", 0.10, True, False,
         ["--drop-rate", "0.05", "--client-retries", "2", "--client-timeout", "30"]),
        ("err10_drop5_retry_idem_on", 0.10, True, True,
         ["--drop-rate", "0.05", "--client-retries", "2", "--client-timeout", "30",
          "--idempotency"]),
    ]
    if a.only:
        scenarios = [s for s in scenarios if s[0] in a.only.split(",")]
    settings = {"concurrency": a.concurrency, "duration_s": a.duration, "error_mix": "429:500:timeout "
                "= 1:1:1 (before first byte)", "gateway_ttft_timeout_s": 2.0, "mock_hang_s": 60,
                "max_attempts": 3, "backoff": "full jitter, base 0.05 s, cap 1 s",
                "retry_budget": "ratio 0.2, floor 10/s, max 100", "scenarios": [s[0] for s in scenarios],
                "providers": "mock-a (OpenAI format) then mock-b (Anthropic format), same profile",
                "power_at_start": power}
    write_json(run_dir / "settings.json", settings)
    summary = {"settings": settings, "runs": []}
    for name, err, fallback, idem, client in scenarios:
        ledger = run_dir / f"{name}.ledger"
        cfg = gw_config(run_dir / f"{name}.gateway.yaml",
                        resilience={"fallback_enabled": fallback},
                        idempotency={"enabled": idem},
                        cache={"exact_enabled": False},
                        telemetry={"exporter": "counting"})
        stack = Stack(run_dir / "logs" / name)
        try:
            for nm, port in (("mock-a", 9001), ("mock-b", 9002)):
                stack.mock(nm, port, "configs/mock-realistic.yaml", 2, ledger,
                           ["--error-rate", str(err), "--hang-s", "60"])
            stack.gateway(cfg)
            groups = {"gateway": lambda s=stack: s.pids("gateway")}
            out = run_dir / f"{name}.jsonl"
            print(f"[B] {name}", flush=True)
            meta, samples = run_loadgen(
                ["--url", "http://127.0.0.1:8080/v1/chat/completions", "--model", "cheap",
                 "--concurrency", str(a.concurrency), "--duration", str(a.duration), "--ramp", "2",
                 "--procs", "2", "--seed", "studyB", *client], stack, groups, out)
            stats = gw_stats()
        finally:
            stack.stop()
        s = summarize_b(out, ledger, stats)
        s["name"] = name
        s["error_rate"] = err
        s["fallback"] = fallback
        s["idempotency"] = idem
        s["client_flags"] = client
        summary["runs"].append(s)
        print(json.dumps({k: s[k] for k in ("logical_success_rate", "duplicate_billed_logical",
                                            "first_attempt_success_rate")}), flush=True)
        write_json(run_dir / "summary.json", summary)
        time.sleep(3)
    print(f"[B] done: {run_dir}")


def summarize_b(out: Path, ledger_dir: Path, stats: dict) -> dict:
    from collections import Counter, defaultdict

    recs = analyze.load_jsonl(out)
    by_logical: dict[str, list] = defaultdict(list)
    for r in recs:
        by_logical[r["logical_id"]].append(r)
    logical_ok = sum(1 for rs in by_logical.values() if any(analyze.ok(r) for r in rs))
    first = [rs[0] for rs in by_logical.values()]
    first_ok = sum(1 for r in first if analyze.ok(r))
    good = [r for r in recs if analyze.ok(r)]
    attempts_hist = Counter(r.get("x-gateway-attempts") for r in good)
    billed = []
    faults = Counter()
    for f in sorted(ledger_dir.glob("*.jsonl")):
        for line in f.read_text().splitlines():
            x = json.loads(line)
            if x.get("billed"):
                billed.append(x)
            elif x.get("fault"):
                faults[x["fault"]] += 1
    per_logical = Counter(x["client_request_id"] for x in billed)
    dup_ids = [k for k, v in per_logical.items() if v > 1]
    extra_calls = sum(v - 1 for v in per_logical.values() if v > 1)
    # Extra billed tokens: everything billed for a logical id beyond its largest single record.
    by_id = defaultdict(list)
    for x in billed:
        by_id[x["client_request_id"]].append(x)
    extra_in = extra_out = 0
    for _k, xs in by_id.items():
        if len(xs) > 1:
            xs = sorted(xs, key=lambda x: x["output_tokens"], reverse=True)
            extra_in += sum(x["input_tokens"] for x in xs[1:])
            extra_out += sum(x["output_tokens"] for x in xs[1:])
    attempts_total = sum(faults.values()) + len(billed)
    return {
        "logical_requests": len(by_logical),
        "http_requests": len(recs),
        "logical_success_rate": logical_ok / len(by_logical),
        "first_attempt_success_rate": first_ok / len(first),
        "client_errors_first_attempt": dict(Counter(r["error"] for r in first if r.get("error"))),
        "ttft_s_success": analyze.pct([r["ttft"] for r in good]),
        "total_s_success": analyze.pct([r["total"] for r in good]),
        "ttft_s_by_gateway_attempts": {k: analyze.pct([r["ttft"] for r in good
                                                       if r.get("x-gateway-attempts") == k])
                                       for k in sorted(attempts_hist, key=str)},
        "gateway_attempts_hist_success": dict(attempts_hist),
        "upstream_faults_injected": dict(faults),
        "upstream_calls_total": attempts_total,
        "upstream_fault_rate_observed": sum(faults.values()) / attempts_total if attempts_total else None,
        "billed_upstream_records": len(billed),
        "billed_logical_ids": len(per_logical),
        "duplicate_billed_logical": len(dup_ids),
        "duplicate_extra_billed_calls": extra_calls,
        "duplicate_extra_input_tokens": extra_in,
        "duplicate_extra_output_tokens": extra_out,
        "idempotent_replays_seen_by_client": sum(1 for r in recs
                                                 if r.get("x-gateway-idempotent-replay") == "true"),
        "gateway_stats": stats,
    }


# ------------------------------------------------------------------ study D


def cmd_d(a) -> None:
    raise_fd_limit()
    run_dir = RESULTS / "D" / (a.tag or stamp())
    run_dir.mkdir(parents=True, exist_ok=True)
    over = {"cache": {"exact_enabled": False}}
    if a.workers > 1:
        over["state"] = {"backend": "redis", "redis_url": "redis://127.0.0.1:6390/0"}
    cfg = gw_config(run_dir / "gateway.yaml", **over)
    stack = Stack(run_dir / "logs")
    try:
        stack.mock("mock-a", 9001, "configs/mock-instant.yaml", 2)
        stack.mock("mock-b", 9002, "configs/mock-instant.yaml", 1)
        if a.workers > 1:
            stack.redis(6390)
        stack.gateway(cfg, workers=a.workers)
        res = asyncio.run(_burst(a))
        res["gateway_stats"] = gw_stats()
    finally:
        stack.stop()
    write_json(run_dir / "raw.json", res["raw"])
    res.pop("raw")
    res["settings"] = {"tenant": "burst-tenant", "rate_per_s": 50, "burst": 100,
                       "burst_requests": a.burst, "sustained_rps": a.rps,
                       "sustained_s": a.sustain, "quiet_tenant_rps": 10,
                       "mock_profile": "configs/mock-instant.yaml", "stream": False,
                       "gateway_workers": a.workers,
                       "state_backend": "redis" if a.workers > 1 else "memory"}
    write_json(run_dir / "summary.json", res)
    print(json.dumps({k: v for k, v in res.items() if k != "gateway_stats"}, indent=2))


async def _burst(a) -> dict:
    import aiohttp

    url = "http://127.0.0.1:8080/v1/chat/completions"
    body = json.dumps({"model": "cheap", "messages": [{"role": "user", "content": "hi"}],
                       "max_tokens": 16}).encode()
    raw: list[dict] = []
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn) as s:
        async def one(tenant: str, phase: str) -> None:
            t = time.time()
            async with s.post(url, data=body, headers={"x-tenant": tenant,
                                                       "content-type": "application/json"}) as r:
                await r.read()
                raw.append({"tenant": tenant, "phase": phase, "t_send": t, "status": r.status,
                            "admit_ts": r.headers.get("x-gateway-admit-ts"),
                            "reject_ts": r.headers.get("x-gateway-reject-ts"),
                            "retry_after": r.headers.get("retry-after"),
                            "reset_s": r.headers.get("x-ratelimit-reset-s")})

        async def quiet(stop: float) -> None:
            tasks = []
            while time.time() < stop:
                tasks.append(asyncio.create_task(one("quiet-tenant", "quiet")))
                await asyncio.sleep(0.1)
            await asyncio.gather(*tasks)

        # Warm the connection pool a little with the quiet tenant only.
        t0 = time.time()
        stop = t0 + 1 + a.sustain + 1
        qt = asyncio.create_task(quiet(stop))
        await asyncio.sleep(0.5)
        burst_start = time.time()
        await asyncio.gather(*[one("burst-tenant", "burst") for _ in range(a.burst)])
        burst_end = time.time()
        tasks = []
        interval = 1.0 / a.rps
        sustain_start = time.time()
        k = 0
        while time.time() < sustain_start + a.sustain:
            target = sustain_start + k * interval
            d = target - time.time()
            if d > 0:
                await asyncio.sleep(d)
            tasks.append(asyncio.create_task(one("burst-tenant", "sustained")))
            k += 1
        await asyncio.gather(*tasks)
        sustain_end = time.time()
        await qt
        # Retry-After check: wait what the last rejection said, then try once.
        rejected = [r for r in raw if r["status"] == 429 and r["tenant"] == "burst-tenant"]
        ra = float(rejected[-1]["retry_after"]) if rejected else 0
        await asyncio.sleep(ra)
        await one("burst-tenant", "after_retry_after")
    return analyze_burst(raw, burst_start, burst_end, sustain_start, sustain_end, a)


def analyze_burst(raw, burst_start, burst_end, sustain_start, sustain_end, a) -> dict:
    rate, burst = 50.0, 100.0
    bt = [r for r in raw if r["tenant"] == "burst-tenant" and r["phase"] in ("burst", "sustained")]
    admitted = sorted(float(r["admit_ts"]) for r in bt if r["status"] == 200)
    decisions = sorted([float(r["admit_ts"] or r["reject_ts"]) for r in bt
                        if (r["admit_ts"] or r["reject_ts"])])
    first_decision = decisions[0]
    last_decision = decisions[-1]
    elapsed = last_decision - first_decision
    bound_total = burst + rate * elapsed
    # Sliding windows: for every admitted request i, count admissions in [t_i, t_i + w].
    import bisect

    worst = {}
    for w in (0.1, 0.5, 1.0, 2.0, 5.0):
        mx = 0
        for i, t in enumerate(admitted):
            j = bisect.bisect_right(admitted, t + w)
            mx = max(mx, j - i)
        worst[str(w)] = {"max_admitted": mx, "bound_burst_plus_rate_w": burst + rate * w}
    burst_phase = [r for r in bt if r["phase"] == "burst"]
    sus = [r for r in bt if r["phase"] == "sustained"]
    quiet = [r for r in raw if r["tenant"] == "quiet-tenant"]
    after = [r for r in raw if r["phase"] == "after_retry_after"]
    ra_vals = [int(r["retry_after"]) for r in bt if r["status"] == 429 and r["retry_after"]]
    return {
        "burst_phase": {"sent": len(burst_phase),
                        "admitted": sum(r["status"] == 200 for r in burst_phase),
                        "rejected_429": sum(r["status"] == 429 for r in burst_phase),
                        "other_status": sum(r["status"] not in (200, 429) for r in burst_phase),
                        "wall_s": burst_end - burst_start},
        "sustained_phase": {"sent": len(sus), "admitted": sum(r["status"] == 200 for r in sus),
                            "rejected_429": sum(r["status"] == 429 for r in sus),
                            "wall_s": sustain_end - sustain_start,
                            "admitted_per_s": sum(r["status"] == 200 for r in sus)
                            / (sustain_end - sustain_start)},
        "total_admitted": len(admitted),
        "decision_span_s": elapsed,
        "theoretical_max_admitted": bound_total,
        "admitted_over_bound": len(admitted) - bound_total,
        "sliding_window_check": worst,
        "quiet_tenant": {"sent": len(quiet), "rejected_429": sum(r["status"] == 429 for r in quiet),
                         "other_errors": sum(r["status"] not in (200, 429) for r in quiet)},
        "retry_after_values_seen": sorted(set(ra_vals)),
        "request_after_waiting_retry_after": [r["status"] for r in after],
        "raw": raw,
    }


# ------------------------------------------------------------------- smoke


def cmd_smoke(a) -> None:
    """Real upstream through the Claude Code CLI. At most `n` calls (hard cap 20)."""
    n = min(a.n, 20)
    run_dir = RESULTS / "smoke" / (a.tag or stamp())
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = gw_config(run_dir / "gateway.yaml", telemetry={"exporter": "console"},
                    cache={"exact_enabled": False})
    stack = Stack(run_dir / "logs")
    prompts = ["Name three primary colours. One line.",
               "What is 17 times 23? Answer with the number only.",
               "Give one word that rhymes with 'gateway'.",
               "In one sentence, what is a token bucket rate limiter?",
               "Translate 'good morning' into French. Answer only the translation."]
    rows = []
    try:
        stack.mock("mock-a", 9001, "configs/mock-instant.yaml", 1)
        stack.mock("mock-b", 9002, "configs/mock-instant.yaml", 1)
        stack.gateway(cfg)
        import urllib.request

        for i in range(n):
            api = "openai" if i % 2 == 0 else "anthropic"
            path = "/v1/chat/completions" if api == "openai" else "/v1/messages"
            body = {"model": "claude-haiku-real", "max_tokens": 200, "stream": True,
                    "messages": [{"role": "user", "content": prompts[i % len(prompts)]}]}
            req = urllib.request.Request("http://127.0.0.1:8080" + path,
                                         data=json.dumps(body).encode(),
                                         headers={"content-type": "application/json"})
            t0 = time.perf_counter()
            ttft = None
            text = []
            status = None
            cost = None
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    status = r.status
                    for line in r:
                        if line.startswith(b"data: {"):
                            obj = json.loads(line[6:])
                            t = None
                            if api == "openai":
                                for ch in obj.get("choices") or ():
                                    t = (ch.get("delta") or {}).get("content")
                            elif obj.get("type") == "content_block_delta":
                                t = obj["delta"]["text"]
                            if t:
                                ttft = ttft or (time.perf_counter() - t0)
                                text.append(t)
                        elif line.startswith(b": x-gateway-cost-usd="):
                            cost = float(line.split(b"=")[1])
            except Exception as e:  # noqa: BLE001
                status = f"error: {e}"
            rows.append({"i": i, "api": api, "prompt": body["messages"][0]["content"],
                         "status": status, "ttft_s": ttft, "total_s": time.perf_counter() - t0,
                         "text": "".join(text), "gateway_cost_usd": cost})
            print(rows[-1], flush=True)
        stats = gw_stats()
    finally:
        stack.stop()
    write_json(run_dir / "smoke.json", {"calls": len(rows), "rows": rows, "gateway_stats": stats,
                                        "note": "TTFT includes Claude Code CLI process start-up; "
                                                "cost uses the gateway price table, not a real bill"})
    print(f"[smoke] done: {run_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="bench.study")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("env")
    pa = sub.add_parser("a")
    pa.add_argument("--levels", default="100,250,500,750,1000")
    pa.add_argument("--modes", default="direct,gateway")
    pa.add_argument("--duration", type=float, default=60)
    pa.add_argument("--warmup", type=float, default=15)
    pa.add_argument("--ramp", type=float, default=5)
    pa.add_argument("--procs", type=int, default=4)
    pa.add_argument("--mock-workers", type=int, default=4)
    pa.add_argument("--telemetry", default="counting")
    pa.add_argument("--tag")
    pb = sub.add_parser("b")
    pb.add_argument("--concurrency", type=int, default=100)
    pb.add_argument("--duration", type=float, default=90)
    pb.add_argument("--only")
    pb.add_argument("--tag")
    pd = sub.add_parser("d")
    pd.add_argument("--burst", type=int, default=1000)
    pd.add_argument("--rps", type=float, default=200)
    pd.add_argument("--sustain", type=float, default=10)
    pd.add_argument("--workers", type=int, default=1)
    pd.add_argument("--tag")
    ps = sub.add_parser("smoke")
    ps.add_argument("--n", type=int, default=10)
    ps.add_argument("--tag")
    from . import cache1m, cache_study, soak, study2

    cache_study.add_parsers(sub)
    study2.add_parsers(sub)
    soak.add_parsers(sub)
    cache1m.add_parsers(sub)
    a = ap.parse_args()
    if a.cmd.startswith("c-"):
        cache_study.dispatch(a)
    elif study2.dispatch(a) or soak.dispatch(a) or cache1m.dispatch(a):
        pass
    else:
        {"env": cmd_env, "a": cmd_a, "b": cmd_b, "d": cmd_d, "smoke": cmd_smoke}[a.cmd](a)


if __name__ == "__main__":
    main()

