"""Round 2 of the study: multiple workers, repeats, and an open-loop load test.

  python -m bench.study a2 --round 1 [--plan sweep,repeat] [--levels ...]
  python -m bench.study a2-report
  python -m bench.study open --rates 150,200,250 --modes direct,mem1,redis4 [--tag ...]
  python -m bench.study open-report

Gateway modes:
  direct  load generator straight to the mock (reference)
  mem1    1 worker, in-memory state (the default single-process gateway)
  redisN  N workers, shared state in Redis (N = 1, 2, 4)
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from . import analyze
from .stack import Stack, contention_snapshot, machine_info, power_source, raise_fd_limit, require_ac

RESULTS = Path(__file__).resolve().parents[2] / "results"
MOCK_PROFILE = "configs/mock-realistic.yaml"
LOADGEN_PROCS = 6
MOCK_WORKERS = 6
DURATION, WARMUP, RAMP = 60.0, 15.0, 5.0


def _gw_cfg(run_dir: Path, mode: str, label: str) -> tuple[Path | None, int]:
    from .study import gw_config

    if mode == "direct":
        return None, 0
    workers = int(mode[-1])
    over = {"telemetry": {"exporter": "counting"}}
    if mode.startswith("redis"):
        over["state"] = {"backend": "redis", "redis_url": "redis://127.0.0.1:6390/0"}
    return gw_config(run_dir / "configs" / f"{label}.gateway.yaml", **over), workers


def run_one(run_dir: Path, label: str, mode: str, level: int | None = None,
            rate: float | None = None) -> dict:
    """One measured run. Closed loop at `level` streams, or open loop at `rate` req/s."""
    from .study import gw_stats, run_loadgen

    raise_fd_limit(65536)
    power_before = require_ac()
    cfg, workers = _gw_cfg(run_dir, mode, label)
    stack = Stack(run_dir / "logs" / label)
    try:
        stack.mock("mock-a", 9001, MOCK_PROFILE, MOCK_WORKERS)
        groups = {"mock": lambda: stack.pids("mock-a")}
        if mode == "direct":
            url, model = "http://127.0.0.1:9001/v1/chat/completions", "claude-haiku-5-5"
        else:
            stack.mock("mock-b", 9002, MOCK_PROFILE, 1)
            if mode.startswith("redis"):
                stack.redis(6390)
                groups["redis"] = lambda: stack.pids("redis")
            stack.gateway(cfg, workers=workers)
            groups["gateway"] = lambda: stack.pids("gateway")
            url, model = "http://127.0.0.1:8080/v1/chat/completions", "cheap"
        time.sleep(1.0)
        ours = set(sum((stack.pids(n) for n in stack.procs), []))
        cont = contention_snapshot(ours)
        out = run_dir / f"{label}.jsonl"
        args = ["--url", url, "--model", model, "--duration", str(DURATION), "--procs",
                str(LOADGEN_PROCS)]
        if rate:
            args += ["--rate", str(rate), "--seed", "open", "--client-timeout", "60",
                     "--max-inflight", "6000"]
        else:
            args += ["--concurrency", str(level), "--ramp", str(RAMP), "--seed", "studyA"]
        print(f"[{run_dir.name}] {label} other_cpu={cont['other_cpu_pct_total']}%", flush=True)
        meta, samples = run_loadgen(args, stack, groups, out)
        stats = gw_stats() if mode != "direct" else None
    finally:
        stack.stop()
    (run_dir / f"{label}.samples.json").write_text(json.dumps(samples))
    s = analyze.summarize_open(out, WARMUP) if rate else analyze.summarize_load(out, WARMUP)
    s.update({"label": label, "mode": mode, "workers": workers, "level": level, "rate": rate,
              "resources": analyze.summarize_samples(samples, meta["start_at"], WARMUP, DURATION),
              "contention_before": cont, "gateway_stats_one_worker": stats,
              "power_before": power_before, "power_after": power_source()})
    (run_dir / f"{label}.summary.json").write_text(json.dumps(s, indent=2))
    lg = s["resources"].get("loadgen_cpu_pct", {})
    t = s["ttft_s"]
    print(f"    rps={s.get('rps_completed', s.get('completed_rps')):.1f} ttft p50={t['p50']} "
          f"p99={t['p99']} lg_cpu={lg} errors={s['errors']}", flush=True)
    time.sleep(3)
    return s


# --------------------------------------------------------------------- A2


def cmd_a2(a) -> None:
    run_dir = RESULTS / "A2" / a.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    settings = {"duration_s": DURATION, "warmup_s": WARMUP, "ramp_s": RAMP,
                "loadgen_procs": LOADGEN_PROCS, "mock_workers": MOCK_WORKERS,
                "mock_profile": MOCK_PROFILE, "telemetry": "counting",
                "redis": "fresh redis-server per run on :6390, no persistence, allkeys-lru 1gb"}
    (run_dir / "settings.json").write_text(json.dumps(settings, indent=2))
    if not (run_dir / "machine.json").exists():
        (run_dir / "machine.json").write_text(json.dumps(machine_info(), indent=2))
    plan = a.plan.split(",")
    levels = [int(x) for x in a.levels.split(",")]
    runs: list[tuple[str, int]] = []
    for lvl in levels:
        runs.append(("direct", lvl))
        if "repeat" in plan:
            if lvl in (500, 750):
                runs.append(("mem1", lvl))
            if lvl in (1000, 2000):
                runs.append(("redis4", lvl))
        if "sweep" in plan and lvl in (500, 1000, 2000):
            for m in ("redis1", "redis2") + (("redis4",) if lvl == 500 else ()):
                runs.append((m, lvl))
    for mode, lvl in runs:
        label = f"r{a.round}-{mode}-c{lvl}"
        if (run_dir / f"{label}.summary.json").exists():
            continue
        run_one(run_dir, label, mode, level=lvl)


def _load_summaries(run_dir: Path) -> dict[str, dict]:
    return {p.name[: -len(".summary.json")]: json.loads(p.read_text())
            for p in run_dir.glob("*.summary.json")}


def cmd_a2_report(a) -> None:
    run_dir = RESULTS / "A2" / a.tag
    sums = _load_summaries(run_dir)
    rows = []
    for label, s in sorted(sums.items()):
        rnd, mode, lvl = label.split("-")
        lvl_n = int(lvl[1:])
        with analyze.open_any(run_dir / f"{label}.samples.json") as fh:
            samples = json.load(fh)
        meta = json.loads((run_dir / f"{label}.jsonl.meta.json").read_text())
        lo, hi = meta["start_at"] + WARMUP, meta["start_at"] + DURATION
        win = [x for x in samples if lo <= x["t"] <= hi]
        others = [x["system_cpu_pct"] * 10 - sum(v for k, v in x.items()
                                                  if k.endswith("_cpu_pct") and k != "system_cpu_pct"
                                                  and "max_proc" not in k and k != "other_cpu_pct_est")
                  for x in win]
        row = {"other_cpu_during_mean": statistics.fmean(others) if others else None,
               "label": label, "round": int(rnd[1:]), "mode": mode, "level": lvl_n,
               "rps": s["rps_completed"], "ttft": s["ttft_s"], "total": s["total_s"],
               "errors": s["errors"], "resources": s["resources"],
               "other_cpu_before": s["contention_before"]["other_cpu_pct_total"]}
        d = run_dir / f"{rnd}-direct-{lvl}.jsonl"
        if mode != "direct" and (d.exists() or Path(str(d) + ".gz").exists()):
            row["paired"] = analyze.paired_overhead(d, run_dir / f"{label}.jsonl", WARMUP)
            row["direct_rps"] = sums[f"{rnd}-direct-{lvl}"]["rps_completed"]
        rows.append(row)
    # Repeats: mean, min, max over rounds for each (mode, level).
    groups: dict[str, list] = {}
    for r in rows:
        groups.setdefault(f"{r['mode']}-c{r['level']}", []).append(r)

    def agg(vals):
        vals = [v for v in vals if v is not None]
        if not vals:
            return None
        return {"n": len(vals), "mean": statistics.fmean(vals), "min": min(vals),
                "max": max(vals)}

    rep = {}
    for k, rs in groups.items():
        g = {"rounds": sorted(r["round"] for r in rs),
             "rps": agg([r["rps"] for r in rs]),
             "ttft_p50": agg([r["ttft"]["p50"] for r in rs]),
             "ttft_p99": agg([r["ttft"]["p99"] for r in rs]),
             "loadgen_cpu_mean": agg([r["resources"].get("loadgen_cpu_pct", {}).get("mean")
                                      for r in rs]),
             "mock_cpu_mean": agg([r["resources"].get("mock_cpu_pct", {}).get("mean")
                                   for r in rs]),
             "gateway_cpu_mean": agg([r["resources"].get("gateway_cpu_pct", {}).get("mean")
                                      for r in rs]),
             "redis_cpu_mean": agg([r["resources"].get("redis_cpu_pct", {}).get("mean")
                                    for r in rs]),
             "system_cpu_mean": agg([r["resources"].get("system_cpu_pct", {}).get("mean")
                                     for r in rs]),
             "other_cpu_before": agg([r["other_cpu_before"] for r in rs]),
             "other_cpu_during": agg([r["other_cpu_during_mean"] for r in rs])}
        if all("paired" in r for r in rs):
            for q in ("p50", "p95", "p99"):
                g[f"overhead_ttft_{q}"] = agg([r["paired"]["ttft_diff_s"][q] for r in rs])
            g["rps_vs_direct_pct"] = agg([(r["rps"] / r["direct_rps"] - 1) * 100 for r in rs])
        rep[k] = g
    (run_dir / "report.json").write_text(json.dumps({"runs": rows, "by_config": rep}, indent=2))
    for k, g in sorted(rep.items()):
        ov = g.get("overhead_ttft_p99")
        print(k, "n=%d" % g["rps"]["n"], "rps=%.1f" % g["rps"]["mean"],
              "ovh p50=%s p99=%s" % (
                  None if not g.get("overhead_ttft_p50") else round(g["overhead_ttft_p50"]["mean"] * 1000, 1),
                  None if not ov else round(ov["mean"] * 1000, 1)),
              "lg=%s gw=%s" % (g["loadgen_cpu_mean"] and round(g["loadgen_cpu_mean"]["mean"], 1),
                               g["gateway_cpu_mean"] and round(g["gateway_cpu_mean"]["mean"], 1)))


# ------------------------------------------------------------------- open loop


def cmd_open(a) -> None:
    run_dir = RESULTS / "OPEN" / a.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    if not (run_dir / "machine.json").exists():
        (run_dir / "machine.json").write_text(json.dumps(machine_info(), indent=2))
    for rate in [float(x) for x in a.rates.split(",")]:
        for mode in a.modes.split(","):
            label = f"{mode}-rate{int(rate)}"
            if (run_dir / f"{label}.summary.json").exists():
                continue
            run_one(run_dir, label, mode, rate=rate)


def cmd_open_report(a) -> None:
    run_dir = RESULTS / "OPEN" / a.tag
    sums = _load_summaries(run_dir)
    for label, s in sorted(sums.items(), key=lambda kv: (kv[1]["mode"], kv[1]["rate"])):
        t = s["ttft_s"]
        print(f"{label}: arrivals/s={s['arrival_rps_in_window']:.1f} done/s={s['completed_rps']:.1f} "
              f"succ={s['success_rate']} ttft p50={t['p50']} p99={t['p99']} "
              f"thirds_p50={[x['p50'] for x in s['ttft_s_by_third']]} peak={s['peak_inflight_sum_over_procs']} "
              f"err={s['errors']} gw={s['resources'].get('gateway_cpu_pct')} lg={s['resources'].get('loadgen_cpu_pct')}")


def add_parsers(sub) -> None:
    p = sub.add_parser("a2")
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--plan", default="sweep,repeat")
    p.add_argument("--levels", default="500,750,1000,2000")
    p.add_argument("--tag", default="main")
    p = sub.add_parser("a2-report")
    p.add_argument("--tag", default="main")
    p = sub.add_parser("open")
    p.add_argument("--rates", required=True)
    p.add_argument("--modes", default="direct,mem1,redis4")
    p.add_argument("--tag", default="main")
    p = sub.add_parser("open-report")
    p.add_argument("--tag", default="main")


def dispatch(a) -> bool:
    fn = {"a2": cmd_a2, "a2-report": cmd_a2_report, "open": cmd_open,
          "open-report": cmd_open_report}.get(a.cmd)
    if fn is None:
        return False
    fn(a)
    return True
