"""Print the Markdown result tables used in README.md and docs/STUDY.md.

Numbers are truncated to the shown precision, never rounded up.

Every number in those tables comes from this script's output, so the docs can
be regenerated from results/ at any time:  .venv/bin/python scripts/make_tables.py
"""

import json
import math
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"


def _trunc(x: float, nd: int) -> str:
    """Format with nd decimals, truncating toward zero instead of rounding, so no
    displayed number is ever larger than the measured one."""
    f = 10 ** nd
    v = math.trunc(x * f) / f
    return f"{v:.{nd}f}"



def ms(x):
    return "n/a" if x is None else _trunc(x * 1000, 1)


def s3(x):
    return "n/a" if x is None else _trunc(x, 3)


def table_a(tag="main"):
    s = json.loads((R / "A" / tag / "summary.json").read_text())
    runs = {(r["mode"], r["concurrency"]): r for r in s["runs"]}
    levels = sorted({r["concurrency"] for r in s["runs"]})
    print("\n### A. Overhead (direct to mock vs through the gateway)\n")
    print("| Streams | Mode | Req/s | Tokens/s | TTFT p50 / p95 / p99 (ms) | Total p50 / p95 / p99 (s) "
          "| Gateway CPU mean / max (%) | Gateway RSS max (MB) |")
    print("|---|---|---|---|---|---|---|---|")
    for c in levels:
        for mode in ("direct", "gateway"):
            r = runs.get((mode, c))
            if not r:
                continue
            t, tot, res = r["ttft_s"], r["total_s"], r["resources"]
            cpu = res.get("gateway_cpu_pct")
            rss = res.get("gateway_rss_mb")
            cpu_s = "-" if not cpu else f"{_trunc(cpu['mean'], 1)} / {_trunc(cpu['max'], 1)}"
            rss_s = "-" if not rss else f"{_trunc(rss['max'], 0)}"
            print(f"| {c} | {mode} | {_trunc(r['rps_completed'], 1)} | {_trunc(r['tokens_per_s_delivered'], 0)} | "
                  f"{ms(t['p50'])} / {ms(t['p95'])} / {ms(t['p99'])} | "
                  f"{s3(tot['p50'])} / {s3(tot['p95'])} / {s3(tot['p99'])} | "
                  f"{cpu_s} | {rss_s} |")
    print("\nPaired per-request overhead (same mock seed in both runs; gateway minus direct):\n")
    print("| Streams | Pairs | TTFT overhead p50 / p95 / p99 (ms) | Total-time overhead p50 / p95 / p99 (ms) |")
    print("|---|---|---|---|")
    for c, p in sorted(s["paired"].items(), key=lambda kv: int(kv[0])):
        t, tot = p["ttft_diff_s"], p["total_diff_s"]
        print(f"| {c} | {p['pairs']} | {ms(t['p50'])} / {ms(t['p95'])} / {ms(t['p99'])} | "
              f"{ms(tot['p50'])} / {ms(tot['p95'])} / {ms(tot['p99'])} |")
    print("\nResources during the measurement window (mean / max, % of one core):\n")
    print("| Streams | Mode | System CPU % | Mock CPU % | Load generator CPU % | Other processes before run (% of one core) |")
    print("|---|---|---|---|---|---|")
    for c in levels:
        for mode in ("direct", "gateway"):
            r = runs.get((mode, c))
            if not r:
                continue
            res = r["resources"]

            def mm(k, res=res):
                v = res.get(k)
                return "-" if not v else f"{_trunc(v['mean'], 1)} / {_trunc(v['max'], 1)}"
            print(f"| {c} | {mode} | {mm('system_cpu_pct')} | {mm('mock_cpu_pct')} | "
                  f"{mm('loadgen_cpu_pct')} | {r['contention_before']['other_cpu_pct_total']} |")


def table_b(tag="main"):
    s = json.loads((R / "B" / tag / "summary.json").read_text())
    print("\n### B. Resilience (100 concurrent streams, 90 s per scenario)\n")
    print("| Scenario | Logical requests | Success | Observed upstream fault rate | TTFT p50 / p95 / p99 (ms) "
          "| Logical requests billed more than once | Extra billed upstream calls |")
    print("|---|---|---|---|---|---|---|")
    for r in s["runs"]:
        t = r["ttft_s_success"]
        print(f"| {r['name']} | {r['logical_requests']} | {_trunc(r['logical_success_rate'] * 100, 2)}% | "
              f"{_trunc(r['upstream_fault_rate_observed'] * 100, 1)}% | {ms(t['p50'])} / {ms(t['p95'])} / {ms(t['p99'])} | "
              f"{r['duplicate_billed_logical']} | {r['duplicate_extra_billed_calls']} |")
    print("\nTTFT of successful requests by number of gateway attempts (fallback on, 10% faults):\n")
    print("| Scenario | Attempts | Requests | TTFT p50 / p95 / p99 (ms) |")
    print("|---|---|---|---|")
    for r in s["runs"]:
        if r["name"] != "err10_fallback_on":
            continue
        for k, v in r["ttft_s_by_gateway_attempts"].items():
            print(f"| {r['name']} | {k} | {v['n']} | {ms(v['p50'])} / {ms(v['p95'])} / {ms(v['p99'])} |")


def table_c(tag="main"):
    d = R / "C" / tag
    print("\n### C. Caching (WildChat-1M shard 0 replay)\n")
    print("| Run | Requests | Exact hit rate | Semantic hit rate | Total hit rate |")
    print("|---|---|---|---|---|")
    for f in sorted(d.glob("replay-*.summary.json")):
        s = json.loads(f.read_text())
        print(f"| {s['name']} | {s['requests']} | {_trunc(s['exact_hit_rate'] * 100, 2)}% | "
              f"{_trunc(s['semantic_hit_rate'] * 100, 2)}% | {_trunc(s['total_hit_rate'] * 100, 2)}% |")
    cp = d / "cost_per_1k.json"
    if cp.exists():
        c = json.loads(cp.read_text())
        print("\nModelled cost per 1,000 requests (USD):\n")
        print("| Run | Model | Before | After | Saving |")
        print("|---|---|---|---|---|")
        for name, r in c["runs"].items():
            for m, v in r["by_model"].items():
                print(f"| {name} | {m} | {_trunc(v['usd_per_1k_before'], 4)} | {_trunc(v['usd_per_1k_after'], 4)} | "
                      f"{_trunc(v['saving_pct'], 1)}% |")
    q = json.loads((R / "C" / "qqp_false_hits.json").read_text())
    print("\nSemantic cache on labelled QQP pairs (test split, 2,500 pairs):\n")
    print("| Embedder | Threshold | Hits | False hits | False-hit share of hits | False-hit rate on non-duplicates | Recall on duplicates |")
    print("|---|---|---|---|---|---|---|")
    for name, v in q.items():
        for row in v["sweep"]:
            if row["threshold"] in (0.90, 0.95, 0.98) or row["threshold"] == v["chosen_threshold"]:
                t = row["test"]
                share = "n/a" if t["false_hit_share_of_hits"] is None else f"{_trunc(t['false_hit_share_of_hits'] * 100, 1)}%"
                print(f"| {name.split('/')[-1]} | {_trunc(row['threshold'], 2)} | {t['hits']} | {t['false_hits']} | {share} | "
                      f"{_trunc(t['false_hit_rate_on_non_duplicates'] * 100, 2)}% | {_trunc(t['recall_on_duplicates'] * 100, 1)}% |")


def table_d(tag="main"):
    s = json.loads((R / "D" / tag / "summary.json").read_text())
    print("\n### D. Rate limiting under burst (tenant limit 50 req/s, burst 100)\n")
    b, su = s["burst_phase"], s["sustained_phase"]
    print("| Phase | Sent | Admitted | Rejected (429) | Other |")
    print("|---|---|---|---|---|")
    print(f"| Burst: {b['sent']} at once ({_trunc(b['wall_s'], 2)} s) | {b['sent']} | {b['admitted']} | {b['rejected_429']} | {b['other_status']} |")
    print(f"| Sustained: 200 req/s for {_trunc(su['wall_s'], 1)} s | {su['sent']} | {su['admitted']} | {su['rejected_429']} | 0 |")
    q = s["quiet_tenant"]
    print(f"| Other tenant at 10 req/s, same time | {q['sent']} | {q['sent'] - q['rejected_429'] - q['other_errors']} | {q['rejected_429']} | {q['other_errors']} |")
    print(f"\nTotal admitted {s['total_admitted']} vs theoretical maximum {_trunc(s['theoretical_max_admitted'], 1)} "
          f"(burst + rate x {_trunc(s['decision_span_s'], 2)} s).\n")
    print("| Window (s) | Max admitted in any window | Bound (burst + rate x window) |")
    print("|---|---|---|")
    for w, v in s["sliding_window_check"].items():
        print(f"| {w} | {v['max_admitted']} | {_trunc(v['bound_burst_plus_rate_w'], 0)} |")


if __name__ == "__main__":
    for fn in (table_a, table_b, table_c, table_d):
        try:
            fn()
        except FileNotFoundError as e:
            print(f"\n(missing: {e.filename})")
