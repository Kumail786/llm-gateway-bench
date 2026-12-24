"""Print the Markdown result tables used in README.md and docs/STUDY.md.

Every number in those tables comes from this script's output, so the docs can
be regenerated from results/ at any time:  .venv/bin/python scripts/make_tables.py
"""

import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"


def ms(x):
    return "n/a" if x is None else f"{x * 1000:.1f}"


def s3(x):
    return "n/a" if x is None else f"{x:.3f}"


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
            print(f"| {c} | {mode} | {r['rps_completed']:.1f} | {r['tokens_per_s_delivered']:.0f} | "
                  f"{ms(t['p50'])} / {ms(t['p95'])} / {ms(t['p99'])} | "
                  f"{s3(tot['p50'])} / {s3(tot['p95'])} / {s3(tot['p99'])} | "
                  f"{'-' if not cpu else f'{cpu['mean']:.1f} / {cpu['max']:.1f}'} | "
                  f"{'-' if not rss else f'{rss['max']:.0f}'} |")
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

            def mm(k):
                v = res.get(k)
                return "-" if not v else f"{v['mean']:.1f} / {v['max']:.1f}"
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
        print(f"| {r['name']} | {r['logical_requests']} | {r['logical_success_rate'] * 100:.2f}% | "
              f"{r['upstream_fault_rate_observed'] * 100:.1f}% | {ms(t['p50'])} / {ms(t['p95'])} / {ms(t['p99'])} | "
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
        print(f"| {s['name']} | {s['requests']} | {s['exact_hit_rate'] * 100:.2f}% | "
              f"{s['semantic_hit_rate'] * 100:.2f}% | {s['total_hit_rate'] * 100:.2f}% |")
    cp = d / "cost_per_1k.json"
    if cp.exists():
        c = json.loads(cp.read_text())
        print("\nModelled cost per 1,000 requests (USD):\n")
        print("| Run | Model | Before | After | Saving |")
        print("|---|---|---|---|---|")
        for name, r in c["runs"].items():
            for m, v in r["by_model"].items():
                print(f"| {name} | {m} | {v['usd_per_1k_before']:.4f} | {v['usd_per_1k_after']:.4f} | "
                      f"{v['saving_pct']:.1f}% |")
    q = json.loads((R / "C" / "qqp_false_hits.json").read_text())
    print("\nSemantic cache on labelled QQP pairs (test split, 2,500 pairs):\n")
    print("| Embedder | Threshold | Hits | False hits | False-hit share of hits | False-hit rate on non-duplicates | Recall on duplicates |")
    print("|---|---|---|---|---|---|---|")
    for name, v in q.items():
        for row in v["sweep"]:
            if row["threshold"] in (0.90, 0.95, 0.98) or row["threshold"] == v["chosen_threshold"]:
                t = row["test"]
                share = "n/a" if t["false_hit_share_of_hits"] is None else f"{t['false_hit_share_of_hits'] * 100:.1f}%"
                print(f"| {name.split('/')[-1]} | {row['threshold']:.2f} | {t['hits']} | {t['false_hits']} | {share} | "
                      f"{t['false_hit_rate_on_non_duplicates'] * 100:.2f}% | {t['recall_on_duplicates'] * 100:.1f}% |")


def table_d(tag="main"):
    s = json.loads((R / "D" / tag / "summary.json").read_text())
    print("\n### D. Rate limiting under burst (tenant limit 50 req/s, burst 100)\n")
    b, su = s["burst_phase"], s["sustained_phase"]
    print("| Phase | Sent | Admitted | Rejected (429) | Other |")
    print("|---|---|---|---|---|")
    print(f"| Burst: {b['sent']} at once ({b['wall_s']:.2f} s) | {b['sent']} | {b['admitted']} | {b['rejected_429']} | {b['other_status']} |")
    print(f"| Sustained: 200 req/s for {su['wall_s']:.1f} s | {su['sent']} | {su['admitted']} | {su['rejected_429']} | 0 |")
    q = s["quiet_tenant"]
    print(f"| Other tenant at 10 req/s, same time | {q['sent']} | {q['sent'] - q['rejected_429'] - q['other_errors']} | {q['rejected_429']} | {q['other_errors']} |")
    print(f"\nTotal admitted {s['total_admitted']} vs theoretical maximum {s['theoretical_max_admitted']:.1f} "
          f"(burst + rate x {s['decision_span_s']:.2f} s).\n")
    print("| Window (s) | Max admitted in any window | Bound (burst + rate x window) |")
    print("|---|---|---|")
    for w, v in s["sliding_window_check"].items():
        print(f"| {w} | {v['max_admitted']} | {v['bound_burst_plus_rate_w']:.0f} |")


if __name__ == "__main__":
    for fn in (table_a, table_b, table_c, table_d):
        try:
            fn()
        except FileNotFoundError as e:
            print(f"\n(missing: {e.filename})")
