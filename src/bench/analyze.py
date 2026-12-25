"""Summaries of load generator output. Percentiles use numpy's default (linear)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np


def open_any(path: str | Path, mode: str = "rt"):
    """Open `path`, or `path.gz` if only the compressed copy exists (committed raw
    files are gzipped to keep the repository small)."""
    import gzip

    p = Path(path)
    if not p.exists() and Path(str(p) + ".gz").exists():
        return gzip.open(str(p) + ".gz", mode, encoding="utf-8")
    return open(p, mode, encoding="utf-8")


def load_jsonl(path: str | Path, with_meta: bool = False) -> list[dict]:
    with open_any(path) as f:
        rows = [json.loads(x) for x in f if x.strip()]
    return rows if with_meta else [r for r in rows if not r.get("_meta")]


def pct(values, qs=(50, 95, 99)) -> dict:
    a = np.asarray([v for v in values if v is not None], dtype=float)
    if a.size == 0:
        return {f"p{q}": None for q in qs} | {"n": 0}
    out = {f"p{q}": float(np.percentile(a, q)) for q in qs}
    out["mean"] = float(a.mean())
    out["n"] = int(a.size)
    return out


def ok(r: dict) -> bool:
    return r.get("status") == 200 and r.get("complete") and r.get("error") is None


def window(recs: list[dict], start_at: float, warmup: float, duration: float) -> list[dict]:
    """Requests that completed inside [start+warmup, start+duration]."""
    lo, hi = start_at + warmup, start_at + duration
    return [r for r in recs if r.get("total") is not None and lo <= r["t_send"] + r["total"] <= hi]


def summarize_load(path: str | Path, warmup: float) -> dict:
    meta = json.loads(Path(str(path) + ".meta.json").read_text())
    start_at, duration = meta["start_at"], meta["args"]["duration"]
    recs = load_jsonl(path)
    w = window(recs, start_at, warmup, duration)
    good = [r for r in w if ok(r)]
    span = duration - warmup
    return {
        "file": str(path),
        "concurrency": meta["args"]["concurrency"],
        "requests_total": len(recs),
        "requests_in_window": len(w),
        "window_s": span,
        "success_in_window": len(good),
        "success_rate_in_window": (len(good) / len(w)) if w else None,
        "rps_completed": len(good) / span,
        "tokens_per_s_delivered": sum(r["chunks"] for r in good) / span,
        "ttft_s": pct([r["ttft"] for r in good]),
        "total_s": pct([r["total"] for r in good]),
        "errors": dict(Counter(r["error"] for r in w if r.get("error"))),
    }


def paired_overhead(direct_path: str | Path, gw_path: str | Path, warmup: float) -> dict:
    """Per-request differences for requests with the same mock seed in both runs."""
    def by_seed(path):
        meta = json.loads(Path(str(path) + ".meta.json").read_text())
        recs = window(load_jsonl(path), meta["start_at"], warmup, meta["args"]["duration"])
        return {r["seed"]: r for r in recs if ok(r)}

    d, g = by_seed(direct_path), by_seed(gw_path)
    common = sorted(set(d) & set(g))
    ttft = [g[s]["ttft"] - d[s]["ttft"] for s in common]
    total = [g[s]["total"] - d[s]["total"] for s in common]
    return {"pairs": len(common), "ttft_diff_s": pct(ttft), "total_diff_s": pct(total)}


def summarize_samples(samples: list[dict], start_at: float, warmup: float, duration: float) -> dict:
    lo, hi = start_at + warmup, start_at + duration
    w = [s for s in samples if lo <= s["t"] <= hi]
    if not w:
        return {}
    keys = [k for k in w[0] if k != "t"]
    out = {}
    for k in keys:
        vals = [s[k] for s in w if k in s]
        out[k] = {"mean": round(float(np.mean(vals)), 1), "max": round(float(np.max(vals)), 1)}
    return out


def summarize_open(path: str | Path, warmup: float) -> dict:
    """Open-loop run: requests whose arrival fell inside [start+warmup, start+duration]."""
    meta = json.loads(Path(str(path) + ".meta.json").read_text())
    start_at, duration = meta["start_at"], meta["args"]["duration"]
    rows = load_jsonl(path, with_meta=True)
    metas = [r for r in rows if r.get("_meta")]
    recs = [r for r in rows if not r.get("_meta")]
    lo, hi = start_at + warmup, start_at + duration
    w = [r for r in recs if lo <= r["scheduled"] <= hi]
    good = [r for r in w if ok(r)]
    span = duration - warmup
    # TTFT over time: split the window in thirds to show queues building up.
    thirds = []
    for k in range(3):
        a, b = lo + k * span / 3, lo + (k + 1) * span / 3
        g = [r for r in good if a <= r["scheduled"] < b]
        thirds.append(pct([r["ttft"] for r in g]))
    return {
        "file": str(path),
        "offered_rps": meta["args"]["rate"],
        "arrivals_in_window": len(w),
        "arrival_rps_in_window": len(w) / span,
        "success_in_window": len(good),
        "success_rate": len(good) / len(w) if w else None,
        "completed_rps": len(good) / span,
        "ttft_s": pct([r["ttft"] for r in good]),
        "total_s": pct([r["total"] for r in good]),
        "ttft_s_by_third": thirds,
        "send_lag_s": pct([r.get("send_lag") for r in w if r.get("send_lag") is not None]),
        "errors": dict(Counter(r["error"] for r in w if r.get("error"))),
        "peak_inflight_sum_over_procs": sum(m["peak_inflight"] for m in metas),
    }
