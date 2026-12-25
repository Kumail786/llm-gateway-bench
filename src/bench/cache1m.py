"""Cache replay at million scale: the first user prompt of every conversation in
WildChat-1M (all 14 shards), in timestamp order, through the exact cache with and
without request coalescing. CPU only; no timing is measured, so no CPU lock.

  python -m bench.study c1m-prepare      # reads data/raw/wildchat1m/*.parquet
  python -m bench.study c1m-run [--coalesce]
  python -m bench.study c1m-cost
"""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import time
from collections import Counter

from .cache_study import PRICES, SEED, WILDCHAT, sha256
from .stack import ROOT, Stack, raise_fd_limit

RAW = ROOT / "data" / "raw" / "wildchat1m"
DERIVED = ROOT / "data" / "derived"
REPLAY = DERIVED / "wildchat1m_replay.jsonl"
OUT = ROOT / "results" / "C1M"


def prepare(a) -> None:
    import pyarrow.parquet as pq
    import tiktoken

    enc = tiktoken.get_encoding("o200k_base")
    DERIVED.mkdir(parents=True, exist_ok=True)
    shards = sorted(RAW.glob("train-*-of-00014.parquet"))
    if len(shards) != 14:
        raise SystemExit(f"expected 14 shards, found {len(shards)}")
    n_conv = n_rows = 0
    prev_ts = None
    out_of_order = 0
    seen: set[bytes] = set()
    repeats = 0
    langs = Counter()
    manifest_shards = []
    with open(REPLAY, "w", encoding="utf-8") as f:
        for sh in shards:
            t = pq.read_table(sh, columns=["timestamp", "conversation", "language", "hashed_ip",
                                           "toxic", "redacted"])
            rows_here = 0
            for r in t.to_pylist():
                n_conv += 1
                conv = r["conversation"]
                user = next((m for m in conv if m["role"] == "user"), None)
                if user is None or not user["content"]:
                    continue
                asst = next((m for m in conv if m["role"] == "assistant"), None)
                p = user["content"]
                ts = r["timestamp"].isoformat()
                if prev_ts and ts < prev_ts:
                    out_of_order += 1
                prev_ts = ts
                h = hashlib.sha256(p.encode()).digest()[:16]
                repeats += h in seen
                seen.add(h)
                langs[r["language"]] += 1
                f.write(json.dumps({
                    "ts": ts, "lang": r["language"], "hashed_ip": r["hashed_ip"],
                    "toxic": r["toxic"], "redacted": r["redacted"], "prompt": p,
                    "prompt_tokens": len(enc.encode(p, disallowed_special=())),
                    "response_tokens": len(enc.encode(asst["content"] if asst else "",
                                                      disallowed_special=()))},
                    ensure_ascii=False) + "\n")
                n_rows += 1
                rows_here += 1
            manifest_shards.append({"file": sh.name, "sha256": sha256(sh.resolve()),
                                    "conversations": t.num_rows, "replay_rows": rows_here})
            print(sh.name, t.num_rows, rows_here, flush=True)
            del t
    manifest = {
        "dataset": WILDCHAT["dataset"], "revision": WILDCHAT["revision"],
        "license": WILDCHAT["license"], "url": WILDCHAT["url"],
        "shards": manifest_shards, "conversations": n_conv, "replay_rows": n_rows,
        "rows_whose_prompt_appeared_before": repeats, "distinct_prompts": len(seen),
        "rows_out_of_timestamp_order": out_of_order,
        "first_ts_last_ts": "see data/derived/wildchat1m_replay.jsonl",
        "languages_top": langs.most_common(10),
        "tokenizer_for_cost": "tiktoken o200k_base (approximation, not Claude's tokenizer)",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "data_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in manifest.items() if k != "shards"}, indent=2))


def _iter_prompts():
    with open(REPLAY, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)["prompt"]


async def _replay(concurrency: int, total: int) -> list[str]:
    import aiohttp

    url = "http://127.0.0.1:8080/v1/chat/completions"
    states: list[str | None] = [None] * total
    it = enumerate(_iter_prompts())
    t0 = time.time()

    async def worker(s: aiohttp.ClientSession) -> None:
        for i, p in it:
            body = {"model": "cheap", "max_tokens": 1024, "stream": False,
                    "messages": [{"role": "user", "content": p}]}
            for _attempt in range(3):
                try:
                    async with s.post(url, json=body) as r:
                        await r.read()
                        states[i] = (r.headers.get("x-gateway-cache", "none") if r.status == 200
                                     else f"http_{r.status}")
                    break
                except aiohttp.ClientError as e:
                    states[i] = f"error:{type(e).__name__}"
                    await asyncio.sleep(0.5)
            if i % 100_000 == 0:
                print(f"{i} requests, {time.time() - t0:.0f} s", flush=True)

    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn,
                                     timeout=aiohttp.ClientTimeout(total=300)) as s:
        await asyncio.gather(*[worker(s) for _ in range(concurrency)])
    return states  # type: ignore[return-value]


def run(a) -> None:
    from .study import gw_config, gw_stats

    raise_fd_limit(65536)
    with open(REPLAY, encoding="utf-8") as fh:
        total = sum(1 for _ in fh)
    name = "replay1m-exact" + ("-coalesce" if a.coalesce else "")
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = gw_config(OUT / f"{name}.gateway.yaml",
                    cache={"exact_enabled": True, "semantic_enabled": False, "coalesce": a.coalesce,
                           "ttl_s": 10 ** 9, "max_entries": 10 ** 7},
                    tenants={"default": {"requests_per_s": 100000, "burst": 100000}})
    stack = Stack(ROOT / "results_raw" / "c1m" / "logs" / name)
    try:
        stack.mock("mock-a", 9001, "configs/mock-instant.yaml", 2)
        stack.mock("mock-b", 9002, "configs/mock-instant.yaml", 1)
        stack.gateway(cfg)
        t0 = time.time()
        states = asyncio.run(_replay(a.concurrency, total))
        wall = time.time() - t0
        stats = gw_stats()
    finally:
        stack.stop()
    with gzip.open(OUT / f"{name}.states.txt.gz", "wt") as g:
        g.write("\n".join(states) + "\n")
    c = Counter(states)
    hits = c.get("hit-exact", 0) + c.get("hit-coalesced", 0)
    summary = {"name": name, "requests": total, "concurrency": a.concurrency, "wall_s": wall,
               "cache_states": dict(c), "exact_hit_rate": c.get("hit-exact", 0) / total,
               "coalesced_hit_rate": c.get("hit-coalesced", 0) / total,
               "total_hit_rate": hits / total,
               "errors": sum(v for k, v in c.items() if k.startswith(("http_", "error:", "none"))),
               "gateway_stats": stats, "seed_note": f"no sampling; seed {SEED} unused"}
    (OUT / f"{name}.summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "gateway_stats"}, indent=2))


def cost(a) -> None:
    res = {"price_table": {k: {"input_per_mtok": v[0], "output_per_mtok": v[1]}
                           for k, v in PRICES.items()},
           "price_source": "platform.claude.com/docs/en/about-claude/pricing, read 2026-12-24",
           "token_counts": "tiktoken o200k_base on the logged prompt and logged first response",
           "assumption": "a cache hit costs 0 upstream", "runs": {}}
    for summ in sorted(OUT.glob("replay1m-*.summary.json")):
        s = json.loads(summ.read_text())
        with gzip.open(OUT / f"{s['name']}.states.txt.gz", "rt") as g:
            states = g.read().split("\n")
        tot = {m: 0.0 for m in PRICES}
        miss = {m: 0.0 for m in PRICES}
        same_ip_hits = 0
        first_ip: dict[bytes, str] = {}
        with open(REPLAY, encoding="utf-8") as f:
            for i, line in enumerate(f):
                r = json.loads(line)
                hit = states[i] in ("hit-exact", "hit-coalesced")
                for m, (pin, pout) in PRICES.items():
                    c = (r["prompt_tokens"] * pin + r["response_tokens"] * pout) / 1e6
                    tot[m] += c
                    if not hit:
                        miss[m] += c
                h = hashlib.sha256(r["prompt"].encode()).digest()[:16]
                if hit and first_ip.get(h) == r["hashed_ip"]:
                    same_ip_hits += 1
                first_ip.setdefault(h, r["hashed_ip"])
        n = s["requests"]
        res["runs"][s["name"]] = {
            "requests": n, "total_hit_rate": s["total_hit_rate"],
            "hits_from_same_hashed_ip_as_first_sender": same_ip_hits,
            "by_model": {m: {"usd_per_1k_before": tot[m] / n * 1000,
                             "usd_per_1k_after": miss[m] / n * 1000,
                             "saving_pct": (1 - miss[m] / tot[m]) * 100,
                             "usd_total_before": tot[m], "usd_total_after": miss[m]}
                         for m in PRICES}}
        print(s["name"], json.dumps(res["runs"][s["name"]]["by_model"]))
    (OUT / "cost.json").write_text(json.dumps(res, indent=2))


def add_parsers(sub) -> None:
    sub.add_parser("c1m-prepare")
    p = sub.add_parser("c1m-run")
    p.add_argument("--coalesce", action="store_true")
    p.add_argument("--concurrency", type=int, default=4)
    sub.add_parser("c1m-cost")


def dispatch(a) -> bool:
    fn = {"c1m-prepare": prepare, "c1m-run": run, "c1m-cost": cost}.get(a.cmd)
    if fn is None:
        return False
    fn(a)
    return True
