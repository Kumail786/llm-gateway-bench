"""Study C: caching on a public query log.

c-prepare  build the replay log (WildChat-1M shard 0) and the labelled QQP subset
c-qqp      semantic false-hit rate on labelled QQP pairs, threshold sweep
c-run      replay the log through the gateway (exact only, or exact + semantic)
c-cost     modelled cost per 1,000 requests before and after caching
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .stack import ROOT, Stack, raise_fd_limit

RAW = ROOT / "data" / "raw"
DERIVED = ROOT / "data" / "derived"
RESULTS = ROOT / "results" / "C"
SEED = 20261224

WILDCHAT = {
    "dataset": "allenai/WildChat-1M",
    "revision": "f12f35c1a0a6084770f68fa40a6167d36b1984e1",
    "file": "data/train-00000-of-00014.parquet",
    "local": "wildchat-1m-train-00000-of-00014.parquet",
    "license": "ODC-BY 1.0 (dataset card on Hugging Face)",
    "url": "https://huggingface.co/datasets/allenai/WildChat-1M",
}
QQP = {
    "dataset": "nyu-mll/glue (config qqp, split validation)",
    "revision": "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c",
    "file": "qqp/validation-00000-of-00001.parquet",
    "local": "glue-qqp-validation.parquet",
    "license": "Quora Question Pairs: released by Quora for non-commercial use, subject to "
               "Quora's Terms of Service (GLUE card defers to the original licence)",
    "url": "https://huggingface.co/datasets/nyu-mll/glue",
}
PRICES = {  # USD per million tokens, read 2026-12-24 from platform.claude.com/docs/en/about-claude/pricing
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
}


def _jsonl(path: Path) -> list[dict]:
    # Not str.splitlines(): it also splits on U+2028 and friends inside JSON strings.
    from .analyze import open_any

    with open_any(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ prepare


def prepare(a) -> None:
    import pyarrow.parquet as pq
    import tiktoken

    enc = tiktoken.get_encoding("o200k_base")
    DERIVED.mkdir(parents=True, exist_ok=True)
    wc_path = RAW / WILDCHAT["local"]
    t = pq.read_table(wc_path, columns=["conversation_hash", "timestamp", "conversation",
                                        "language", "hashed_ip", "model"])
    rows = []
    for i, r in enumerate(t.to_pylist()):
        conv = r["conversation"]
        user = next((m for m in conv if m["role"] == "user"), None)
        asst = next((m for m in conv if m["role"] == "assistant"), None)
        if user is None or not user["content"]:
            continue
        prompt = user["content"]
        resp = asst["content"] if asst else ""
        rows.append({"idx": i, "ts": r["timestamp"].isoformat(), "lang": r["language"],
                     "hashed_ip": r["hashed_ip"], "src_model": r["model"], "prompt": prompt,
                     "prompt_tokens": len(enc.encode(prompt, disallowed_special=())),
                     "response_tokens": len(enc.encode(resp, disallowed_special=()))})
    full = DERIVED / "wildchat_s0_replay.jsonl"
    with open(full, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rng = random.Random(SEED)
    sub_idx = sorted(rng.sample(range(len(rows)), 10_000))
    sub = DERIVED / f"wildchat_s0_sub10k_seed{SEED}.jsonl"
    with open(sub, "w") as f:
        for k in sub_idx:
            f.write(json.dumps(rows[k], ensure_ascii=False) + "\n")

    q = pq.read_table(RAW / QQP["local"]).to_pylist()
    rng = random.Random(SEED)
    picked = rng.sample(q, 5000)
    tune, test = picked[:2500], picked[2500:]
    (DERIVED / "qqp_tune.jsonl").write_text("".join(json.dumps(x) + "\n" for x in tune))
    (DERIVED / "qqp_test.jsonl").write_text("".join(json.dumps(x) + "\n" for x in test))

    prompts = [r["prompt"] for r in rows]
    c = Counter(prompts)
    manifest = {
        "wildchat": {**WILDCHAT, "sha256": sha256(wc_path), "conversations_in_file": t.num_rows,
                     "replay_rows": len(rows), "time_range": [rows[0]["ts"], rows[-1]["ts"]],
                     "distinct_prompts": len(c),
                     "rows_whose_prompt_appeared_before": len(rows) - len(c),
                     "subsample": {"n": 10_000, "seed": SEED, "method": "random.Random(seed).sample "
                                   "over row positions, replayed in timestamp order"},
                     "first_turn_only": True,
                     "tokenizer_for_cost": "tiktoken o200k_base (approximation, not Claude's tokenizer)"},
        "qqp": {**QQP, "sha256": sha256(RAW / QQP["local"]), "pairs_in_split": len(q),
                "sample": {"n": 5000, "seed": SEED, "tune": 2500, "test": 2500},
                "duplicate_share_tune": sum(x["label"] for x in tune) / len(tune),
                "duplicate_share_test": sum(x["label"] for x in test) / len(test)},
        "lang_counts_top": Counter(r["lang"] for r in rows).most_common(8),
    }
    (DERIVED / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "data_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


# ---------------------------------------------------------------------- qqp


def qqp(a) -> None:
    from gateway.cache import FastEmbedEmbedder, HashingEmbedder

    out = {}
    for emb_name in a.embedders.split(","):
        emb = HashingEmbedder() if emb_name == "hashing" else FastEmbedEmbedder(emb_name, threads=a.threads)
        res = {}
        for split in ("tune", "test"):
            pairs = _jsonl(DERIVED / f"qqp_{split}.jsonl")
            t0 = time.time()
            v1 = emb.embed([p["question1"] for p in pairs])
            v2 = emb.embed([p["question2"] for p in pairs])
            sims = (v1 * v2).sum(axis=1)
            labels = np.array([p["label"] for p in pairs])
            res[split] = {"sims": sims, "labels": labels, "embed_s": time.time() - t0}
        sweep = []
        for th in np.round(np.arange(0.70, 1.0001, 0.01), 2):
            row = {"threshold": float(th)}
            for split in ("tune", "test"):
                s, y = res[split]["sims"], res[split]["labels"]
                hit = s >= th
                tp = int((hit & (y == 1)).sum())
                fp = int((hit & (y == 0)).sum())
                row[split] = {
                    "hits": int(hit.sum()), "true_hits": tp, "false_hits": fp,
                    "false_hit_share_of_hits": fp / hit.sum() if hit.sum() else None,
                    "false_hit_rate_on_non_duplicates": fp / int((y == 0).sum()),
                    "recall_on_duplicates": tp / int((y == 1).sum()),
                }
            sweep.append(row)
        # Pick on the tune split only. Two rules are reported; the replay uses the FPR rule.
        share_ok = [r for r in sweep if r["tune"]["false_hit_share_of_hits"] is not None
                    and r["tune"]["false_hit_share_of_hits"] <= a.max_false_share]
        chosen = next((r for r in sweep
                       if r["tune"]["false_hit_rate_on_non_duplicates"] <= a.max_fpr), sweep[-1])
        out[emb_name] = {"embedder": getattr(emb, "name", emb_name),
                         "embed_seconds": {k: v["embed_s"] for k, v in res.items()},
                         "selection_rule": f"lowest threshold with tune false-hit rate on "
                                           f"non-duplicates <= {a.max_fpr}",
                         "thresholds_meeting_false_share_rule": {
                             "rule": f"tune false-hit share of hits <= {a.max_false_share}",
                             "thresholds": [r["threshold"] for r in share_ok]},
                         "chosen_threshold": chosen["threshold"], "chosen_row": chosen,
                         "sweep": sweep}
        print(emb_name, json.dumps(chosen))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "qqp_false_hits.json").write_text(json.dumps(out, indent=2))


# ---------------------------------------------------------------------- run


def run(a) -> None:
    from .study import gw_config, gw_stats

    raise_fd_limit()
    src = DERIVED / ("wildchat_s0_replay.jsonl" if a.replay == "full"
                     else f"wildchat_s0_sub10k_seed{SEED}.jsonl")
    rows = _jsonl(src)
    if a.limit:
        rows = rows[: a.limit]
    name = f"replay-{a.replay}-{'semantic' if a.semantic else 'exact'}"
    if a.semantic:
        name += f"-t{a.threshold}"
    if a.coalesce:
        name += "-coalesce"
    run_dir = RESULTS / (a.tag or "runs")
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = gw_config(run_dir / f"{name}.gateway.yaml",
                    cache={"exact_enabled": True, "semantic_enabled": a.semantic,
                           "semantic_threshold": a.threshold, "embedder": a.embedder,
                           "coalesce": a.coalesce,
                           "ttl_s": 10 ** 9, "max_entries": 10 ** 7},
                    tenants={"default": {"requests_per_s": 100000, "burst": 100000}})
    stack = Stack(run_dir / "logs" / name)
    try:
        stack.mock("mock-a", 9001, "configs/mock-instant.yaml", 2)
        stack.mock("mock-b", 9002, "configs/mock-instant.yaml", 1)
        stack.gateway(cfg)
        t0 = time.time()
        recs = asyncio.run(_replay(rows, a.concurrency))
        wall = time.time() - t0
        stats = gw_stats()
    finally:
        stack.stop()
    with open(run_dir / f"{name}.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    states = Counter(r["cache"] for r in recs)
    n = len(recs)
    summary = {
        "name": name, "source": src.name, "requests": n, "wall_s": wall,
        "concurrency": a.concurrency, "semantic": a.semantic,
        "threshold": a.threshold if a.semantic else None, "embedder": stats["cache"]["embedder"],
        "cache_states": dict(states),
        "exact_hit_rate": states.get("hit-exact", 0) / n,
        "coalesced_hit_rate": states.get("hit-coalesced", 0) / n,
        "semantic_hit_rate": states.get("hit-semantic", 0) / n,
        "total_hit_rate": (states.get("hit-exact", 0) + states.get("hit-semantic", 0)
                           + states.get("hit-coalesced", 0)) / n,
        "errors": sum(1 for r in recs if r["status"] != 200),
        "gateway_stats": stats,
    }
    # Same-user share: exact hits whose prompt was first seen from the same hashed IP.
    first_ip: dict[str, str] = {}
    same = 0
    for r, row in zip(recs, rows, strict=True):
        p = row["prompt"]
        if r["cache"] == "hit-exact" and first_ip.get(p) == row["hashed_ip"]:
            same += 1
        first_ip.setdefault(p, row["hashed_ip"])
    summary["exact_hits_same_hashed_ip_as_first_sender"] = same
    if a.semantic:
        sem = [(r, row) for r, row in zip(recs, rows, strict=True) if r["cache"] == "hit-semantic"]
        rng = random.Random(SEED)
        sample = rng.sample(sem, min(40, len(sem)))
        summary["semantic_hit_examples_unlabelled"] = [
            {"prompt": row["prompt"][:300], "similarity": r.get("similarity")}
            for r, row in sample]
    (run_dir / f"{name}.summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ("gateway_stats", "semantic_hit_examples_unlabelled")}, indent=2))


async def _replay(rows: list[dict], concurrency: int) -> list[dict]:
    import aiohttp

    url = "http://127.0.0.1:8080/v1/chat/completions"
    out: list[dict | None] = [None] * len(rows)
    nxt = 0

    async def worker(s: aiohttp.ClientSession) -> None:
        nonlocal nxt
        while nxt < len(rows):
            i = nxt
            nxt += 1
            body = {"model": "cheap", "max_tokens": 1024, "stream": False,
                    "messages": [{"role": "user", "content": rows[i]["prompt"]}]}
            async with s.post(url, json=body) as r:
                await r.read()
                out[i] = {"i": i, "status": r.status,
                          "cache": r.headers.get("x-gateway-cache", "none"),
                          "similarity": r.headers.get("x-gateway-cache-similarity"),
                          "matched": r.headers.get("x-gateway-cache-matched")}

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as s:
        await asyncio.gather(*[worker(s) for _ in range(concurrency)])
    return out  # type: ignore[return-value]


# --------------------------------------------------------------------- cost


def cost(a) -> None:
    run_dir = RESULTS / (a.tag or "runs")
    out = {"price_table": {k: {"input_per_mtok": v[0], "output_per_mtok": v[1]}
                           for k, v in PRICES.items()},
           "price_source": "platform.claude.com/docs/en/about-claude/pricing, read 2026-12-24; "
                           "Haiku 5.5 rate for prompts up to 100k tokens",
           "token_counts": "tiktoken o200k_base on the WildChat prompt and the logged first "
                           "response; Claude's own tokenizer will give different counts",
           "assumption": "a cache hit costs 0 upstream; embedding compute is not priced",
           "runs": {}}
    for summ in sorted(run_dir.glob("replay-*.summary.json")):
        s = json.loads(summ.read_text())
        src = DERIVED / s["source"]
        rows = _jsonl(src)
        recs = _jsonl(run_dir / (s["name"] + ".jsonl"))
        res = {}
        for model, (pin, pout) in PRICES.items():
            costs = np.array([(r["prompt_tokens"] * pin + r["response_tokens"] * pout) / 1e6
                              for r in rows])
            miss = np.array([rec["cache"] not in ("hit-exact", "hit-semantic", "hit-coalesced")
                             for rec in recs])
            before = costs.sum() / len(rows) * 1000
            after = costs[miss].sum() / len(rows) * 1000
            res[model] = {"usd_per_1k_before": before, "usd_per_1k_after": after,
                          "saving_pct": (1 - after / before) * 100}
        out["runs"][s["name"]] = {"requests": len(rows), "total_hit_rate": s["total_hit_rate"],
                                  "by_model": res}
        print(s["name"], json.dumps(res))
    (run_dir / "cost_per_1k.json").write_text(json.dumps(out, indent=2))


def add_parsers(sub) -> None:
    sub.add_parser("c-prepare")
    q = sub.add_parser("c-qqp")
    q.add_argument("--embedders",
                   default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2,hashing")
    q.add_argument("--threads", type=int, default=2)
    q.add_argument("--max-false-share", type=float, default=0.05)
    q.add_argument("--max-fpr", type=float, default=0.01)
    r = sub.add_parser("c-run")
    r.add_argument("--replay", choices=["full", "sub10k"], default="full")
    r.add_argument("--semantic", action="store_true")
    r.add_argument("--threshold", type=float, default=0.95)
    r.add_argument("--embedder", default="fastembed")
    r.add_argument("--concurrency", type=int, default=4)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--coalesce", action="store_true")
    r.add_argument("--tag")
    c = sub.add_parser("c-cost")
    c.add_argument("--tag")


def dispatch(a) -> None:
    {"c-prepare": prepare, "c-qqp": qqp, "c-run": run, "c-cost": cost}[a.cmd](a)
