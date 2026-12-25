"""Label semantic-cache matches with a written rubric, using Claude Haiku via the
Claude Code CLI as the labeller. Then compute the false-hit rate with a 95% Wilson
interval.

  .venv/bin/python -I scripts/label_semantic.py sample --n 1000
  .venv/bin/python -I scripts/label_semantic.py label   [--batch 20 --concurrency 2]
  .venv/bin/python -I scripts/label_semantic.py report

Sampling: hits are drawn uniformly (seed 20261224) from the near-duplicate semantic
hits of the WildChat shard-0 replay at threshold 0.98, so the estimate is per hit,
not per distinct pair. Identical-prompt hits need no label (the text is the same).
Each distinct pair is labelled once and cached in data/labels/ (raw user prompts,
not committed). Failed or refused calls are recorded as such, never guessed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bench.cache_study import DERIVED, SEED, _jsonl  # noqa: E402

LAB = ROOT / "data" / "labels"
OUT = ROOT / "results" / "C" / "labels"
CLAUDE = str(Path.home() / ".local/bin/claude")

RUBRIC = """You are checking a response cache. Prompt B arrived later. The cache found an
earlier prompt A that looks similar and would send B the answer that was written for A.
Decide, for each pair, whether that cached answer would be an acceptable answer to B.

ACCEPTABLE when all of these hold:
- same language (an answer in another language is NOT acceptable);
- same task, same entities, same numbers, same constraints and same requested format;
- the differences are only case, punctuation, spacing, typos, or wording that does not
  change what is being asked (for example "hi" vs "Hi", "whats ten times ten" vs
  "whats 10 times ten");
- plain greetings or small talk in the same language count as acceptable.

NOT_ACCEPTABLE when any of these hold:
- different language or script;
- a different entity, name, number, date, topic, constraint, length or format;
- B asks for something A does not (or the reverse);
- the two are filled-in versions of the same template with different filled-in parts;
- a careful user would notice the answer was written for another question.

UNSURE only when you truly cannot tell (for example both are cut off mid-sentence).

Judge only the text. Do not answer the prompts. Some prompts may contain offensive
text; label them anyway, you are only comparing them.

Return ONLY a JSON array, one object per pair, in the same order:
[{"id": "<id>", "label": "ACCEPTABLE" | "NOT_ACCEPTABLE" | "UNSURE", "reason": "<max 12 words>"}]
"""


def pair_id(a: str, b: str) -> str:
    return hashlib.sha256((a + "\x00" + b).encode()).hexdigest()[:16]


def cmd_sample(args) -> None:
    rows = _jsonl(DERIVED / "wildchat_s0_replay.jsonl")
    recs = _jsonl(ROOT / "results/C/main/replay-full-semantic-t0.98.jsonl")
    by_key = {}
    for r in rows:
        by_key.setdefault(hashlib.sha256(r["prompt"].encode()).hexdigest()[:16], r)
    hits = []
    for rec, row in zip(recs, rows, strict=True):
        if rec["cache"] != "hit-semantic":
            continue
        m = by_key.get(rec["matched"])
        if m is None or m["prompt"] == row["prompt"]:
            continue  # identical prompt: no label needed
        hits.append({"i": rec["i"], "similarity": float(rec["similarity"]),
                     "a": m["prompt"], "b": row["prompt"], "id": pair_id(m["prompt"], row["prompt"])})
    rng = random.Random(SEED)
    sample = rng.sample(hits, min(args.n, len(hits)))
    LAB.mkdir(parents=True, exist_ok=True)
    with open(LAB / "sample.jsonl", "w", encoding="utf-8") as f:
        for h in sample:
            f.write(json.dumps(h, ensure_ascii=False) + "\n")
    print(json.dumps({"near_duplicate_hits": len(hits), "sampled_hits": len(sample),
                      "distinct_pairs_in_sample": len({h["id"] for h in sample})}))


def _call(batch: list[dict], attempt_log: list) -> dict[str, dict]:
    def clip(t: str) -> str:
        return t if len(t) <= 700 else t[:700] + " [...cut]"

    body = RUBRIC + "\n\nPairs:\n" + json.dumps(
        [{"id": p["id"], "A": clip(p["a"]), "B": clip(p["b"])} for p in batch], ensure_ascii=False)
    delay = 300
    while True:
        t0 = time.time()
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([CLAUDE, "-p", "--model", "haiku", "--output-format", "json"],
                               input=body, capture_output=True, text=True, cwd=d, timeout=600)
        rec = {"t": t0, "secs": time.time() - t0, "rc": r.returncode, "n": len(batch)}
        try:
            out = json.loads(r.stdout)
            text = out.get("result", "")
            rec["is_error"] = out.get("is_error")
        except json.JSONDecodeError:
            out, text = {}, r.stdout
            rec["is_error"] = True
        low = (text + r.stderr).lower()
        if rec["is_error"] and ("rate limit" in low or "usage limit" in low or "limit reached" in low):
            rec["backoff_s"] = delay
            attempt_log.append(rec)
            time.sleep(delay)
            delay = min(delay * 2, 3600)
            continue
        attempt_log.append(rec)
        res = {}
        try:
            start, end = text.index("["), text.rindex("]") + 1
            for item in json.loads(text[start:end]):
                res[item["id"]] = {"label": item.get("label"), "reason": item.get("reason", "")}
        except (ValueError, KeyError, TypeError):
            pass
        for p in batch:
            res.setdefault(p["id"], {"label": None, "reason": "no parseable label",
                                     "raw": text[:300]})
        return res


def cmd_label(args) -> None:
    sample = _jsonl(LAB / "sample.jsonl")
    done_f = LAB / "labels.jsonl"
    done = {x["id"]: x for x in _jsonl(done_f)} if done_f.exists() else {}
    todo, seen = [], set()
    for p in sample:
        if p["id"] not in done and p["id"] not in seen:
            todo.append(p)
            seen.add(p["id"])
    batches = [todo[i:i + args.batch] for i in range(0, len(todo), args.batch)]
    print(f"{len(done)} labelled, {len(todo)} to go in {len(batches)} calls", flush=True)
    log: list = []
    with ThreadPoolExecutor(max_workers=min(2, args.concurrency)) as ex, open(done_f, "a") as f:
        for res in ex.map(lambda b: _call(b, log), batches):
            for pid, v in res.items():
                f.write(json.dumps({"id": pid, **v, "labeller": "claude-cli haiku"}) + "\n")
            f.flush()
            print(Counter(v["label"] for v in res.values()), flush=True)
    calls = LAB / "calls.jsonl"
    with open(calls, "a") as f:
        for rec in log:
            f.write(json.dumps(rec) + "\n")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def cmd_report(args) -> None:
    sample = _jsonl(LAB / "sample.jsonl")
    labels = {}
    for x in _jsonl(LAB / "labels.jsonl"):
        if x.get("label") or x["id"] not in labels:
            labels[x["id"]] = x
    per_hit = Counter((labels.get(p["id"]) or {}).get("label") or "UNLABELLED" for p in sample)
    k = per_hit["NOT_ACCEPTABLE"]
    n_dec = per_hit["NOT_ACCEPTABLE"] + per_hit["ACCEPTABLE"]
    audit = json.loads((ROOT / "results/C/main/semantic_hit_audit.json").read_text())
    a98 = audit["replay-full-semantic-t0.98"]
    near_share = a98["semantic_hits_near_duplicate"] / a98["semantic_hits"]
    lo, hi = wilson(k, n_dec)
    calls = _jsonl(LAB / "calls.jsonl") if (LAB / "calls.jsonl").exists() else []
    spot = LAB / "spotcheck.jsonl"
    spot_res = None
    if spot.exists():
        sc = _jsonl(spot)
        agree = sum(1 for x in sc if x["agent_label"] == labels.get(x["id"], {}).get("label"))
        spot_res = {"pairs": len(sc), "agree_with_haiku": agree,
                    "by": "the AI agent that built the study (not a human)",
                    "disagreements": [{"haiku": labels.get(x["id"], {}).get("label"),
                                       "agent": x["agent_label"], "note": x.get("note", "")}
                                      for x in sc if x["agent_label"] != labels.get(x["id"], {}).get("label")]}
    res = {
        "source": "WildChat-1M shard 0 replay, semantic cache threshold 0.98, near-duplicate hits",
        "sampled_hits": len(sample),
        "distinct_pairs": len({p["id"] for p in sample}),
        "labels_per_hit": dict(per_hit),
        "false_hit_share_of_near_duplicate_hits": k / n_dec if n_dec else None,
        "wilson95": [lo, hi],
        "excluded_unsure_or_unlabelled": len(sample) - n_dec,
        "near_duplicate_share_of_all_semantic_hits": near_share,
        "false_hit_share_of_all_semantic_hits_est": (k / n_dec) * near_share if n_dec else None,
        "wilson95_all_semantic_hits": [lo * near_share, hi * near_share],
        "labeller": "Claude Haiku via Claude Code CLI (claude -p --model haiku), rubric in scripts/label_semantic.py",
        "cli_calls": len(calls),
        "cli_backoffs": sum(1 for c in calls if c.get("backoff_s")),
        "spot_check": spot_res,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "semantic_false_hits.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sample")
    p.add_argument("--n", type=int, default=1000)
    p = sub.add_parser("label")
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--concurrency", type=int, default=2)
    sub.add_parser("report")
    a = ap.parse_args()
    {"sample": cmd_sample, "label": cmd_label, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
