"""Break semantic-cache hits into "identical prompt seen before" and "near duplicate",
and export a sample of near-duplicate pairs for a human to label.

The sample skips conversations that WildChat itself flags as toxic or redacted.
It is written to data/review/ (not committed): the prompts are raw user text,
and WildChat's flags do not catch everything. The pairs are NOT labelled here.

Run after the C replays: .venv/bin/python -I scripts/c_hit_audit.py
(-I is fine: the script adds src/ to the path itself.)
"""

import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pyarrow.parquet as pq  # noqa: E402

from bench.cache_study import DERIVED, RAW, SEED, WILDCHAT, _jsonl  # noqa: E402


def script(text: str) -> str:
    """Dominant Unicode script class of the letters in text (rough)."""
    import unicodedata

    counts = Counter()
    for ch in text:
        if not ch.isalpha():
            continue
        name = unicodedata.name(ch, "")
        for tag in ("CJK", "HIRAGANA", "KATAKANA", "HANGUL", "CYRILLIC", "ARABIC", "GREEK",
                    "HEBREW", "DEVANAGARI", "THAI", "LATIN"):
            if tag in name:
                counts["JAPANESE" if tag in ("HIRAGANA", "KATAKANA") else tag] += 1
                break
        else:
            counts["OTHER"] += 1
    return counts.most_common(1)[0][0] if counts else "NONE"


def key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def main() -> None:
    flags = pq.read_table(RAW / WILDCHAT["local"], columns=["toxic", "redacted"]).to_pylist()
    out = {}
    for run_dir in (ROOT / "results/C/main", ROOT / "results/C/main/ablation_char_guard"):
        for summ in sorted(run_dir.glob("replay-*semantic*.summary.json")):
            s = json.loads(summ.read_text())
            rows = _jsonl(DERIVED / s["source"])
            recs = _jsonl(run_dir / (s["name"] + ".jsonl"))
            by_key = {}
            for row in rows:
                by_key.setdefault(key(row["prompt"]), row)
            seen = set()
            ident = near = cross = 0
            near_lens = []
            pairs = []
            for rec, row in zip(recs, rows, strict=True):
                p = row["prompt"]
                if rec["cache"] == "hit-semantic":
                    m = rec.get("matched")
                    if m:
                        is_ident = by_key.get(m, {}).get("prompt") == p
                    else:  # older run without the matched header: fall back to "seen before"
                        is_ident = p in seen
                    if is_ident:
                        ident += 1
                    else:
                        near += 1
                        near_lens.append(len(p))
                        mrow = by_key.get(m) if m else None
                        if mrow and script(p) != script(mrow["prompt"]):
                            cross += 1
                        f1, f2 = flags[row["idx"]], flags[mrow["idx"]] if mrow else {}
                        if mrow and not (f1["toxic"] or f1["redacted"] or f2.get("toxic")
                                         or f2.get("redacted")):
                            pairs.append({"similarity": rec["similarity"], "request": p,
                                          "matched_earlier_prompt": mrow["prompt"],
                                          "label": None})
                seen.add(p)
            n = len(recs)
            near_lens.sort()
            res = {
                "requests": n,
                "semantic_hits": ident + near,
                "semantic_hits_identical_prompt": ident,
                "semantic_hits_near_duplicate": near,
                "near_duplicate_hit_rate": near / n,
                "near_duplicate_hits_different_script": cross if recs and "matched" in recs[0] else None,
                "near_duplicate_prompt_chars_median": near_lens[len(near_lens) // 2] if near_lens else None,
                "near_duplicate_similarity_hist": dict(Counter(
                    r["similarity"][:4] for r in recs if r["cache"] == "hit-semantic")),
            }
            name = s["name"] + ("" if run_dir.name == "main" else f" ({run_dir.name})")
            out[name] = res
            if pairs and "matched" in recs[0]:
                rng = random.Random(SEED)
                sample = rng.sample(pairs, min(50, len(pairs)))
                review_dir = ROOT / "data" / "review"  # gitignored: raw user prompts
                review_dir.mkdir(parents=True, exist_ok=True)
                fn = review_dir / f"{s['name']}.pairs_for_review.jsonl"
                with open(fn, "w", encoding="utf-8") as f:
                    for x in sample:
                        f.write(json.dumps(x, ensure_ascii=False) + "\n")
                res["review_sample_file"] = str(fn.relative_to(ROOT))
            # Drop the unfiltered examples the replay wrote, keep the public files clean.
            if "semantic_hit_examples_unlabelled" in s:
                del s["semantic_hit_examples_unlabelled"]
                summ.write_text(json.dumps(s, indent=2, ensure_ascii=False))
            print(name, json.dumps({k: v for k, v in res.items()
                                    if k != "near_duplicate_similarity_hist"}))
    (ROOT / "results/C/main/semantic_hit_audit.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
