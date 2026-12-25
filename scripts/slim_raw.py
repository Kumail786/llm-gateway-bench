"""Shrink committed raw load-test files: drop two fields no analysis reads
(`logical_id`, a random UUID per request, and `x-gateway-admit-ts`) from the
closed- and open-loop overhead runs (results/A, A2, OPEN). Study B keeps them:
its billing analysis needs logical_id. Writes results/RAW_FILES_SLIMMED.json with
the SHA-256 of each original uncompressed file.

  .venv/bin/python -I scripts/slim_raw.py
"""

import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DROP = ("logical_id", "x-gateway-admit-ts")
manifest_f = ROOT / "results" / "RAW_FILES_SLIMMED.json"
manifest = json.loads(manifest_f.read_text()) if manifest_f.exists() else {
    "dropped_fields": list(DROP), "files": {}}
for d in ("A", "A2", "OPEN"):
    for f in sorted((ROOT / "results" / d).rglob("*.jsonl.gz")):
        rel = str(f.relative_to(ROOT))
        if rel in manifest["files"]:
            continue
        raw = gzip.decompress(f.read_bytes())
        out = []
        for line in raw.splitlines():
            r = json.loads(line)
            for k in DROP:
                r.pop(k, None)
            out.append(json.dumps(r, separators=(",", ":")))
        f.write_bytes(gzip.compress(("\n".join(out) + "\n").encode(), 9))
        manifest["files"][rel] = {"original_sha256": hashlib.sha256(raw).hexdigest(),
                                  "lines": len(out)}
manifest_f.write_text(json.dumps(manifest, indent=1))
print(len(manifest["files"]), "files")
