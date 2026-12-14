"""Import the JM-R clean-room wording pool into the V3 registry as train-side agent-code frames.
Cleared by the coordinator 2026-12-04 14:45 PST (JM-R results msg, point 5: reusable as agent-written templates under D2).
Source: assay_lab/jmr/pool_filtered.jsonl (71 sentences; author: Claude Opus 5.5 clean-room subagent per jmr/GENERATION.md;
blind-intent-checked and filtered against the challenge templates by JM-R's overlap_check.py). Train pool only.
Run: python3 -I -B assay_lab/v3/strings/import_jmr_pool.py"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import registry  # noqa: E402

SRC = HERE.parents[1] / "jmr" / "pool_filtered.jsonl"
raw = SRC.read_bytes()
sha = hashlib.sha256(raw).hexdigest()
entries = []
for line in raw.decode().splitlines():
    if not line.strip():
        continue
    r = json.loads(line)
    assert r["intent"] in ("loss", "half", "both", "either"), r
    entries.append({
        "id": f"jmr_pool:{r['intent']}:{r['id']}",
        "text": r["text"],
        "author": "agent-code:claude",
        "kind": "claim_frame",
        "pool": "train",
        "family": "growth",
        "claim_type": r["intent"],
        "source_file": "assay_lab/jmr/pool_filtered.jsonl",
        "note": f"JM-R clean-room pool (Claude subagent), reused under D2 as a second agent-code writer run, train only; source sha256 {sha}",
    })
p = registry.write_entries("jmr_pool", entries)
print(json.dumps({"written": str(p.relative_to(HERE.parent)), "n": len(entries), "source_sha256": sha}))
