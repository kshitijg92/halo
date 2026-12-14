"""W7 Part A: open held-out eval sets. Reads W2's paired renders (wording/rendered/<fam>_ho_open.jsonl, sha-checked), sets
axes.heldout_set and hidden.cluster (w7lib docstring), orders train_wording then eval_wording, writes eval/open/<fam>.jsonl in the
input's own JSON dump style. Nothing else in an episode changes.
Usage: python3 -I -B assay_lab/v3/eval/w7/build_open.py"""
import sys
sys.dont_write_bytecode = True
V3 = "/workspace/participant/halo-assay-investigator/assay_lab/v3"
sys.path.insert(0, V3)
import guard  # noqa: E402
guard.install()
sys.path.insert(0, V3 + "/eval/w7")
import hashlib  # noqa: E402
import json  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import w7lib as L  # noqa: E402

INPUTS = {"growth": "44780c73fade", "cp": "33ef1a82a6d5", "v2": "4f010d2929be", "kill": "bece53e9c4c5"}
OUT = Path(V3) / "eval/open"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    info = {}
    for fam, pre in INPUTS.items():
        src = Path(V3) / f"wording/rendered/{fam}_ho_open.jsonl"
        raw = src.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        assert sha.startswith(pre), (fam, "input sha256 mismatch")
        lines = [l for l in raw.decode().splitlines() if l.strip()]
        style = L.detect_style(lines[0])
        kw = L.DUMP_STYLES[style]
        eps = [json.loads(l) for l in lines]
        assert all(json.dumps(e, **kw) == l for e, l in zip(eps, lines)), fam
        assert all(e["family"] == fam and e["split"] == "ho_open" for e in eps), fam
        ordered, tags = L.label_and_order(fam, eps)
        data = "".join(json.dumps(e, **kw) + "\n" for e in ordered)
        dst = OUT / f"{fam}.jsonl"
        dst.write_text(data)
        info[fam] = {"input": str(src), "input_sha256": sha, "json_style": style, "episodes": len(ordered),
                     "output": str(dst), "output_sha256": hashlib.sha256(data.encode()).hexdigest(), "cluster_rule_counts": dict(tags)}
        print(json.dumps({fam: {k: info[fam][k] for k in ("episodes", "json_style", "cluster_rule_counts")},
                          "sets": dict(sorted(Counter(e["axes"]["heldout_set"] for e in ordered).items()))}))
    (OUT / "_build_open.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
