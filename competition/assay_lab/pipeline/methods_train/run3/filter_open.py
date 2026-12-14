"""Run 3 data (PREREG_RUN3.md): the run-2b training rows whose paper licence is CC BY or CC0, nothing else changed.
Rows and their meta lines stay paired and in input order. Usage: filter_open.py IN.jsonl OUT.jsonl"""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
OPEN = ("cc-by", "cc0")
src, out = sys.argv[1], sys.argv[2]
rows = open(src).read().splitlines(); meta = open(src + ".meta.jsonl").read().splitlines()
assert len(rows) == len(meta)
keep = [i for i, m in enumerate(meta) if json.loads(m).get("licence") in OPEN]
with open(out, "w") as f, open(out + ".meta.jsonl", "w") as g:
    for i in keep:
        f.write(rows[i] + "\n"); g.write(meta[i] + "\n")
mk = [json.loads(meta[i]) for i in keep]
print(json.dumps({"in": len(rows), "out": len(keep), "out_of_scope": sum(m["teacher_scope"] == "out_of_scope" for m in mk),
                  "papers": len({m["paper"] for m in mk})}))
