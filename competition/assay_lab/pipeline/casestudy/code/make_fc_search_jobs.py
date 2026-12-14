"""Firecrawl web-search discovery arm: one query per clean (line, drug) pair (2 credits per 10 results).
Run: python3 -I -B code/make_fc_search_jobs.py CHUNK -> code/jobs/cs_search_NN.json"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from aliases import DRUGS, LINES  # noqa: E402

CS = HERE.parent
PRIMARY = {"SK-OV-3": "SKOV3", "HL-60(TB)": "HL-60", "786-0": "786-O", "DU-145": "DU145", "K-562": "K562",
           "SW-620": "SW620", "HT29": "HT-29", "HCT-116": "HCT116", "NCI/ADR-RES": "NCI/ADR-RES"}


def main():
    chunk = int(sys.argv[1])
    pairs = [p for p in json.loads((CS / "work/pairs.json").read_text()) if p["line"] in LINES]
    ops = []
    for p in pairs:
        a = PRIMARY.get(p["line"], LINES[p["line"]][0])
        d = DRUGS[p["nsc"]][0]
        oid = "w_" + "".join(ch if ch.isalnum() else "_" for ch in f"{p['line']}__{p['nsc']}")
        ops.append({"id": oid, "kind": "search", "query": f"\"{a}\" {d} IC50 µM cells", "limit": 10,
                    "pair": [p["line"], p["nsc"]]})
    (HERE / "jobs/cs_search_test.json").write_text(json.dumps(ops[:40], indent=0))
    rest = ops[40:]
    for i in range(0, len(rest), chunk):
        (HERE / f"jobs/cs_search_{i // chunk:02d}.json").write_text(json.dumps(rest[i:i + chunk], indent=0))
    print(len(ops), "ops;", (len(rest) + chunk - 1) // chunk, "chunks + test(40)")


if __name__ == "__main__":
    main()
