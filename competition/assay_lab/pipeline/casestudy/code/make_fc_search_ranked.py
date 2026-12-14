"""Firecrawl search job for the clean pairs with the most Europe PMC proximity hits that Firecrawl has not searched yet.
Run: python3 -I -B code/make_fc_search_ranked.py NAME N MIN_HITS"""
import glob
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CS = HERE.parent


def main():
    name, n, mh = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    allops = {}
    for f in glob.glob(str(HERE / "jobs/cs_search_*.json")):
        if "ranked" in f:
            continue
        for o in json.loads(Path(f).read_text()):
            allops[tuple(o["pair"])] = o
    done = set()
    for x in (CS / "work/fc_ledger.jsonl").read_text().splitlines():
        r = json.loads(x)
        if r.get("kind") == "search":
            done.add(r["op_id"])
    for f in glob.glob(str(HERE / "jobs/cs_search_ranked_*.json")):
        done |= {o["id"] for o in json.loads(Path(f).read_text())}
    hits = {}
    for f in glob.glob(str(CS / "raw/europepmc/search/clean_*.json")):
        m = json.loads(Path(f).read_text())["meta"]
        hits[(m["line"], m["nsc"])] = m["hitCount"] or 0
    cand = sorted((p for p in allops if hits.get(p, 0) >= mh and allops[p]["id"] not in done), key=lambda p: (-hits[p], p))
    ops = [allops[p] for p in cand[:n]]
    (HERE / f"jobs/cs_search_ranked_{name}.json").write_text(json.dumps(ops, indent=0))
    print(len(ops), "ops; min hits in job", min((hits[p] for p in cand[:n]), default=None))


if __name__ == "__main__":
    main()
