"""Rebuild the NC claims' extract prompts from Europe PMC at run time and check each against its pinned sha256.
Stdlib only. Network: one GET per NC paper (18) to the Europe PMC REST API, >= 1 s apart, User-Agent batch-client/1.0.
Usage: python3 -I -B rebuild_nc.py --data DIR_OR_HF_ID --out DIR [--xml-dir DIR] [--data-revision main]
  --xml-dir DIR   use XML files already on disk (<PMCID>.xml) instead of fetching (offline / dry run)
Writes OUT/nc_xml/<k>/ (the downloads; a fresh numbered folder per run), OUT/nc_rebuild.json (per-claim status, XML sha256 vs
the test's, fetch log) and OUT/nc_prompts.jsonl (the rebuilt prompts of the claims that reproduced). Both contain or derive from NC paper text: keep OUT local, do not redistribute.
Prints one JSON line: {nc_expected, nc_reproduced, nc_excluded, excluded_claim_ids, status_counts, xml_same_as_test, ...}.
run_eval.py does the same step itself (methods_eval.nc); this script runs it alone."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from methods_eval import core, data, nc, shim  # noqa: E402


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def run(nc_rows, out, xml_dir=None):
    """Fetch (unless xml_dir) and rebuild. Returns (ok {claim_id: messages}, report dict)."""
    M = shim.load()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fetched = None
    if xml_dir is None:                      # a fresh numbered folder per run: downloads never mix with an earlier run's
        k = 1
        while (out / "nc_xml" / str(k)).exists():
            k += 1
        xml_dir = out / "nc_xml" / str(k)
        fetched = nc.fetch_xml([r["pmcid"] for r in nc_rows], xml_dir, log=log)
    ok, rep = nc.rebuild(nc_rows, xml_dir, M)
    st = Counter(r["status"] for r in rep)
    excl = [r["claim_id"] for r in rep if r["status"] != "ok"]
    papers = sorted({r["pmcid"] for r in nc_rows})
    xml_same = {p: next((r.get("xml_same_as_test") for r in rep if r["pmcid"] == p), None) for p in papers}
    report = {"nc_expected": len(nc_rows), "nc_reproduced": len(ok), "nc_excluded": len(excl), "excluded_claim_ids": excl,
              "status_counts": dict(st), "nc_papers": len(papers),
              "papers_xml_same_as_test": sum(bool(v) for v in xml_same.values()),
              "xml_source": f"fetched from Europe PMC into {xml_dir}" if fetched is not None else f"local: {xml_dir}",
              "fetch": fetched, "claims": rep}
    (out / "nc_rebuild.json").write_text(json.dumps(report, indent=1) + "\n")
    core.write_jsonl(out / "nc_prompts.jsonl", [{"claim_id": k, "messages": v, "sha256": core.prompt_sha(v)} for k, v in ok.items()])
    return ok, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--xml-dir")
    ap.add_argument("--data-revision", default="main")
    a = ap.parse_args()
    d = data.load(data.resolve(a.data, Path(a.out) / "data_cache", a.data_revision, log))
    _, rep = run(d["nc"], a.out, Path(a.xml_dir) if a.xml_dir else None)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("claims", "fetch")}))


if __name__ == "__main__":
    main()
