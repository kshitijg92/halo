"""corpus2: fetch report + gateA_methods builder acceptance test. Stdlib only, CPU only, no labels read.
- Fetch stats from fulltext/fetch_counts.json (ledger + disk, written by freeze.py) and fulltext/MANIFEST.tsv; licence mix, years, top-20 journals from units/papers.jsonl
  (JATS licence) joined to search/sample.jsonl (year, journal).
- Methods found: gateA_methods/build_inputs.py and common_m.py imported UNCHANGED; common_m.FULLTEXT and common_m.UNITS are
  re-pointed to corpus2 in this process only (as methods_dev/build_inputs_dev.py does). For every fetched paper:
  B.methods_block(CM.paper(pmcid)) -> 'methods_section' = >= 1 paragraph under a Methods-like top section (B.is_methods);
  'methods_found' = the builder did NOT fall back to the whole body (>= 400 chars from Methods paragraphs).
- Builder acceptance: common_m.claim_for_episode is replaced (this process only) by synthetic claims for a deterministic sample
  of up to 150 units per kind (first non-ledger cancer line and first drug as the claim's line/drug); B.build() is called on each
  and the source-found / row-found rates are reported.
Run: python3 -I -B code/fetch_report.py -> fulltext/fetch_report.json"""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
from collections import Counter  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/corpus2/code")
import common2 as C  # noqa: E402

sys.path.insert(0, str(C.AL / "gateA_methods"))
import build_inputs as B  # noqa: E402  (unchanged)
import common_m as CM  # noqa: E402  (unchanged)

assert B.C is CM
CM.FULLTEXT = C.FULLTEXT
CM.UNITS = C.C2 / "units.jsonl"


def main():
    import freeze  # noqa: E402
    sample = {x["pmcid"]: x for x in C.read(C.C2 / "search/sample.jsonl")}
    on_disk = {pid for pid, _, _ in freeze.read_manifest()}
    fsrc = freeze.read_sources()
    counts = json.loads((C.C2 / "fulltext/fetch_counts.json").read_text())
    papers = {p["paper"]: p for p in C.read(C.C2 / "units/papers.jsonl")}
    kept = [p for p in papers.values() if not p.get("excluded")]
    meth = Counter()
    per_paper = {}
    for i, pid in enumerate(sorted(on_disk)):
        try:
            P = CM.paper(pid)
            _, mi = B.methods_block(P)
            sec, found = mi["n_methods_candidates"] > 0, not mi["methods_fallback"]
        except Exception:  # noqa: BLE001
            sec, found = False, False
            meth["builder_parse_error"] += 1
        per_paper[pid] = found
        meth["methods_section"] += sec
        meth["methods_found"] += found
        meth[f"{fsrc[pid]}:papers"] += 1
        meth[f"{fsrc[pid]}:methods_section"] += sec
        meth[f"{fsrc[pid]}:methods_found"] += found
        if i % 200 == 199:
            CM.paper.cache_clear()
    CM.paper.cache_clear()
    meth_kept = Counter(per_paper.get(p["paper"], False) for p in kept)
    # builder acceptance on a deterministic unit sample
    units = C.read(CM.UNITS)
    view = {}
    for kind in ("body", "table_row", "fig_caption", "abstract"):
        us = sorted([u for u in units if u["kind"] == kind], key=lambda u: C.h("c2bcheck", C.SEED, u["unit_id"]))[:150]
        for u in us:
            eid = "chk_" + u["unit_id"]
            view[eid] = {"unit_id": u["unit_id"], "paper": u["paper"], "unit_kind": u["kind"], "sentence": u["text"],
                         "extracted": {"line": u["cl_lines"][0]["surface"], "drug": u["drugs"][0]["surface"],
                                       "claim_type": "(synthetic check)"},
                         "line": u["cl_lines"][0]["id"], "drug": u["drugs"][0]["surface"]}
    CM.claim_for_episode = lambda: view  # the single substitution (this process only)
    acc = Counter()
    for eid, c in view.items():
        r = B.build(eid)
        k = c["unit_kind"]
        acc[f"{k}:n"] += 1
        acc[f"{k}|{fsrc[c['paper']]}:n"] += 1
        acc[f"{k}|{fsrc[c['paper']]}:source_found"] += bool(r["stats"].get("source_found"))
        acc[f"{k}:source_found"] += bool(r["stats"].get("source_found"))
        if k == "table_row":
            acc[f"{k}:row_found"] += bool(r["stats"].get("row_found"))
        acc[f"{k}:methods_fallback"] += bool(r["stats"]["methods_fallback"])
        acc[f"{k}:no_methods_text"] += r["stats"]["chars_methods"] == 0
        if len(acc) and int(eid[-1], 16) == 0:
            CM.paper.cache_clear()
    yrs = Counter(sample.get(p["paper"], {}).get("year") for p in kept)
    st = {"generated_at": C.date_now(), "manifest_header": (C.C2 / "fulltext/MANIFEST.tsv").read_text().split("\n", 1)[0],
          "sampled": len(sample), "fetch_counts_from_ledger_and_disk": counts,
          "xml_in_manifest": len(on_disk),
          "papers_parsed": len(papers), "papers_excluded_after_fetch": dict(Counter((p.get("excluded") or "kept").split(":")[0]
                                                                                    for p in papers.values())),
          "licence_jats_all": dict(Counter(p.get("licence") for p in papers.values()).most_common()),
          "licence_jats_kept": dict(Counter(p.get("licence") for p in kept).most_common()),
          "kept_nc_or_nd": sum(("nc" in (p.get("licence") or "")) or ("nd" in (p.get("licence") or "")) for p in kept),
          "kept_by_year": dict(sorted(yrs.items(), key=lambda x: str(x[0]))),
          "kept_top20_journals": dict(Counter(sample.get(p["paper"], {}).get("journal") for p in kept).most_common(20)),
          "kept_by_family": dict(Counter(sample.get(p["paper"], {}).get("family") for p in kept)),
          "methods_all_on_disk": dict(sorted(meth.items())),
          "kept_by_fetch_source": dict(Counter(fsrc[p["paper"]] for p in kept)),
          "methods_found_kept_by_fetch_source": dict(Counter(fsrc[p["paper"]] for p in kept if per_paper.get(p["paper"]))),
          "units_per_kept_paper_by_fetch_source_and_kind": {
              f"{fs}|{k}": round(sum(1 for u in units if u["kind"] == k and u["fetch_source"] == fs)
                                 / max(1, sum(1 for p in kept if fsrc[p["paper"]] == fs)), 3)
              for fs in sorted(set(fsrc.values())) for k in ("body", "table_row", "fig_caption", "abstract")}, "methods_found_kept_papers": meth_kept.get(True, 0), "kept_papers": len(kept),
          "builder_acceptance": dict(sorted(acc.items()))}
    (C.C2 / "fulltext/fetch_report.json").write_text(json.dumps(st, indent=1) + "\n")
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
