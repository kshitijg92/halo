"""corpus2 step 2: candidate papers from the cached search pages (untrusted data), pre-fetch exclusions, deterministic sample.

Per paper: every (family, year) cell it was returned in, with its relevance rank there. Pre-fetch exclusions, first reason counted:
  no_pmcid; test_paper_pmcid / test_paper_doi (common2.is_test); pubtype:<review|editorial|letter|comment|preprint|retracted|
  erratum|correction>; review_title ('review' as a word in the title); licence_not_cc:<value> (Europe PMC core 'license' field
  present and not Creative Commons / CC0). A missing licence field is kept and re-checked from the JATS after fetching.
  NC / ND / SA licences are kept and flagged.
Candidate pool: the smallest K (1..100) such that eligible papers ranked < K in at least one cell number >= TARGET (6,000);
if no K reaches it, all eligible papers. Sample to BUDGET (4,000): each paper's primary cell is its best-ranked cell (ties: family
order, then year); within a cell papers are ordered by sha256('c2sample|SEED|pmcid'); cells are interleaved round-robin (1st of
every cell, then 2nd, ...) until BUDGET. Papers flagged in_methods_dev (methods_dev/split.json dev papers) are kept, flagged.
Run: python3 -I -B code/candidates.py -> search/candidates.jsonl, search/sample.jsonl, search/search_stats.json"""
import sys
sys.dont_write_bytecode = True
import glob  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/corpus2/code")
import common2 as C  # noqa: E402
from search import FAMILIES, YEARS  # noqa: E402

TARGET, BUDGET = 6000, 4000
FAM_ORDER = list(FAMILIES)
BAD_PUBTYPE = re.compile(r"review|editorial|letter|comment|preprint|retract|erratum|correction|news|case report", re.I)
CC_RX = re.compile(r"^(?:cc0|cc by(?:-nc)?(?:-nd|-sa)?|cc-by.*|public domain)$", re.I)


def main():
    rows = defaultdict(lambda: {"cells": []})
    pages = 0
    for f in sorted(glob.glob(str(C.C2 / "search/raw/q_*_p*.json"))):
        d = json.loads(Path(f).read_text())
        m = d["meta"]
        if m["status"] != 200:
            continue
        pages += 1
        res = ((d["response"].get("resultList") or {}).get("result")) or []
        for i, r in enumerate(res):
            rank = (m["page"] - 1) * 100 + i
            key = r.get("pmcid") or ("noid:" + str(r.get("id")))
            x = rows[key]
            x["cells"].append([m["family"], m["year"], rank])
            if "pmcid" not in x:
                ji = (r.get("journalInfo") or {}).get("journal") or {}
                x.update(pmcid=r.get("pmcid"), doi=C.norm_doi(r.get("doi")), title=(r.get("title") or "")[:300],
                         year=int(r.get("pubYear") or 0), journal=ji.get("medlineAbbreviation") or ji.get("title") or "",
                         licence_search=r.get("license"), pub_types=sorted(set((r.get("pubTypeList") or {}).get("pubType") or [])),
                         source=r.get("source"))
    dev = set(json.loads((C.AL / "methods_dev/split.json").read_text()).get("dev_papers", []))
    excl = Counter()
    lic_excluded = Counter()
    for key, x in rows.items():
        x["cells"].sort(key=lambda c: (c[2], FAM_ORDER.index(c[0]), c[1]))
        x["best_rank"] = x["cells"][0][2]
        x["family"], x["family_year"] = x["cells"][0][0], x["cells"][0][1]
        why = None
        if not x.get("pmcid"):
            why = "no_pmcid"
        elif C.is_test(x["pmcid"], x["doi"]):
            why = "test_paper_" + C.is_test(x["pmcid"], x["doi"]).split("_")[1]
        else:
            bad = [t for t in x["pub_types"] if BAD_PUBTYPE.search(t)]
            if bad:
                why = "pubtype:" + BAD_PUBTYPE.search(bad[0]).group(0).lower()
            elif re.search(r"\breview\b", x["title"], re.I):
                why = "review_title"
            elif x["licence_search"] and not CC_RX.match(x["licence_search"].strip()):
                why = "licence_not_cc:" + x["licence_search"]
                lic_excluded[x["licence_search"]] += 1
        x["excluded"] = why
        lic = (x.get("licence_search") or "").lower()
        x["nc_nd_flag"] = ("nc" in lic) or ("nd" in lic)
        x["in_methods_dev"] = x.get("pmcid") in dev
        excl[(why or "eligible").split(":")[0]] += 1
    elig = [x for x in rows.values() if not x["excluded"]]
    K = None
    for k in range(1, 101):
        n = sum(1 for x in elig if x["best_rank"] < k)
        if n >= TARGET:
            K = k
            break
    pool = [x for x in elig if K is None or x["best_rank"] < K]
    by_cell = defaultdict(list)
    for x in pool:
        by_cell[(x["family"], x["family_year"])].append(x)
    for c in by_cell:
        by_cell[c].sort(key=lambda x: C.h("c2sample", C.SEED, x["pmcid"]))
    cells = sorted(by_cell, key=lambda c: (FAM_ORDER.index(c[0]), c[1]))
    sample, j = [], 0
    while len(sample) < min(BUDGET, len(pool)):
        for c in cells:
            if j < len(by_cell[c]) and len(sample) < BUDGET:
                sample.append(by_cell[c][j])
        j += 1
    for x in pool:
        x["in_pool"] = True
    for i, x in enumerate(sample):
        x["sampled"] = True
        x["sample_order"] = i  # round-robin position: any prefix is balanced across (family, year) cells
    allrows = sorted(rows.values(), key=lambda x: (x.get("pmcid") or "~"))
    C.write(C.C2 / "search/candidates.jsonl", allrows)
    C.write(C.C2 / "search/sample.jsonl", sorted(sample, key=lambda x: x["pmcid"]))
    q = C.read(C.C2 / "search/queries.jsonl") if (C.C2 / "search/queries.jsonl").exists() else []
    led = C.read(C.C2 / "search/ledger.jsonl")
    st = {"generated_at": C.date_now(), "queries": len({(m["family"], m["year"]) for m in q}), "pages_used": pages,
          "search_ledger_requests_all_runs": len(led), "search_ledger_status": dict(Counter(str(r["status"]) for r in led)),
          "hitCount_by_family": {f: sum(m["hitCount"] or 0 for m in q if m["family"] == f and m["page"] == 1) for f in FAM_ORDER},
          "hitCount_by_year": {y: sum(m["hitCount"] or 0 for m in q if m["year"] == y and m["page"] == 1) for y in YEARS},
          "results_returned": sum(len(x["cells"]) for x in rows.values()), "unique_records": len(rows),
          "pre_fetch_exclusions_first_reason": dict(excl.most_common()), "licence_not_cc_values": dict(lic_excluded.most_common()),
          "eligible": len(elig), "K_rank_cutoff": K, "candidate_pool": len(pool), "sample": len(sample),
          "pool_licence": dict(Counter(x.get("licence_search") for x in pool).most_common()),
          "sample_licence": dict(Counter(x.get("licence_search") for x in sample).most_common()),
          "sample_nc_nd_flagged": sum(x["nc_nd_flag"] for x in sample),
          "sample_in_methods_dev": sum(x["in_methods_dev"] for x in sample),
          "sample_by_family": dict(Counter(x["family"] for x in sample)),
          "sample_by_pubyear": dict(sorted(Counter(x["year"] for x in sample).items())),
          "pool_by_family": dict(Counter(x["family"] for x in pool)),
          "pool_by_pubyear": dict(sorted(Counter(x["year"] for x in pool).items())),
          "sample_top_journals": dict(Counter(x["journal"] for x in sample).most_common(20)),
          "cells_short_of_round_robin_depth": sum(len(by_cell[c]) < j for c in cells)}
    (C.C2 / "search/search_stats.json").write_text(json.dumps(st, indent=1) + "\n")
    print(json.dumps({k: v for k, v in st.items() if k not in ("hitCount_by_year", "pool_by_pubyear")}, indent=1))


if __name__ == "__main__":
    main()
