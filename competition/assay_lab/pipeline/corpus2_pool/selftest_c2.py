"""Self-tests for the corpus-2 pipeline (no model, no labels). CPU only.
Usage: python3 -I -B selftest_c2.py [--no-meta]
 1. select_teacher.allocate: sums, caps, floors, determinism (randomised cases, fixed seed)
 2. select_teacher.select on synthetic pools: invariants (check_selection), sizes, 70/30 mix, val size and paper-disjointness,
    the per-paper cap counting main + broad, no backfill, val cap on small pools, empty pools, N above N_MAX refused, and
    independence from input row order
 3. teacher_labels: the label rule, decisive fields, verbatim denominators (empty quotes excluded)
 4. exclusion id sets: 95 test PMCIDs, 46 dev papers, no overlap
 5. (unless --no-meta) paper metadata derived from the XML (casestudy/code/units.py parse_xml) equals casestudy/work/papers.jsonl on
    every old-claims paper that has XML (licence, article_type, title, nci60_paper, doi)"""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
import random  # noqa: E402
from collections import Counter  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/corpus2_pool")
import common2 as C2  # noqa: E402
import select_teacher as ST  # noqa: E402
import teacher_labels as TL  # noqa: E402

STRATA = ["nci60_or_database_context", "origin_public_database", "review_article", "derived_line_or_model", "combination",
          "origin_cited_work", "readout_other", "exposure_out_of_24_96h", "formulation_context"]


def t_allocate():
    assert ST.allocate(0, {"a": 5}) == {"a": 0}
    assert ST.allocate(10, {"a": 3, "b": 4}) == {"a": 3, "b": 4}
    a = ST.allocate(25, {"a": 100, "b": 30, "c": 3}, floor=10)
    assert a["c"] == 3 and sum(a.values()) == 25 and a["a"] > a["b"], a
    a = ST.allocate(15, {s: 50 for s in "abcdef"}, floor=10)  # floors (60) do not fit -> plain proportional
    assert sum(a.values()) == 15 and max(a.values()) - min(a.values()) <= 1, a
    rnd = random.Random(7)
    for _ in range(2000):
        sizes = {f"s{i}": rnd.randint(0, 300) for i in range(rnd.randint(1, 15))}
        q = rnd.randint(0, sum(sizes.values()) + 50)
        a = ST.allocate(q, sizes)
        nz = {s: n for s, n in sizes.items() if n > 0}
        assert sum(a.values()) == min(q, sum(nz.values())) and all(a[s] <= nz[s] for s in a)
        if q < sum(nz.values()) and sum(min(n, C2.STRATUM_FLOOR) for n in nz.values()) <= q:
            assert all(a[s] >= min(nz[s], C2.STRATUM_FLOOR) for s in a)
        assert a == ST.allocate(q, dict(reversed(list(sizes.items()))))
    return "ok"


def pools(n_main_papers, n_broad_papers, seed, max_main=6, max_broad=8, mech_frac=0.1):
    rnd = random.Random(seed)
    main, broad = [], []
    for i in range(n_main_papers):
        p = f"PMC{1000000 + i}"
        for j in range(rnd.randint(1, max_main)):
            main.append({"claim_id": C2.h("m", seed, p, j)[:24], "paper": p, "easy_positive": None, "stratum": None})
    for i in range(n_broad_papers):
        p = f"PMC{1000000 + rnd.randint(0, int(1.5 * n_broad_papers))}"
        for j in range(rnd.randint(1, max_broad)):
            ep = rnd.random() > mech_frac
            broad.append({"claim_id": C2.h("b", seed, p, j, rnd.random())[:24], "paper": p, "easy_positive": ep,
                          "stratum": rnd.choice(STRATA[:3] * 6 + STRATA) if ep else "mechanical_only"})
    return main, broad


def t_select():
    out = {}
    # large pools: full size, exact mix
    m, b = pools(3000, 2500, 1)
    sel, info = ST.select(m, b, C2.N_MAX)
    ST.check_selection(sel, m, b, C2.N_MAX)
    nm = sum(x["pool"] == "main" for x in sel)
    assert len(sel) == C2.N_MAX and nm == round(C2.MAIN_SHARE * C2.N_MAX), (len(sel), nm)
    nv = sum(x["split"] == "val" for x in sel)
    assert C2.VAL_TARGET <= nv <= C2.VAL_TARGET + C2.CAP_PER_PAPER - 1, nv
    assert info["strata_alloc"] and sum(info["strata_alloc"].values()) == len(sel) - nm
    out["large"] = {"selected": len(sel), "main": nm, "val": nv, "broad": len(sel) - nm}
    # order independence: shuffled rows give the same selection
    rnd = random.Random(3)
    m2, b2 = [dict(x) for x in m], [dict(x) for x in b]
    rnd.shuffle(m2)
    rnd.shuffle(b2)
    sel2, _ = ST.select(m2, b2, C2.N_MAX)
    assert [x["claim_id"] for x in sel2] == [x["claim_id"] for x in sel], "selection depends on input order"
    # smaller N
    sel3, info3 = ST.select(m, b, 1000)
    ST.check_selection(sel3, m, b, 1000)
    assert len(sel3) == 1000 and info3["val_target"] == min(C2.VAL_TARGET, int(700 * C2.VAL_MAX_FRAC_OF_MAIN))
    # short main pool: no backfill, val capped at a third of main
    m, b = pools(20, 400, 2, max_main=3)
    sel, info = ST.select(m, b, C2.N_MAX)
    ST.check_selection(sel, m, b, C2.N_MAX)
    nm = sum(x["pool"] == "main" for x in sel)
    assert nm == info["main_after_paper_cap"] and len(sel) - nm == round(nm * 3 / 7), (nm, len(sel))
    assert info["val_target"] == nm // 3
    out["short_main"] = {"main": nm, "broad": len(sel) - nm, "val": info["val_claims"]}
    # per-paper cap counts main + broad: papers that hold 4 main get no broad
    full = {x["paper"] for x in sel if x["pool"] == "main"}
    pc = Counter(x["paper"] for x in sel if x["pool"] == "main")
    assert all(pc[x["paper"]] < C2.CAP_PER_PAPER for x in sel if x["pool"] == "broad" and x["paper"] in full)
    # empty pools
    assert ST.select([], b, C2.N_MAX)[0] == []
    m, _ = pools(50, 0, 4)
    sel, _ = ST.select(m, [], C2.N_MAX)
    ST.check_selection(sel, m, [], C2.N_MAX)
    assert all(x["pool"] == "main" for x in sel) and sel
    try:
        ST.select(m, [], C2.N_MAX + 1)
        raise RuntimeError("N above N_MAX must be refused")
    except AssertionError:
        pass
    return out


def t_labels():
    def d(p, reason="meets_all_rules", q="", qv=None):
        return {"pred": p, "reasons": [reason] if p != "invalid" else [], "quote": q, "quote_verbatim": qv}

    def e(p, reasons=(), qv=None):
        return {"pred": p, "reasons": list(reasons), "quote_verbatim": qv or {}}
    assert TL.label_of(d("in_scope"), e("in_scope")) == ("agree", "in_scope")
    assert TL.label_of(d("out_of_scope", "not_single_agent"), e("out_of_scope", ["exposure_out_of_range"])) == ("agree", "out_of_scope")
    assert TL.label_of(d("in_scope"), e("out_of_scope", ["not_single_agent"])) == ("disagree", None)
    assert TL.label_of(d("invalid"), e("in_scope")) == ("missing", None)
    assert TL.label_of(d("in_scope"), e("invalid")) == ("missing", None)
    ex = e("out_of_scope", ["exposure_out_of_range", "modified_or_derived_line"],
           {"exposure_hours": True, "cell_modification": None, "readout": False})
    assert TL.decisive(ex) == {"exposure_hours": True, "cell_modification": None}
    assert TL.decisive(e("in_scope", [], {"readout": True})) == {}
    assert set(TL.CODE_FIELD) == {"exposure_out_of_range", "readout_not_growth", "not_2d_culture", "modified_or_derived_line",
                                  "not_single_agent", "cited_not_measured"}
    assert TL.rate(3, 1) == {"nonempty": 4, "verbatim": 3, "rate": 0.75} and TL.rate(0, 0)["rate"] is None
    return "ok"


def t_ids():
    tp, td = C2.test_ids()
    dp, dd = C2.dev_ids()
    assert len(tp) == 95 and len(dp) == 46 and not (tp & dp) and not (td & dd), (len(tp), len(dp))
    return {"test_pmcids": len(tp), "test_dois": len(td), "dev_pmcids": len(dp), "dev_dois": len(dd)}


def t_meta():
    papers = {p["paper"]: p for p in C2.read(C2.OLD_PAPERS)}
    ids = sorted({r["paper"] for r in C2.read(C2.OLD_CLAIMS)})
    n = bad = 0
    diff = Counter()
    for p in ids:
        m = C2.PaperMeta.from_xml(C2.OLD_FULLTEXT, p)
        if m is None or p not in papers:
            continue
        n += 1
        for k in ("licence", "article_type", "title", "nci60_paper", "doi"):
            if m.get(k) != papers[p].get(k):
                diff[k] += 1
        bad += any(m.get(k) != papers[p].get(k) for k in ("licence", "article_type", "title", "nci60_paper", "doi"))
    assert bad == 0, dict(diff)
    return {"papers_compared": n, "mismatches": bad}


if __name__ == "__main__":
    res = {"allocate": t_allocate(), "select": t_select(), "labels": t_labels(), "ids": t_ids()}
    if "--no-meta" not in sys.argv:
        res["xml_metadata_vs_papers_jsonl"] = t_meta()
    print(json.dumps(res, indent=1))
    print("selftest_c2 ok")
