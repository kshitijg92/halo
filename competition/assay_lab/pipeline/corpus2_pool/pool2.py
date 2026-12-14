"""Corpus-2 claim pool (PREREG_CORPUS2.md section 2). Stdlib only, CPU only, no labels or model scope outputs read.
Usage:
  python3 -I -B pool2.py --claims CLAIMS.jsonl --units UNITS.jsonl --fulltext DIR --out WORKDIR [--papers PAPERS.jsonl]
                         [--test-keep-dev-papers] [--allow-format-mismatch]
  -> WORKDIR/pool_main.jsonl, pool_broad.jsonl, pool_stats.json, SOURCES.json (+ TEST_ONLY in test mode)

Input: claims in the casestudy/work/claims.jsonl format (gpt-oss-120b extractions), units in the units.jsonl format, a JATS
full-text dir (PMCxxxx.xml), optionally papers metadata in the papers.jsonl format (else derived from the XML).
The stored resolution fields (line, nsc, line_status, fail) are NOT trusted: the line and drug are re-resolved from the
extracted names with claims.resolve_line / resolve_drug, and the stored fail tag is never used.

Every claim goes through these steps; the first exclusion reason is counted:
  not_a_claim (claim_type 'not_a_claim'); malformed_row (no unit_id / paper / extracted dict)
  test_paper (PMCID among the 95 test papers) / test_paper_doi (DOI of a test paper)
  dev_paper (PMCID in methods_dev pool.jsonl or pool_ext.jsonl) / dev_paper_doi            [skipped with --test-keep-dev-papers]
  duplicate_paper_doi (another PMCID in the claims file has the same DOI; the lowest PMCID number is kept)
  ledger_line_exact / ledger_line_alias_substring (methods_dev/pool.py ledger_match: the 7 ledger lines, aliases included)
  ledger_line_corpus1_parser / noncancer_line_corpus1_parser (exclusion only: the claim row's stored corpus-1 Cellosaurus verdict
     line_status 'excluded' or a ledger_line field / line_status 'cellosaurus_noncancer'; absent on the old claims)
  unit_missing / non_xml_unit (unit kind 'md' or source not europepmc_xml)
  licence_not_cc:<licence> (claim row licence, else the paper metadata licence)
  no_fulltext / fulltext_unparseable
  not_mappable:<why> (stage 4: claims.implication() gives no clause; the dose window is not applied)
  -> classified: stage-5 coded rules (methods_dev/pool.py coded_checks: claims.main()'s check sequence minus the ALMANAC dose
     window and ALMANAC row, plus its ext:* checks for unresolved names). pass -> main; any check -> broad
  duplicate_same_unit (paper, unit, extracted line, drug) / duplicate_same_claim (paper, extracted line, drug, claim type,
     relation, value, dose, viability: the same statement in another unit); main before broad, then file order
  no_methods_text (the unchanged input builder finds no Methods text for the claim: chars_methods == 0)
pool_main = mappable + coded pass ("test-like"); pool_broad = mappable + coded fail, failing checks recorded, easy_positive =
at least one scope check (stratum = the first scope check in coded order; 'mechanical_only' otherwise)."""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import datetime  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/corpus2_pool")
import common2 as C2  # noqa: E402

P1, CL, B, CM = C2.P1, C2.CL, C2.B, C2.CM
REQUIRED = ("unit_id", "paper", "extracted")


def date_now():
    return subprocess.run(["date"], capture_output=True, text=True).stdout.strip()


def num_key(v):
    try:
        return f"{float(v):.6g}"
    except (TypeError, ValueError):
        return str(v)


def describe(xs):
    pp = Counter(x["paper"] for x in xs)
    return {"claims": len(xs), "papers": len(pp), "claims_per_paper": dict(sorted(Counter(pp.values()).items())),
            "claim_types": dict(Counter(x["claim_type"] for x in xs).most_common()),
            "unit_kinds": dict(Counter(x["unit_kind"] for x in xs).most_common()),
            "licences": dict(Counter(x["licence"] for x in xs).most_common()),
            "line_status": dict(Counter(x["line_status"] for x in xs).most_common()),
            "drug_resolved": sum(bool(x["nsc"]) for x in xs),
            "intent_direction": dict(Counter(f"{x['intent']}/{x['paper_direction']}" for x in xs).most_common()),
            "methods_fallback": sum(bool(x.get("methods_fallback")) for x in xs),
            "source_found": sum(bool(x.get("source_found")) for x in xs),
            "unit_recomputed": sum(x["unit_note"] == "unit_recomputed" for x in xs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--claims", required=True)
    ap.add_argument("--units", required=True)
    ap.add_argument("--fulltext", required=True)
    ap.add_argument("--papers", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-keep-dev-papers", action="store_true",
                    help="TEST ONLY: do not exclude the methods_dev dev papers (writes TEST_ONLY; paid stages refuse)")
    ap.add_argument("--allow-format-mismatch", action="store_true")
    a = ap.parse_args()
    out = C2.guard_path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in (a.claims, a.units, a.fulltext) + ((a.papers,) if a.papers else ()):
        C2.guard_path(p)
    t0 = date_now()
    rows = C2.read(a.claims)
    units = {u["unit_id"]: u for u in C2.read(a.units)}
    meta = C2.PaperMeta(a.papers, a.fulltext)
    veto = {(v["unit_id"], v["line"], v["drug"]) for v in json.loads(C2.VETO.read_text())["veto"]}  # keys only
    view = C2.setup_builder(units, a.fulltext)
    test_pm, test_doi = C2.test_ids()
    dev_pm, dev_doi = C2.dev_ids()
    ft = Path(a.fulltext)
    have_ft = {p.stem for p in ft.glob("PMC*.xml")}

    # one DOI per paper: the claim rows' DOI, else the paper metadata's (papers file or XML); used for the test / dev DOI
    # exclusions and the paper-level DOI duplicates (the lowest PMCID number is kept)
    paper_doi = {}
    for r in rows:
        if isinstance(r, dict) and r.get("paper") and r.get("doi"):
            paper_doi.setdefault(r["paper"], C2.norm_doi(r["doi"]))
    doi_from_meta = 0
    for p in sorted({r["paper"] for r in rows if isinstance(r, dict) and r.get("paper")} - set(paper_doi)):
        try:
            m = meta.get(p) or {}
        except Exception:  # noqa: BLE001
            m = {}
        if m.get("doi"):
            paper_doi[p] = C2.norm_doi(m["doi"])
            doi_from_meta += 1
    by_doi = defaultdict(set)
    for p, d in paper_doi.items():
        if d:
            by_doi[d].add(p)
    dup_paper = set()
    for d, ps in by_doi.items():
        if len(ps) > 1:
            keep = min(ps, key=lambda p: (int(p[3:]) if p[3:].isdigit() else 10 ** 12, p))
            dup_paper |= ps - {keep}

    excl = Counter()
    fate = defaultdict(list)  # (paper, unit_id, line_key, drug_key) -> fates of every row with that key (test-mode comparison)
    resol = Counter()
    lic_src = Counter()
    lic_disagree = 0
    ledger_names = Counter()
    format_stage_n = 0
    parse_ok = {}
    classified = []
    for i, r in enumerate(rows):
        if not isinstance(r, dict) or any(k not in r for k in REQUIRED) or not isinstance(r.get("extracted"), dict):
            excl["malformed_row"] += 1
            continue
        c0 = r["extracted"]
        ls, line = CL.resolve_line(c0.get("line"))
        nsc = CL.resolve_drug(c0.get("drug"))
        for k, v in (("line_status", ls), ("line", line), ("nsc", nsc)):
            if k in r:
                resol[f"{k}_{'same' if r[k] == v else 'differs'}"] += 1
        line_key = C2.alnum(c0.get("line"))
        drug_key = nsc or C2.alnum(CL.SALTS.sub("", c0.get("drug") or ""))
        key4 = (r["paper"], r["unit_id"], line_key, drug_key)

        def drop(reason):
            excl[reason] += 1
            fate[key4].append(reason)

        if c0.get("claim_type") == "not_a_claim":
            drop("not_a_claim")
            continue
        paper = r["paper"]
        doi = paper_doi.get(paper, "")
        if paper in test_pm:
            drop("test_paper")
            continue
        if doi and doi in test_doi:
            drop("test_paper_doi")
            continue
        if not a.test_keep_dev_papers:
            if paper in dev_pm:
                drop("dev_paper")
                continue
            if doi and doi in dev_doi:
                drop("dev_paper_doi")
                continue
        if paper in dup_paper:
            drop("duplicate_paper_doi")
            continue
        lm = P1.ledger_match({"line_status": ls, "extracted": c0})
        if lm:
            drop(lm)
            ledger_names[(lm, c0.get("line"))] += 1
            continue
        # corpus-1's parser (corpus2/code/parse_claims2.py) resolves lines against a Cellosaurus lexicon this lane cannot
        # recompute; its stored verdicts are used for EXCLUSION ONLY (they can only remove claims; absent on the old claims)
        st_ls = r.get("line_status")
        if st_ls == "excluded" or r.get("ledger_line"):
            drop("ledger_line_corpus1_parser")
            continue
        if st_ls == "cellosaurus_noncancer":
            drop("noncancer_line_corpus1_parser")
            continue
        format_stage_n += 1
        u = units.get(r["unit_id"])
        if u is None:
            drop("unit_missing")
            continue
        if u.get("kind") == "md" or u.get("source") not in C2.XML_SOURCES:
            drop("non_xml_unit")
            continue
        if paper not in have_ft:
            drop("no_fulltext")
            continue
        try:
            pap = meta.get(paper) or {}
        except Exception:  # noqa: BLE001
            drop("fulltext_unparseable")
            continue
        lic_row, lic_pap = r.get("licence"), pap.get("licence")
        lic = lic_row or lic_pap or "unknown"
        lic_src["claim_row" if lic_row else "paper_meta" if lic_pap else "unknown"] += 1
        lic_disagree += bool(lic_row and lic_pap and lic_row != lic_pap)
        if not str(lic).startswith("cc"):
            drop("licence_not_cc:" + str(lic))
            continue
        if paper not in parse_ok:  # parse once per paper; keep only the verdict (common_m.paper's cache is unbounded)
            try:
                CM.paper(paper)
                parse_ok[paper] = True
            except Exception:  # noqa: BLE001
                parse_ok[paper] = False
            CM.paper.cache_clear()
        if not parse_ok[paper]:
            drop("fulltext_unparseable")
            continue
        c, note = P1.recompute_units(c0)
        imp, why = CL.implication(c)
        if not imp:
            drop("not_mappable:" + why)
            continue
        pap_l = dict(pap, licence=lic)
        checks, ext = P1.coded_checks({"line": line, "nsc": nsc}, c, u, pap_l, veto)
        assert not any(ch.startswith("licence_") for ch in checks), checks
        status = "main" if not (checks or ext) else "broad"
        scope = [ch for ch in checks + ext if P1.is_scope_check(ch)]
        mech = [ch for ch in checks + ext if not P1.is_scope_check(ch)]
        classified.append({
            "claim_id": C2.claim_id(paper, r["unit_id"], line_key, drug_key), "paper": paper, "unit_id": r["unit_id"],
            "unit_kind": r.get("unit_kind") or u.get("kind"), "doi": r.get("doi") or pap.get("doi"), "licence": lic,
            "article_type": pap.get("article_type"), "source_fail_tag_untrusted": r.get("fail"), "line_status": ls, "line": line,
            "nsc": nsc, "drug": CL.DRUGS[nsc][0] if nsc else None, "line_shown": line or c.get("line"),
            "drug_shown": (CL.DRUGS[nsc][0] if nsc else None) or c.get("drug"), "line_key": line_key, "drug_key": drug_key,
            "claim_type": c.get("claim_type"), "unit_note": note, "sentence": r.get("sentence") or u.get("text"),
            "extracted": c, "extracted_by": r.get("extracted_by"), "intent": imp[0], "paper_direction": imp[1],
            "status": status, "checks": checks, "ext_checks": ext, "scope_checks": scope, "mechanical_checks": mech,
            "easy_positive": bool(scope) if status == "broad" else None,
            "stratum": (scope[0] if scope else "mechanical_only") if status == "broad" else None,
            "_order": i, "_key4": key4})

    # format sanity: most claims reaching the unit / full-text steps should be buildable
    n_fmt_bad = sum(excl[k] for k in ("unit_missing", "non_xml_unit", "no_fulltext", "fulltext_unparseable"))
    fmt = {"claims_reaching_unit_step": format_stage_n, "unit_or_fulltext_failures": n_fmt_bad,
           "failure_fraction": round(n_fmt_bad / format_stage_n, 4) if format_stage_n else None,
           "fulltext_files_found": len(have_ft)}

    # dedupe 1: same unit, line, drug; dedupe 2: the same statement in another unit of the same paper
    rk = {"main": 0, "broad": 1}

    def dedupe(xs, keyf, reason):
        groups = defaultdict(list)
        for x in xs:
            groups[keyf(x)].append(x)
        kept = []
        for g in groups.values():
            g.sort(key=lambda x: (rk[x["status"]], x["_order"]))
            kept.append(g[0])
            for x in g[1:]:
                excl[f"{reason}_{x['status']}"] += 1
                fate[x["_key4"]].append(f"{reason}_{x['status']}")
        return sorted(kept, key=lambda x: x["_order"])

    kept = dedupe(classified, lambda x: x["_key4"], "duplicate_same_unit")
    kept = dedupe(kept, lambda x: (x["paper"], x["line_key"], x["drug_key"], x["claim_type"],
                                   (x["extracted"].get("value_relation") or "=").strip(), num_key(x["extracted"].get("value_uM")),
                                   num_key(x["extracted"].get("dose_uM")), num_key(x["extracted"].get("viability_pct"))),
                  "duplicate_same_claim")
    assert len({x["claim_id"] for x in kept}) == len(kept), "claim id collision"

    # no Methods text: build each claim's input with the unchanged builder (one paper at a time; cache cleared per paper)
    final = []
    cur = None
    for x in sorted(kept, key=lambda x: (x["paper"], x["_order"])):
        if x["paper"] != cur:
            CM.paper.cache_clear()
            view.clear()
            cur = x["paper"]
        view[x["claim_id"]] = C2.claim_view(x)
        try:
            s = B.build(x["claim_id"])["stats"]
        except Exception as e:  # noqa: BLE001
            excl["builder_error"] += 1
            fate[x["_key4"]].append("builder_error:" + type(e).__name__)
            continue
        if s["chars_methods"] == 0:
            excl[f"no_methods_text_{x['status']}"] += 1
            fate[x["_key4"]].append("no_methods_text")
            continue
        x.update(methods_fallback=s["methods_fallback"], source_found=bool(s.get("source_found")),
                 chars_methods=s["chars_methods"], chars_total=s["chars_claim"] + s["chars_paper_text"])
        fate[x["_key4"]].append(x["status"])
        final.append(x)
    CM.paper.cache_clear()
    view.clear()
    final.sort(key=lambda x: x["_order"])
    for x in final:
        x.pop("_order")
        x.pop("_key4")
    main_rows = [x for x in final if x["status"] == "main"]
    broad_rows = [x for x in final if x["status"] == "broad"]
    C2.write(out / "pool_main.jsonl", main_rows)
    C2.write(out / "pool_broad.jsonl", broad_rows)

    easy = [x for x in broad_rows if x["easy_positive"]]
    n_cls = len(main_rows) + len(broad_rows)
    st = {
        "time_start": t0, "time_end": date_now(), "test_keep_dev_papers": a.test_keep_dev_papers,
        "inputs": {"claims": str(Path(a.claims).resolve()), "units": str(Path(a.units).resolve()),
                   "fulltext": str(ft.resolve()), "papers": str(Path(a.papers).resolve()) if a.papers else None},
        "claims_rows": len(rows), "units_rows": len(units), "format_check": fmt,
        "stored_resolution_vs_recomputed": dict(resol),
        "stored_line_status_values": dict(Counter(str(r.get("line_status")) for r in rows if isinstance(r, dict)).most_common()),
        "stored_mixed_ledger_units": sum(bool(r.get("mixed_ledger")) for r in rows if isinstance(r, dict)), "licence_source": dict(lic_src), "licence_row_vs_paper_disagree": lic_disagree,
        "paper_metadata_source": "papers file" if a.papers else "XML via casestudy/code/units.py parse_xml",
        "paper_metadata_counts": meta.counts,
        "extractor_vocabulary": {  # drift check: unexpected values here turn into readout_* / origin_* checks
            k: {"all_rows": dict(Counter(str(r["extracted"].get(k)) for r in rows
                                         if isinstance(r, dict) and isinstance(r.get("extracted"), dict)).most_common(25)),
                "classified": dict(Counter(str(x["extracted"].get(k)) for x in classified).most_common(25))}
            for k in ("claim_type", "readout", "data_origin", "single_agent", "parental_line")},
        "excluded_by_reason": dict(excl.most_common()),
        "excluded_total": sum(excl.values()),
        "test_ids": {"pmcids": len(test_pm), "dois": len(test_doi)}, "dev_ids": {"pmcids": len(dev_pm), "dois": len(dev_doi)},
        "duplicate_paper_doi_papers": len(dup_paper), "papers_with_doi": len(paper_doi), "paper_doi_from_metadata": doi_from_meta,
        "ledger_line_names_dropped": {f"{lm}|{nm}": n for (lm, nm), n in sorted(ledger_names.items(), key=str)},
        "pool_main": describe(main_rows), "pool_broad": describe(broad_rows),
        "pool_broad_easy_positive": len(easy), "pool_broad_mechanical_only": len(broad_rows) - len(easy),
        "broad_strata": dict(Counter(x["stratum"] for x in broad_rows).most_common()),
        "broad_checks_all": dict(Counter(ch for x in broad_rows for ch in x["checks"] + x["ext_checks"]).most_common()),
        "natural_mix_from_coded_rules": {
            "classified_claims": n_cls,
            "coded_in_scope_main": len(main_rows), "coded_out_of_scope_easy_positive": len(easy),
            "mechanical_fail_only": len(broad_rows) - len(easy),
            "main_fraction": round(len(main_rows) / n_cls, 4) if n_cls else None,
            "easy_positive_fraction": round(len(easy) / n_cls, 4) if n_cls else None},
        "rows_accounted": len(rows) == sum(excl.values()) + len(final),
    }
    if a.test_keep_dev_papers:
        st["methods_dev_comparison"] = compare_methods_dev(main_rows, broad_rows, fate)
        (out / "TEST_ONLY").write_text("pipeline test only (methods_dev dev papers kept): paid stages refuse this dir\n")
    srcs = {"claims": a.claims, "units": a.units, "fulltext": a.fulltext, "papers": a.papers}
    C2.write_json(out / "SOURCES.json", {
        "time": st["time_end"], "test_keep_dev_papers": a.test_keep_dev_papers,
        **{k: (str(Path(v).resolve()) if v else None) for k, v in srcs.items()},
        "claims_sha256": C2.sha_file(a.claims), "units_sha256": C2.sha_file(a.units),
        "papers_sha256": C2.sha_file(a.papers) if a.papers else None, "fulltext_xml_files": len(have_ft)})
    C2.write_json(out / "pool_stats.json", st)
    print(json.dumps({k: st[k] for k in ("claims_rows", "format_check", "excluded_by_reason", "natural_mix_from_coded_rules",
                                         "broad_strata", "rows_accounted")}, indent=1))
    print("pool_main", len(main_rows), "papers", st["pool_main"]["papers"], "| pool_broad", len(broad_rows),
          "(easy", len(easy), ") papers", st["pool_broad"]["papers"])
    assert st["rows_accounted"], "row accounting failed"
    if fmt["failure_fraction"] is not None and fmt["failure_fraction"] > 0.5 and not a.allow_format_mismatch:
        raise SystemExit(f"FORMAT MISMATCH: {n_fmt_bad} of {format_stage_n} claims fail the unit / full-text step "
                         f"({json.dumps({k: excl[k] for k in ('unit_missing', 'non_xml_unit', 'no_fulltext', 'fulltext_unparseable')})}); "
                         "check the units file, the full-text dir (PMCxxxx.xml) and unit 'source' values. "
                         "--allow-format-mismatch overrides.")


def compare_methods_dev(main_rows, broad_rows, fate):
    """TEST MODE ONLY: with the dev papers kept, pool_main should contain every methods_dev pool.jsonl / pool_ext.jsonl claim,
    matched by (paper, unit, extracted line key, drug key). Every difference is listed with its fate here."""
    want = {}
    for p in C2.DEV_POOLS:
        for x in C2.read(p):
            want[(x["paper"], x["unit_id"], x["line_key"], x["drug_key"])] = Path(p).name
    got = {(x["paper"], x["unit_id"], x["line_key"], x["drug_key"]): x for x in main_rows}
    broad = {(x["paper"], x["unit_id"], x["line_key"], x["drug_key"]): x for x in broad_rows}
    missing = [{"key": list(k), "from": want[k], "fates_here": fate.get(k, ["not seen"]),
                "checks_here": (broad[k]["checks"] + broad[k]["ext_checks"]) if k in broad else None}
               for k in sorted(want) if k not in got]
    extra = [{"key": list(k), "source_fail_tag_untrusted": got[k]["source_fail_tag_untrusted"]} for k in sorted(got) if k not in want]
    return {"methods_dev_claims": len(want), "in_pool_main": len(want) - len(missing), "missing_from_main": missing,
            "main_not_in_methods_dev": len(extra), "main_not_in_methods_dev_rows": extra,
            "main_not_in_methods_dev_by_tag": dict(Counter(str(e["source_fail_tag_untrusted"]).split(":")[0] for e in extra))}


if __name__ == "__main__":
    main()
