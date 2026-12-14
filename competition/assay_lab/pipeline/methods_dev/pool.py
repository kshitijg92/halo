"""Build the non-eval Methods-reading pool (PREREG_DEV.md section 1). Stdlib only, CPU only, no labels or model scope outputs read.
Usage: python3 -I -B pool.py            -> pool.jsonl, pool_ext.jsonl, pool_coded_out.jsonl, split.json, pool_stats.json

Source: casestudy/work/claims.jsonl (gpt-oss-120b extractions resolved by casestudy/code/claims.py), units.jsonl, papers.jsonl.
Primary candidates (pool.jsonl): fail tags pair_not_in_clean_rows and pair_unresolved (stage 3; MAPPING.md 'Stages').
Extension candidates (pool_ext.jsonl, opt-in secondary only): non-test claims that reached stage 5 on a clean pair and failed only
on ALMANAC conditions (incompatible:no_almanac_dose_in_window alone, compatible_but_row_dropped_no_inhibition) or were usable.
Exclusions, in this order (first reason counted):
  test_paper (PMCID anywhere in casestudy_episodes.jsonl) / test_paper_doi (same DOI as a test paper);
  ledger_line_exact (line_status 'excluded', or the extracted line equals an alias of the 7 ledger lines, case- and
  punctuation-insensitive) / ledger_line_alias_substring (an alias of the 7 lines appears inside the extracted line text);
  md_unit (firecrawl markdown units; the test set has none) / no_fulltext / fulltext_unparseable;
  not_mappable:<why> (stage 4: claims.implication() gives no clause; the dose window, which needs the ALMANAC grid, is not
  applied);
  coded rules (stage 5 as claims.main() implements it, minus no_almanac_dose_in_window and the ALMANAC row) -> pool_coded_out;
  duplicate on (paper, unit_id, extracted line, drug), keeping a passing claim first, then file order;
  the per-paper cap of 6 by a fixed hash order.
claims.py is imported unchanged (helpers and regexes); its inline check sequence is re-built here and verified against every
recorded check list in claims.jsonl (see verify())."""
import sys
sys.dont_write_bytecode = True
import copy  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/methods_dev")
import common_dev as D  # noqa: E402

sys.path.insert(0, str(D.CSCODE))
import claims as CL  # noqa: E402  (installs casestudy/code/csguard: refuses final/sealed/secret paths)

sys.path.insert(0, str(D.GM))
import common_m as CM  # noqa: E402

POOL_TAGS = ("pair_not_in_clean_rows", "pair_unresolved")
EXT_DOSEWIN = "incompatible:no_almanac_dose_in_window"
EXT_TAGS = ("compatible_but_row_dropped_no_inhibition", "usable")
LEDGER_ALIASES = sorted({D.alnum(a) for ln, als in CL.EXCLUDED_LINES.items() for a in als + [ln]})
SCOPE_CHECKS = {"combination", "derived_line_or_model", "nci60_or_database_context", "nci60_paper_table_or_gi50",
                "combination_context", "derivative_line_in_text", "formulation_context", "row_label_not_the_drug",
                "review_article", "derived_line_row_label", "exposure_out_of_24_96h", "ext:derivative_line_in_text",
                "ext:row_label_not_the_drug"}
SCOPE_PREFIX = ("origin_", "readout_")


def is_scope_check(ch):
    return ch in SCOPE_CHECKS or ch.startswith(SCOPE_PREFIX)


def row_label_ok_syn(u, syn):
    """claims.row_label_ok with an explicit synonym list (used when the drug is unresolved: syn = [extracted drug name])."""
    lab = re.sub(r"^\[[^\]]*\]\s*", "", u["text"].split("\nRow:", 1)[-1].split("|")[0].strip())
    syn = [x for x in syn if x]
    if not any(re.search(r"(?<![A-Za-z0-9])" + re.escape(x) + r"(?![A-Za-z0-9])", lab, re.I) for x in syn):
        return True
    core = CL.key(CL.SALTS.sub("", CL.UNIT_TOK.sub(" ", lab)))
    return core in {CL.key(x) for x in syn}


def recompute_units(e):
    """claims.main()'s deterministic unit re-conversion (pair_unresolved rows exited before it). Returns (copy, unit_note)."""
    c = copy.deepcopy(e)
    note = None
    for vk, rk in (("value_uM", "value_raw"), ("dose_uM", "dose_raw")):
        rv = CL.raw_to_uM(c.get(rk))
        mv = CL.fnum(c.get(vk))
        if rv is not None and mv is not None and abs(rv - mv) > 0.01 * max(rv, mv):
            c[vk] = rv
            note = "unit_recomputed"
    return c, note


def coded_checks(rec, c, u, pap, veto):
    """The stage-5 check sequence of claims.main(), in its order, minus no_almanac_dose_in_window (ALMANAC dose grid) and the
    ALMANAC row lookup. Returns (checks, ext_checks): checks use the original semantics exactly (verified); ext_checks apply
    the line/drug-dependent checks with the extracted name when the line or drug is unresolved (the original skips them)."""
    line, nsc = rec["line"], rec["nsc"]
    checks, ext = [], []
    if c.get("single_agent") is False:
        checks.append("combination")
    if c.get("parental_line") is False:
        checks.append("derived_line_or_model")
    origin = c.get("data_origin")
    if origin != "this_study":
        checks.append("origin_" + str(origin))
    if CL.NCI60.search(u["text"] + " " + u.get("prev", "")) or CL.PRISM_CS.search(u["text"]):
        checks.append("nci60_or_database_context")
    elif pap.get("nci60_paper") and (u["kind"] == "table_row" or c.get("claim_type") in ("gi50", "tgi", "lc50")):
        checks.append("nci60_paper_table_or_gi50")
    ct = c.get("claim_type")
    if ct == "net_kill_at_dose" and not CL.NET_KILL_TXT.search(u["text"]):
        checks.append("net_kill_not_explicit")
    if ct in ("effect_at_dose", "resistant_up_to") and u["kind"] != "table_row" and CL.COMBO_TXT.search(u["text"]):
        checks.append("combination_context")

    def deriv(aliases):
        return any(re.search(r"(?<![A-Za-z0-9])" + re.escape(a) + r"(?:/[A-Za-z0-9]|-R\b|R\b)", u["text"], re.I) for a in aliases)
    if ct in ("effect_at_dose", "resistant_up_to"):
        if line and deriv(CL.LINES.get(line) or CL.EXCLUDED_LINES.get(line) or []):
            checks.append("derivative_line_in_text")
        elif not line and c.get("line") and deriv([c.get("line")]):
            ext.append("ext:derivative_line_in_text")
    if u["kind"] == "table_row":
        if line:
            tcc = CL.table_cell_check(u, c, (CL.LINES.get(line) or CL.EXCLUDED_LINES.get(line) or []) + [c.get("line") or line],
                                      ([CL.DRUGS[nsc][0]] + CL.DRUGS[nsc][1] + [c.get("drug") or ""]) if nsc else ())
            if tcc == "mismatch":
                checks.append("table_cell_mismatch")
        elif c.get("line"):
            names = ([CL.DRUGS[nsc][0]] + CL.DRUGS[nsc][1] + [c.get("drug") or ""]) if nsc else [c.get("drug") or ""]
            if CL.table_cell_check(u, c, [c.get("line")], [x for x in names if x]) == "mismatch":
                ext.append("ext:table_cell_mismatch")
    if not CL.grounded(u, c):
        checks.append("number_not_in_text")
    if not CL.MOLAR_UNIT.search(u["text"]):
        checks.append("unit_not_stated_in_text")
    if CL.FORMULATION.search(u["text"]):
        checks.append("formulation_context")
    if u["kind"] == "table_row":
        if nsc and not CL.row_label_ok(u, nsc):
            checks.append("row_label_not_the_drug")
        elif not nsc and not row_label_ok_syn(u, [c.get("drug") or ""]):
            ext.append("ext:row_label_not_the_drug")
    if (u["unit_id"], line, CL.DRUGS[nsc][0] if nsc else None) in veto:
        checks.append("hand_check_veto")
    if "review" in (pap.get("article_type") or "").lower() or re.search(r"\breview\b", pap.get("title") or "", re.I):
        checks.append("review_article")
    if u["kind"] == "table_row":
        lab = re.sub(r"^\[[^\]]*\]\s*", "", u["text"].split("\nRow:", 1)[-1].split("|")[0].strip())
        for a in sorted(set([c.get("line") or ""] + CL.LINES.get(line or "", [])), key=len, reverse=True):
            if a and a.upper() in lab.upper():
                rest = lab.upper().split(a.upper(), 1)[1].strip(" -_()[]:;,*")
                if rest and rest.lower() not in CL.PARENTAL_OK:
                    checks.append("derived_line_row_label")
                break
    ro = c.get("readout")
    if ro not in CL.OK_READOUT and ro not in ("not stated", None):
        checks.append("readout_" + str(ro))
    eh = CL.fnum(c.get("exposure_h"))
    if eh is not None and not 24 <= eh <= 96:
        checks.append("exposure_out_of_24_96h")
    lic = pap.get("licence") or "unknown"
    if not lic.startswith("cc"):
        checks.append("licence_" + lic)
    return checks, ext


def load():
    units = {u["unit_id"]: u for u in D.read(D.UNITS)}
    papers = {p["paper"]: p for p in D.read(D.PAPERS)}
    veto = {(v["unit_id"], v["line"], v["drug"]) for v in json.loads(D.VETO.read_text())["veto"]}  # keys only
    return D.read(D.CLAIMS), units, papers, veto


def verify(rows, units, papers, veto):
    """Re-run coded_checks over every claim whose check list claims.py recorded (incompatible:*, usable, row-dropped: the latter
    two passed every check) and assert equality, minus no_almanac_dose_in_window. Aggregates only."""
    n, bad, n_rl = 0, 0, 0
    for r in rows:
        f = r.get("fail") or "usable"
        if f.startswith("incompatible:"):
            want = [x for x in f.split(":", 1)[1].split(",") if x != "no_almanac_dose_in_window"]
        elif f in EXT_TAGS:
            want = []
        else:
            continue
        u = units[r["unit_id"]]
        c, _ = recompute_units(r["extracted"])
        got, _ = coded_checks(r, c, u, papers.get(u["paper"], {}), veto)
        n += 1
        bad += got != want
        if u["kind"] == "table_row" and r["nsc"]:
            n_rl += 1
            assert row_label_ok_syn(u, [CL.DRUGS[r["nsc"]][0]] + CL.DRUGS[r["nsc"]][1]) == CL.row_label_ok(u, r["nsc"])
    assert bad == 0, f"coded_checks disagrees with claims.py on {bad} of {n} recorded check lists"
    return {"recorded_check_lists_compared": n, "disagreements": bad, "row_label_variant_checked": n_rl}


def ledger_match(rec):
    if rec["line_status"] == "excluded":
        return "ledger_line_exact"
    k = D.alnum(rec["extracted"].get("line"))
    if k and k in LEDGER_ALIASES:
        return "ledger_line_exact"
    if k and any(a in k for a in LEDGER_ALIASES):
        return "ledger_line_alias_substring"
    return None


def main():
    rows, units, papers, veto = load()
    ver = verify(rows, units, papers, veto)
    test = D.test_pmcids()
    test_doi = {(papers[p].get("doi") or "").lower() for p in test if p in papers} - {""}
    have_ft = {p.stem for p in D.FULLTEXT.glob("PMC*.xml")}
    st = {"verify": ver, "source_fail_tags_all": dict(Counter((r.get("fail") or "usable").split(":")[0] for r in rows))}
    excl = {"pool": Counter(), "ext": Counter()}
    ledger_names = Counter()
    ledger_any = Counter()  # ledger-line hits among candidates irrespective of exclusion order
    classified = []
    for i, r in enumerate(rows):
        f = r.get("fail") or "usable"
        fam = "pool" if f in POOL_TAGS else "ext" if (f == EXT_DOSEWIN or f in EXT_TAGS) else None
        if fam is None:
            continue
        lm = ledger_match(r)
        if lm:
            ledger_any[(fam, lm)] += 1
        u = units.get(r["unit_id"])
        if r["paper"] in test:
            excl[fam]["test_paper"] += 1
            continue
        if (r.get("doi") or "").lower() in test_doi:
            excl[fam]["test_paper_doi"] += 1
            continue
        if lm:
            excl[fam][lm] += 1
            ledger_names[(lm, r["extracted"].get("line"))] += 1
            continue
        if u is None:
            excl[fam]["unit_missing"] += 1
            continue
        if u["kind"] == "md" or u.get("source") != "europepmc_xml":
            excl[fam]["md_unit"] += 1
            continue
        if r["paper"] not in have_ft:
            excl[fam]["no_fulltext"] += 1
            continue
        try:
            CM.paper(r["paper"])
        except Exception:  # noqa: BLE001
            excl[fam]["fulltext_unparseable"] += 1
            continue
        c, note = recompute_units(r["extracted"])
        imp, why = CL.implication(c)
        pap = papers.get(u["paper"], {})
        line_key = D.alnum(c.get("line"))
        drug_key = r["nsc"] or D.alnum(CL.SALTS.sub("", c.get("drug") or ""))
        base = {"dev_id": D.dev_id(r["paper"], r["unit_id"], line_key, drug_key), "paper": r["paper"], "unit_id": r["unit_id"],
                "unit_kind": r["unit_kind"], "doi": r.get("doi"), "licence": pap.get("licence") or "unknown",
                "article_type": pap.get("article_type"), "source_fail": f, "family": fam, "line_status": r["line_status"],
                "line": r["line"], "nsc": r["nsc"], "drug": r["drug"],
                "line_shown": r["line"] or c.get("line"), "drug_shown": r["drug"] or c.get("drug"),
                "line_key": line_key, "drug_key": drug_key, "claim_type": c.get("claim_type"), "unit_note": note,
                "sentence": r["sentence"], "extracted": c, "extracted_by": r["extracted_by"], "_order": i}
        if not imp:
            excl[fam]["not_mappable:" + why] += 1
            continue
        checks, ext = coded_checks(r, c, u, pap, veto)
        base.update(intent=imp[0], paper_direction=imp[1])
        status = "pass" if not (checks or ext) else "coded_out"
        classified.append(dict(base, status=status, checks=checks, ext_checks=ext))
    # dedupe: one per (paper, unit, extracted line, drug); a passing claim first, then the earlier one in claims.jsonl
    groups = defaultdict(list)
    for x in classified:
        groups[(x["paper"], x["unit_id"], x["line_key"], x["drug_key"])].append(x)
    kept, dups = [], Counter()
    for k, g in groups.items():
        g.sort(key=lambda x: (x["status"] != "pass", x["_order"]))
        kept.append(g[0])
        for x in g[1:]:
            dups[(x["family"], x["status"])] += 1
    kept.sort(key=lambda x: x["_order"])
    assert len({x["dev_id"] for x in kept}) == len(kept)
    for fam in ("pool", "ext"):
        for (fm, s), n in dups.items():
            if fm == fam:
                excl[fam][f"duplicate_{s}"] += n
    passed = {fam: [x for x in kept if x["family"] == fam and x["status"] == "pass"] for fam in ("pool", "ext")}
    coded_out = [x for x in kept if x["status"] == "coded_out"]
    coded_counts = {fam: {"pass": len(passed[fam]), "fail": sum(x["family"] == fam for x in coded_out)} for fam in ("pool", "ext")}
    # per-paper cap of 6 by a fixed hash order (pool first; ext fills a paper only up to 6 in total)
    for x in passed["pool"] + passed["ext"]:
        x["cap_rank_hash"] = D.h("devcap", D.SEED, x["dev_id"])
    per_paper = Counter()
    final = {"pool": [], "ext": []}
    for fam in ("pool", "ext"):
        for x in sorted(passed[fam], key=lambda x: x["cap_rank_hash"]):
            if per_paper[x["paper"]] >= D.CAP_PER_PAPER:
                excl[fam]["over_cap_6_per_paper"] += 1
                continue
            per_paper[x["paper"]] += 1
            final[fam].append(x)
        final[fam].sort(key=lambda x: x["_order"])
    # split by paper: seeded paper order; fill dev to the target with primary (pool) claims, the rest to train
    pool_by_paper = Counter(x["paper"] for x in final["pool"])
    all_papers = sorted({x["paper"] for x in final["pool"] + final["ext"]}, key=lambda p: D.h("devsplit", D.SEED, p))
    dev_p, n_dev = [], 0
    for p in all_papers:
        if n_dev >= D.DEV_TARGET:
            break
        dev_p.append(p)
        n_dev += pool_by_paper[p]
    dev_set = set(dev_p)
    for fam in ("pool", "ext"):
        for x in final[fam]:
            x["split"] = "dev" if x["paper"] in dev_set else "train"
    for x in coded_out:
        x["paper_in_dev"] = x["paper"] in dev_set
        x["paper_in_pool"] = x["paper"] in pool_by_paper
        x["scope_checks"] = [ch for ch in x["checks"] + x["ext_checks"] if is_scope_check(ch)]
        x["mechanical_checks"] = [ch for ch in x["checks"] + x["ext_checks"] if not is_scope_check(ch)]
        x["easy_positive"] = bool(x["scope_checks"])
    for lst in (final["pool"], final["ext"], coded_out):
        for x in lst:
            x.pop("_order", None)
    D.write(D.HERE / "pool.jsonl", final["pool"])
    D.write(D.HERE / "pool_ext.jsonl", final["ext"])
    D.write(D.HERE / "pool_coded_out.jsonl", coded_out)
    split = {"seed": D.SEED, "rule": "papers ordered by sha256('devsplit|SEED|paper'); dev filled until >= DEV_TARGET primary claims",
             "dev_target": D.DEV_TARGET, "dev_papers": sorted(dev_set),
             "train_papers": sorted(set(all_papers) - dev_set)}
    (D.HERE / "split.json").write_text(json.dumps(split, indent=1) + "\n")

    def describe(xs):
        pp = Counter(x["paper"] for x in xs)
        return {"claims": len(xs), "papers": len(pp), "claims_per_paper": dict(sorted(Counter(pp.values()).items())),
                "claim_types": dict(Counter(x["claim_type"] for x in xs).most_common()),
                "unit_kinds": dict(Counter(x["unit_kind"] for x in xs).most_common()),
                "licences": dict(Counter(x["licence"] for x in xs).most_common()),
                "source_fail": dict(Counter(x["source_fail"].split(":")[0] for x in xs).most_common()),
                "line_status": dict(Counter(x["line_status"] for x in xs).most_common()),
                "drug_resolved": sum(bool(x["nsc"]) for x in xs),
                "intent_direction": dict(Counter(f"{x['intent']}/{x['paper_direction']}" for x in xs).most_common()),
                "unit_recomputed": sum(x["unit_note"] == "unit_recomputed" for x in xs)}
    st.update({
        "candidate_tags": {"pool": list(POOL_TAGS), "ext": [EXT_DOSEWIN] + list(EXT_TAGS)},
        "candidates_before_exclusion": {
            "pool": sum((r.get("fail") or "usable") in POOL_TAGS for r in rows),
            "ext": sum((r.get("fail") or "usable") == EXT_DOSEWIN or (r.get("fail") or "usable") in EXT_TAGS for r in rows)},
        "excluded_by_reason": {fam: dict(excl[fam].most_common()) for fam in ("pool", "ext")},
        "ledger_line_hits_among_candidates_any_order": {f"{fam}|{lm}": n for (fam, lm), n in sorted(ledger_any.items())},
        "ledger_line_names_dropped": {f"{lm}|{nm}": n for (lm, nm), n in sorted(ledger_names.items(), key=str)},
        "non_candidate_tags_not_used": {k: v for k, v in st["source_fail_tags_all"].items() if k not in POOL_TAGS + EXT_TAGS},
        "coded_rule_counts_after_dedupe": coded_counts,
        "coded_out_checks": dict(Counter(ch for x in coded_out for ch in x["checks"] + x["ext_checks"]).most_common()),
        "coded_out_by_family": dict(Counter(x["family"] for x in coded_out)),
        "coded_out_easy_positive": sum(x["easy_positive"] for x in coded_out),
        "coded_out_mechanical_only": sum(not x["easy_positive"] for x in coded_out),
        "coded_out_papers": len({x["paper"] for x in coded_out}),
        "coded_out_paper_in_dev": sum(x["paper_in_dev"] for x in coded_out),
        "ext_checks_fired": dict(Counter(ch for x in classified for ch in x["ext_checks"])),
        "ext_checks_only_rejections": sum(1 for x in classified if x["ext_checks"] and not x["checks"]),
        "pool_uncapped": describe(passed["pool"]), "pool": describe(final["pool"]),
        "ext_uncapped": describe(passed["ext"]), "ext": describe(final["ext"]),
        "coded_out": describe(coded_out),
        "split": {"dev_papers": len(dev_set), "train_papers": len(set(all_papers) - dev_set),
                  "dev_pool_claims": sum(x["split"] == "dev" for x in final["pool"]),
                  "train_pool_claims": sum(x["split"] == "train" for x in final["pool"]),
                  "dev_ext_claims": sum(x["split"] == "dev" for x in final["ext"]),
                  "train_ext_claims": sum(x["split"] == "train" for x in final["ext"]),
                  "dev_pool_papers": len({x["paper"] for x in final["pool"] if x["split"] == "dev"}),
                  "dev_ext_only_papers": len({x["paper"] for x in final["ext"]} - set(pool_by_paper))},
    })
    (D.HERE / "pool_stats.json").write_text(json.dumps(st, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: st[k] for k in ("verify", "excluded_by_reason", "coded_rule_counts_after_dedupe", "split")}, indent=1))
    print("pool", st["pool"]["claims"], "papers", st["pool"]["papers"], "| ext", st["ext"]["claims"], "| coded_out", len(coded_out))


if __name__ == "__main__":
    main()
