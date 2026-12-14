"""corpus2: parse gpt-oss-120b extraction responses (MODEL OUTPUT) into claim rows in the casestudy/work/claims.jsonl format
(the `rec` dict of casestudy/code/claims.py: unit_id, paper, doi, licence, unit_kind, sentence, extracted, extracted_by, stage,
line_status, line, nsc, drug, unit_note, fail, intent, paper_direction, rule), plus: generated_with, line_ac, almanac_line,
checks, scope_checks, mechanical_checks, flags, mixed_ledger, fetch_source. No ALMANAC rows are used (no dose window, no verdict).

Line resolution: Cellosaurus lexicon key (cancer -> 'cellosaurus'; other category -> 'cellosaurus_noncancer'); else the longest
prefix cut at / - _ ( or space that is a lexicon key ('cellosaurus_derived'); else 'unmatched'. Ledger lines (alias of the 7
ledger lines equal to or inside the extracted name, case- and punctuation-insensitive, or a ledger lexicon key) -> 'excluded'.
Drug: claims.resolve_drug (ALMANAC NSC, optional) else the extracted name.
fail (first reason): not_a_claim; test_paper; line_excluded_by_ledger; licence_not_cc; pair_unresolved (line unmatched or no drug
name); line_noncancer; not_mappable:<why> (claims.implication); incompatible:<checks> (claims.py stage-5 checks minus the ALMANAC
ones, in claims.py's order and naming); absent = passes every coded rule. Dedupe as claims.py (paper, line status, line, drug,
claim type, value, dose, viability).
Run: python3 -I -B code/parse_claims2.py [--units U] [--papers P] [--resp GLOB] [--out DIR]
     default: units.jsonl, units/papers.jsonl, extract/*.resp.jsonl -> extract/claims.jsonl, extract/claims_stats.json"""
import sys
sys.dont_write_bytecode = True
import glob  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/corpus2/code")
import common2 as C  # noqa: E402

sys.path.insert(0, str(C.AL / "casestudy/code"))
import claims as CL  # noqa: E402  (unchanged; helpers and regexes only, main() is never called)

LEX = json.loads((C.C2 / "lexicon/cell_lexicon.json").read_text())
GENERATED_WITH = "openai/gpt-oss-120b (open-weight model, Apache-2.0 licence) via Nebius Token Factory"
EXTRACTED_BY = "MODEL OUTPUT: nebius openai/gpt-oss-120b"
SCOPE_CHECKS = {"combination", "derived_line_or_model", "nci60_or_database_context", "nci60_paper_table_or_gi50",
                "combination_context", "derivative_line_in_text", "formulation_context", "row_label_not_the_drug",
                "review_article", "derived_line_row_label", "exposure_out_of_24_96h"}
SCOPE_PREFIX = ("origin_", "readout_")


def resolve_line2(name):
    """-> (status, canonical id or None, accession or None, ledger line or None)"""
    name = (name or "").strip()
    k = C.alnum(name)
    if not k:
        return "unmatched", None, None, None
    led = C.ledger_of_name(name) or (LEX[k]["ledger"] if k in LEX else None)
    if led:
        return "excluded", led, None, led
    if k in LEX and len(k) >= 2:
        e = LEX[k]
        return ("cellosaurus" if e["cancer"] else "cellosaurus_noncancer"), e["id"], e["ac"], None
    cuts = [j for j, ch in enumerate(name) if ch in "/-_( " and j > 0]
    for j in reversed(cuts):
        k2 = C.alnum(name[:j])
        if len(k2) >= 3 and k2 in LEX:
            e = LEX[k2]
            if e["ledger"]:
                return "excluded", e["ledger"], None, e["ledger"]
            return ("cellosaurus_derived" if e["cancer"] else "cellosaurus_noncancer"), e["id"], e["ac"], None
    return "unmatched", None, None, None


def row_label_ok_syn(u, syn):
    lab = re.sub(r"^\[[^\]]*\]\s*", "", u["text"].split("\nRow:", 1)[-1].split("|")[0].strip())
    syn = [x for x in syn if x]
    if not any(re.search(r"(?<![A-Za-z0-9])" + re.escape(x) + r"(?![A-Za-z0-9])", lab, re.I) for x in syn):
        return True
    core = CL.key(CL.SALTS.sub("", CL.UNIT_TOK.sub(" ", lab)))
    return core in {CL.key(x) for x in syn}


def line_aliases(c, line_id, ac):
    al = {c.get("line") or ""}
    if line_id:
        al.add(line_id)
    for k, e in ((k, e) for k, e in [(C.alnum(c.get("line")), LEX.get(C.alnum(c.get("line"))))] if e):
        al |= set(e["spell"][:12])
    return sorted(x for x in al if x)


def coded_checks(c, u, pap, line_id, ac, nsc):
    checks = []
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
    aliases = line_aliases(c, line_id, ac)
    if ct in ("effect_at_dose", "resistant_up_to") and any(
            re.search(r"(?<![A-Za-z0-9])" + re.escape(a) + r"(?:/[A-Za-z0-9]|-R\b|R\b)", u["text"], re.I) for a in aliases):
        checks.append("derivative_line_in_text")
    drug_names = ([CL.DRUGS[nsc][0]] + CL.DRUGS[nsc][1] if nsc else []) + [c.get("drug") or ""]
    if u["kind"] == "table_row":
        if CL.table_cell_check(u, c, aliases, [d for d in drug_names if d]) == "mismatch":
            checks.append("table_cell_mismatch")
    if not CL.grounded(u, c):
        checks.append("number_not_in_text")
    if not CL.MOLAR_UNIT.search(u["text"]):
        checks.append("unit_not_stated_in_text")
    if CL.FORMULATION.search(u["text"]):
        checks.append("formulation_context")
    if u["kind"] == "table_row" and not row_label_ok_syn(u, [d for d in drug_names if d]):
        checks.append("row_label_not_the_drug")
    if "review" in (pap.get("article_type") or "").lower() or re.search(r"\breview\b", pap.get("title") or "", re.I):
        checks.append("review_article")
    if u["kind"] == "table_row":
        lab = re.sub(r"^\[[^\]]*\]\s*", "", u["text"].split("\nRow:", 1)[-1].split("|")[0].strip())
        for a in sorted(set(aliases), key=len, reverse=True):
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
    return checks


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def main():
    units = {u["unit_id"]: u for u in C.read(arg("--units", str(C.C2 / "units.jsonl")))}
    papers = {p["paper"]: p for p in C.read(arg("--papers", str(C.C2 / "units/papers.jsonl")))}
    resp_glob = arg("--resp", str(C.C2 / "extract/*.resp.jsonl"))
    outdir = Path(arg("--out", str(C.C2 / "extract")))
    out, fun, seen = [], Counter(), set()
    parse_fail = not_joined = 0
    answered = set()
    for f in sorted(glob.glob(resp_glob)):
        for x in Path(f).read_text().splitlines():
            if not x.strip():
                continue
            r = json.loads(x)
            if r.get("status") != 200:
                continue
            if r["req_id"] in answered:
                continue  # a request answered twice (smoke + full): first answer only
            if r["req_id"] not in units:
                not_joined += 1
                continue
            answered.add(r["req_id"])
            u = units[r["req_id"]]
            try:
                cl = json.loads(r.get("content") or "")["claims"]
            except Exception:  # noqa: BLE001
                parse_fail += 1
                continue
            fun["responses_parsed"] += 1
            for c in cl if isinstance(cl, list) else []:
                if not isinstance(c, dict):
                    continue
                pap = papers.get(u["paper"], {})
                ls, line, ac, led = resolve_line2(c.get("line"))
                nsc = CL.resolve_drug(c.get("drug")) if c.get("drug") else None
                a_ls, a_line = CL.resolve_line(c.get("line"))
                rec = {"unit_id": u["unit_id"], "paper": u["paper"], "doi": pap.get("doi"), "licence": pap.get("licence"),
                       "unit_kind": u["kind"], "sentence": u["text"], "extracted": c, "extracted_by": EXTRACTED_BY,
                       "generated_with": GENERATED_WITH, "stage": [], "line_status": ls, "line": line, "line_ac": ac,
                       "almanac_line": a_line if a_ls == "clean" else None, "nsc": nsc,
                       "drug": CL.DRUGS[nsc][0] if nsc else (c.get("drug") or None), "mixed_ledger": u.get("mixed_ledger", False),
                       "fetch_source": u.get("fetch_source")}
                dk = (u["paper"], ls, line, CL.key(rec["drug"] or ""), c.get("claim_type"), c.get("value_uM"), c.get("dose_uM"),
                      c.get("viability_pct"))
                if dk in seen:
                    fun["duplicates_dropped"] += 1
                    continue
                seen.add(dk)
                fun["claims_extracted"] += 1
                if c.get("claim_type") == "not_a_claim":
                    rec["fail"] = "not_a_claim"
                    out.append(rec)
                    continue
                fun["claims_drug_response"] += 1
                if C.is_test(u["paper"], pap.get("doi")):
                    rec["fail"] = "test_paper"
                    out.append(rec)
                    continue
                if ls == "excluded":
                    rec["fail"] = "line_excluded_by_ledger"
                    rec["ledger_line"] = led
                    fun["ledger_line_claims_dropped"] += 1
                    out.append(rec)
                    continue
                if not (pap.get("licence") or "").startswith("cc"):
                    rec["fail"] = "licence_not_cc"
                    out.append(rec)
                    continue
                if ls == "unmatched" or not (c.get("drug") or "").strip():
                    rec["fail"] = "pair_unresolved"
                    out.append(rec)
                    continue
                if ls == "cellosaurus_noncancer":
                    rec["fail"] = "line_noncancer"
                    out.append(rec)
                    continue
                unit_note = None
                for vk, rk in (("value_uM", "value_raw"), ("dose_uM", "dose_raw")):
                    rv = CL.raw_to_uM(c.get(rk))
                    mv = CL.fnum(c.get(vk))
                    if rv is not None and mv is not None and abs(rv - mv) > 0.01 * max(rv, mv):
                        c[vk] = rv
                        unit_note = "unit_recomputed"
                rec["unit_note"] = unit_note
                imp, why = CL.implication(c)
                checks = coded_checks(c, u, pap, line, ac, nsc)
                rec["checks"] = checks
                rec["scope_checks"] = [x for x in checks if x in SCOPE_CHECKS or x.startswith(SCOPE_PREFIX)]
                rec["mechanical_checks"] = [x for x in checks if x not in rec["scope_checks"]]
                eh = CL.fnum(c.get("exposure_h"))
                ro = c.get("readout")
                lic = pap.get("licence") or "unknown"
                rec["flags"] = [f for f in ("readout_not_stated" if ro in ("not stated", None) else "",
                                            "exposure_not_stated" if eh is None else "", unit_note or "",
                                            "nc_licence" if "nc" in lic else "", "nd_licence" if "nd" in lic else "",
                                            "line_derived_name" if ls == "cellosaurus_derived" else "",
                                            "mixed_ledger_unit" if u.get("mixed_ledger") else "") if f]
                if not imp:
                    rec["fail"] = "not_mappable:" + why
                    out.append(rec)
                    continue
                rec.update(intent=imp[0], paper_direction=imp[1], rule=imp[4])
                fun["mappable"] += 1
                if checks:
                    rec["fail"] = "incompatible:" + ",".join(checks)
                    out.append(rec)
                    continue
                fun["coded_pass"] += 1
                out.append(rec)
    outdir.mkdir(parents=True, exist_ok=True)
    C.write(outdir / "claims.jsonl", out)
    fun["response_parse_failures"] = parse_fail
    fun["responses_not_joined_to_units"] = not_joined
    st = {"generated_at": C.date_now(), "generated_with": GENERATED_WITH, "funnel": dict(fun),
          "fail_reasons": dict(Counter((o.get("fail") or "coded_pass").split(":")[0] for o in out).most_common()),
          "incompatible_detail": dict(Counter(ch for o in out if (o.get("fail") or "").startswith("incompatible:")
                                              for ch in o["fail"].split(":", 1)[1].split(",")).most_common()),
          "not_mappable_detail": dict(Counter(o["fail"] for o in out if (o.get("fail") or "").startswith("not_mappable")).most_common()),
          "line_status": dict(Counter(o["line_status"] for o in out)),
          "ledger_lines_dropped_by_line": dict(Counter(o.get("ledger_line") for o in out if o.get("fail") == "line_excluded_by_ledger")),
          "claim_types": dict(Counter((o["extracted"].get("claim_type") or "none") for o in out).most_common()),
          "papers": len({o["paper"] for o in out}),
          "coded_pass_papers": len({o["paper"] for o in out if "fail" not in o})}
    (outdir / "claims_stats.json").write_text(json.dumps(st, indent=1) + "\n")
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
