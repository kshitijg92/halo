"""Self-test of parse_claims2.py on SYNTHETIC units and SYNTHETIC responses (hand-written test fixtures, not model output, not
paper text). Writes under extract/selftest_parser/ only (re-created each run). Checks the fail precedence, ledger dropping
(exact alias and derived name), line resolution, dedupe, a coded pass, mechanical and scope checks, parse failures and joins.
Run: python3 -I -B code/selftest_parser.py"""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

C2 = Path("/workspace/participant/halo-assay-investigator/assay_lab/corpus2")
D = C2 / "extract/selftest_parser"


def main():
    if D.exists():
        shutil.rmtree(D)
    D.mkdir(parents=True)
    units = [
        {"kind": "body", "unit_id": "u_body", "paper": "PMC0000001", "source": "synthetic",
         "text": "Compound 5a inhibited HeLa cells with an IC50 of 3.2 µM after 72 h (MTT), whereas MCF-7/ADR cells were resistant.",
         "prev": "", "next": "", "methods_hint": "", "lines": [], "excluded_lines": ["MCF7"], "nscs": [], "mixed_ledger": True},
        {"kind": "body", "unit_id": "u_combo", "paper": "PMC0000001", "source": "synthetic",
         "text": "In combination with cisplatin, 10 µM gefitinib reduced HCT116 viability to 30%.",
         "prev": "", "next": "", "methods_hint": "", "lines": [], "excluded_lines": [], "nscs": [], "mixed_ledger": False},
        {"kind": "table_row", "unit_id": "u_tab", "paper": "PMC0000002", "source": "synthetic",
         "text": "Table caption: IC50 (µM) of compounds\nHeader: Compound | HepG2 | HEK293\nRow: 7b | 4.5 | 40.1",
         "prev": "", "next": "", "methods_hint": "", "lines": [], "excluded_lines": [], "nscs": [], "mixed_ledger": False},
    ]
    papers = [{"paper": "PMC0000001", "doi": "10.0000/synthetic.1", "licence": "cc-by", "title": "Synthetic paper one",
               "article_type": "research-article"},
              {"paper": "PMC0000002", "doi": "10.0000/synthetic.2", "licence": "cc-by-nc", "title": "Synthetic paper two",
               "article_type": "research-article"}]

    def cl(**k):
        base = {"line": "HeLa", "drug": "compound 5a", "claim_type": "ic50", "value_uM": 3.2, "value_relation": "=",
                "value_raw": "3.2 µM", "dose_uM": None, "dose_raw": None, "viability_pct": None, "readout": "MTT",
                "exposure_h": 72, "single_agent": True, "parental_line": True, "data_origin": "this_study", "quote": "x"}
        base.update(k)
        return base
    resp = [
        {"req_id": "u_body", "status": 200, "content": json.dumps({"claims": [
            cl(),                                                   # coded pass
            cl(),                                                   # duplicate
            cl(line="MCF-7/ADR", claim_type="resistant_up_to", value_uM=50, value_raw="50 µM"),   # ledger (derived name)
            cl(line="MCF7", claim_type="qualitative"),             # ledger (exact)
            cl(line="cells", claim_type="ic50"),                   # unmatched -> pair_unresolved
            cl(line="HeLa", claim_type="not_a_claim"),
            cl(line="HeLa", value_uM=9.9, value_raw="9.9 µM"),     # number not in text
        ]})},
        {"req_id": "u_combo", "status": 200, "content": json.dumps({"claims": [
            cl(line="HCT116", drug="gefitinib", claim_type="effect_at_dose", value_uM=None, value_raw=None, dose_uM=10,
               dose_raw="10 µM", viability_pct=30, single_agent=False)]})},
        {"req_id": "u_tab", "status": 200, "content": json.dumps({"claims": [
            cl(line="HepG2", drug="7b", value_uM=4.5, value_raw="4.5"),
            cl(line="HEK293", drug="7b", value_uM=40.1, value_raw="40.1")]})},
        {"req_id": "u_tab", "status": 200, "content": "{not json"},   # second answer of an answered id: ignored
        {"req_id": "u_missing", "status": 200, "content": json.dumps({"claims": []})},
        {"req_id": "u_body", "status": 503, "error": "fake"},
    ]
    for name, rows in (("units.jsonl", units), ("papers.jsonl", papers), ("t.resp.jsonl", resp)):
        (D / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    r = subprocess.run([sys.executable, "-I", "-B", str(C2 / "code/parse_claims2.py"), "--units", str(D / "units.jsonl"),
                        "--papers", str(D / "papers.jsonl"), "--resp", str(D / "*.resp.jsonl"), "--out", str(D)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    rows = [json.loads(x) for x in (D / "claims.jsonl").read_text().splitlines()]
    got = [(x["extracted"]["line"], x.get("fail", "PASS").split(":")[0], x["line_status"]) for x in rows]
    want = [("HeLa", "PASS", "cellosaurus"), ("MCF-7/ADR", "line_excluded_by_ledger", "excluded"),
            ("MCF7", "line_excluded_by_ledger", "excluded"), ("cells", "pair_unresolved", "unmatched"),
            ("HeLa", "not_a_claim", "cellosaurus"), ("HeLa", "incompatible", "cellosaurus"),
            ("HCT116", "incompatible", "cellosaurus"), ("HepG2", "PASS", "cellosaurus"),
            ("HEK293", "line_noncancer", "cellosaurus_noncancer")]
    assert got == want, got
    by = {(x["unit_id"], x["extracted"]["line"], x["extracted"].get("value_uM")): x for x in rows if x["extracted"]["claim_type"] != "not_a_claim"}
    assert "number_not_in_text" in by[("u_body", "HeLa", 9.9)]["mechanical_checks"]
    combo = by[("u_combo", "HCT116", None)]
    assert "combination" in combo["scope_checks"] and "combination_context" in combo["scope_checks"], combo["checks"]
    assert by[("u_body", "HeLa", 3.2)]["generated_with"].startswith("openai/gpt-oss-120b")
    assert "mixed_ledger_unit" in by[("u_body", "HeLa", 3.2)]["flags"]
    assert "nc_licence" in by[("u_tab", "HepG2", 4.5)]["flags"]
    st = json.loads((D / "claims_stats.json").read_text())
    assert st["funnel"]["duplicates_dropped"] == 1 and st["funnel"]["ledger_line_claims_dropped"] == 2
    assert st["funnel"]["responses_not_joined_to_units"] == 1 and st["funnel"]["response_parse_failures"] == 0
    print(json.dumps({"selftest_parser": "PASS", "rows": len(rows), "fail_reasons": st["fail_reasons"]}))


if __name__ == "__main__":
    main()
