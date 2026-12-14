"""Keyword-script arm (no model) for the Methods-scope test (PREREG_METHODS.md). Regexes and fixed rules over the SAME selected
text the models see (inputs_methods.jsonl). Same six rules, same reason codes, same 'not stated -> met' default.
Text zones:
  claim_local = the pipeline unit text + the rendered claim sentence (with [n] citation markers) + for table rows / figure
                legends the caption line and table footnotes of the SOURCE block (not the other rows).
  protocol    = SOURCE + LINKED + METHODS blocks.
Rules (each fires at most one reason; scope = out_of_scope iff any fires):
  S1 exposure: durations (h / days / weeks; ranges and lists expanded) not preceded within 60 chars by a reagent / seeding /
     fixation word, and not compound labels ("12h", "12d" next to other labels such as "12c"). If claim_local has any: fail iff none lies in [24, 96] h. Else, durations in protocol sentences that carry a
     treatment cue: fail iff some are found and none lies in [24, 96] h. Else met.
  S2 readout: claim_local names a colony/clonogenic or death-stain endpoint -> fail. Else, protocol names an in-scope readout ->
     met; else protocol names only out-of-scope endpoints -> fail; else met.
  S3 format: claim_local names 3D / spheroid / organoid / soft agar / methylcellulose / in vivo -> fail.
  S4 line: claim_local names transfection / knockdown / knockout / overexpression / a resistant subline / a derivative suffix.
  S5 single agent: claim_local names a combination, pretreatment, irradiation or a formulation.
  S6 cited: the claim sentence or claim_local has a numeric citation marker, 'et al', 'previously reported'-type wording, a
     public-screen name; or the article type is a review.
Usage: python3 -I -B keyword_m.py INPUTS.jsonl OUT.jsonl"""
import sys
sys.dont_write_bytecode = True
import re  # noqa: E402
from collections import Counter  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/gateA_methods")
import common_m as C  # noqa: E402

NUM = r"\d+(?:\.\d+)?"
DUR = re.compile(r"(?<![\w.])(" + NUM + r"(?:\s*(?:,|and|or|to|-|/)\s*" + NUM + r")*)\s*(h|hr|hrs|hours?|d|days?|weeks?|wk)\b", re.I)
REAGENT_BEFORE = re.compile(r"MTT|MTS|XTT|CCK|WST|SRB|sulforhodamine|resazurin|alamar|CellTiter|reagent|\bdye|stain|solution|"
                            r"\bfix|TCA|trichloroacetic|substrate|formazan|seed|plat(?:ed|ing)|attach|adher|overnight|recover|starv|"
                            r"transfect|lys[ie]|centrifug|DMSO|wash|harvest|passag|doubling|incubator|CO2|humidified|stor", re.I)
TREAT = re.compile(r"treat|expos|incubat|in the presence|added|addition of|drug|compound|concentration", re.I)
R_IN = re.compile(r"\bMTT\b|\bMTS\b|\bXTT\b|CCK-?8|\bWST|\bSRB\b|sulforhodamine|CellTiter|\bATP\b|resazurin|alamar|crystal violet|"
                  r"acid phosphatase|trypan|cell count|counted|\bFMCA\b|viability|proliferation assay|growth inhibition|"
                  r"cytotoxicity assay|antiproliferative assay", re.I)
R_OUT = re.compile(r"clonogenic|colony[- ]form|colonies|annexin|propidium iodide|7-AAD|caspase|migration|invasion|wound heal", re.I)
R_OUT_CLAIM = re.compile(r"clonogenic|colony[- ]form|colonies|annexin|propidium iodide|7-AAD", re.I)
FORMAT = re.compile(r"\b3D\b|three-dimensional|spheroid|organoid|soft agar|methylcellulose|\bin vivo\b|xenograft|\bmice\b|"
                    r"tumou?r-bearing|explant", re.I)
MODIFIED = re.compile(r"transfect|transduc|shRNA|siRNA|sgRNA|CRISPR|knock-?down|knock-?out|overexpress|over-express|empty vector|"
                      r"stably express|resistant sub-?lines?|resistant (?:cell )?lines? (?:was|were) (?:established|generated|"
                      r"developed|derived)|acquired resistance|\b[A-Za-z0-9-]+/(?:ADR|DOX|DDP|CDDP|OXA|PTX|TAX|5-?FU|GEM|VCR|MDR|"
                      r"R)\b|-(?:DOC|DTX|PTX|TAX|CIS|DDP|OXA|ADR|DOX|GEM|VCR|5FU|R)\d*\b", re.I)
SINGLE = re.compile(r"combination|combined with|in combination|co-?treat|co-?administ|pre-?treat|pre-?incubat|in the presence of|"
                    r"\bplus\b|together with|synerg|irradiat|radiation|\bGy\b|liposom|nanoparticle|micelle|conjugate|encapsulat|"
                    r"\bloaded\b|prodrug|nano-?formul", re.I)
CITE_MARK = re.compile(r"\[\s*\d+(?:\s*[,–\-]\s*\d+)*\s*\]")
CITE_WORDS = re.compile(r"\bet al\b|previously (?:reported|described|shown|published|determined)|(?:has|have|had) been (?:reported|"
                        r"shown|described)|(?:was|were) reported|reported (?:previously|earlier|by)|according to|in the literature|"
                        r"our previous|literature", re.I)
DB = re.compile(r"NCI-?\s?60|Developmental Therapeutics|\bDTP\b|CellMiner|\bGDSC\b|Genomics of Drug Sensitivity|\bCCLE\b|"
                r"Cancer Cell Line Encyclopedia|DepMap|ALMANAC|\bPRISM\b")
LABELISH = re.compile(r"(?<![\w.])\d+[a-z](?![\w])")  # compound labels such as 12c, 7e
LO, HI = 24.0, 96.0


def durations(text, need_treat):
    out = []
    for sent in re.split(r"(?<=[.;!?])\s+", text or ""):
        if need_treat and not TREAT.search(sent):
            continue
        for m in DUR.finditer(sent):
            before = sent[max(0, m.start() - 60):m.start()]
            if REAGENT_BEFORE.search(before):
                continue
            if m.group(2).lower() in ("h", "d") and not re.search(r"\s", m.group(0)):  # "12h", "12d": a compound label in a list?
                around = sent[max(0, m.start() - 20):m.start()] + " " + sent[m.end():m.end() + 20]
                if LABELISH.search(around) or re.search(r"compounds?\s*$", sent[max(0, m.start() - 12):m.start()], re.I):
                    continue
            unit = m.group(2).lower()
            mult = 24.0 if unit.startswith("d") else 168.0 if unit.startswith("w") else 1.0
            nums = [float(x) for x in re.findall(NUM, m.group(1))]
            out += [x * mult for x in nums if x > 0]
    return out


def zones(r):
    local = [r["claim_unit_text"] or "", r.get("claim_sentence_rendered") or ""]
    if r["unit_kind"] in ("table_row", "fig_caption"):
        lines = (r["source_text"] or "").split("\n")
        local.append(lines[0] if lines else "")
        local += [x for x in lines if x.startswith("Table footnotes:")]
    protocol = "\n".join([r["source_text"] or "", r["linked_text"] or "", r["methods_text"] or ""])
    return "\n".join(local), protocol


def decide(r):
    local, protocol = zones(r)
    sent = (r.get("claim_sentence_rendered") or "") + "\n" + (r["claim_unit_text"] or "")
    fired = {}
    # S1
    dl = durations(local, need_treat=False)
    if dl:
        if not any(LO <= x <= HI for x in dl):
            fired["exposure_out_of_range"] = f"claim durations {dl[:6]}"
    else:
        dp = durations(protocol, need_treat=True)
        if dp and not any(LO <= x <= HI for x in dp):
            fired["exposure_out_of_range"] = f"protocol durations {dp[:6]}"
    # S2
    m = R_OUT_CLAIM.search(local)
    if m:
        fired["readout_not_growth"] = m.group(0)
    elif not R_IN.search(protocol):
        m = R_OUT.search(protocol)
        if m:
            fired["readout_not_growth"] = m.group(0)
    # S3-S5
    for code, rx in (("not_2d_culture", FORMAT), ("modified_or_derived_line", MODIFIED), ("not_single_agent", SINGLE)):
        hits = [x.group(0) for x in rx.finditer(local)]
        if code == "modified_or_derived_line":  # NCI/ADR-RES is an ALMANAC (parental) line under the rubric
            hits = [x for x in hits if not x.upper().replace(" ", "").startswith("NCI/ADR")]
        if hits:
            fired[code] = hits[0]
    # S6
    m = CITE_MARK.search(sent) or CITE_WORDS.search(sent) or DB.search(local)
    if m:
        fired["cited_not_measured"] = m.group(0)
    elif "review" in (r["paper_text"].split("\n")[1] if "\n" in r["paper_text"] else "").lower():
        fired["cited_not_measured"] = "article type review"
    return ("out_of_scope" if fired else "in_scope"), fired


def main(inputs, out):
    rows = []
    for r in C.read(inputs):
        scope, fired = decide(r)
        rows.append({"episode_id": r["episode_id"], "arm": "keyword", "pred": scope, "reasons": list(fired), "triggers": fired})
    C.write(out, rows)
    print("keyword preds", len(rows), dict(Counter(r["pred"] for r in rows)), dict(Counter(x for r in rows for x in r["reasons"])))


def _selftest():
    assert durations("Cells were treated with drug for 5 days.", True) == [120.0]
    assert durations("After 72 h, MTT solution was added for 4 h.", True) == [72.0], durations("After 72 h, MTT solution was added for 4 h.", True)
    assert durations("cells were treated for 24, 48 and 72 h", True) == [24.0, 48.0, 72.0]
    assert durations("cells were seeded and allowed to attach overnight (24 h)", True) == []
    assert durations("compounds 4a, 12c, 12d, 12h and 12j were more active than the drug", False) == []
    assert durations("IC50 after 72h of treatment", False) == [72.0]
    assert CITE_MARK.search("IC50 of 2 µM [12, 13]") and not CITE_MARK.search("[Figure 6]")
    r = {"claim_unit_text": "NCI/ADR-RES cells had an IC50 of 2 µM", "claim_sentence_rendered": None, "unit_kind": "body",
         "source_text": "", "linked_text": "", "methods_text": "", "paper_text": "Paper title: x\nArticle type: research-article"}
    assert decide(r) == ("in_scope", {}), decide(r)
    print("keyword_m selftest ok")


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "selftest":
        _selftest()
    elif len(sys.argv) == 3:
        main(*sys.argv[1:])
    else:
        raise SystemExit(__doc__)
