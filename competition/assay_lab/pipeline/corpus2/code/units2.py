"""corpus2 step 4: claim units from the fetched full texts (untrusted data; parsed as data only). Generalises
casestudy/code/units.py to ANY cancer cell line and ANY drug/compound.

A unit = one sentence (abstract / body / figure legend) or one table row (with caption + header) that has
  - a response cue: textutil.strong_cue (IC50/GI50/EC50/LC50/TGI/half-maximal, or a concentration + a response word) or a
    'resistant/no effect up to <conc>' phrase; table rows: textutil.table_cue on caption + header, as units.py;
  - a drug or compound (drug_lexicon.find_drugs, plus abbreviations the paper defines for a drug or chemical-looking name;
    table rows also the row label under a Compound/Drug header);
  - a cell-line mention (Cellosaurus lexicon, cancer cell lines; rules in detect_lines()).
Same fields as casestudy/work/units.jsonl (kind, text, prev, next, lines, excluded_lines, nscs, paper, source, unit_id,
methods_hint) with the ORIGINAL meaning (lines / excluded_lines / nscs = ALMANAC clean lines / ledger lines / NSCs via
textutil), plus new fields: cl_lines (non-ledger cancer lines found: surface, Cellosaurus id/ac), cl_noncancer (other lines),
ledger_lines (ledger lines hit by any rule), mixed_ledger, drugs (surface, how, nsc), year, journal, fetch_source (MANIFEST
column 4). `source` is always the casestudy constant 'europepmc_xml' (methods_dev/pool.py filters on it); provenance is
`fetch_source`.
Figure legends are taken from every <fig> in the document (as gateA_methods/common_m.py does), so <floats-group> legends count.
Unit-level exclusions (counted, not written to units.jsonl): ledger-only units (all lines found are ledger lines), units whose
only lines are non-cancer lines. Paper-level exclusions (counted): test paper (PMCID / DOI), non-Creative-Commons licence in
the JATS, review article (JATS article-type or 'review' in the title, as claims.py A2), XML parse error.
Input: the XMLs listed in fulltext/MANIFEST.tsv (sha256-verified), never a live directory glob.
Run: python3 -I -B code/units2.py [WORKERS]   -> units.jsonl, units/papers.jsonl, units/units_stats.json"""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import xml.etree.ElementTree as ET  # noqa: E402
from collections import Counter  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/corpus2/code")
import common2 as C  # noqa: E402  (installs csguard)
import drug_lexicon as DL  # noqa: E402

sys.path.insert(0, str(C.AL / "casestudy/code"))
from textutil import EXCL_RX, classify_licence, norm, sentences, strong_cue, table_cue  # noqa: E402
from textutil import find_drugs as almanac_drugs  # noqa: E402
from textutil import find_lines as almanac_lines  # noqa: E402
from units import NCI60_PAPER, methods_hint, txt  # noqa: E402  (casestudy units.py, unchanged)

XL = "{http://www.w3.org/1999/xlink}href"
LEX = json.loads((C.C2 / "lexicon/cell_lexicon.json").read_text())
CELL_WORD = re.compile(r"\bcell|\bline", re.I)
UPTO = re.compile(r"(?:resistan\w*|no (?:significant )?(?:effect|inhibition|cytotoxicity)|inactive|insensitive)\b.{0,40}"
                  r"\b(?:up to|at concentrations? (?:of )?up to|even at)\b.{0,20}\d", re.I)
PCT_DOSE = re.compile(r"\d\s?%.{0,80}\d\s?(?:µM|uM|nM|mM|pM|µg|ug|ng|mg)|\d\s?(?:µM|uM|nM|mM|pM|µg|ug|ng|mg).{0,80}\d\s?%", re.I)
# keys that collide with assay words, metrics, reagents or common abbreviations (hand-curated after eyeballing matches; see
# HANDBACK): never read as a cell line
STOP_KEYS = set("""IC50 GI50 EC50 LC50 CC50 ED50 TGI CO2 H2O H2O2 WST1 WST8 CCK8 MTT MTS XTT SRB ATP DMSO PBS FBS RPMI DMEM
EDTA HEPES TRIS SDS BSA DNA RNA PCR ROS GFP RFP YFP CFP DAPI FITC APC MEM ELISA HPLC NMR LC MS ESI TOF UV IR KI67 KI-67 SEM SD
P53 TP53 CD44 CD133 CD24 CD34 HER2 EGFR VEGF ERK AKT MTOR PI3K MAPK JNK P38 NFKB STAT3 BCL2 MCL1 BAX PARP CASP3 HIF1 COX2
IL6 TNF TGF BRCA1 BRCA2 KRAS NRAS BRAF PTEN MYC ALK RET MET ROS1 FGFR1 FGFR2 IDH1 IDH2 CDK4 CDK6 CDK2 CDK1 PLK1 AURKA
TABLE1 TABLE2 TABLE3 FIG1 FIG2 FIG3 S1 S2 S3 NA ND NT NE NR LCMS HRMS ESIMS MALDI MUC1 MUC16 MUC4 CA125 CA199 CEA PSA AFP KI67 CK19 CK7 CK20""".split())


def _strip(w):
    w2 = w.lstrip("([{\"'“‘")
    w2 = w2.rstrip(".,;:!?\"'”’]}")
    while w2.endswith(")") and w2.count("(") < w2.count(")"):
        w2 = w2[:-1].rstrip(".,;:!?")
    return w2


STOP_KEY_RX = re.compile(r"^\d+(?:H|HR|HRS|HOURS?|D|DAYS?|MIN|S|SEC|M|NM|UM|MM|PM|MG|ML|UL|NL|KG|G|L|X|K|KDA|WELLS?|GY|NG|UG|"
                         r"MOL|MMOL|UMOL|NMOL|PCT|CM|W|V|Y|YR|WK|WKS|WEEKS?)$")


LOWER_WORDS = set()  # per paper (set in parse_paper): words the paper itself writes in lower case ('dark', 'cancer')


def _accept(surface, key, ent, cell_ctx):
    if len(key) < 3 or key.isdigit() or key in STOP_KEYS or STOP_KEY_RX.match(key):
        return False
    if surface in PAPER_ABBR["map"]:
        return False  # the paper defines this token as a drug abbreviation ('Sal' = salinomycin, not the line Sal-BL)
    if not any(ch.isdigit() for ch in key):
        if surface not in ent["spell"] and surface != ent["id"]:
            return False
        if (surface == surface.capitalize() or surface.isupper()) and surface.lower() in LOWER_WORDS:
            return False  # an ordinary word in this paper ('Dark' at a sentence start; 'dark' elsewhere); mixed case ('HeLa') exempt
        if surface.islower() or not cell_ctx:
            return False
        if surface.isupper() and len(key) <= 3:
            return False
        return True
    if len(key) <= 4 and (not cell_ctx or (surface not in ent["spell"] and surface != ent["id"])):
        return False  # short names: a 'cell'/'line' word AND an exact case-sensitive Cellosaurus spelling ('mL-1' is not 'ML-1')
    return True


def detect_lines(text, cell_ctx=None):
    """Cellosaurus normalised-key lookup over 1-3 word spans (multi-word spans only when the key has a digit and every word is
    short or has a digit), longest span first; a single word not in the lexicon is retried as its prefixes cut at / - _ ( so a
    derived name ('HCT116-p53KO', 'SW480/OXA') yields its parental line with derived_surface set.
    Rules: key >= 3 chars, not all digits, not a stop key; all-letter names need an exact case-sensitive Cellosaurus spelling,
    not all lower-case, not <= 3 capitals, and a 'cell'/'line' word in the unit; names with a digit and <= 4 chars need the
    'cell'/'line' word (generalising units.py's AMBIGUOUS set). Returns list of dicts (one per distinct key)."""
    if cell_ctx is None:
        cell_ctx = bool(CELL_WORD.search(text))
    toks = []
    for m in re.finditer(r"\S+", text):
        w = _strip(m.group(0))
        if not w:
            continue
        off = m.group(0).find(w)
        k = C.alnum(w)
        if not k:
            continue  # pure punctuation (e.g. table pipes) never joins a span
        toks.append((w, m.start() + off, m.start() + off + len(w), k))
    out, seen, i = [], set(), 0
    while i < len(toks):
        hit = None
        for n in (3, 2, 1):
            if i + n > len(toks):
                continue
            span = toks[i:i + n]
            key = "".join(t[3] for t in span)
            if n > 1:
                if not any(ch.isdigit() for ch in key) or not all(len(t[0]) <= 6 or any(ch.isdigit() for ch in t[0]) for t in span):
                    continue
                if not re.search(r"[A-Za-z]", span[0][0]) or span[0][0].islower():
                    continue  # never start a multi-word span with a bare number ('24 h') or a lower-case word ('at 4', 'to 3')
                gap = text[span[0][2]:span[1][1]]
                if gap.strip():
                    continue
            surface = text[span[0][1]:span[-1][2]]
            ent = LEX.get(key)
            if ent and _accept(surface, key, ent, cell_ctx):
                hit = (n, surface, key, ent, None)
                break
            if n == 1:
                w = span[0][0]
                cuts = [j for j, ch in enumerate(w) if ch in "/-_(" and j > 0]
                for j in reversed(cuts):
                    pre = w[:j]
                    k2 = C.alnum(pre)
                    e2 = LEX.get(k2)
                    if e2 and _accept(pre, k2, e2, cell_ctx):
                        hit = (1, pre, k2, e2, w)
                        break
        if hit:
            n, surface, key, ent, derived = hit
            led = ent["ledger"] or C.ledger_of_name(derived or surface)
            if key not in seen:
                seen.add(key)
                out.append({"surface": surface, "key": key, "id": ent["id"], "ac": ent["ac"], "cancer": ent["cancer"],
                            "ledger": led, "derived_surface": derived})
            i += n
        else:
            # a token that is not a lexicon line but contains a ledger alias (e.g. 'MCF-7R') still marks a ledger line
            led = C.ledger_of_name(toks[i][0]) if any(ch.isdigit() for ch in toks[i][3]) else None
            if led and toks[i][3] not in seen:
                seen.add(toks[i][3])
                out.append({"surface": toks[i][0], "key": toks[i][3], "id": None, "ac": None, "cancer": True, "ledger": led,
                            "derived_surface": toks[i][0]})
            i += 1
    return out


def is_line_key(w):
    e = LEX.get(C.alnum(w))
    return bool(e) and len(C.alnum(w)) >= 3


PAPER_ABBR = {"rx": None, "map": {}}  # per paper (set in parse_paper)


def drugs_in(text):
    return [{"surface": s, "how": how, "nsc": nsc} for s, how, nsc in DL.find_drugs(text, is_line_key=is_line_key,
                                                                                     extra=PAPER_ABBR["rx"])]


def split_lines(found, text_for_excl):
    cl = [x for x in found if x["cancer"] and not x["ledger"]]
    other = [x for x in found if not x["cancer"] and not x["ledger"]]
    led = sorted({x["ledger"] for x in found if x["ledger"]} | set(almanac_lines(text_for_excl, EXCL_RX)))
    return cl, other, led


def cue(s):
    return strong_cue(s) or bool(UPTO.search(s)) or bool(PCT_DOSE.search(s))


def _span_label(r):
    cells = [c.strip() for c in r.split(" | ")]
    filled = [c for c in cells if c]
    if len(cells) >= 2 and filled and (len(set(filled)) == 1 and (len(filled) == len(cells) or cells[0] == filled[0])):
        return filled[0]
    return None


def sectionize(head, rows):
    """units.py A5 rule with the general drug detector: a section-label row inside the body is carried onto the rows below it as a
    '[label]' prefix."""
    sec = None
    while len(head) > 1 and _span_label(head[-1]) and drugs_in(head[-1]):
        sec = _span_label(head.pop())
    out = []
    for r in rows:
        lab = _span_label(r)
        if lab and not re.search(r"\d", lab.replace("5-FU", "").replace("SN-38", "")) or (lab and drugs_in(lab) and len(lab) < 40):
            sec = lab
            continue
        out.append(f"[{sec}] {r}" if sec else r)
    return head, out


def mk_units(pid, blocks, tables, stats):
    units, allsents = [], []
    for kind, par in blocks:
        ss = sentences(par)
        for i, s in enumerate(ss):
            allsents.append(s)
            if len(s) > 1200 or not cue(s):
                continue
            dr = drugs_in(s)
            if not dr:
                continue
            found = detect_lines(s)
            if not found:
                continue
            cl, other, led = split_lines(found, s)
            u = {"kind": kind, "text": s, "prev": ss[i - 1][-250:] if i else "", "next": ss[i + 1][:250] if i + 1 < len(ss) else "",
                 "lines": almanac_lines(s), "excluded_lines": almanac_lines(s, EXCL_RX), "nscs": almanac_drugs(s),
                 "cl_lines": cl, "cl_noncancer": other, "ledger_lines": led, "drugs": dr}
            units.append(u)
    for cap, head, body in tables:
        ctx = cap + " " + " ".join(head)
        if not table_cue(ctx):
            continue
        hfirst = ""
        for hr in head:
            c0 = hr.split(" | ")[0].strip()
            if c0:
                hfirst = c0
        hd = " ".join(head)
        d_ctx, l_ctx_head, l_ctx_cap = None, None, None
        n = 0
        for row in body:
            cell_ctx = bool(CELL_WORD.search(ctx + " " + row))
            label = re.sub(r"^\[[^\]]*\]\s*", "", row.split(" | ")[0]).strip()
            dr = drugs_in(row)
            rl = DL.row_label_compound(hfirst, label, is_line_key=is_line_key)
            if rl and not any(d["surface"].lower() == rl.lower() for d in dr):
                dr = dr + [{"surface": rl, "how": "compound_id", "nsc": None}]
            found = detect_lines(row, cell_ctx)
            if found and not dr:
                if d_ctx is None:
                    d_ctx = drugs_in(ctx)
                dr = d_ctx
            if dr and not found:
                if l_ctx_head is None:
                    l_ctx_head = detect_lines(hd, cell_ctx)
                    l_ctx_cap = detect_lines(cap, cell_ctx) if not l_ctx_head else []
                found = l_ctx_head or l_ctx_cap
            if not dr or not found:
                continue
            text = f"Table caption: {cap[:400]}\nHeader: {' / '.join(head)[:600]}\nRow: {row[:600]}"
            cl, other, led = split_lines(found, text)
            # original-meaning ALMANAC fields, computed exactly as units.py does for table rows
            a_dr = almanac_drugs(row) or (almanac_drugs(cap + " " + hd) if almanac_lines(row) or almanac_lines(row, EXCL_RX) else [])
            a_ln = almanac_lines(row) or (almanac_lines(hd) if almanac_drugs(row) else [])
            a_ex = almanac_lines(row, EXCL_RX) or (almanac_lines(hd, EXCL_RX) if almanac_drugs(row) else [])
            units.append({"kind": "table_row", "text": text, "prev": "", "next": "", "lines": a_ln, "excluded_lines": a_ex,
                          "nscs": a_dr, "cl_lines": cl, "cl_noncancer": other, "ledger_lines": led, "drugs": dr})
            n += 1
            if n >= 60:
                break
    mh = methods_hint(allsents)
    seen, outu = set(), []
    for u in units:
        uid = hashlib.sha256(f"{pid}|{u['kind']}|{u['text']}".encode()).hexdigest()[:16]
        if uid in seen:
            continue
        seen.add(uid)
        stats["candidate_units"] += 1
        if not u["cl_lines"]:
            if u["ledger_lines"]:
                stats["excluded_unit_ledger_only"] += 1
            else:
                stats["excluded_unit_noncancer_only"] += 1
            continue
        u["mixed_ledger"] = bool(u["ledger_lines"])
        stats["kept_units_mixed_ledger"] += u["mixed_ledger"]
        u.update({"paper": pid, "source": "europepmc_xml", "unit_id": uid, "methods_hint": mh})
        outu.append(u)
    return outu


def parse_paper(fp):
    """-> (paper record, units, stats Counter). Mirrors units.parse_xml (same blocks, same table handling)."""
    st = Counter()
    # per-paper state is reset FIRST, so nothing (e.g. sectionize -> drugs_in) can see the previous paper's abbreviations or
    # lower-case words (the result must not depend on the order papers are processed in a worker)
    LOWER_WORDS.clear()
    PAPER_ABBR["rx"], PAPER_ABBR["map"] = None, {}
    root = ET.fromstring(fp.read_bytes())
    parent = {c: p for p in root.iter() for c in p}

    def inside(el, tags):
        while el in parent:
            el = parent[el]
            if el.tag in tags:
                return True
        return False

    pmcid = fp.stem
    doi = next((txt(a) for a in root.iter("article-id") if a.get("pub-id-type") == "doi"), "")
    title = txt(next(root.iter("article-title"), None))
    lic_el = next(root.iter("license"), None)
    lic_text = ""
    if lic_el is not None:
        lic_text = " ".join([lic_el.get("license-type") or "", lic_el.get(XL) or "", txt(lic_el)])
        for c in lic_el.iter():
            if c.get(XL):
                lic_text += " " + c.get(XL)
    for c in root.iter():
        if c.tag.endswith("license_ref"):
            lic_text += " " + txt(c)
    art_type = root.get("article-type") or ""
    paper = {"paper": pmcid, "pmcid": pmcid, "doi": doi, "title": title[:300], "source": "europepmc_xml", "article_type": art_type,
             "licence": classify_licence(lic_text), "licence_evidence": lic_text[:300]}
    excl = C.is_test(pmcid, doi)
    if not excl and not paper["licence"].startswith("cc"):
        excl = "licence_not_cc:" + paper["licence"]
    if not excl and ("review" in art_type.lower() or re.search(r"\breview\b", title, re.I)):
        excl = "review_article"
    paper["excluded"] = excl
    if excl:
        return paper, [], st
    blocks = []
    for ab in root.iter("abstract"):
        for p in ab.iter("p"):
            blocks.append(("abstract", txt(p)))
    body = next(root.iter("body"), None)
    if body is not None:
        for p in body.iter("p"):
            if inside(p, {"table-wrap", "fig", "table-wrap-foot"}):
                continue
            blocks.append(("body", txt(p)))
    for fg in root.iter("fig"):  # whole document, like gateA_methods/common_m.py: legends in <floats-group> count too
        cap = fg.find(".//caption")
        if cap is not None:
            blocks.append(("fig_caption", txt(cap)))
    tables = []
    for tw in root.iter("table-wrap"):
        cap = txt(tw.find(".//caption"))
        head, rows = [], []
        for tr in tw.iter("tr"):
            cells = []
            for c in tr:
                if c.tag in ("td", "th"):
                    try:
                        span = max(1, min(int(c.get("colspan") or 1), 12))
                    except ValueError:
                        span = 1
                    cells += [txt(c)] * span
            r = " | ".join(cells)
            if inside(tr, {"thead"}) or (not head and all(c.tag == "th" for c in tr)):
                head.append(r)
            else:
                rows.append(r)
        if not head and rows:
            head, rows = [rows[0]], rows[1:]
        while rows and len(head) < 3 and not re.search(r"\d", rows[0].replace("50", "")):
            head.append(rows.pop(0))
        head, rows = sectionize(head, rows)
        tables.append((cap, head, rows))
    alltext = " ".join(b[1] for b in blocks) + " " + " ".join(t[0] + " " + " ".join(t[1]) for t in tables)
    paper["nci60_paper"] = bool(NCI60_PAPER.search(alltext))
    LOWER_WORDS.clear()
    LOWER_WORDS.update(w for w in re.findall(r"\b[a-z]{3,}\b", alltext))
    PAPER_ABBR["rx"], PAPER_ABBR["map"] = None, {}
    ab = DL.paper_abbreviations(alltext, is_line_key=is_line_key)
    if ab:
        PAPER_ABBR["map"] = ab
        PAPER_ABBR["rx"] = re.compile(r"(?<![A-Za-z0-9\-])(" + "|".join(re.escape(a) for a in sorted(ab, key=len, reverse=True))
                                      + r")(?![A-Za-z0-9])")
    paper["drug_abbreviations"] = ab
    units = mk_units(pmcid, blocks, tables, st)
    paper["n_units"] = len(units)
    return paper, units, st


def work(fp):
    try:
        return parse_paper(Path(fp))
    except ET.ParseError:
        return {"paper": Path(fp).stem, "excluded": "xml_parse_error"}, [], Counter()


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    meta = {r["pmcid"]: r for r in C.read(C.C2 / "search/sample.jsonl")}
    import freeze  # noqa: E402
    man = freeze.read_manifest()
    fsrc = freeze.read_sources()
    for pid, sha, _ in man:
        assert C.sha_file(C.FULLTEXT / f"{pid}.xml") == sha, pid
    files = [str(C.FULLTEXT / f"{pid}.xml") for pid, _, _ in man]
    papers, units, st = [], [], Counter()
    with Pool(workers) as pool:
        for paper, us, s in pool.imap(work, files, chunksize=8):
            m = meta.get(paper["paper"], {})
            fs = fsrc[paper["paper"]]
            # `source` stays the casestudy constant 'europepmc_xml' (methods_dev/pool.py keeps only units with that value);
            # where the XML actually came from is `fetch_source`
            paper.update(year=m.get("year"), journal=m.get("journal"), family=m.get("family"), fetch_source=fs)
            for u in us:
                u.update(year=m.get("year"), journal=m.get("journal"), fetch_source=fs)
            papers.append(paper)
            units += us
            st.update(s)
            st["papers_excluded:" + (paper["excluded"] or "none").split(":")[0]] += 1
            if (paper.get("excluded") or "").startswith("licence_not_cc"):
                st["excluded_licence:" + paper["excluded"].split(":", 1)[1]] += 1
    C.write(C.C2 / "units/papers.jsonl", papers)
    C.write(C.C2 / "units.jsonl", units)
    stats = {"generated_at": C.date_now(), "manifest_header": (C.C2 / "fulltext/MANIFEST.tsv").read_text().split("\n", 1)[0],
             "xml_files": len(files), "papers_kept": sum(not p.get("excluded") for p in papers),
             "papers_with_units": sum(1 for p in papers if p.get("n_units")), "units": len(units),
             "by_kind": dict(Counter(u["kind"] for u in units)), "counts": dict(sorted(st.items())),
             "by_fetch_source": {fs: {"papers": sum(1 for p in papers if p.get("fetch_source") == fs),
                                      "papers_kept": sum(1 for p in papers if p.get("fetch_source") == fs and not p.get("excluded")),
                                      "papers_excluded": dict(Counter((p["excluded"] or "").split(":")[0] + (
                                          ":" + p["excluded"].split(":", 1)[1] if (p["excluded"] or "").startswith("licence") else "")
                                          for p in papers if p.get("fetch_source") == fs and p.get("excluded"))),
                                      "units": sum(1 for u in units if u["fetch_source"] == fs),
                                      "units_by_kind": dict(Counter(u["kind"] for u in units if u["fetch_source"] == fs))}
                                 for fs in sorted(set(fsrc.values()))},
             "units_with_almanac_clean_line": sum(bool(u["lines"]) for u in units),
             "drug_how": dict(Counter(d["how"] for u in units for d in u["drugs"])),
             "units_by_best_drug_how": dict(Counter(min((d["how"] for d in u["drugs"]), key=["named_almanac", "named_list", "abbrev_defined",
                                                     "named_stem", "code", "compound_id"].index) for u in units)),
             "units_per_paper_quantiles": sorted(Counter(u["paper"] for u in units).values())[::max(1, len(papers) // 20)]}
    (C.C2 / "units/units_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
