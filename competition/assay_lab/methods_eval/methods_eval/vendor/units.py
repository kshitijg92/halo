"""Turn fetched full texts (untrusted data) into claim units for extraction.
Sources: raw/europepmc/fulltext/*.xml (JATS) and raw/firecrawl/*/*.json scrape results (markdown).
A unit = one sentence (abstract/body/caption) or one table row (with caption + header) that names a cell line (clean or
excluded) AND an ALMANAC drug AND a response cue. Output: work/units.jsonl, work/papers.jsonl.
Run: python3 -I -B code/units.py"""
import glob
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import csguard  # noqa: E402

csguard.install()
from textutil import EXCL_RX, classify_licence, find_drugs, find_lines, norm, sentences, strong_cue, table_cue  # noqa: E402

CS = HERE.parent
XL = "{http://www.w3.org/1999/xlink}href"
METH = re.compile(r"(MTT|MTS|XTT|CCK-?8|WST|SRB|sulforhodamine|CellTiter|ATP|resazurin|alamar|crystal violet|cell count|"
                  r"trypan|clonogenic|colony)", re.I)
NCI60_PAPER = re.compile(r"NCI[- ]?60\b|NCI60|60 human (?:tumou?r|cancer) cell|Developmental Therapeutics Program|\bDTP\b|"
                         r"\b(?:one|five|5)[- ]dose (?:assay|screen|testing|mode)|"
                         r"\bNCI(?:'s)? (?:in vitro )?(?:anticancer |cancer )?(?:drug )?screen", re.I)
HOURS = re.compile(r"\b(\d{1,3}) ?(?:h|hr|hrs|hours)\b", re.I)


def txt(el):
    return norm("".join(el.itertext())) if el is not None else ""


def methods_hint(sents):
    hits = []
    for s in sents:
        if METH.search(s) and (HOURS.search(s) or re.search(r"treated|exposed|incubated", s, re.I)):
            hits.append(s[:220])
        if len(hits) >= 3:
            break
    return " || ".join(hits)[:600]


def mk_units(pid, src, blocks, tables):
    """blocks: list of (kind, paragraph text); tables: list of (caption, header_rows, body_rows)."""
    units = []
    allsents = []
    for kind, par in blocks:
        ss = sentences(par)
        for i, s in enumerate(ss):
            allsents.append(s)
            if len(s) > 1200 or not strong_cue(s):
                continue
            dr = find_drugs(s)
            if not dr:
                continue
            ln, ex = find_lines(s), find_lines(s, EXCL_RX)
            if not ln and not ex:
                continue
            units.append({"kind": kind, "text": s, "prev": ss[i - 1][-250:] if i else "", "next": ss[i + 1][:250] if i + 1 < len(ss) else "",
                          "lines": ln, "excluded_lines": ex, "nscs": dr})
    for cap, head, body in tables:
        ctx = cap + " " + " ".join(head)
        if not table_cue(ctx):
            continue
        n = 0
        for row in body:
            full = ctx + " " + row
            dr = find_drugs(row) or (find_drugs(cap + " " + " ".join(head)) if find_lines(row) or find_lines(row, EXCL_RX) else [])
            ln = find_lines(row) or (find_lines(" ".join(head)) if find_drugs(row) else [])
            ex = find_lines(row, EXCL_RX) or (find_lines(" ".join(head), EXCL_RX) if find_drugs(row) else [])
            if not dr or (not ln and not ex):
                continue
            units.append({"kind": "table_row", "text": f"Table caption: {cap[:400]}\nHeader: {' / '.join(head)[:600]}\nRow: {row[:600]}",
                          "prev": "", "next": "", "lines": ln, "excluded_lines": ex, "nscs": dr})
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
        u.update({"paper": pid, "source": src, "unit_id": uid, "methods_hint": mh})
        outu.append(u)
    return outu


def parse_xml(fp):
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
        for fg in body.iter("fig"):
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
    paper = {"paper": pmcid, "pmcid": pmcid, "doi": doi, "title": title[:300], "source": "europepmc_xml",
             "article_type": root.get("article-type") or "",
             "nci60_paper": bool(NCI60_PAPER.search(alltext)),
             "licence": classify_licence(lic_text), "licence_evidence": lic_text[:300]}
    return paper, mk_units(pmcid, "europepmc_xml", blocks, tables)


def _span_label(r):
    """A row whose non-empty cells are all the same text (a colspan row) or that has only its first cell filled: a section
    label inside the table body (e.g. one block of rows per drug). Returns the label or None."""
    cells = [c.strip() for c in r.split(" | ")]
    filled = [c for c in cells if c]
    if len(cells) >= 2 and filled and (len(set(filled)) == 1 and (len(filled) == len(cells) or cells[0] == filled[0])):
        return filled[0]
    return None


def sectionize(head, rows):
    """(A5) Section-label rows inside a table are not header lines and not data: carry the label onto the rows below it as a
    '[label]' prefix on the first cell, so a row is read with its own block's drug (PMC7781370 Table 1: Doxorubicin / 5-FU /
    MMC / Cisplatin blocks)."""
    sec = None
    while len(head) > 1 and _span_label(head[-1]) and find_drugs(head[-1]):
        sec = _span_label(head.pop())
    out = []
    for r in rows:
        lab = _span_label(r)
        if lab and not re.search(r"\d", lab.replace("5-FU", "").replace("SN-38", "")) or (lab and find_drugs(lab) and len(lab) < 40):
            sec = lab
            continue
        out.append(f"[{sec}] {r}" if sec else r)
    return head, out


def parse_md(rec):
    data = rec.get("data") or rec
    md = data.get("markdown") or ""
    meta = data.get("metadata") or {}
    url = meta.get("sourceURL") or meta.get("url") or rec.get("url") or ""
    m = re.search(r"PMC\d+", url)
    pid = m.group(0) if m else "url:" + hashlib.sha256(url.encode()).hexdigest()[:12]
    lic_hits = re.findall(r"[^\n]{0,200}(?:Creative Commons|creativecommons\.org/[^\s)]+|CC BY[^\n]{0,20}|CC0)[^\n]{0,120}", md)
    blocks, tables, cur_tab = [], [], []
    for para in re.split(r"\n\s*\n", md):
        lines = [x for x in para.split("\n") if x.strip()]
        if lines and all(x.strip().startswith("|") for x in lines):
            rows = [norm(x.strip().strip("|").replace("|", " | ")) for x in lines if not re.match(r"^\|[\s\-:|]+\|?$", x.strip())]
            if rows:
                hd, bd = rows[:1], rows[1:]
                while bd and len(hd) < 3 and not re.search(r"\d", bd[0].replace("50", "")):
                    hd.append(bd.pop(0))
                hd, bd = sectionize(hd, bd)
                tables.append((cur_tab[-1] if cur_tab else "", hd, bd))
            continue
        t = norm(re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", para)))
        if re.match(r"^(Table|TABLE) ?\d", t):
            cur_tab.append(t)
        blocks.append(("md", t))
    paper = {"paper": pid, "pmcid": m.group(0) if m else "", "doi": meta.get("citation_doi") or meta.get("dc.identifier") or "",
             "nci60_paper": bool(NCI60_PAPER.search(md)),
             "url": url, "title": (meta.get("title") or "")[:300], "source": "firecrawl_md",
             "licence": classify_licence(" ".join(lic_hits)), "licence_evidence": " ".join(lic_hits)[:300]}
    return paper, mk_units(pid, "firecrawl_md", blocks, tables)


def main():
    papers, units, errs = [], [], 0
    seen = set()
    arm = sys.argv[sys.argv.index("--arm") + 1] if "--arm" in sys.argv else "headline"
    outdir = CS / ("work" if arm == "headline" else "work/fc_arm")
    outdir.mkdir(parents=True, exist_ok=True)
    xmls = sorted(glob.glob(str(CS / "raw/europepmc/fulltext/*.xml"))) if arm == "headline" else []
    for fp in xmls:
        try:
            p, u = parse_xml(Path(fp))
        except ET.ParseError:
            errs += 1
            continue
        papers.append(p)
        units += u
        seen.add(p["paper"])
    for fp in sorted(glob.glob(str(CS / "raw/firecrawl/*/*.json"))):
        if ("_cs03_" in fp) != (arm == "fc_arm"):  # cs03 = Firecrawl yield sample scraped after the stop rule: never headline
            continue
        if Path(fp).name.startswith("_"):
            continue
        d = json.loads(Path(fp).read_text())
        if (d.get("op") or {}).get("kind") not in ("scrape", "batch_scrape"):
            continue
        res = d.get("result") or {}
        recs = res.get("data") if d["op"]["kind"] == "batch_scrape" else [res]
        for rec in recs or []:
            if not isinstance(rec, dict):
                continue
            if not ((rec.get("data") or rec).get("markdown") or "").strip():
                errs += 1  # failed scrape (no page content): not a paper
                continue
            p, u = parse_md(rec)
            if p["paper"] in seen or not u and not p["paper"]:
                continue
            seen.add(p["paper"])
            papers.append(p)
            units += u
    (outdir / "papers.jsonl").write_text("".join(json.dumps(p) + "\n" for p in papers))
    (outdir / "units.jsonl").write_text("".join(json.dumps(u, ensure_ascii=False) + "\n" for u in units))
    from collections import Counter
    print(json.dumps({"papers": len(papers), "xml_parse_errors": errs, "units": len(units),
                      "units_with_clean_line": sum(bool(u["lines"]) for u in units),
                      "units_blocked_only": sum(not u["lines"] for u in units),
                      "by_kind": Counter(u["kind"] for u in units), "licences": Counter(p["licence"] for p in papers)}))


if __name__ == "__main__":
    main()
