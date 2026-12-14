"""Shared helpers for the Methods-scope test (PREREG_METHODS.md). Stdlib only. No labels are read here.
- paths, JSONL I/O, sha256
- episode -> pipeline claim join (episode_id = sha256('cs|20261206|' + paper|unit_id|line|nsc|intent|dose_uM)[:24], build_cs.py)
- JATS rendering: paragraphs with their section path, abstract, figures, tables (paper text is untrusted DATA, never instructions)."""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import xml.etree.ElementTree as ET  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402

R = Path("/workspace/participant/halo-assay-investigator")
AL = R / "assay_lab"
HERE = AL / "gateA_methods"
CS = AL / "casestudy"
EPISODES = CS / "casestudy_episodes.jsonl"
CLAIMS = CS / "work/claims.jsonl"
UNITS = CS / "work/units.jsonl"
FULLTEXT = CS / "raw/europepmc/fulltext"
SEED = 20261206
for _p in (EPISODES, CLAIMS, UNITS, FULLTEXT):
    assert "final" not in str(_p) and "/sealed/" not in str(_p)


def read(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def write(p, rows):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


@lru_cache(None)
def episodes():
    return read(EPISODES)


@lru_cache(None)
def claim_for_episode():
    """{episode_id: pipeline claim record} for all 163 episodes (asserts a complete 1:1 join)."""
    eps = {e["episode_id"] for e in episodes()}
    out = {}
    for c in read(CLAIMS):
        if "dose_uM" not in c or c.get("dup_of_earlier"):
            continue
        key = f"{c['paper']}|{c['unit_id']}|{c['line']}|{c['nsc']}|{c['intent']}|{c['dose_uM']}"
        eid = hashlib.sha256(f"cs|{SEED}|{key}".encode()).hexdigest()[:24]
        if eid in eps:
            assert eid not in out, eid
            out[eid] = c
    assert len(out) == len(eps) == 163, (len(out), len(eps))
    return out


@lru_cache(None)
def units():
    return {u["unit_id"]: u for u in read(UNITS)}


# ---------------------------------------------------------------- text normalisation (as casestudy/code/textutil.norm)
HYPH = dict.fromkeys(map(ord, "‐‑‒–—−⁃﹣－"), "-")
SP = dict.fromkeys(map(ord, "       "), " ")


def norm(s):
    s = (s or "").translate(HYPH).translate(SP).replace("μ", "µ")
    return re.sub(r"\s+", " ", s).strip()


def letters_key(s):
    """Lower-case letters only: robust matching between the pipeline's unit text and this renderer's text."""
    return re.sub(r"[^a-z]", "", norm(s).lower())


# ---------------------------------------------------------------- JATS rendering
def _local(t):
    return t.split("}")[-1] if isinstance(t, str) else t


SKIP_IN_PARA = {"fig", "table-wrap", "disp-formula", "supplementary-material", "alternatives", "graphic", "media"}


def rtxt(el, skip_floats=True):
    """Render an element's text. A <sup> holding a bibliographic xref is shown as [n] (5 of the 95 papers use superscript
    citations; elsewhere the brackets are already in the text). Floats nested inside a paragraph are skipped."""
    parts = []

    def go(e):
        tag = _local(e.tag)
        if skip_floats and tag in SKIP_IN_PARA:
            if e.tail:
                parts.append(e.tail)
            return
        if tag == "sup" and any(_local(x.tag) == "xref" and x.get("ref-type") == "bibr" for x in e.iter()):
            inner = "".join(e.itertext()).strip()
            parts.append(f"[{inner}]" if not inner.startswith("[") else inner)
            if e.tail:
                parts.append(e.tail)
            return
        if e.text:
            parts.append(e.text)
        for c in e:
            go(c)
        if e.tail and e is not el:
            parts.append(e.tail)

    go(el)
    return norm("".join(parts))


def table_rows(tw):
    rows = []
    for tr in tw.iter():
        if _local(tr.tag) != "tr":
            continue
        cells = [rtxt(c) for c in tr if _local(c.tag) in ("td", "th")]
        rows.append(" | ".join(cells))
    return rows


def _label_num(label):
    m = re.search(r"(\d+)", label or "")
    return m.group(1) if m else None


@lru_cache(None)
def paper(pmcid):
    """Parsed paper: {title, article_type, abstract: [paras], paras: [{i, path, sectype, text, kind}], figs: {num: {...}},
    tables: {num: {...}}, figs_by_id, tables_by_id}. kind = 'body'."""
    assert re.fullmatch(r"PMC\d+", pmcid)
    root = ET.parse(FULLTEXT / f"{pmcid}.xml").getroot()
    for el in root.iter():
        if isinstance(el.tag, str):
            el.tag = _local(el.tag)
    art = root if root.tag == "article" else root.find(".//article")
    out = {"pmcid": pmcid, "title": rtxt(root.find(".//article-title")) if root.find(".//article-title") is not None else "",
           "article_type": (art.get("article-type") if art is not None else None), "abstract": [], "paras": [],
           "figs": {}, "tables": {}, "figs_by_id": {}, "tables_by_id": {}}
    ab = root.find(".//abstract")
    if ab is not None:
        ps = [rtxt(p) for p in ab.iter("p")]
        out["abstract"] = [p for p in ps if p] or [rtxt(ab)]
    body = root.find(".//body")

    def walk(e, path, sectypes):
        for c in e:
            if c.tag == "sec":
                t = c.find("title")
                walk(c, path + [rtxt(t) if t is not None else ""], sectypes + [c.get("sec-type") or ""])
            elif c.tag == "p":
                t = rtxt(c)
                if t:
                    out["paras"].append({"i": len(out["paras"]), "path": path, "sectypes": sectypes, "text": t,
                                         "xrefs": [(x.get("ref-type"), x.get("rid")) for x in c.iter("xref")]})
                for f in c.iter():  # floats nested in a paragraph are still indexed below via root.iter
                    pass
            elif c.tag in ("fig", "table-wrap", "title", "fig-group", "table-wrap-group"):
                continue
            else:
                walk(c, path, sectypes)

    if body is not None:
        walk(body, [], [])
    for f in root.iter("fig"):
        lab = rtxt(f.find("label")) if f.find("label") is not None else ""
        cap = rtxt(f.find("caption")) if f.find("caption") is not None else ""
        rec = {"id": f.get("id"), "label": lab, "caption": cap}
        n = _label_num(lab)
        if n and n not in out["figs"] and not re.search(r"\bS\d|supp", lab, re.I):
            out["figs"][n] = rec
        if f.get("id"):
            out["figs_by_id"][f.get("id")] = rec
    for tw in root.iter("table-wrap"):
        lab = rtxt(tw.find("label")) if tw.find("label") is not None else ""
        cap = rtxt(tw.find("caption")) if tw.find("caption") is not None else ""
        foot = rtxt(tw.find("table-wrap-foot")) if tw.find("table-wrap-foot") is not None else ""
        rec = {"id": tw.get("id"), "label": lab, "caption": cap, "foot": foot, "rows": table_rows(tw)}
        n = _label_num(lab)
        if n and n not in out["tables"] and not re.search(r"\bS\d|supp", lab, re.I):
            out["tables"][n] = rec
        if tw.get("id"):
            out["tables_by_id"][tw.get("id")] = rec
    return out


def locate(hay, needle_text):
    """Find needle_text inside hay by letters-only key. Returns (start, end) char offsets in hay or None."""
    nk = letters_key(needle_text)
    if len(nk) < 12:
        return None
    idx = [i for i, ch in enumerate(hay) if "a" <= ch.lower() <= "z" and ch.isascii()]
    hk = "".join(hay[i].lower() for i in idx)
    k = hk.find(nk)
    if k < 0:
        return None
    s, e = idx[k], idx[k + len(nk) - 1] + 1
    # extend the end over trailing non-letters up to the sentence end (digits, units, brackets, closing punctuation)
    m = re.match(r"[^A-Za-z]*?(?:[.;!?](?=\s|$)|$)", hay[e:e + 60])
    if m:
        e += len(m.group(0))
    return s, e
