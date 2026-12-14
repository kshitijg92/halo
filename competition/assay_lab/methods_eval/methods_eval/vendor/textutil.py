"""Shared text helpers: normalisation, alias/drug/cue regexes, sentence split, licence classification. No I/O."""
import re

from aliases import AMBIGUOUS, DRUGS, EXCLUDED_LINES, LINES

HYPH = dict.fromkeys(map(ord, "‐‑‒–—−⁃﹣－"), "-")
SP = dict.fromkeys(map(ord, "      "), " ")


def norm(s):
    s = s.translate(HYPH).translate(SP).replace("μ", "µ")
    return re.sub(r"\s+", " ", s).strip()


def _alias_rx(a):
    parts = re.split(r"[\s\-]", a)
    body = r"[\s\-]?".join(re.escape(p) for p in parts if p)
    return body


def _build_line_rx(table):
    out = {}
    for line, als in table.items():
        alts = sorted({_alias_rx(a) for a in als}, key=len, reverse=True)
        out[line] = re.compile(r"(?<![A-Za-z0-9\-/])(?:" + "|".join(alts) + r")(?![A-Za-z0-9])", re.I)
    return out


LINE_RX = _build_line_rx(LINES)
EXCL_RX = _build_line_rx(EXCLUDED_LINES)
CELL_WORD = re.compile(r"\bcell|\bline", re.I)


def _drug_rx():
    out = {}
    for nsc, (canon, syns) in DRUGS.items():
        ci, cs = [], []
        for s in syns:
            (cs if (any(ch.isdigit() for ch in s) or s.isupper() or "-" in s and s.upper() == s) else ci).append(s)
        pats = []
        if ci:
            pats.append(re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(re.escape(x) for x in ci) + r")(?![A-Za-z0-9])", re.I))
        if cs:
            pats.append(re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(re.escape(x) for x in cs) + r")(?![A-Za-z0-9])"))
        out[nsc] = pats
    return out


DRUG_RX = _drug_rx()
CUE = re.compile(r"IC ?50|GI ?50|EC ?50|LC ?50|\bTGI\b|inhibit|viab|prolif|growth|cytotox|resist|sensitiv|\bkill|surviv|"
                 r"µM|\buM\b|\bnM\b|\bmM\b|µg|ug/m|mg/ml|ng/ml", re.I)


METRIC = re.compile(r"\b(?:IC|GI|EC|LC|CC|ED) ?50|\bTGI\b|half[- ]maximal", re.I)
CONC = re.compile(r"\d\s?(?:\u00b5M|uM|nM|mM|pM|\u00b5mol|nmol|\u00b5g|ug|ng|mg)(?![A-Za-z])", re.I)
RESP = re.compile(r"growth|viab|prolif|cytotox|resist|sensitiv|\bkill|surviv|inhibit|death|potenc|potent|lethal|cytostat",
                  re.I)


def strong_cue(s):
    return bool(METRIC.search(s) or (CONC.search(s) and RESP.search(s)))


def table_cue(ctx):
    return bool(METRIC.search(ctx) or (RESP.search(ctx) and (CONC.search(ctx) or "%" in ctx)))


def find_lines(s, rx=LINE_RX):
    hits = []
    for line, r in rx.items():
        m = r.search(s)
        if m:
            tok = m.group(0)
            if tok.upper().replace("-", "").replace(" ", "") in {a.upper().replace("-", "") for a in AMBIGUOUS} \
                    and not CELL_WORD.search(s):
                continue
            hits.append(line)
    return hits


def find_drugs(s):
    return [nsc for nsc, pats in DRUG_RX.items() if any(p.search(s) for p in pats)]


_ABBR = r"(?:et al|e\.g|i\.e|Fig|Figs|approx|vs|ca|resp|no|Ref|Refs|Eq|Tab|Suppl|Inc|Ltd|Co|St|Dr|Mr|Ms)"


def sentences(par):
    par = norm(par)
    if not par:
        return []
    out, cur = [], ""
    for piece in re.split(r"(?<=[.!?])\s+(?=[A-Z(\[])", par):
        cur = (cur + " " + piece).strip() if cur else piece
        if re.search(r"\b" + _ABBR + r"\.$", cur) or re.search(r"\b[A-Z]\.$", cur):
            continue
        out.append(cur)
        cur = ""
    if cur:
        out.append(cur)
    return out


def classify_licence(text):
    t = (text or "").lower()
    if not t.strip():
        return "unknown"
    if "cc0" in t or "publicdomain/zero" in t or "public domain" in t:
        return "cc0"
    if "creativecommons.org/licenses/by-nc-nd" in t or "noncommercial-noderivatives" in t.replace(" ", "") or \
            "non-commercial-no derivatives" in t or "by-nc-nd" in t:
        return "cc-by-nc-nd"
    if "creativecommons.org/licenses/by-nc-sa" in t or "by-nc-sa" in t:
        return "cc-by-nc-sa"
    if "creativecommons.org/licenses/by-nc" in t or "by-nc" in t or "noncommercial" in t.replace(" ", "") or \
            "non-commercial" in t:
        return "cc-by-nc"
    if "creativecommons.org/licenses/by-nd" in t or "by-nd" in t:
        return "cc-by-nd"
    if "creativecommons.org/licenses/by-sa" in t:
        return "cc-by-sa"
    if "creativecommons.org/licenses/by" in t or "creative commons attribution" in t or "cc by" in t or "cc-by" in t:
        return "cc-by"
    if "creative commons" in t:
        return "cc-unspecified"
    if "open access" in t or "openaccess" in t:
        return "oa-other"
    return "other"
