"""Per-episode input builder for the Methods-scope test (PREREG_METHODS.md, section 'Text selection'). Stdlib only, CPU only, no
labels read. One deterministic rule applied identically to all 163 episodes; caps are in CHARACTERS (Qwen3 token counts are
measured afterwards by token_stats.py, for reporting only).

Blocks (in prompt order):
  CLAIM    the pipeline's unit text (sentence / table row with caption+header / figure-caption sentence), prev/next sentence,
           the pipeline's methods_hint (as in the audit packet items), and the extracted fields (gpt-oss-120b) plus the ALMANAC line/drug names. No verdict, ALMANAC number or hidden field.
  SOURCE   where the claim came from: the whole paragraph (body/abstract) with the claim sentence marked >>> <<<, or the whole
           table (label, caption, rows with the claim row marked >>>, footnotes), or the whole figure legend (marked).
  LINKED   body/abstract claims: legends of figures and caption+footnotes of tables cited in the claim sentence (if it cites
           none: those cited in its paragraph); table-row / figure-caption claims: the body paragraph(s) that cite that table /
           figure.
  METHODS  paragraphs of the Methods section(s) ranked by a fixed keyword score (assay > protocol durations > cell culture >
           drug/reagents; chemistry-synthesis, in-vivo and statistics-only paragraphs are skipped unless their own subsection is
           an assay subsection), added best-first up to the cap, then printed in document order with their section path.
           Fallback when the Methods give < 400 chars: the same score over the whole body.
Usage: python3 -I -B build_inputs.py OUT.jsonl"""
import sys
sys.dont_write_bytecode = True
import re  # noqa: E402
from collections import Counter  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/gateA_methods")
import common_m as C  # noqa: E402

CAP = {"unit": 1800, "prevnext": 260, "methods_hint": 620, "source": 3200, "source_caption": 900, "source_foot": 900, "linked_item": 1500,
       "linked": 2800, "methods": 9000, "methods_min_piece": 300, "methods_fallback_floor": 400,
       # global cap on CLAIM + PAPER TEXT characters (keeps the longest prompt near 6k Qwen3 tokens at ~2.5 chars/token).
       # When exceeded, trim in this fixed order: LINKED (dropped if < 300 chars remain), then METHODS (re-selected with a
       # smaller cap, never below methods_floor), then SOURCE (clipped).
       "global": 10650, "methods_floor": 3500}

METHODS_TOP = re.compile(r"method|material|experimental|procedure", re.I)
T_ASSAY = re.compile(r"viab|prolif|cytotox|growth inhib|inhibition of (?:cell )?growth|\bMTT\b|\bMTS\b|\bSRB\b|sulforhodamine|CCK|WST|"
                     r"\bXTT\b|CellTiter|resazurin|alamar|IC ?50|GI ?50|sensitiv|cell survival|cell growth|anti-?tumou?r activ|"
                     r"anti-?cancer activ|anti-?prolif|clonogenic|colony|dose[- ]response|cell death|screen|cell count|"
                     r"biological (?:evaluation|assay|activit)|in vitro (?:assay|activit|evaluation)|drug treatment|treatment of cells",
                     re.I)
T_CULTURE = re.compile(r"cell (?:lines?|culture)|cultur|cells and|cell maintenance|cell source", re.I)
T_DRUG = re.compile(r"drug|reagent|chemical|compound|treatment|inhibitor|agent|material", re.I)
X_ASSAY = re.compile(r"\bMTT\b|\bMTS\b|\bXTT\b|\bSRB\b|sulforhodamine|CCK-?8|\bWST|CellTiter|\bATP\b|resazurin|alamar|crystal violet|"
                     r"trypan|cell count|counted|viab|prolif|cytotox|IC ?50|GI ?50|clonogenic|colony|spheroid|3D|soft agar", re.I)
X_DURATION = re.compile(r"\b\d+(?:\.\d+)?\s?(?:-|to|or|and|,)?\s?(?:\d+\s?)?(?:h|hr|hrs|hours?|days?|d)\b", re.I)
X_TREAT = re.compile(r"treat|expos|incubat|added|drug|compound|concentration", re.I)
X_CULTURE = re.compile(r"cells? (?:were|was) (?:cultured|maintained|grown|obtained|purchased)|obtained from|purchased from|ATCC|"
                       r"\bDMEM\b|RPMI|fetal bovine|FBS|humidified", re.I)
X_MODIFIED = re.compile(r"resistant|transfect|transduc|shRNA|siRNA|sgRNA|CRISPR|knock-?(?:down|out)|overexpress|stabl[ey]|lentivir|"
                        r"parental|derived|vector", re.I)
SKIP_PATH = re.compile(r"synthe|chemistry|\bNMR\b|spectr|characteri[sz]|preparation of|general procedure|docking|computational|"
                       r"molecular dynamics|in vivo|animal|xenograft|mice|\bmouse|statistic|data analysis|ethic|patient|western|"
                       r"immunoblot|PCR|RNA (?:extraction|isolation|seq)|sequencing|immunohisto", re.I)
SKIP_TEXT = re.compile(r"\bNMR\b|\bppm\b|\bMHz\b|reflux|\bstirred\b|\byield\b|m\.p\.|\bHRMS\b|ESI-MS|\bTLC\b|chromatography on|"
                       r"recrystalli", re.I)
# ctx.py --methods floor (the audit's own Methods dump): path regex AND text regex
FLOOR_PATH = re.compile(r"method|material|experimental|procedure|assay|cell cult|cytotox|viab|prolif", re.I)
FLOOR_TEXT = re.compile(r"\b\d+\s*(h|hr|hrs|hours?|days?)\b|MTT|MTS|SRB|sulforhodamine|CCK|WST|XTT|CellTiter|resazurin|alamar|"
                        r"crystal violet|trypan|count|IC50|GI50|viab", re.I)
CITE = re.compile(r"\b(Fig(?:ure)?s?\.?|Tables?)\s*(S?\d+)", re.I)
KIND_NAME = {"body": "body sentence", "abstract": "abstract sentence", "table_row": "table row", "fig_caption": "figure-legend sentence"}


def clip(s, n):
    s = s or ""
    return s if len(s) <= n else s[: max(0, n - 3)].rstrip() + "..."


def window(text, s, e, cap):
    """Return text with [s,e) marked >>> <<<, clipped to cap chars around the mark."""
    marked = text[:s] + ">>> " + text[s:e] + " <<<" + text[e:]
    if len(marked) <= cap:
        return marked
    s2, e2 = s, e + 8
    room = cap - (e2 - s2) - 6
    if room <= 0:
        return marked[s2:s2 + cap]
    a = max(0, s2 - room // 2)
    b = min(len(marked), e2 + (room - (s2 - a)))
    a = max(0, b - (cap - 6))
    return ("..." if a > 0 else "") + marked[a:b] + ("..." if b < len(marked) else "")


# ------------------------------------------------------------------------------------------------ CLAIM block
def fmt_num(v):
    if v is None:
        return "-"
    return f"{v:g}" if isinstance(v, (int, float)) else str(v)


def claim_block(c, u):
    e = c["extracted"]
    unit_text = u["text"] if u else c["sentence"]
    L = [f"Claim source: {KIND_NAME.get(c['unit_kind'], c['unit_kind'])}",
         "Claim text (as the pipeline stored it):", clip(unit_text, CAP["unit"])]
    if u and u.get("prev"):
        L.append("Previous sentence: " + clip(u["prev"], CAP["prevnext"]))
    if u and u.get("next"):
        L.append("Next sentence: " + clip(u["next"], CAP["prevnext"]))
    if u and u.get("methods_hint"):
        L.append("Pipeline's methods hint (sentences anywhere in the paper naming an assay and a time): "
                 + clip(u["methods_hint"], CAP["methods_hint"]))
    val = "-"
    if e.get("value_uM") is not None or e.get("value_raw"):
        val = f"{e.get('value_relation') or ''} {fmt_num(e.get('value_uM'))} µM (as written: {e.get('value_raw')!r})".strip()
    dose = "-" if e.get("dose_uM") is None and not e.get("dose_raw") else f"{fmt_num(e.get('dose_uM'))} µM (as written: {e.get('dose_raw')!r})"
    L += ["Extracted fields (automatic extraction; may be wrong):",
          f"  cell line as written: {e.get('line')}  ->  screen cell line: {c['line']}",
          f"  drug as written: {e.get('drug')}  ->  screen drug: {c['drug']}",
          f"  claim type: {e.get('claim_type')}",
          f"  value: {val}",
          f"  dose: {dose}; viability at that dose (%): {fmt_num(e.get('viability_pct'))}",
          f"  readout: {e.get('readout') or 'not stated'}",
          f"  exposure (h): {fmt_num(e.get('exposure_h')) if e.get('exposure_h') is not None else 'not stated'}",
          f"  single agent: {e.get('single_agent')}; parental line: {e.get('parental_line')}; data origin: {e.get('data_origin')}",
          f"  extractor's supporting quote: {e.get('quote')!r}"]
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------ SOURCE block
def find_para(P, sentence, kind):
    pools = ([("abstract", i, t) for i, t in enumerate(P["abstract"])] + [("body", p["i"], p["text"]) for p in P["paras"]]) \
        if kind == "abstract" else ([("body", p["i"], p["text"]) for p in P["paras"]] + [("abstract", i, t) for i, t in enumerate(P["abstract"])])
    for where, i, t in pools:
        loc = C.locate(t, sentence)
        if loc:
            return where, i, t, loc
    return None


def unit_parts(u_text):
    cap = re.search(r"Table caption: (.*?)\nHeader:", u_text, re.S)
    head = re.search(r"\nHeader: (.*?)\nRow:", u_text, re.S)
    row = re.search(r"\nRow: (.*)$", u_text, re.S)
    return (cap.group(1) if cap else ""), (head.group(1) if head else ""), (row.group(1) if row else "")


def find_table(P, cap_text, row_text):
    ck = C.letters_key(cap_text)[:200]
    rk = C.letters_key(re.sub(r"^\[[^\]]*\]\s*", "", row_text))
    best = None
    for tid, t in P["tables_by_id"].items():
        tk = C.letters_key(t["label"] + " " + t["caption"])
        if ck and ck in tk or (not ck and False):
            ri = next((j for j, r in enumerate(t["rows"]) if rk and C.letters_key(r) == rk), None)
            if ri is None:
                ri = next((j for j, r in enumerate(t["rows"]) if rk and len(rk) >= 4 and rk in C.letters_key(r)), None)
            score = (ri is not None, len(tk))
            if best is None or score > best[0]:
                best = (score, tid, ri)
    if best is None:  # caption absent or unmatched: match on the row alone
        for tid, t in P["tables_by_id"].items():
            ri = next((j for j, r in enumerate(t["rows"]) if rk and C.letters_key(r) == rk), None)
            if ri is not None:
                return tid, ri
        return None, None
    return best[1], best[2]


def render_table(t, ri, cap):
    head = f"{t['label']} {clip(t['caption'], CAP['source_caption'])}".strip()
    foot = ("Table footnotes: " + clip(t["foot"], CAP["source_foot"])) if t["foot"] else ""
    budget = cap - len(head) - len(foot) - 2
    rows = t["rows"]
    lines, used, shown = [], 0, set()
    order = list(range(len(rows)))
    if ri is not None:  # header rows (first 2), the claim row, then the rest in order
        order = [j for j in (0, 1) if j < len(rows)] + [ri] + [j for j in range(len(rows)) if j not in (0, 1, ri)]
    for j in order:
        line = (">>> " if j == ri else "") + clip(rows[j], 600)
        if used + len(line) + 1 > budget:
            continue
        shown.add(j)
        used += len(line) + 1
    for j in range(len(rows)):
        if j in shown:
            lines.append((">>> " if j == ri else "") + clip(rows[j], 600))
        elif lines and lines[-1] != "...":
            lines.append("...")
    return "\n".join([head] + lines + ([foot] if foot else [])), len(shown) == len(rows)


def source_block(c, u, P):
    kind = c["unit_kind"]
    info = {"source_found": False}
    if kind in ("body", "abstract"):
        hit = find_para(P, u["text"] if u else c["sentence"], kind)
        if hit:
            where, i, t, (s, e) = hit
            path = " > ".join(x for x in P["paras"][i]["path"] if x) if where == "body" else "Abstract"
            info.update(source_found=True, where=where, para_i=i, sentence_rendered=t[s:e])
            return f"[Section: {path or '(untitled)'}]\n" + window(t, s, e, CAP["source"]), info
        return "(the claim sentence could not be located in the full text; see the claim text above)", info
    if kind == "table_row":
        cap_t, head_t, row_t = unit_parts(u["text"] if u else c["sentence"])
        tid, ri = find_table(P, cap_t, row_t)
        if tid:
            t = P["tables_by_id"][tid]
            txt, full = render_table(t, ri, CAP["source"])
            info.update(source_found=True, table_id=tid, row_found=ri is not None, table_complete=full,
                        table_label=t["label"])
            return txt, info
        return "(the table could not be located in the full text; see the claim text above)", info
    if kind == "fig_caption":
        sent = u["text"] if u else c["sentence"]
        for fid, f in P["figs_by_id"].items():
            loc = C.locate(f["caption"], sent)
            if loc:
                info.update(source_found=True, fig_id=fid, fig_label=f["label"], sentence_rendered=f["caption"][loc[0]:loc[1]])
                return f"{f['label']} (figure legend)\n" + window(f["caption"], loc[0], loc[1], CAP["source"]), info
        return "(the figure legend could not be located in the full text; see the claim text above)", info
    return "(unknown unit kind)", info


# ------------------------------------------------------------------------------------------------ LINKED block
def cited_items(text):
    out = []
    for m in CITE.finditer(text or ""):
        typ = "table" if m.group(1).lower().startswith("tab") else "fig"
        if (typ, m.group(2)) not in out:
            out.append((typ, m.group(2)))
    for m in re.finditer(r"\b(Fig(?:ure)?s?\.?|Tables?)\s*S?\d+[A-Za-z]?(?:\s*(?:,|and|&|-)\s*(\d+))+", text or "", re.I):
        typ = "table" if m.group(1).lower().startswith("tab") else "fig"
        for n in re.findall(r"(?:,|and|&|-)\s*(\d+)", m.group(0)):
            if (typ, n) not in out:
                out.append((typ, n))
    return out


def linked_block(c, P, info):
    items, seen = [], set()
    kind = c["unit_kind"]
    if kind in ("body", "abstract") and info.get("source_found"):
        sent = info.get("sentence_rendered", "")
        refs = cited_items(sent)
        if not refs:
            ptxt = P["paras"][info["para_i"]]["text"] if info["where"] == "body" else P["abstract"][info["para_i"]]
            refs = cited_items(ptxt)
        for typ, n in refs:
            if n.startswith("S"):
                continue
            if typ == "fig" and n in P["figs"]:
                f = P["figs"][n]
                items.append(f"{f['label']} (figure legend): " + clip(f["caption"], CAP["linked_item"]))
            elif typ == "table" and n in P["tables"]:
                t = P["tables"][n]
                items.append(clip(f"{t['label']} (table caption): {t['caption']}" + (f" Footnotes: {t['foot']}" if t["foot"] else ""),
                                  CAP["linked_item"]))
    elif kind in ("table_row", "fig_caption") and info.get("source_found"):
        if kind == "table_row":
            rid, lab = info["table_id"], info.get("table_label", "")
        else:
            rid, lab = info["fig_id"], info.get("fig_label", "")
        n = re.search(r"(\d+)", lab or "")
        word = r"Tables?" if kind == "table_row" else r"Fig(?:ure)?s?\.?"
        rx = re.compile(word + r"\s*" + n.group(1) + r"(?![0-9])", re.I) if n else None
        for p in P["paras"]:
            if any(r == rid for _, r in p["xrefs"]) or (rx and rx.search(p["text"])):
                m = rx.search(p["text"]) if rx else None
                s = m.start() if m else 0
                path = " > ".join(x for x in p["path"] if x)
                items.append(f"[Paragraph citing {lab or 'this item'}; section: {path or '(untitled)'}]\n"
                             + window(p["text"], s, s, CAP["linked_item"]).replace(">>>  <<<", ""))
                if len(items) >= 2:
                    break
    out, used = [], 0
    for it in items:
        if it in seen:
            continue
        seen.add(it)
        if used + len(it) > CAP["linked"]:
            if CAP["linked"] - used >= 300:
                out.append(clip(it, CAP["linked"] - used))
            break
        out.append(it)
        used += len(it) + 2
    return "\n\n".join(out), {"n_linked": len(out)}


# ------------------------------------------------------------------------------------------------ METHODS block
def para_score(p, in_methods):
    sub = " > ".join(p["path"][1:]) if in_methods else " > ".join(p["path"])
    t = p["text"]
    title_assay = bool(T_ASSAY.search(sub))
    if not title_assay and (SKIP_PATH.search(sub) or SKIP_TEXT.search(t)):
        return None
    s = 0
    s += 4 if title_assay else 0
    s += 3 if X_ASSAY.search(t) else 0
    s += 2 if (X_DURATION.search(t) and X_TREAT.search(t)) else 0
    s += 2 if (T_CULTURE.search(sub) or X_CULTURE.search(t)) else 0
    s += 1 if X_MODIFIED.search(t) else 0
    s += 1 if T_DRUG.search(sub) else 0
    floor = bool(FLOOR_PATH.search(" > ".join(p["path"])) and FLOOR_TEXT.search(t))
    if s == 0 and not floor:
        return None
    return s + (1 if floor else 0)


def is_methods(p):
    top = p["path"][0] if p["path"] else ""
    return bool(METHODS_TOP.search(top) or any("method" in (st or "").lower() for st in p["sectypes"][:1]))


def methods_block(P, exclude_para=None, cap=None):
    cap = CAP["methods"] if cap is None else cap

    def pick(cands, in_methods):
        scored = []
        for p in cands:
            if p["i"] == exclude_para:
                continue
            sc = para_score(p, in_methods)
            if sc is not None:
                scored.append((sc, p))
        scored.sort(key=lambda x: (-x[0], x[1]["i"]))
        chosen, used = {}, 0
        for sc, p in scored:
            t = p["text"]
            room = cap - used
            if room < CAP["methods_min_piece"]:
                break
            hdr = len(" > ".join(x for x in p["path"] if x)) + 13
            piece = t if len(t) + hdr <= room else clip(t, room - hdr)
            if len(t) + hdr > room and room - hdr < CAP["methods_min_piece"]:
                continue
            chosen[p["i"]] = (p, piece)
            used += len(piece) + len(" > ".join(x for x in p["path"] if x)) + 13
        return chosen, used

    mparas = [p for p in P["paras"] if is_methods(p)]
    chosen, used = pick(mparas, True)
    fallback = False
    if used < CAP["methods_fallback_floor"]:
        fallback = True
        chosen, used = pick([p for p in P["paras"] if not is_methods(p)] + mparas, False)
    out, last = [], None
    for i in sorted(chosen):
        p, piece = chosen[i]
        path = " > ".join(x for x in p["path"] if x) or "(untitled)"
        if path != last:
            out.append(f"[Section: {path}]")
            last = path
        out.append(piece)
    return "\n".join(out), {"n_methods_paras": len(chosen), "n_methods_candidates": len(mparas), "methods_fallback": fallback}


def build(eid):
    c = C.claim_for_episode()[eid]
    u = C.units().get(c["unit_id"])
    P = C.paper(c["paper"])
    cb = claim_block(c, u)
    sb, info = source_block(c, u, P)
    lb, linfo = linked_block(c, P, info)
    excl = info.get("para_i") if info.get("where") == "body" else None
    mb, minfo = methods_block(P, exclude_para=excl)
    header = f"Paper title: {clip(P['title'], 300)}\nArticle type: {P['article_type'] or 'not given'}"

    def assemble(sb, lb, mb):
        return "\n\n".join(x for x in [
            header,
            "--- Where the claim comes from ---\n" + sb,
            ("--- Legends and paragraphs linked to the claim ---\n" + lb) if lb else "",
            "--- Methods (selected paragraphs, in document order) ---\n" + (mb or "(no Methods paragraphs selected)")] if x)

    paper_text = assemble(sb, lb, mb)
    trims = []
    excess = len(cb) + len(paper_text) - CAP["global"]
    if excess > 0 and lb:
        keep = len(lb) - excess
        lb = clip(lb, keep) if keep >= 300 else ""
        trims.append("linked")
        paper_text = assemble(sb, lb, mb)
        excess = len(cb) + len(paper_text) - CAP["global"]
    if excess > 0:
        mcap = max(CAP["methods_floor"], len(mb) - excess)
        mb, minfo = methods_block(P, exclude_para=excl, cap=mcap)
        trims.append("methods")
        paper_text = assemble(sb, lb, mb)
        excess = len(cb) + len(paper_text) - CAP["global"]
    if excess > 0:
        sb = clip(sb, max(600, len(sb) - excess))
        trims.append("source")
        paper_text = assemble(sb, lb, mb)
    minfo["global_trims"] = trims
    linfo["n_linked"] = linfo["n_linked"] if lb else 0
    stats = dict(info, **linfo, **minfo, chars_claim=len(cb), chars_source=len(sb), chars_linked=len(lb), chars_methods=len(mb),
                 chars_paper_text=len(paper_text))
    stats.pop("sentence_rendered", None)
    return {"episode_id": eid, "paper": c["paper"], "unit_id": c["unit_id"], "unit_kind": c["unit_kind"],
            "claim_text": cb, "paper_text": paper_text, "claim_unit_text": (u["text"] if u else c["sentence"]),
            "claim_sentence_rendered": info.get("sentence_rendered"), "source_text": sb, "linked_text": lb, "methods_text": mb,
            "stats": stats}


def main(out):
    rows = [build(e["episode_id"]) for e in C.episodes()]
    C.write(out, rows)
    st = Counter()
    for r in rows:
        s = r["stats"]
        st["source_found"] += s.get("source_found", False)
        st["row_found"] += s.get("row_found", False)
        st["methods_fallback"] += s["methods_fallback"]
        st["no_methods_text"] += s["chars_methods"] == 0
        st["has_linked"] += s["n_linked"] > 0
    ch = sorted(r["stats"]["chars_paper_text"] + r["stats"]["chars_claim"] for r in rows)
    print("inputs", len(rows), dict(st), "chars median", ch[len(ch) // 2], "max", ch[-1])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
