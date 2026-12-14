"""Teacher generations + Methods inputs -> SFT rows for the Methods reader (extract and bind formats). CPU only, no labels.
Usage:
  make_sft.py build --inputs IN.jsonl [IN2.jsonl ...] --teacher-gen GEN1.jsonl [GEN2.jsonl ...] --out DIR
                    [--exclude-extra FILE ...] [--per-paper-cap 6] [--max-ratio 1.5] [--oversample-minority]
                    [--val-frac 0.05] [--reasoning none|teacher|both] [--max-reasoning-tokens 2048]
                    [--max-length 8192] [--max-length-reasoning 10240] [--tokenizer tokenizer.json]
                    [--system-prompt TEXT] [--allow-empty-quote] [--seed 20261215]
  make_sft.py selftest          fake inputs and teacher generations (no model, no labels); writes SELFTEST_MAKE_SFT.json

INPUT records (one per claim): the gateA_methods / methods_dev input schema: episode_id, paper (PMCID), claim_text,
paper_text; optional doi, licence, unit_kind, source_text, claim_unit_text, claim_sentence_rendered, generated_with.
TEACHER rows: the run_gen.py / gatea_baseten.py schema {id, task (scope_direct | scope_extract), episode_id, attempt 1|2,
visible, raw (teacher reasoning, never parsed), budget_stop, served_model}. Attempt 1 is used if readable, else attempt 2.

PRE-REGISTERED FILTERS, applied in this order, each counted (MAKE_SFT_REPORT.json "funnel"):
  F0 excluded paper: PMCID or DOI appears in casestudy/casestudy_episodes.jsonl (Methods test), methods_dev/pool.jsonl or
     pool_ext.jsonl (dev set), or any --exclude-extra file (e.g. the binding_cf test once it exists). Ids only.
  F1 both teacher arms parse (parse_m.parse_direct, parse_m.parse_extract, unchanged; budget-stop rows never parse).
  F2 agreement: the direct verdict equals rule_m.decide(extract fields) (unchanged rule).
  F3 quotes: every field whose value is not "not stated" has a non-empty quote, and every non-empty quote (the seven fields
     and the direct quote) is verbatim in CLAIM + PAPER TEXT by parse_m.quote_verbatim (unchanged). --allow-empty-quote
     lets a stated field pass with an empty quote; the report gives the count either way.
Then: F4 per-paper cap (sha256 order); a paper-disjoint train/val split (sha256 order of papers, --val-frac); class balance on
TRAIN only: the majority class is downsampled to at most --max-ratio x the minority; --oversample-minority duplicates minority
rows up to parity, never beyond 1:1. The natural ratio is reported before and after. VAL keeps its natural ratio.
FORMATS: extract (prompt_extract.txt; target = the teacher's extract object, values canonicalised to the enums, quotes as the
teacher wrote them) and bind (prompt_bind.txt; target = {"experiment": derived, + the same fields}). The bind "experiment" is
DERIVED, not generated: location from the claim's unit kind / table or figure label, quote = the claim's own sentence or table
row (verbatim, cut to <= 300 chars at a word boundary), assay = the assay named in the teacher's readout quote (keyword list) or
the source wording for cited / public-database numbers. Rows whose locating quote cannot be found verbatim are dropped from
bind only (counted) -- TODO(teacher-bind): run the teacher on prompt_bind.txt to get generated bind targets.
REASONING: none = answer-only targets; teacher = the teacher's reasoning (raw) as the assistant turn's reasoning_content
(Halo passes it to the chat template), extract format only (bind stays answer-only: the reasoning was written for the extract
prompt); rows whose reasoning is empty or over --max-reasoning-tokens are dropped from that arm (counted, never truncated).
LENGTH: rows over --max-length (reasoning rows: --max-length-reasoning) are dropped and counted, because Halo drops them
silently. Counts are exact with --tokenizer (the student's tokenizer.json), else chars/3.2 (conservative)."""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/methods_train")
import common_mt as C  # noqa: E402

PM, RM = C.PM, C.RM
SEED = 20261215
TEACHER_DEFAULT = "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B (open weights), arms scope_direct + scope_extract"
ASSAY_WORDS = [  # (regex, name as reported); first match in the readout quote wins, longest names first
    (r"sulforhodamine\s*b|\bSRB\b", "SRB"), (r"CellTiter[\s-]*Glo", "CellTiter-Glo"), (r"CellTiter[\s-]*Blue", "CellTiter-Blue"),
    (r"alamar\s*blue", "alamarBlue"), (r"resazurin", "resazurin"), (r"\bCCK[\s-]*8\b|cell counting kit", "CCK-8"),
    (r"\bWST[\s-]*\d?\b", "WST"), (r"\bMTT\b", "MTT"), (r"\bMTS\b", "MTS"), (r"\bXTT\b", "XTT"), (r"\bATP\b", "ATP luminescence"),
    (r"crystal\s*violet", "crystal violet"), (r"acid\s*phosphatase", "acid phosphatase"), (r"trypan\s*blue", "trypan blue counting"),
    (r"\bFMCA\b", "FMCA"), (r"clonogenic", "clonogenic survival"), (r"colony[\s-]*formation", "colony formation"),
    (r"annexin", "annexin V"), (r"propidium\s*iodide|\bPI\b", "propidium iodide"), (r"\b7-?AAD\b", "7-AAD"), (r"caspase", "caspase activity"),
    (r"migration|wound[\s-]*healing", "migration"), (r"invasion", "invasion"), (r"cell\s*count", "cell counting"),
]
READOUT_FALLBACK = {"growth_viability": "growth/viability assay", "clonogenic_colony": "colony formation assay",
                    "apoptosis_death_stain": "apoptosis/cell-death stain", "other_non_growth": "non-growth endpoint"}


# ------------------------------------------------------------------------------------------------ teacher parsing
def _readable(g, task):
    if g is None:
        return ("missing", None)
    if g.get("budget_stop"):
        return ("budget_stop", None)
    k = (PM.parse_direct if task == "scope_direct" else PM.parse_extract)(g.get("visible", ""))
    return (k[0], k[1] if k[0] == "ok" else None)


def pick_attempt(gens, task, eid):
    """Attempt 1 if readable, else attempt 2 if readable: (kind, parsed, gen_row, attempt_used)."""
    g1, g2 = gens.get((task, eid, 1)), gens.get((task, eid, 2))
    k1, d1 = _readable(g1, task)
    if k1 == "ok":
        return k1, d1, g1, 1
    if g2 is not None:
        k2, d2 = _readable(g2, task)
        if k2 == "ok":
            return k2, d2, g2, 2
    return k1, None, g1, None


def teacher_object(visible):
    """The teacher's last JSON object holding exposure_hours (the object parse_extract read)."""
    objs = [o for o in PM.json_objects(visible) if "exposure_hours" in o]
    return objs[-1]


def canon_hours(v):
    if v == "not stated":
        return v
    if isinstance(v, list):
        return [canon_hours(x) for x in v]
    return int(v) if float(v).is_integer() else v


def target_fields(parsed, visible):
    """Canonical extract object: values from parse_extract (enum spelling), quotes as the teacher wrote them."""
    raw = teacher_object(visible)
    out = {}
    for f in C.FIELDS:
        q = raw[f].get("quote", "") if isinstance(raw.get(f), dict) else ""
        out[f] = {"value": canon_hours(parsed[f]) if f == "exposure_hours" else parsed[f],
                  "quote": q if isinstance(q, str) else json.dumps(q, ensure_ascii=False)}
    return out


# ------------------------------------------------------------------------------------------------ filters
def quote_check(parsed_x, parsed_d, text, allow_empty, check_direct=True):
    """-> (passes, detail). Stated field needs a non-empty verbatim quote; any non-empty quote must be verbatim.
    check_direct=False (--no-direct-quote-check, added Dec 8 for run 2a): the direct arm's quote, which is not in any training
    target, is not checked."""
    bad, empty_stated, n_checked = [], [], 0
    for f in C.FIELDS:
        q = parsed_x["_quotes"].get(f, "")
        stated = parsed_x[f] != "not stated"
        v = PM.quote_verbatim(q, text)
        if v is None:
            if stated:
                empty_stated.append(f)
            continue
        n_checked += 1
        if v is not True:
            bad.append(f)
    vd = PM.quote_verbatim(parsed_d.get("quote", ""), text) if check_direct else None
    if vd is False:
        bad.append("direct")
    elif vd is True:
        n_checked += 1
    ok = not bad and (allow_empty or not empty_stated)
    return ok, {"non_verbatim": bad, "empty_quote_stated": empty_stated, "quotes_checked": n_checked}


# ------------------------------------------------------------------------------------------------ bind derivation
def _cut(s, n=300):
    s = s.strip()
    if len(s) <= n:
        return s
    cut = s[:n]
    return cut[:cut.rfind(" ")].rstrip(" ,;:") if " " in cut else cut


def locate_claim(inp):
    """(location, verbatim locating quote) for the claim, or (location, None) when no verbatim quote is found."""
    kind = inp.get("unit_kind") or ""
    src = inp.get("source_text") or ""
    text = inp["claim_text"] + "\n" + inp["paper_text"]
    first = src.splitlines()[0] if src else ""
    if kind == "table_row":
        m = re.match(r"\s*(Table\s*\w+)", first, re.I)
        loc = m.group(1) if m else "Table row"
        row = re.search(r"^>>> ?(.+)$", inp["paper_text"], re.M)
        quote = row.group(1).strip() if row else None
    else:
        if kind == "fig_caption":
            m = re.match(r"\s*((Figure|Fig\.?)\s*\w+)", first, re.I)
            loc = (m.group(1) if m else "Figure") + " legend"
        elif kind == "abstract":
            loc = "Abstract sentence"
        else:
            sec = re.match(r"\s*\[Section: ([^\]]+)\]", first)
            loc = f"Results sentence ({sec.group(1).split(' > ')[0]})" if sec else "Results sentence"
        marked = re.search(r">>> (.+?) <<<", inp["paper_text"], re.S)
        cand = [marked.group(1) if marked else None, inp.get("claim_sentence_rendered"), inp.get("claim_unit_text")]
        quote = next((c for c in cand if c and PM.quote_verbatim(_cut(c), text) is True), None)
    if quote is not None:
        quote = _cut(quote)
        if PM.quote_verbatim(quote, text) is not True:
            quote = None
    return loc, quote


def assay_name(fields):
    origin = fields["data_origin"]["value"]
    if origin == "cited":
        return "quoted from earlier work"
    if origin == "public_database":
        return "public screening database"
    ro = fields["readout"]
    if ro["value"] == "not stated":
        return "not stated"
    for rx, name in ASSAY_WORDS:
        if re.search(rx, ro["quote"] or "", re.I):
            return name
    return READOUT_FALLBACK[ro["value"]]


def bind_target(inp, fields):
    loc, quote = locate_claim(inp)
    if quote is None:
        return None
    return dict({"experiment": {"location": loc, "assay": assay_name(fields), "quote": quote}}, **fields)


# ------------------------------------------------------------------------------------------------ line / drug (for the GRPO bonus)
def line_drug(inp):
    """Cell line and drug as the claim text writes them (the 'as written' extracted fields), or None."""
    t = inp.get("claim_text", "")
    ln = re.search(r"cell line as written: (.+?)\s+->", t)
    dr = re.search(r"drug as written: (.+?)\s+->", t)
    return (ln.group(1).strip() if ln else inp.get("line_as_written")), (dr.group(1).strip() if dr else inp.get("drug_as_written"))


# ------------------------------------------------------------------------------------------------ build
def dumps_target(obj):
    return json.dumps(obj, ensure_ascii=False)


def messages(prompt, target, system=None, reasoning=None):
    m = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    a = {"role": "assistant", "content": target}
    if reasoning is not None:
        a["reasoning_content"] = reasoning
    return m + [a]


def build(a):
    excl_paths = tuple(str(p) for p in C.DEFAULT_EXCLUDE) + tuple(str(Path(p).resolve()) for p in (a.exclude_extra or []))
    ex_pm, ex_doi, ex_per = C.exclusion_sets(excl_paths)
    ev_pm, ev_doi = C.eval_paper_ids()           # the eval papers, by their own fields: excluded even if a scan missed one
    ex_per["eval_inputs_exact"] = {"pmcids": len(ev_pm), "dois": len(ev_doi), "already_in_scan": len(ev_pm & ex_pm),
                                   "files": {str(p.relative_to(C.R)): C.sha_file(p) for p in C.EVAL_INPUTS}}
    ex_pm, ex_doi = ex_pm | ev_pm, ex_doi | ev_doi
    tc = C.TokenCounter(a.tokenizer)
    inputs = []
    for p in a.inputs:
        assert "final" not in str(p) and "/sealed/" not in str(p), p
        inputs += C.read(p)
    ids = [r["episode_id"] for r in inputs]
    assert len(ids) == len(set(ids)), "duplicate episode_id across --inputs"
    gens = {}
    for p in a.teacher_gen:
        for g in C.read(p):
            k = (g["task"], g["episode_id"], int(g.get("attempt", 1)))
            assert k not in gens, f"duplicate teacher row {k}"
            gens[k] = g
    funnel = Counter()
    kinds = Counter()
    detail = Counter()
    kept = []
    for inp in inputs:
        eid, paper, doi = inp["episode_id"], inp.get("paper", ""), C.norm_doi(inp.get("doi"))
        funnel["F_in"] += 1
        if paper in ex_pm or (doi and doi in ex_doi):
            funnel["F0_excluded_paper"] += 1
            continue
        kd, d, gd, ad = pick_attempt(gens, "scope_direct", eid)
        kx, x, gx, ax = pick_attempt(gens, "scope_extract", eid)
        kinds[("direct", kd)] += 1
        kinds[("extract", kx)] += 1
        if kd != "ok" or kx != "ok":
            funnel["F1_unparsed"] += 1
            continue
        rule_scope, rule_reasons = RM.decide(x)
        if d["scope"] != rule_scope:
            funnel["F2_disagree"] += 1
            detail[("disagree", d["scope"] + "->" + rule_scope)] += 1
            continue
        text = inp["claim_text"] + "\n" + inp["paper_text"]
        ok, qd = quote_check(x, d, text, a.allow_empty_quote, not getattr(a, "no_direct_quote_check", False))
        ok_strict, _ = quote_check(x, d, text, False)
        ok_loose, _ = quote_check(x, d, text, True)
        detail["quote_pass_strict"] += ok_strict
        detail["quote_pass_allow_empty"] += ok_loose
        if qd["empty_quote_stated"]:
            detail["has_empty_quote_on_stated_field"] += 1
        if not ok:
            funnel["F3_quote"] += 1
            for f in qd["non_verbatim"]:
                detail[("non_verbatim_field", f)] += 1
            continue
        funnel["passed_F0_F3"] += 1
        fields = target_fields(x, gx["visible"])
        kept.append({"inp": inp, "eid": eid, "paper": paper, "doi": doi, "scope": rule_scope, "reasons": rule_reasons,
                     "direct_reason": d["reason"], "fields": fields, "reasoning": (gx.get("raw") or "").strip(),
                     "teacher_model": gx.get("served_model") or a.teacher_name, "attempts": {"direct": ad, "extract": ax}})
    natural = Counter(k["scope"] for k in kept)
    # F4 per-paper cap
    by_paper = defaultdict(list)
    for k in kept:
        by_paper[k["paper"] or k["doi"] or k["eid"]].append(k)
    capped = []
    for p, ks in by_paper.items():
        ks.sort(key=lambda k: C.h("mtcap", a.seed, k["eid"]))
        capped += ks[:a.per_paper_cap]
        funnel["F4_over_paper_cap"] += max(0, len(ks) - a.per_paper_cap)
    # paper-disjoint split
    papers = sorted({k["paper"] or k["doi"] or k["eid"] for k in capped}, key=lambda p: C.h("mtsplit", a.seed, p))
    n_val = max(1, round(a.val_frac * len(papers))) if len(papers) > 1 else 0
    val_papers = set(papers[:n_val])
    split = {"train": [k for k in capped if (k["paper"] or k["doi"] or k["eid"]) not in val_papers],
             "val": [k for k in capped if (k["paper"] or k["doi"] or k["eid"]) in val_papers]}
    assert not ({k["paper"] for k in split["train"]} & {k["paper"] for k in split["val"]} - {""})
    # class balance on train
    tr = split["train"]
    cls = defaultdict(list)
    for k in tr:
        cls[k["scope"]].append(k)
    for v in cls.values():
        v.sort(key=lambda k: C.h("mtbal", a.seed, k["eid"]))
    nat_train = {c: len(v) for c, v in cls.items()}
    balanced, dup = list(tr), 0
    if len(cls) == 2:
        (minc, mins), (majc, majs) = sorted(cls.items(), key=lambda kv: (len(kv[1]), kv[0]))
        keep_major = min(len(majs), int(a.max_ratio * len(mins)))
        funnel["F5_balance_downsampled"] = len(majs) - keep_major
        majs = majs[:keep_major]
        extra = []
        if a.oversample_minority and len(mins) < len(majs):
            need = len(majs) - len(mins)          # never beyond 1:1
            extra = [dict(mins[i % len(mins)], dup=True) for i in range(need)]
            dup = len(extra)
        balanced = mins + extra + majs
    balanced.sort(key=lambda k: C.h("mtorder", a.seed, k["eid"], k.get("dup", False)))
    split["train"] = balanced
    # rows
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    arms = {"extract": "none", "bind": "none"}
    reason_modes = {"none": ["none"], "teacher": ["teacher"], "both": ["none", "teacher"]}[a.reasoning]
    files, tok_report, drops = {}, {}, Counter()
    for sp, ks in split.items():
        for fmt in ("extract", "bind"):
            for rm in reason_modes:
                if fmt == "bind" and rm == "teacher":
                    continue  # bind stays answer-only (teacher reasoning was written for the extract prompt)
                rows, metas, toks = [], [], defaultdict(list)
                maxlen = a.max_length_reasoning if rm == "teacher" else a.max_length
                for k in ks:
                    inp = k["inp"]
                    if fmt == "extract":
                        tgt = k["fields"]
                    else:
                        tgt = bind_target(inp, k["fields"])
                        if tgt is None:
                            drops[(sp, fmt, rm, "bind_locating_quote_not_found")] += 1
                            continue
                    reasoning = None
                    if rm == "teacher":
                        reasoning = k["reasoning"]
                        if not reasoning:
                            drops[(sp, fmt, rm, "empty_reasoning")] += 1
                            continue
                        if tc(reasoning) > a.max_reasoning_tokens:
                            drops[(sp, fmt, rm, "reasoning_over_cap")] += 1
                            continue
                    prompt = C.render_prompt(fmt, inp)
                    msgs = messages(prompt, dumps_target(tgt), a.system_prompt, reasoning)
                    n_row = tc.messages(msgs)
                    if n_row > maxlen:
                        drops[(sp, fmt, rm, "over_max_length")] += 1
                        continue
                    n_tgt = tc(msgs[-1]["content"]) + (tc(reasoning) if reasoning else 0) + 2
                    toks["row"].append(n_row)
                    toks["target"].append(n_tgt)
                    toks["prompt"].append(n_row - n_tgt)
                    rows.append({"messages": msgs})
                    ln, dr = line_drug(inp)
                    metas.append({"episode_id": k["eid"], "paper": k["paper"], "doi": k["doi"], "licence": inp.get("licence"),
                                  "format": fmt, "reasoning": rm, "teacher_scope": k["scope"], "teacher_reasons": k["reasons"],
                                  "direct_reason": k["direct_reason"], "duplicate_for_balance": bool(k.get("dup")),
                                  "line_as_written": ln, "drug_as_written": dr, "row_tokens": n_row, "target_tokens": n_tgt,
                                  "generated_with": {"claims": inp.get("generated_with", "TODO: corpus2 claim extractor (gpt-oss-120b)"),
                                                     "teacher": k["teacher_model"], "bind_experiment": "derived (make_sft.py)" if fmt == "bind" else None},
                                  "teacher_attempts": k["attempts"]})
                name = f"sft_{fmt}{'_reasoning' if rm == 'teacher' else ''}_{sp}"
                C.write(out / f"{name}.jsonl", rows)
                C.write(out / f"{name}.jsonl.meta.jsonl", metas)
                files[name] = {"rows": len(rows), "sha256": C.sha_file(out / f"{name}.jsonl"),
                               "scope": dict(Counter(m["teacher_scope"] for m in metas)), "papers": len({m["paper"] for m in metas})}
                tok_report[name] = {k2: C.stats(v) for k2, v in toks.items()}
    rep = {"tool": "assay_lab/methods_train/make_sft.py", "tool_sha256": C.sha_file(__file__), "seed": a.seed,
           "args": {k: (v if not isinstance(v, list) else [str(x) for x in v]) for k, v in vars(a).items() if k != "func"},
           "inputs_sha256": {str(p): C.sha_file(p) for p in a.inputs}, "teacher_gen_sha256": {str(p): C.sha_file(p) for p in a.teacher_gen},
           "exclusions": ex_per, "funnel": dict(funnel), "parse_kinds": {f"{t}|{k}": v for (t, k), v in sorted(kinds.items())},
           "filter_detail": {("|".join(k) if isinstance(k, tuple) else k): v for k, v in sorted(detail.items(), key=str)},
           "natural_ratio_after_F3": dict(natural), "natural_ratio_train_before_balance": nat_train,
           "train_after_balance": dict(Counter(k["scope"] for k in split["train"])), "minority_duplicates": dup,
           "val_natural": dict(Counter(k["scope"] for k in split["val"])),
           "papers": {"after_F3": len(by_paper), "train": len({k["paper"] for k in split["train"]}), "val": len(val_papers)},
           "licences_train": dict(Counter(k["inp"].get("licence") for k in split["train"])),
           "drops": {"|".join(k): v for k, v in sorted(drops.items())}, "files": files, "tokens": tok_report, "token_counter": tc.kind,
           "max_length": a.max_length, "max_length_reasoning": a.max_length_reasoning}
    (out / "MAKE_SFT_REPORT.json").write_text(json.dumps(rep, indent=1) + "\n")
    return rep


# ------------------------------------------------------------------------------------------------ self-test (fake records)
FAKE_METHODS = ("Cells were seeded in 96-well plates and treated with the drug for 72 h. Cell viability was measured with the "
                "MTT assay. HCT116 cells were obtained from ATCC.")


def _fake(n_papers=40, seed=7):
    """Fake inputs + teacher rows covering every filter branch. Returns (inputs, gens, expect)."""
    rng = random.Random(seed)
    inputs, gens = [], []
    test_pm = sorted(C.exclusion_sets()[0])[0]
    pool_doi = next(r["doi"] for r in C.read(C.DEV_POOLS[0]) if r.get("doi"))
    kinds = ["good_in"] * 5 + ["good_out"] * 9 + ["disagree", "unparsed", "nonverbatim", "empty_quote", "budget", "retry_ok"]
    for pi in range(n_papers):
        paper = f"PMC9{pi:06d}"
        doi = f"10.9999/fake.{pi}"
        if pi == 0:
            paper = test_pm                       # F0 by PMCID
        if pi == 1:
            doi = pool_doi                        # F0 by DOI
        n_claims = 9 if pi == 2 else rng.randint(1, 3)   # paper 2 exceeds the cap of 6
        for ci in range(n_claims):
            eid = C.h("fake", pi, ci)[:24]
            kind = rng.choice(kinds)
            sentence = f"HCT116 cells were treated with fakeomycin (IC50 {ci + 1}.5 µM) as shown in Table {ci + 1}."
            claim_text = ("Claim source: body sentence\nClaim text (as the pipeline stored it):\n" + sentence +
                          "\nExtracted fields (automatic extraction; may be wrong):\n  cell line as written: HCT116  ->  screen cell line: HCT-116\n"
                          "  drug as written: fakeomycin  ->  screen drug: fakeomycin\n")
            paper_text = (f"Paper title: Fake {pi}\n\n--- Where the claim comes from ---\n[Section: Results > Sensitivity]\n>>> {sentence} <<<\n\n"
                          f"--- Methods ---\n[Section: Methods > Viability]\n{FAKE_METHODS}")
            unit_kind = "body"
            if ci == 1:  # a table-row claim
                unit_kind = "table_row"
                paper_text = (f"Paper title: Fake {pi}\n\n--- Where the claim comes from ---\nTable 2. IC50 values.\nCell | Drug | IC50\n"
                              f">>> HCT116 | fakeomycin | {ci + 1}.5\nSW480 | fakeomycin | 9.9\n\n--- Methods ---\n{FAKE_METHODS}")
            inputs.append({"episode_id": eid, "paper": paper, "doi": doi, "licence": "cc-by", "unit_kind": unit_kind,
                           "source_text": "Table 2. IC50 values." if unit_kind == "table_row" else "[Section: Results > Sensitivity]\n" + sentence,
                           "claim_unit_text": sentence, "claim_sentence_rendered": sentence, "claim_text": claim_text, "paper_text": paper_text,
                           "_kind": kind})
            out = kind in ("good_out",)
            fields = {"exposure_hours": {"value": 72, "quote": "treated with the drug for 72 h"},
                      "exposure_mode": {"value": "not stated", "quote": ""},
                      "readout": {"value": "growth_viability", "quote": "Cell viability was measured with the MTT assay"},
                      "assay_format": {"value": "2d_culture", "quote": "seeded in 96-well plates"},
                      "cell_modification": {"value": "parental", "quote": "HCT116 cells were obtained from ATCC"},
                      "data_origin": {"value": "measured_here", "quote": sentence[:40]},
                      "treatment": {"value": "single_free_drug", "quote": "treated with fakeomycin"}}
            if out:
                fields["exposure_hours"] = {"value": 120, "quote": "treated with the drug for 72 h"}  # rule: out (120 h)
            if kind == "nonverbatim":
                fields["readout"]["quote"] = "viability was measured by SRB staining"
            if kind == "empty_quote":
                fields["readout"]["quote"] = ""
            direct = {"scope": "out_of_scope" if out else "in_scope", "reason": "exposure_out_of_range" if out else "meets_all_rules",
                      "quote": "treated with the drug for 72 h" if out else ""}
            if kind == "disagree":
                direct = {"scope": "out_of_scope", "reason": "readout_not_growth", "quote": ""}
            xv, dv = json.dumps(fields), json.dumps(direct)
            att1x = "" if kind in ("unparsed", "retry_ok") else xv
            reasoning = "" if ci == 2 else ("The Methods say 72 h and MTT. " * (400 if (ci == 0 and pi % 4 == 0) else 3))
            gens.append({"id": f"scope_direct|{eid}|1", "task": "scope_direct", "episode_id": eid, "attempt": 1, "visible": dv, "raw": "",
                         "budget_stop": kind == "budget", "served_model": "fake-teacher"})
            gens.append({"id": f"scope_extract|{eid}|1", "task": "scope_extract", "episode_id": eid, "attempt": 1,
                         "visible": "```json\n" + att1x + "\n```" if att1x else "", "raw": reasoning, "budget_stop": False,
                         "served_model": "fake-teacher"})
            if kind == "retry_ok":
                gens.append({"id": f"scope_extract|{eid}|2", "task": "scope_extract", "episode_id": eid, "attempt": 2, "visible": xv,
                             "raw": reasoning, "budget_stop": False, "served_model": "fake-teacher"})
    return inputs, gens


def check_eval_papers_excluded():
    """Every Methods test / dev / ext paper is in the default scan's exclusion set (pinned: 95 + 33 + 27 papers)."""
    ev_pm, _ = C.eval_paper_ids()
    scan_pm = C.exclusion_sets()[0]
    missing = sorted(ev_pm - scan_pm)
    assert not missing, f"eval papers missing from the default exclusion scan: {missing[:5]}"
    return len(ev_pm)


def selftest():
    W = C.HERE / "selftest_work"
    if W.exists():
        shutil.rmtree(W)
    W.mkdir()
    summ = {}
    try:
        inputs, gens = _fake()
        kinds = {r["episode_id"]: r.pop("_kind") for r in inputs}
        C.write(W / "inputs.jsonl", inputs)
        C.write(W / "gen.jsonl", gens)
        ns = argparse.Namespace(inputs=[str(W / "inputs.jsonl")], teacher_gen=[str(W / "gen.jsonl")], out=str(W / "out"), exclude_extra=[],
                                per_paper_cap=6, max_ratio=1.5, oversample_minority=False, val_frac=0.1, reasoning="both",
                                max_reasoning_tokens=2048, max_length=8192, max_length_reasoning=10240, tokenizer=None, system_prompt=None,
                                allow_empty_quote=False, seed=SEED, teacher_name=TEACHER_DEFAULT)
        rep = build(ns)
        f = rep["funnel"]
        excluded = sum(1 for r in inputs if r["paper"] in C.exclusion_sets()[0] or C.norm_doi(r["doi"]) in C.exclusion_sets()[1])
        live = [r for r in inputs if not (r["paper"] in C.exclusion_sets()[0] or C.norm_doi(r["doi"]) in C.exclusion_sets()[1])]
        exp_unparsed = sum(kinds[r["episode_id"]] in ("unparsed", "budget") for r in live)
        exp_disagree = sum(kinds[r["episode_id"]] == "disagree" for r in live)
        exp_quote = sum(kinds[r["episode_id"]] in ("nonverbatim", "empty_quote") for r in live)
        exp_pass = sum(kinds[r["episode_id"]] in ("good_in", "good_out", "retry_ok") for r in live)
        assert excluded >= 2 and f["F0_excluded_paper"] == excluded, (f, excluded)
        assert f["F1_unparsed"] == exp_unparsed, (f, exp_unparsed)
        assert f["F2_disagree"] == exp_disagree, (f, exp_disagree)
        assert f["F3_quote"] == exp_quote, (f, exp_quote)
        assert f["passed_F0_F3"] == exp_pass, (f, exp_pass)
        assert f.get("F4_over_paper_cap", 0) >= 1, "paper 2 has 9 claims; the cap of 6 must bind"
        # allow-empty variant: empty_quote rows pass, nonverbatim still fail
        ns2 = argparse.Namespace(**dict(vars(ns), out=str(W / "out2"), allow_empty_quote=True, reasoning="none"))
        rep2 = build(ns2)
        exp_empty = sum(kinds[r["episode_id"]] == "empty_quote" for r in live)
        assert rep2["funnel"]["passed_F0_F3"] == exp_pass + exp_empty, (rep2["funnel"], exp_pass, exp_empty)
        assert rep["filter_detail"]["quote_pass_allow_empty"] - rep["filter_detail"]["quote_pass_strict"] == exp_empty
        # balance: majority <= 1.5 x minority, val natural, paper-disjoint
        tb = rep["train_after_balance"]
        assert max(tb.values()) <= 1.5 * min(tb.values()) + 1e-9, tb
        tr_meta = C.read(W / "out/sft_extract_train.jsonl.meta.jsonl")
        va_meta = C.read(W / "out/sft_extract_val.jsonl.meta.jsonl")
        assert not ({m["paper"] for m in tr_meta} & {m["paper"] for m in va_meta})
        assert all(m["paper"] not in C.exclusion_sets()[0] for m in tr_meta + va_meta)
        # oversampling never beyond 1:1
        ns3 = argparse.Namespace(**dict(vars(ns), out=str(W / "out3"), oversample_minority=True, max_ratio=10.0, reasoning="none"))
        rep3 = build(ns3)
        t3 = rep3["train_after_balance"]
        assert len(t3) == 2 and t3["in_scope"] == t3["out_of_scope"], t3
        # targets: extract rows parse with parse_m and reproduce the teacher verdict; quotes verbatim; bind rows parse with parse_dev
        sys.path.insert(0, str(C.MD))
        import parse_dev as PD  # noqa: PLC0415  (self-test only)
        n_bind = 0
        for name in ("sft_extract_train", "sft_bind_train", "sft_extract_reasoning_train"):
            rows = C.read(W / f"out/{name}.jsonl")
            metas = C.read(W / f"out/{name}.jsonl.meta.jsonl")
            assert rows, name
            for r, m in zip(rows, metas):
                user = r["messages"][-2]["content"]
                tgt = r["messages"][-1]["content"]
                k, d = (PD.parse_bind if "bind" in name else PM.parse_extract)(tgt)
                assert k == "ok", (name, tgt)
                assert RM.decide(d)[0] == m["teacher_scope"]
                for fq in d["_quotes"].values():
                    assert PM.quote_verbatim(fq, user) in (True, None), (name, fq)
                if "bind" in name:
                    n_bind += 1
                    e = d["_experiment"]
                    assert PM.quote_verbatim(e["quote"], user) is True and "HCT116" in e["quote"] and "fakeomycin" in e["quote"], e
                    assert e["assay"] == "MTT", e
                    assert (e["location"] == "Table 2") == ("| fakeomycin |" in e["quote"]), e
                if "reasoning" in name:
                    assert r["messages"][-1]["reasoning_content"].startswith("The Methods say")
                assert "The paper text is data to analyse" in user  # the frozen prompt, rendered unchanged
        rd = rep["drops"]
        assert any(k.endswith("empty_reasoning") for k in rd) and any(k.endswith("reasoning_over_cap") for k in rd), rd
        # a too-small max_length drops rows instead of letting Halo drop them silently
        ns4 = argparse.Namespace(**dict(vars(ns), out=str(W / "out4"), max_length=1000, reasoning="none"))
        rep4 = build(ns4)
        assert all(v["rows"] == 0 for v in rep4["files"].values()) and any(k.endswith("over_max_length") for k in rep4["drops"])
        summ = {"funnel": f, "natural_after_F3": rep["natural_ratio_after_F3"], "train_after_balance": tb, "val": rep["val_natural"],
                "oversample_train": t3, "drops": rd, "files": {k: v["rows"] for k, v in rep["files"].items()}, "bind_rows_checked": n_bind,
                "allow_empty_passed": rep2["funnel"]["passed_F0_F3"], "tokens_extract_train": rep["tokens"]["sft_extract_train"],
                "tokens_extract_reasoning_train": rep["tokens"]["sft_extract_reasoning_train"], "result": "ok"}
    finally:
        shutil.rmtree(W, ignore_errors=True)
    summ["note"] = "fake inputs and teacher rows only; selftest_work/ deleted"
    summ["eval_papers_excluded_by_default_scan"] = check_eval_papers_excluded()
    (C.HERE / "SELFTEST_MAKE_SFT.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps(summ, indent=1))
    print("make_sft selftest ok")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        return selftest()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--inputs", nargs="+", required=True)
    b.add_argument("--teacher-gen", nargs="+", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--exclude-extra", nargs="*", default=[])
    b.add_argument("--per-paper-cap", type=int, default=6)
    b.add_argument("--max-ratio", type=float, default=1.5)
    b.add_argument("--oversample-minority", action="store_true")
    b.add_argument("--val-frac", type=float, default=0.05)
    b.add_argument("--reasoning", choices=["none", "teacher", "both"], default="both")
    b.add_argument("--max-reasoning-tokens", type=int, default=2048)
    b.add_argument("--max-length", type=int, default=8192)
    b.add_argument("--max-length-reasoning", type=int, default=10240)
    b.add_argument("--tokenizer")
    b.add_argument("--system-prompt")
    b.add_argument("--allow-empty-quote", action="store_true")
    b.add_argument("--no-direct-quote-check", action="store_true")
    b.add_argument("--seed", type=int, default=SEED)
    b.add_argument("--teacher-name", default=TEACHER_DEFAULT)
    a = ap.parse_args()
    assert "methods_train" in str(Path(a.out).resolve()) or "/tmp/" in str(Path(a.out).resolve()), "write outputs under methods_train/ or /tmp"
    rep = build(a)
    print(json.dumps({k: rep[k] for k in ("funnel", "natural_ratio_after_F3", "train_after_balance", "val_natural", "drops")}, indent=1))


if __name__ == "__main__":
    main()
