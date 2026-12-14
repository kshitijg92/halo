"""W2 wording pipeline CLI (local, guarded). Never calls Nebius itself: nebius_modal.py does, from Modal.

  gen-requests  --family F --run {T,E} --tag N [--calls K]   -> runs/<run_id>.req.jsonl + .meta.json
  parse         --run-id R                                    -> runs/<run_id>.cands.jsonl
  check-requests --run-id R                                   -> runs/<run_id>-chk.req.jsonl (blind checkers)
  check-eval    --run-id R                                    -> runs/<run_id>.checked.jsonl

run_id = <run>-<family>-<tag>, e.g. T-growth-1. Every run is logged separately.
"""
import argparse
import hashlib
import json
import re
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3")
import guard  # noqa: E402

guard.install()
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3/wording")
import common as C  # noqa: E402
import prompts as P  # noqa: E402
import slotgroups as SG  # noqa: E402
from common import leakage, registry  # noqa: E402

FAMILIES = ("growth", "cp", "v2", "kill")
DEFAULT_CALLS = {("T", "growth"): 35, ("E", "growth"): 28, ("T", "other"): 14, ("E", "other"): 9}


# ---------------------------------------------------------------------------------------------------------------
def slot_spec(family):
    p = C.Path(C.V3) / family / "slot_spec.json"
    return json.loads(p.read_text()), C.sha256_file(p)


M1_TERM = {"potent": "potent", "inactive": "inactive", "cytotoxic": "cytotoxic",
           "inhibitory": "strongly inhibits", "reproducible": "reproducible"}
SLOT_POLICY = {"cp": "threshold_one_of"}
# kill atoms whose frames fix the comparison direction in the text (spec tags ge/lt/le/gt): one generation type each
KILL_DIR = {"atom:cp_ratio": [("ge", "the activity ratio is at least {T}"), ("lt", "the activity ratio is below {T}")],
            "atom:netloss": [("lt", "the ratio is below 1, i.e. a net loss of cells"),
                             ("ge", "the ratio is 1 or more, i.e. no net loss of cells")],
            "atom:ratio": [("le", "the ratio is at most P/100 (equivalently a reduction of at least X%)"),
                           ("gt", "the ratio is above P/100 (equivalently a reduction of less than X%)")]}  # cp frames carry the threshold once, as {T} or {Tp}% (see prompts)


def _shape(family, key):
    """'clause' (inserted into a parent frame: no final period) or 'sentence'."""
    if family == "v2":
        return "clause"
    if family == "kill":
        return "clause" if key.startswith("atom:") else "sentence"
    return "sentence"


def claim_types(family):
    """{gen_type: {"slots", "formal", "slot_meanings", "slot_policy", "registry_ct", "tags", "shape"}}.
    growth: the brief's four intents. cp: slot_spec keys. v2: slot_spec frame keys (operator/source/form), WRAP excluded.
    kill: slot_spec sub-types; M1 terms are split by polarity (pos/neg tags) into two generation types."""
    if family == "growth":
        spec_p = C.Path(C.V3) / "growth" / "slot_spec.json"
        return {ct: {"slots": [], "formal": P.GROWTH_FORMAL[ct], "registry_ct": ct, "tags": [], "shape": "sentence"}
                for ct in P.GROWTH_FORMAL}, (C.sha256_file(spec_p) if spec_p.exists() else None)
    spec, sha = slot_spec(family)
    out = {}
    for key, s in spec.items():
        if not isinstance(s, dict) or "semantics" not in s or key == "WRAP":
            continue
        base = {"slots": list(s.get("slots") or []),
                "slot_meanings": s.get("slot_meanings") or s.get("slot_meaning") or s.get("slot_defs") or s.get("slot_format"),
                "slot_policy": SLOT_POLICY.get(family, "all_exactly_once"), "registry_ct": key, "tags": [],
                "shape": _shape(family, key)}
        formal = str(s["semantics"])
        if family == "v2" and key.count("/") == 2:
            formal += f"\nThis claim type is the form '{key.rsplit('/', 1)[1]}' of that definition, and only that form."
        for pat, extra in V2_EXTRA:
            if family == "v2" and re.fullmatch(pat, key):
                formal += "\n" + extra
        check = {}
        if family == "v2" and re.search(r"/(line|plate)$", key):
            kind = key.rsplit("/", 1)[1]
            check = {"check_name": key.rsplit("/", 1)[0] + "/*", "group_kind": kind,
                     "check_formal": formal + "\nThe groups may be cell lines or plates; that choice is not part of the type."}
            formal += ("\nHere the groups are cell lines; say 'cell lines' (never 'plates')." if kind == "line" else
                       "\nHere the groups are Cell Painting plates; say 'plates' (never 'cell lines').")
        if family == "kill" and key.startswith("M1:"):
            term = M1_TERM[key.split(":")[1]]
            for pol in ("pos", "neg"):
                f = (f"Protocol-term claim about agent {{A}} at concentration {{D}} in cell line {{L}}. "
                     f"The claim asserts that the protocol term '{term}' {'APPLIES' if pol == 'pos' else 'does NOT apply'}, "
                     f"with '{term}' exactly as defined in the lab protocol section for that term (after any amendments). "
                     f"Use the words '{term}' verbatim.")
                out[f"{key}#{pol}"] = dict(base, formal=f, tags=[pol], term=term)
            continue
        if family == "kill" and key in KILL_DIR:
            for d, desc in KILL_DIR[key]:
                out[f"{key}#{d}"] = dict(base, formal=formal + f"\nThis claim type is ONLY the '{d}' form: {desc}.",
                                         tags=[d])
            continue
        if family == "kill" and key.startswith("comp:"):
            n = len(base["slots"])
            op = "and" if "and" in key else ("or" if "or" in key else "single")
            formal = {"and": f"Conjunction of the {n} clauses {', '.join('{%s}' % x for x in base['slots'])}: the "
                             "sentence asserts that every one of them holds (Kleene AND).",
                      "or": f"Inclusive disjunction of the {n} clauses {', '.join('{%s}' % x for x in base['slots'])}: the "
                            "sentence asserts that at least one of them holds; several or all holding also satisfies it "
                            "(Kleene OR).",
                      "single": "The sentence asserts the single clause {P1}, adding nothing."}[op] + \
                " Each placeholder stands for a whole clause that is inserted later." + \
                (COMP_SINGLE if op == "single" else COMP_ONLY)
        out[key] = dict(base, formal=formal, **check)
    # single-form variants: builders store only the slot form their frame uses ({Tpct} or {X}; with or without {n}),
    # so the pools need strings in each form (rerender.py keeps the form). One generation type per form.
    for base_key, tag, drop, extra in VARIANTS.get(family, []):
        if base_key not in out:
            continue
        b = out[base_key]
        v = dict(b, slots=[x for x in b["slots"] if x != drop], formal=b["formal"] + "\n" + extra)
        if drop is None:  # @init: same slots and slot groups, only the opening differs; checked as the base type
            v["variant_keeps_groups"] = True
            v["check_name"] = b.get("check_name", base_key)
            v["check_formal"] = b.get("check_formal", b["formal"])
        if "check_name" in b:
            v["check_name"] = b["check_name"] + "@" + tag
            v["check_formal"] = b["check_formal"] + "\n" + extra
        out[f"{base_key}@{tag}"] = v
    return out, sha


_XV2 = ("This variant states the threshold only through {X}, the percent reduction of the mean cell count relative to "
        "the vehicle control (X = 100 - Tpct), written as {X}% or {X} percent: ")
_XK = ("This variant states the threshold only through {X}, the percent reduction relative to the vehicle-control "
       "count (X = 100 - P), written as {X}% or {X} percent: ")
_INIT = ("This variant starts with the placeholder {first} as its very first characters, so that it can also open a "
         "sentence.")
_NON = ("This variant names the groups {gl} and the minimum {k} but does not state the number of groups {n}.")
VARIANTS = {
    "v2": [(f"CTRL_RATIO.vehicle/{src}/{d}", "X", "Tpct", _XV2 + ("the count falls by at least {X} percent. {X} is the size of the drop, not the share of cells that remain."
                                                                   if d == "le" else "the count falls by less than {X} percent. {X} is the size of the drop, not the share of cells that remain."))
           for src in ("brca", "mc") for d in ("le", "gt")] +
          [(f"AT_LEAST_K/{g}", "non", "n", _NON) for g in ("line", "plate")],
    "kill": [("atom:ratio#le", "X", "P", _XK + "the count falls by at least {X} percent. {X} is the size of the drop, not the share of cells that remain."),
             ("atom:ratio#gt", "X", "P", _XK + "the count falls by less than {X} percent. {X} is the size of the drop, not the share of cells that remain."),
             *[(k, "init", None, _INIT.format(first=f)) for k, f in
               (("atom:netloss#ge", "{A} or {L}"), ("atom:netloss#lt", "{A} or {L}"), ("atom:ratio#gt", "{A} or {L}"),
                ("atom:ratio#le", "{A} or {L}"), ("atom:replicate", "{A} or {L}"), ("atom:cp_level", "{pert}"),
                ("atom:cp_ratio#lt", "{pert}"), ("atom:cp_ratio#ge", "{pert}"))],
             ("M2:kofn", "non", "n", "This variant names the cell lines {nl} and the minimum {k} but does not state the "
              "number of lines {n}. The value of {P} already ends with its percent sign (for example 60%), so write no "
              "percent sign or the word percent after {P}."),
             # X-form gt that can open a sentence (a kill held-out composite leads with such a part; 2026-12-04)
             ("atom:ratio#gt@X", "init", None, _INIT.format(first="{A} or {L}"))],
}


COMP_ONLY = (" Around the placeholders use only connective and truth words (such as and, or, both, either, also, "
             "as well, holds, true, at least one of) and no negation; add no other words: nothing about measurements, thresholds, values, "
             "results, data, observations, conditions, criteria, validity or the assay, because each placeholder is "
             "already a complete statement.")
COMP_SINGLE = (" There is only one placeholder and nothing else to state: affirm it in four to eight words, with no "
               "connective (no and, or, both, either, also, nor), no negation, no second clause or 'other case', and no "
               "words about measurements, thresholds, values, results, data, observations, conditions or the assay.")
COMP_WORDS = set("""and or both either neither nor not it is are was were the case that at least one of these those all
each also as well so does do too holds hold held true in addition additionally furthermore moreover likewise same time
statements statement following more any them they apply applies false untrue none every cannot can be there plus two
three four simultaneously jointly concurrently whichever which if no than other others another its their equally a to
fact""".split()) | set("""confirmed confirm confirms observed occurs occur valid remains remain satisfied met verified correct
stands stand obtains obtain fulfilled established found shown indeed given""".split())  # neutral assertion words


def composite_frame(c):
    """v2 AND/OR and kill composite frames join complete statements: only connective and truth words may surround the
    placeholders (no 'the measured quantity falls short of {P1}', no 'threshold', 'observed', 'in the assay data')."""
    ct = c["claim_type"]
    if not ((c["family"] == "v2" and ct.split("@")[0] in ("AND", "OR")) or (c["family"] == "kill" and ct.startswith("comp:"))):
        return None
    bare = re.sub(r"\{[^{}]*\}", " ", c["text"]).lower()
    words = re.findall(r"[a-z]+", bare)
    if re.search(r"[0-9<>=≤≥≠%]", bare) or any(w not in COMP_WORDS for w in words):
        return "composite_extra_wording"
    # rule-based connective label (in addition to the two LLM checks): no negation at all; AND frames use only
    # conjunctive words, OR frames an explicit inclusive disjunction, single frames no connective
    W = set(words)
    txt = " ".join(words)
    if W & {"not", "neither", "nor", "none", "no", "cannot", "untrue", "false"}:
        return "composite_negation"
    op = "and" if ("and" in ct.lower() and "or" not in ct.lower().replace("and", "")) else \
        ("or" if "or" in ct.lower() else "single")
    if ct.split("@")[0] == "AND":
        op = "and"
    if ct.split("@")[0] == "OR":
        op = "or"
    some = "at least one" in txt or "one or more" in txt
    if op == "and" and (W & {"or", "either", "any", "whichever"} or some or not W & {"and", "both", "all", "each", "also",
                                                                                     "well", "too", "plus", "likewise"}):
        return "composite_not_and"
    if op == "or" and "and" in W:
        # "at least one of {c1} and {c2} holds" reads as an AND once {c1} and {c2} are full sentences (2026-12-04 review)
        return "composite_or_with_and"
    if op == "or" and (not ("or" in W or some or "any" in W) or ("and" in W and not some) or
                       (W & {"all", "each", "jointly", "simultaneously"})):
        return "composite_not_or"
    if op == "single" and W & {"and", "or", "both", "either", "any", "all", "each"}:
        return "composite_not_single"
    return None


# W2-authored clarifications of spec semantics for v2 forms whose one-line semantics left the generator or checkers
# guessing (formal descriptions only; no claim sentences).
V2_EXTRA = [
    (r"AND|OR", COMP_ONLY.strip()),
    (r"CTRL_RATIO\.netloss/brca/frac", "In the 'frac' form r is stated as a percentage: the claim says the mean "
     "end-of-treatment cell count is {cw} {Tpct} percent of the mean time-zero count of the same cell line, where "
     "{cw} is the comparison word applied to 100 x r versus {Tpct}."),
    (r"LEVEL_TERM/.*", "The claim says the agent, under the stated conditions, is {word}: the defined term itself "
     "carries the statistic, the comparison and the threshold (the case's rules define it). Name the term with the "
     "placeholder {word}; do not add a threshold, a comparison word or a statistic of your own. The sentence must read "
     "correctly with any of these terms in place of {word}: potent, inactive, growth-suppressive, tolerated, "
     "phenotypically active, phenotypically silent. Use {word} as a predicate (as in 'X is {word}'), with no article "
     "before it and no noun of your own after it (no 'activity', 'effect', 'response', 'profile')."),
    (r"AT_LEAST_K/.*", "Formally: #{g in gl : st_g(A, D) cw T} >= k, where gl lists n groups."),
    (r"CONSISTENCY/.*", "Formally: for all groups g that tested (A, D): st_g(A, D) cw T."),
]
GROUP_WORDS = {"plate": re.compile(r"\bplates?\b", re.I), "line": re.compile(r"\b(cell[- ])?lines?\b", re.I)}


def group_kind_ok(text, kind):
    """v2 line/plate siblings: the text may be neutral ('groups') or name its own kind, never the other kind."""
    other = "plate" if kind == "line" else "line"
    return not GROUP_WORDS[other].search(text)


KILL_SLOT_MEANING = {"P1": "a whole clause inserted later", "P2": "a whole clause inserted later",
                     "P3": "a whole clause inserted later", "P4": "a whole clause inserted later",
                     "pert": "perturbation (compound) name as in the table", "plate": "plate barcode",
                     "nl": "the named cell lines, 'a, b and c'", "wt": "comparison words such as 'at most' or 'at least'",
                     "P": "a proportion of the vehicle-control count, as a percentage", "X": "a ratio threshold"}


def _defs(family, run, ct_info):
    if family == "growth":
        return P.GROWTH_DEFS_T if run == "T" else P.GROWTH_DEFS_E
    sm = ct_info.get("slot_meanings")
    if family == "kill":
        v2spec = json.loads((C.Path(C.V3) / "v2" / "slot_spec.json").read_text())
        merged = {}
        for v in v2spec.values():
            if isinstance(v, dict) and isinstance(v.get("slot_meaning"), dict):
                for k2, m in v["slot_meaning"].items():
                    merged.setdefault(k2, m)
        merged.update(KILL_SLOT_MEANING)
        sm = {**merged, **(sm if isinstance(sm, dict) else {})}
    lines = []
    for s in ct_info["slots"]:
        meaning = sm.get(s) if isinstance(sm, dict) else None
        lines.append((f"- {{{s}}}: {meaning}" if run == "T" else f"{{{s}}} = {meaning}") if meaning else
                     (f"- {{{s}}}: a value filled in later" if run == "T" else f"{{{s}}} = placeholder, value supplied later"))
    return "\n".join(lines) if lines else "(none)"


def prompt_lint(prompts):
    """Counts only. prompts = [(full_prompt_text, formal_block)].
    (1) the full prompt vs protected texts (dev/challenge/CP dev/v2 test): must be 0 flags;
    (2) the prompt with its formal-semantics block removed vs registry frames: must be 0 flags;
    (3) the formal block alone vs registry frames: informational (symbolic agent frames restate the semantics)."""
    prot, _ = C.protected_texts()
    pt = [t for _, t in prot]
    fr = [t for _, t, _, _ in C.registry_frames()]
    f1 = f2 = f3 = 0
    worst = 0.0
    for full, formal in prompts:
        r = C.overlap_one(pt, full)
        f1 += bool(r["flag"])
        worst = max(worst, r["fwd_containment"] or 0.0)
        f2 += bool(C.overlap_one(fr, full.replace(formal, " "))["flag"]) if fr else 0
        f3 += bool(C.overlap_one(fr, formal)["flag"]) if fr else 0
    return {"prompts": len(prompts), "flagged_vs_protected": f1, "flagged_vs_frames_excl_formal": f2,
            "formal_block_overlaps_a_frame_info": f3, "max_prompt_containment_in_a_protected_text": worst,
            "protected_refs": len(pt), "frame_refs": len(fr), "flagged": f1 + f2}


def cmd_gen_requests(a):
    run = P.RUNS[a.run]
    run_id = f"{a.run}-{a.family}-{a.tag}"
    cts, spec_sha = claim_types(a.family)
    if a.only:
        cts = {k: v for k, v in cts.items() if k in a.only.split(",")}
    calls = a.calls or DEFAULT_CALLS[(a.run, "growth" if a.family == "growth" else "other")]
    cards = list(run["cards"].items())
    reqs, users = [], []
    for ci, (ct, info) in enumerate(sorted(cts.items())):
        defs = _defs(a.family, a.run, info)
        if a.family == "growth" and a.tag != "1":
            info = dict(info, formal=(P.GROWTH_FORMAL_T if a.run == "T" else P.GROWTH_FORMAL_E)[ct])
        for k in range(calls):
            card_name, card = cards[(k + ci) % len(cards)]
            user = run["user"](defs, info["formal"], info["slots"], card, run["n"],
                               direct_counts=(a.family == "growth"),
                               slot_policy=info.get("slot_policy") if a.family == "cp" else
                               (None if "@" in ct and not info.get("variant_keeps_groups") else SG.groups(a.family, ct)),
                               extra=" ".join(x for x in (
                                   (P.EITHER_EXPLICIT_T if a.run == "T" else P.EITHER_EXPLICIT_E)
                                   if (a.explicit_or and ct == "either") else None,
                                   (P.NO_META_T if a.run == "T" else P.NO_META_E) if a.no_meta else None,
                                   (P.SHAPE_T if a.run == "T" else P.SHAPE_E)[info["shape"]]
                                   if a.family in ("v2", "kill") else None,
                                   (P.TERM_T if a.run == "T" else P.TERM_E).format(term=info["term"])
                                   if info.get("term") else None) if x) or None)
            users.append((run["system"] + "\n" + user, info["formal"]))
            seed = run["seed_base"] + int(hashlib.sha256(f"{run_id}/{ct}/{k}".encode()).hexdigest(), 16) % 100000
            reqs.append({"req_id": f"{run_id}:{ct}:{k:03d}", "model": C.QWEN, "family": a.family, "claim_type": ct,
                         "card": card_name, "max_tokens": run["max_tokens"], "temperature": run["temperature"],
                         "top_p": run["top_p"], "seed": seed, "response_format": {"type": "json_object"},
                         "messages": [{"role": "system", "content": run["system"]}, {"role": "user", "content": user}]})
    lint = prompt_lint(sorted(set(users)))
    if lint["flagged"]:
        raise SystemExit(f"prompt lint flagged {lint['flagged']} prompts; refusing to write requests")
    C.wjl(C.RUNS / f"{run_id}.req.jsonl", reqs)
    meta = {"run_id": run_id, "pool": "train" if a.run == "T" else "eval", "template": a.run, "family": a.family,
            "generator": C.QWEN, "created_at": C.date(), "claim_types": sorted(cts), "calls_per_type": calls,
            "sentences_per_call": run["n"], "temperature": run["temperature"], "top_p": run["top_p"],
            "seed_base": run["seed_base"], "style_cards": run["cards"], "system": run["system"],
            "slot_spec_sha256": spec_sha, "prompt_lint": lint, "requests": len(reqs),
            "explicit_or_constraint": bool(a.explicit_or), "no_meta_constraint": bool(a.no_meta)}
    (C.RUNS / f"{run_id}.meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(json.dumps({k: meta[k] for k in ("run_id", "requests", "prompt_lint", "slot_spec_sha256")}))


# ---------------------------------------------------------------------------------------------------------------
def cmd_parse(a):
    reqs = {r["req_id"]: r for r in C.jl(C.RUNS / f"{a.run_id}.req.jsonl")}
    resps = {}
    for r in C.jl(C.RUNS / f"{a.run_id}.resp.jsonl"):
        if r.get("status") == 200:
            resps[r["req_id"]] = r
    cands, bad = [], 0
    for rid, r in sorted(resps.items()):
        q = reqs[rid]
        try:
            j = json.loads(r["content"])
            items = j.get("sentences") if "sentences" in j else [v.get("text") if isinstance(v, dict) else v
                                                                 for v in j.get("variants", [])]
        except Exception:
            bad += 1
            continue
        for i, t in enumerate(items or []):
            if not isinstance(t, str):
                continue
            cands.append({"cand_id": f"{rid}:{i}", "run_id": a.run_id, "family": q["family"],
                          "claim_type": q["claim_type"], "card": q["card"], "text": t.strip()})
    C.wjl(C.RUNS / f"{a.run_id}.cands.jsonl", cands)
    print(json.dumps({"run_id": a.run_id, "responses_ok": len(resps), "requests": len(reqs), "unparseable": bad,
                      "candidates": len(cands)}))


# ---------------------------------------------------------------------------------------------------------------
GROWTH_NUMS = {"0", "1", "2", "50", "0.5", "½"}
IDENT_RE = re.compile(r"\b(?:[A-Z]{2,}[-]?\d+[A-Z0-9]*|\d+(?:\.\d+)?\s?(?:µM|uM|nM|mM|h|hr|hours|days?)\b)")


PCT_AFTER = r"(\s?%|\s+percent\b|\s+per\s+cent\b)"


def percent_format(c):
    """Percent-valued slots whose value is a bare number (v2 {Tpct}/{X}, kill atom:ratio {P}/{X}) must be followed by
    '%' or 'percent'; kill M2:kofn {P} already carries its '%' (value like '60%') and must not get another."""
    t, ct = c["text"], c["claim_type"]
    if c["family"] == "v2" or (c["family"] == "kill" and ct.startswith("atom:ratio")):
        for s_ in (("Tpct", "X") if c["family"] == "v2" else ("P", "X")):
            if "{" + s_ + "}" in t and not re.search(r"\{" + s_ + r"\}" + PCT_AFTER, t):
                return "percent_slot_without_percent"
    if c["family"] == "kill" and ct.startswith("M2:kofn") and re.search(r"\{P\}" + PCT_AFTER, t):
        return "percent_slot_with_extra_percent"
    return None


TERM_EXTRA = re.compile(r"\b(activ\w*|inactiv\w*|inhibit\w*|poten\w*|toxic\w*|silent|suppress\w*|tolerat\w*|"
                        r"effect\w*|respons\w*|behavio\w*|profile|classif\w*|categor\w*|label\w*|criteri\w*|"
                        r"threshold\w*|defin\w*|terms?|designat\w*|qualif\w*|status)\b", re.I)


def term_frame(c):
    """v2 LEVEL_TERM frames carry the meaning in {word} (potent, inactive, phenotypically silent, ...). The frame must
    read correctly for every term: no article before {word} ('an inactive' vs 'a inactive') and no wording of its own
    about activity, effect, classification or definitions (which can contradict a term such as 'inactive')."""
    if c["family"] != "v2" or not c["claim_type"].startswith("LEVEL_TERM"):
        return None
    t = c["text"]
    if re.search(r"\b(a|an)\s+\{word\}", t, re.I):
        return "term_frame_article"
    if TERM_EXTRA.search(t.replace("{word}", " ")):
        return "term_frame_extra_wording"
    return None


def format_rules(c):
    return percent_format(c) or term_frame(c) or composite_frame(c)


def precheck(c, info):
    t = c["text"]
    pf = format_rules(c)
    if pf:
        return pf
    if not t or "\n" in t:
        return "empty_or_multiline"
    n = len(t.split())
    if n < 3 or n > 60:
        return "length"
    try:
        sl = registry.slots_of(t)
    except ValueError:
        return "brace_format_error"
    if not SG.ok_slot_set(c["family"], c["claim_type"], info["slots"], sl):
        return "slot_set_mismatch"
    if c["family"] == "cp" and "Tp" in sl and "{Tp}%" not in t.replace("{Tp} %", "{Tp}%"):
        return "percent_slot_without_percent_sign"
    for s in sl:
        if t.count("{" + s + "}") != 1:
            return "slot_not_exactly_once"
    dummy = {s: f"<<{s}>>" for s in sl}
    try:
        out = registry.render(t, dummy)
    except Exception:
        return "render_error"
    if "{" in out or "}" in out:
        return "stray_brace"
    if c["family"] == "growth":
        if out != t:
            return "render_changes_text"
        nums = re.findall(r"\d+(?:\.\d+)?|½", t)
        if any(x not in GROWTH_NUMS for x in nums):
            return "extra_number"
    if IDENT_RE.search(re.sub(r"\{[^}]*\}", "", t)):
        return "identifier_or_unit"
    shape = info.get("shape", "sentence")
    if c["family"] in ("v2", "kill"):
        if shape == "clause" and t.rstrip().endswith((".", "!", "?")):
            return "clause_ends_with_period"
        if shape == "sentence" and not (t.rstrip().endswith(".") and (t[0].isupper() or t[0] == "{")):
            return "sentence_shape"
        for cmp_slot, val_slot in (("cw", "T"), ("cw", "Tpct"), ("wt", "P")):
            if cmp_slot in sl and val_slot in sl and "{%s} {%s}" % (cmp_slot, val_slot) not in t:
                return "comparator_not_adjacent_to_threshold"
        if info.get("term") and info["term"].lower() not in t.lower():
            return "protocol_term_missing"
    return None


def cmd_check_requests(a):
    cands = C.jl(C.RUNS / f"{a.run_id}.cands.jsonl")
    family = cands[0]["family"]
    cts, _ = claim_types(family)
    seen, reqs, pre = {}, [], {}
    for c in cands:
        key = " ".join(leakage.tokens(c["text"])) + "|" + c["text"]
        if c["claim_type"] not in cts:
            pre[c["cand_id"]] = "unknown_claim_type"
            continue
        reason = precheck(c, cts[c["claim_type"]])
        if reason:
            pre[c["cand_id"]] = reason
            continue
        if c["text"] in seen:
            pre[c["cand_id"]] = "dup_in_run:" + seen[c["text"]]
            continue
        seen[c["text"]] = c["cand_id"]
        if family == "growth":
            reqs.append({"req_id": c["cand_id"] + "|A", "model": C.OSS, "max_tokens": 4000, "temperature": 0.0,
                         "reasoning_effort": "medium",
                         "response_format": {"type": "json_schema", "json_schema": {
                             "name": "formula", "strict": True, "schema": P.GROWTH_CHECK_A_SCHEMA}},
                         "messages": [{"role": "system", "content": P.GROWTH_CHECK_A_SYS},
                                      {"role": "user", "content": P.GROWTH_CHECK_A_USER.format(text=c["text"])}]})
            reqs.append({"req_id": c["cand_id"] + "|B", "model": C.QWEN, "max_tokens": 300, "temperature": 0.0,
                         "seed": 4242, "response_format": {"type": "json_object"},
                         "messages": [{"role": "system", "content": P.GROWTH_CHECK_B_SYS},
                                      {"role": "user", "content": P.GROWTH_CHECK_B_USER.format(text=c["text"])}]})
        else:
            my = set(cts[c["claim_type"]]["slots"])
            # same declared slot set; v2 line/plate siblings are one checker option (group kind is a rule check)
            opts = {}
            for n in cts:
                if set(cts[n]["slots"]) == my:
                    opts[cts[n].get("check_name", n)] = cts[n].get("check_formal", cts[n]["formal"])
            names = sorted(opts)
            types_a = "\n".join(f"- {n}: {opts[n]} (slots: {', '.join(sorted(my)) or 'none'})" for n in names)
            types_b = "\n".join(f"[{n}] {opts[n]}" for n in reversed(names))
            reqs.append({"req_id": c["cand_id"] + "|A", "model": C.OSS, "max_tokens": 4000, "temperature": 0.0,
                         "reasoning_effort": "medium",
                         "response_format": {"type": "json_schema", "json_schema": {
                             "name": "ctype", "strict": True, "schema": P.type_check_a_schema(names)}},
                         "messages": [{"role": "system", "content": P.TYPE_CHECK_A_SYS},
                                      {"role": "user", "content": P.TYPE_CHECK_A_USER.format(types=types_a, text=c["text"])}]})
            reqs.append({"req_id": c["cand_id"] + "|B", "model": C.QWEN, "max_tokens": 300, "temperature": 0.0,
                         "seed": 4242, "response_format": {"type": "json_object"},
                         "messages": [{"role": "system", "content": P.TYPE_CHECK_B_SYS},
                                      {"role": "user", "content": P.TYPE_CHECK_B_USER.format(types=types_b, text=c["text"])}]})
    C.wjl(C.RUNS / f"{a.run_id}-chk.req.jsonl", reqs)
    (C.RUNS / f"{a.run_id}.precheck.json").write_text(json.dumps(pre, indent=0))
    from collections import Counter
    print(json.dumps({"run_id": a.run_id, "candidates": len(cands), "sent_to_checkers": len(seen),
                      "check_requests": len(reqs),
                      "precheck_drops": dict(Counter(v.split(":")[0] for v in pre.values()))}))


# ---------------------------------------------------------------------------------------------------------------
THRESH_SLOTS = {"cw", "wt", "T", "Tp", "Tpct", "X", "Tx", "P"}
DIR_SUFFIX = ("/ge", "/lt", "/ge1", "/lt1", "/gt", "/le", "/frac", "#ge", "#lt", "#le", "#gt")


def comparator_free(ct, cts):
    """'n/a' direction is acceptable only for claim types with no comparison: no comparator/threshold slot and no
    direction-specific form (kill M1 terms, composites, REPLICATE, AND/OR, LEVEL_TERM, TREND)."""
    if ct not in cts:  # superseded generation type
        return False
    sm = cts[ct].get("slot_meanings") if isinstance(cts[ct].get("slot_meanings"), dict) else {}
    thr = {x for x in THRESH_SLOTS if not (x == "P" and "compound" in str(sm.get("P", "")))}  # v2 cp: P = compound id
    return not (set(cts[ct]["slots"]) & thr) and not ct.endswith(DIR_SUFFIX)


def cmd_check_eval(a):
    import growth_sem as G
    cands = C.jl(C.RUNS / f"{a.run_id}.cands.jsonl")
    family = cands[0]["family"]
    cts, _ = claim_types(family)
    pre = json.loads((C.RUNS / f"{a.run_id}.precheck.json").read_text())
    resp = {r["req_id"]: r for r in C.jl(C.RUNS / f"{a.run_id}-chk.resp.jsonl") if r.get("status") == 200}
    out = []
    for c in cands:
        r = dict(c)
        if c["cand_id"] in pre:
            r.update(passed=False, stage="precheck", reason=pre[c["cand_id"]])
            out.append(r)
            continue
        ra, rb = resp.get(c["cand_id"] + "|A"), resp.get(c["cand_id"] + "|B")
        if ra is None or rb is None:
            r.update(passed=False, stage="checker", reason="checker_call_missing")
            out.append(r)
            continue
        try:
            ja = json.loads(ra["content"])
        except Exception:
            ja = None
        try:
            jb = json.loads(rb["content"])
        except Exception:
            jb = None
        r["check_A"], r["check_B"] = ja, jb
        if family == "growth":
            ta, ea = G.eval_structured(ja) if isinstance(ja, dict) else (None, "A_unparseable")
            tb, eb = G.eval_expr(jb.get("expr")) if isinstance(jb, dict) else (None, "B_unparseable")
            ma, mb = (G.classify(ta) if ta else []), (G.classify(tb) if tb else [])
            r["A_matches"], r["B_matches"] = ma, mb
            r["A_err"], r["B_err"] = ea, eb
            r["A_diff_points"] = G.diff_count(ta, c["claim_type"]) if ta else None
            r["B_diff_points"] = G.diff_count(tb, c["claim_type"]) if tb else None
            ok = ma == [c["claim_type"]] and mb == [c["claim_type"]]
            r.update(passed=ok, stage="equivalence",
                     reason="exact_on_grid_both_translations" if ok else
                     f"A:{ea or ma or 'differs@' + str(r['A_diff_points'])} B:{eb or mb or 'differs@' + str(r['B_diff_points'])}")
        else:
            ca = ja.get("claim_type") if isinstance(ja, dict) else None
            cb = jb.get("type") if isinstance(jb, dict) else None
            cb = cb.strip().strip("[]") if isinstance(cb, str) else cb
            info = cts.get(c["claim_type"], {})
            tgt = info.get("check_name", c["claim_type"])
            dir_ok = isinstance(ja, dict) and (ja.get("direction") == "same" or
                                               (ja.get("direction") == "n/a" and comparator_free(c["claim_type"], cts)))
            ok = (ca in (tgt, c["claim_type"]) and cb in (tgt, c["claim_type"]) and dir_ok and ja.get("ambiguous") is False)
            reason = "type_direction_slots_ok" if ok else \
                f"A:{ca}/{(ja or {}).get('direction')}/amb={(ja or {}).get('ambiguous')} B:{cb}"
            if ok and info.get("group_kind") and not group_kind_ok(c["text"], info["group_kind"]):
                ok, reason = False, "group_kind_mismatch"
            r.update(passed=ok, stage="type_check", reason=reason)
        out.append(r)
    C.wjl(C.RUNS / f"{a.run_id}.checked.jsonl", out)
    from collections import Counter
    by = Counter((r["claim_type"], r["passed"]) for r in out)
    print(json.dumps({"run_id": a.run_id, "candidates": len(out), "passed": sum(r["passed"] for r in out),
                      "by_type": {ct: [by[(ct, True)], by[(ct, True)] + by[(ct, False)]] for ct in sorted(cts)},
                      "stage_fail": dict(Counter(r["stage"] for r in out if not r["passed"]))}))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("gen-requests")
    g.add_argument("--family", choices=FAMILIES, required=True)
    g.add_argument("--run", choices=("T", "E"), required=True)
    g.add_argument("--tag", default="1")
    g.add_argument("--calls", type=int, default=0)
    g.add_argument("--only", default="")
    g.add_argument("--explicit-or", action="store_true")
    g.add_argument("--no-meta", action="store_true")
    for name in ("parse", "check-requests", "check-eval"):
        s = sp.add_parser(name)
        s.add_argument("--run-id", required=True)
    a = ap.parse_args()
    {"gen-requests": cmd_gen_requests, "parse": cmd_parse, "check-requests": cmd_check_requests,
     "check-eval": cmd_check_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
