"""Assay Lab v2 pilot generator: train (BRCA) and test (multi-center growth + Cell Painting) items.

Usage: python3 -I gen.py            -> pilot/{train,test}_{public,hidden}.jsonl, pilot/tables/<case_id>.json, pilot/gen_report.json
Every random choice comes from random.Random(seed) per split; reruns are byte-identical.
"""
from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grammar as G  # noqa: E402
from engine import BUDGET, MAX_ACTIONS, sig, fmt  # noqa: E402
from prompt import first_prompt  # noqa: E402

V2 = Path(__file__).resolve().parents[1]
DATA, PILOT = V2 / "data", V2 / "pilot"
SEEDS = {"train": 20261204, "test": 20261205}


import math


def logdist(d, doses):
    return min(abs(math.log10(d / x)) for x in doses) if doses else 9.9


def near_miss(d, doses):
    """True if some tested dose is close to d but outside the 1% match (ambiguous for a human reader)."""
    return any(0.0043 < abs(math.log10(d / x)) < 0.15 for x in doses)


CLEAR_UNTESTED = (0.0002, 0.0005, 0.002, 0.005, 0.02, 0.05, 0.2, 0.5, 2.0, 5.0, 20.0, 50.0)


def load(name):
    recs = json.loads((DATA / f"canon_{name}.json").read_text())["records"]
    for r in recs:
        if "dose_uM" in r:
            r["dose"] = r.pop("dose_uM")
    return recs


# ------------------------------------------------------------------ text helpers
def g3(x):
    s = f"{sig(x, 3):.6g}"
    return s


def dtext(d, rng, prefer=None):
    """Dose text, mixing units (uM / nM) so the reader must convert."""
    use_nm = (prefer == "nM") or (prefer is None and (d < 0.1 or rng.random() < 0.35))
    return f"{g3(d * 1000)} nM" if use_nm else f"{g3(d)} µM"


CMPW = {"<": ["below", "under", "less than"], "<=": ["at most", "no more than"], ">": ["above", "over", "greater than"], ">=": ["at least"]}
CMP_RULE = {"<": "strictly below", "<=": "at or below", ">": "strictly above", ">=": "at or above"}


def cap(s):
    return s[0].upper() + s[1:]


def tnum(T):
    return fmt(T)


# ------------------------------------------------------------------ claim templates (train and test pools are disjoint)
def clause(spec, split, src, rng, terms):
    op = spec["op"]
    c = spec.get("cond", {})
    if src == "cp":
        P, plate = c.get("pert"), c.get("plate")
    else:
        A, L, S = c.get("agent"), c.get("line", "MCF10A"), c.get("site")
        D = dtext(c["dose"], rng) if "dose" in c else None
    if op == "LEVEL":
        st, cw, T = spec["stat"], rng.choice(CMPW[spec["cmp"]]), tnum(spec["T"])
        if spec.get("term"):
            terms.append(spec["term"])
            word = spec["term"]["word"]
            if src == "brca":
                return rng.choice([f"{A} is {word} in {L} at {D}", f"at {D}, {A} is {word} against {L} cells"])
            if src == "mc":
                return rng.choice([f"{A} at {D} is {word} at {S}", f"{S} found {A} ({D}) {word} for MCF10A"])
            return rng.choice([f"{P} is {word} on plate {plate}", f"on plate {plate}, {P} comes out {word}"])
        if src == "brca":
            return rng.choice([f"{A} at {D} brings the {st} GR value of {L} {cw} {T}",
                               f"in {L}, {A} ({D}) gives a {st} GR value {cw} {T}",
                               f"{L} cells treated with {A} at {D} have a {st} GR value {cw} {T}"])
        if src == "mc":
            return rng.choice([f"at {S}, MCF10A treated with {A} at {D} shows a {st} GR {cw} {T}",
                               f"{S} recorded a {st} GR {cw} {T} for {A} at {D}"])
        return rng.choice([f"{P} has a {st} activity {cw} {T} on plate {plate}",
                           f"on plate {plate}, the {st} activity of {P}'s wells is {cw} {T}"])
    if op == "CTRL_RATIO":
        T = spec["T"]
        if spec["form"] == "netloss":
            if src == "brca":
                if spec["cmp"] == "<" and T == 1.0:
                    return rng.choice([f"{A} at {D} is cytotoxic to {L}: fewer cells remain after treatment than were present at time zero",
                                       f"with {A} at {D}, the {L} population ends below its time-zero size"])
                if spec["cmp"] == ">=" and T == 1.0:
                    return rng.choice([f"with {A} at {D}, the {L} population does not fall below its time-zero size",
                                       f"{A} ({D}) causes no net loss of {L} cells relative to time zero"])
                return f"{A} at {D} shrinks the {L} population to {CMPW[spec['cmp']][0]} {g3(T * 100)}% of its time-zero size"
            if spec["cmp"] == "<" and T == 1.0:
                return rng.choice([f"{A} at {D} kills MCF10A cells outright at {S}: end counts fall below the starting count",
                                   f"at {S}, MCF10A cultures exposed to {A} ({D}) finish with fewer cells than they started with"])
            return rng.choice([f"at {S}, {A} ({D}) does not push MCF10A below its starting cell number",
                               f"{S} saw no net loss of MCF10A cells with {A} at {D}"])
        if src == "cp":
            if spec["cmp"] in (">", ">="):
                return rng.choice([f"on plate {plate}, {P}'s wells are at least {g3(T)} times as active as the negative-control wells",
                                   f"on plate {plate}, {P}'s activity reaches at least {g3(T)} times the negative-control level"])
            return rng.choice([f"{P} is barely distinguishable from DMSO on plate {plate}: its activity is under {g3(T)} times the control level",
                               f"on plate {plate}, {P}'s activity stays below {g3(T)} times the negative-control level"])
        X = round((1 - T) * 100)
        if src == "brca":
            if spec["cmp"] == "<=":
                return rng.choice([f"{A} at {D} cuts {L} cell numbers by at least {X}% relative to vehicle",
                                   f"{L} cells exposed to {A} at {D} end at no more than {g3(T * 100)}% of the vehicle-control count"])
            return rng.choice([f"{A} ({D}) reduces {L} cell counts by less than {X}% versus the vehicle control",
                               f"{L} cells exposed to {A} at {D} keep more than {g3(T * 100)}% of the vehicle-control count"])
        if spec["cmp"] == "<=":
            return rng.choice([f"at {S}, {A} at {D} leaves at most {g3(T * 100)}% of the vehicle-treated cell count",
                               f"{S} saw {A} ({D}) lower MCF10A cell numbers by {X}% or more against vehicle"])
        return rng.choice([f"at {S}, {A} at {D} leaves more than {g3(T * 100)}% of the vehicle-treated cell count",
                           f"{S} saw {A} ({D}) lower MCF10A cell numbers by less than {X}% against vehicle"])
    if op == "REPLICATE":
        dl = g3(spec["delta"])
        if src == "brca":
            return rng.choice([f"the {A} replicates in {L} at {D} agree to within {dl} GR units",
                               f"replicate GR values for {L} with {A} at {D} are consistent with each other (spread no more than {dl})"])
        if src == "mc":
            return rng.choice([f"{S}'s replicate GR readings for {A} at {D} lie within {dl} of each other",
                               f"the repeat wells at {S} for {A} ({D}) reproduce the GR to within {dl}"])
        return rng.choice([f"the {P} wells on plate {plate} give consistent activity readings (spread at most {dl})",
                           f"{P}'s replicate wells on plate {plate} agree in activity to within {dl}"])
    if op == "TREND":
        lo, hi = dtext(spec["lo"], rng), dtext(spec["hi"], rng)
        return rng.choice([f"at {S}, {A} suppresses MCF10A growth in a dose-dependent manner between {lo} and {hi}",
                           f"{A}'s effect on MCF10A at {S} deepens steadily as the concentration rises from {lo} to {hi}"])
    if op == "CONSISTENCY":
        st, cw, T = spec["stat"], rng.choice(CMPW[spec["cmp"]]), tnum(spec["T"])
        if src == "mc":
            return rng.choice([f"{A} at {D} reproducibly brings the {st} MCF10A GR {cw} {T}: every center that tested this concentration agrees",
                               f"the result that {A} ({D}) yields a {st} GR {cw} {T} holds at every site that ran it"])
        return rng.choice([f"{P}'s {st} activity is {cw} {T} on every physical plate: the phenotype reproduces across plates",
                           f"the {P} phenotype replicates: its {st} activity is {cw} {T} on each independent plate"])
    if op == "AT_LEAST_K":
        st, cw, T, k, n = spec["stat"], rng.choice(CMPW[spec["cmp"]]), tnum(spec["T"]), spec["k"], len(spec["groups"])
        gl = ", ".join(spec["groups"][:-1]) + " and " + spec["groups"][-1]
        if src == "mc":
            return rng.choice([f"at least {k} of the {n} centers ({gl}) saw {A} at {D} bring the {st} GR {cw} {T}",
                               f"{A} ({D}) gives a {st} GR {cw} {T} at {k} or more of these sites: {gl}"])
        return rng.choice([f"{P}'s {st} activity is {cw} {T} on at least {k} of the plates {gl}",
                           f"on {k} or more of the plates {gl}, {P} shows a {st} activity {cw} {T}"])
    if op in ("AND", "OR"):
        c1 = clause(spec["parts"][0], split, src, rng, terms)
        c2 = clause(spec["parts"][1], split, src, rng, terms)
        if split == "train":
            return rng.choice([f"{c1}, and {c2}", f"both of these hold: {c1}; {c2}"]) if op == "AND" else \
                rng.choice([f"{c1}, or {c2}", f"at least one of these holds: {c1}; {c2}"])
        return rng.choice([f"{c1}, and also {c2}", f"{c1}; in addition, {c2}"]) if op == "AND" else \
            rng.choice([f"either {c1}, or {c2}", f"{c1}, or else {c2}"])
    raise KeyError(op)


# ------------------------------------------------------------------ measurement rules
def rule_lines(spec, split, src, sn, distractor=None):
    out = []
    mcol = {"GR": G.measure_cols(sn, "GR")[0] if G.measure_cols(sn, "GR") else None}

    def gr_col():
        cs = G.measure_cols(sn, "GR")
        return f"`{cs[0]}`" if len(cs) == 1 else "the replicate columns " + ", ".join(f"`{c}`" for c in cs)

    owner = []   # spec part that produced each line (parallel to out)

    def one(s):
        op = s["op"]
        if op in ("AND", "OR"):
            for p in s["parts"]:
                one(p)
                owner.extend([p] * (len(out) - len(owner)))
            return
        if op == "LEVEL":
            if s.get("term"):
                t = s["term"]
                if src == "cp":
                    out.append(f"'{cap(t['word'])}' on a plate: the {s['stat']} of `activity` over the compound's wells on that plate is {CMP_RULE[s['cmp']]} {tnum(s['T'])}.")
                else:
                    out.append(f"'{cap(t['word'])}' at a dose: the {s['stat']} of {gr_col()} over the condition's replicate values is {CMP_RULE[s['cmp']]} {tnum(s['T'])}.")
            elif src == "brca":
                out.append(f"A claim about the GR value of a (cell line, drug, dose) condition is judged on the {s['stat']} of {gr_col()} over all of that condition's replicate values.")
            elif src == "mc":
                out.append(f"A claim about the GR at a site, compound and concentration is judged on the {s['stat']} of `GR` over every replicate row of that condition at that site.")
            else:
                out.append(f"A claim about a compound's activity on a plate is judged on the {s['stat']} of `activity` over that compound's wells on that plate.")
        elif op == "CTRL_RATIO":
            if src == "cp":
                out.append(f"Activity relative to the negative control: the {s['stat']} of `activity` over the compound's wells on a plate divided by the "
                           f"{s['stat']} of `activity` over the negative-control wells (`role` = negative control) of the same plate and imaging run.")
            elif s["form"] == "netloss":
                cnt, t0 = G.measure_cols(sn, "count")[0], G.measure_cols(sn, "t0")[0]
                out.append(f"Net cell loss: compare the mean of `{cnt}` over the condition's rows with the mean of `{t0}` over the same rows. "
                           f"The population shrank (net loss) if the first is below the second, i.e. their ratio is below 1; 'no net loss' or 'does "
                           f"not fall below the starting / time-zero count' means the ratio is 1 or more; a claim about a fraction of the time-zero "
                           f"size uses that ratio.")
            else:
                cnt, ctl = G.measure_cols(sn, "count")[0], G.measure_cols(sn, "ctrl")[0]
                out.append(f"Effect relative to the vehicle control: the relative cell count is the mean of `{cnt}` over the condition's rows divided by "
                           f"the mean of `{ctl}` over the same rows. 'Cuts cell number by at least X%' means a relative cell count of at most 1 - X/100; "
                           f"'at most P% of the control count' means at most P/100. The negated forms are the complements: 'lowers cell number by "
                           f"less than X%' means a relative cell count above 1 - X/100 (including no reduction at all), and 'keeps / leaves more "
                           f"than P%' means above P/100.")
        elif op == "REPLICATE":
            unit = "wells" if src == "cp" else ("values" if sn == "brca_wide" else "rows")
            if src == "cp":
                scope = "the compound's wells on that plate"
            elif src == "mc":
                scope = "that site's replicate rows for the condition"
            else:
                scope = "the condition's replicate values"
            mc = "`activity`" if src == "cp" else gr_col()
            out.append(f"Replicate agreement: replicates agree when the range (largest minus smallest) of {mc} over {scope} is at most "
                       f"{g3(s['delta'])}. A replicate claim needs at least {s['min_n']} replicate {unit}; with fewer it cannot be settled.")
        elif op == "TREND":
            out.append(f"Dose-dependent decrease over a stated concentration range at a site: take the mean of `GR` at each concentration that site "
                       f"tested within the range (both ends included), in increasing order of concentration. The claim holds if no mean exceeds the "
                       f"mean at the previous (lower) concentration by more than {g3(s['eps'])}, and fails otherwise. Every concentration in the range "
                       f"needs at least {s['min_n']} replicate rows at that site; otherwise the claim cannot be settled.")
        elif op == "CONSISTENCY":
            if src == "mc":
                out.append(f"Reproducible across sites: first count the sites that tested the same compound at the same concentration. If fewer "
                           f"than {s['min_groups']} sites tested it, the claim cannot be settled, whatever those sites show. Otherwise compute the "
                           f"{s['stat']} of `GR` for the condition separately at each site that tested it; the claim holds if every such site's value "
                           f"satisfies the claimed bound and fails if any site's value does not.")
            else:
                out.append(f"Reproducible across plates: first count the physical plates with wells of the compound. If fewer than "
                           f"{s['min_groups']} physical plates have it, the claim cannot be settled, whatever those plates show. Otherwise compute the "
                           f"{s['stat']} of `activity` over the compound's wells separately for each physical plate; the claim holds if every plate's "
                           f"value satisfies the claimed bound and fails if any plate's value does not.")
        elif op == "AT_LEAST_K":
            if src == "mc":
                out.append(f"A per-site value is the {s['stat']} of `GR` over that site's replicate rows of the condition; a named site that did not "
                           f"test the condition is an unsettled part.")
            else:
                out.append(f"A per-plate value is the {s['stat']} of `activity` over the compound's wells on that physical plate; a named plate "
                           f"with no wells for the compound is an unsettled part.")
    one(spec)
    owner.extend([spec] * (len(out) - len(owner)))
    # lines of the same kind that differ between claim parts (e.g. two replicate tolerances, mean vs median) name the part they govern
    kind = lambda x: x.split(":")[0][:60] if ":" in x[:80] else x[:45]
    groups = {}
    for x, p in zip(out, owner):
        groups.setdefault(kind(x), set()).add(x)
    labels = {}
    if spec["op"] in ("AND", "OR"):
        for i, p in enumerate(spec["parts"]):
            labels[id(p)] = part_label(p, src)
        if len(set(labels.values())) < len(labels):
            labels = {id(p): ("first", "second", "third", "fourth")[i] + " part of the claim" for i, p in enumerate(spec["parts"])}
    seen, dedup = set(), []
    for x, p in zip(out, owner):
        if len(groups[kind(x)]) > 1 and id(p) in labels:
            x = f"For {labels[id(p)]}: " + x[0].lower() + x[1:] if not x.startswith("'") else f"For {labels[id(p)]}: " + x
        if x not in seen:
            seen.add(x); dedup.append(x)
    return dedup


def part_label(p, src):
    c = p.get("cond", {})
    who = c.get("agent") or c.get("pert") or ""
    where = (f" at {c['site']}" if "site" in c else f" on plate {c['plate']}" if "plate" in c else f" in {c['line']}" if "line" in c else "")
    return f"the part about {who}{where}"


GENERAL = [
    "The reference verdict is the verdict under these rules applied to this table, not a biological ground truth.",
    "'Below', 'under' and 'less than' T mean strictly less than T; 'at most' and 'no more than' T mean less than or equal to T; "
    "'above', 'over', 'exceeds' and 'greater than' mean strictly greater; 'at least' means greater than or equal.",
    "If the table has no measurement for a condition that a claim (or part of a claim) needs, that claim or part cannot be settled.",
]
UNITS = "Concentrations in a claim may use a different unit from the table (1 µM = 1000 nM); a claimed concentration refers to the tested concentration within 1%."
COMPOSE = ("Compound claims: 'A and B' is supported only if both parts are supported, refuted if either part is refuted, and unresolved otherwise. "
           "'A or B' is supported if either part is supported, refuted only if both parts are refuted, and unresolved otherwise.")
ATLEAST = ("'In at least k of the n named sites or plates' is supported if at least k parts are supported, refuted if more than n - k parts are "
           "refuted, and unresolved otherwise.")
CP_PLATES = ("A physical plate is identified by `plate_barcode`. Some plates were imaged more than once (`imaging_run`): only the `original` run "
             "counts; `repeat` and `binned` runs re-image the same wells and are not independent evidence, so they must not be used.")


def description(sn, split, src, spec, distractor):
    S = G.SCHEMAS[sn]
    lines = [S["description"], "", "Columns:"]
    for c in S["columns"]:
        u = f"; unit {c['unit']}" if c.get("unit") else ""
        lines.append(f"- `{c['name']}` ({c['kind']}{u}): {c['desc']}")
    lines.append("")
    lines.append(f"Inspection budget: {BUDGET} cost units and at most {MAX_ACTIONS - 1} actions; after the last action (or when the budget is spent) "
                 f"you get one free verdict turn.")
    lines.append("")
    lines.append("## Measurement rules (how this claim is judged)")
    rl = list(GENERAL)
    if src != "cp":
        rl.append(UNITS)
    if src == "cp":
        rl.append(CP_PLATES)
    rl.append(COMPOSE)
    if split == "test":
        rl.append(ATLEAST)
    rl += rule_lines(spec, split, src, sn, None)   # distractor rules dropped (audit: they could contradict the governing rule)
    lines += [f"- {x}" for x in rl]
    return "\n".join(lines)


# ------------------------------------------------------------------ threshold choice with margins
def pick_T(x, cmp, verdict, margin, rng, decimals=2):
    for _ in range(50):
        gap = margin * rng.uniform(1.3, 3.5)
        below = cmp in ("<", "<=")
        T = x + gap if (below == (verdict == "supported")) else x - gap
        T = round(T, decimals) if abs(T) < 10 else float(sig(T, 2))
        if abs(T - x) >= margin * 1.1 and CMP_OK(x, cmp, T) == (verdict == "supported"):
            return T
    raise G.Unresolvable("no threshold")


def CMP_OK(x, cmp, T):
    return G.CMP[cmp](x, T)


# ------------------------------------------------------------------ source adapters
class Src:
    def __init__(self, name, recs):
        self.name, self.recs = name, recs


def stat(vals, st):
    return G.stat_of(vals, st)


def make_level(rng, src, recs, cond, verdict, margin, measure, stat_choice=None, term=False, term_pool=None, cmp=None):
    st = stat_choice or rng.choice(["mean", "median"])
    cmp = cmp or rng.choice(["<", "<=", ">", ">="])
    if verdict == "unresolved":
        T = round(rng.uniform(0.1, 0.8), 2) if measure == "GR" else round(rng.uniform(1.0, 3.0), 2)
        spec = {"op": "LEVEL", "cond": cond, "measure": measure, "stat": st, "cmp": cmp, "T": T}
    else:
        v, _ = G.vals_cells(G.sel(recs, cond), measure)
        if not v:
            raise G.Unresolvable("no data")
        x = stat(v, st)
        T = pick_T(x, cmp, verdict, margin, rng)
        spec = {"op": "LEVEL", "cond": cond, "measure": measure, "stat": st, "cmp": cmp, "T": T}
    if term and term_pool:
        w, wcmp = rng.choice([t for t in term_pool if (t[1] in ("<", "<=")) == (cmp in ("<", "<="))] or term_pool)
        spec["cmp"] = wcmp if verdict == "unresolved" else spec["cmp"]
        if verdict != "unresolved":
            # re-pick T for the term's comparison
            v, _ = G.vals_cells(G.sel(recs, cond), measure)
            spec["cmp"] = wcmp
            spec["T"] = pick_T(stat(v, st), wcmp, verdict, margin, rng)
        lo_hi = TERM_RANGE[w]
        if lo_hi[0] <= spec["T"] <= lo_hi[1]:
            spec["term"] = {"word": w}
        elif verdict != "unresolved":
            spec["cmp"] = cmp
            spec["T"] = pick_T(stat(v, st), cmp, verdict, margin, rng)
        else:
            spec["T"] = round(rng.uniform(*lo_hi), 2)
            spec["term"] = {"word": w}
    return spec


TERM_RANGE = {"potent": (-0.5, 0.5), "growth-suppressive": (-0.5, 0.6), "inactive": (0.6, 1.2), "tolerated": (0.6, 1.2),
              "phenotypically active": (1.2, 9.0), "phenotypically silent": (0.5, 1.5)}
TERMS = {"brca": [("potent", "<"), ("inactive", ">")], "mc": [("growth-suppressive", "<"), ("tolerated", ">")],
         "cp": [("phenotypically active", ">"), ("phenotypically silent", "<=")]}


# ------------------------------------------------------------------ item assembly
def finish(case_id, split, src, sn, recs_table, spec, rng, ctx, distractor, tags):
    G.reset_reg()
    verdict, alts, _, m = G.evaluate(spec, recs_table, sn, ctx)
    used = {x for a in alts for x in a}
    fact_cells = {k: v for k, v in G.REG["fact_cells"].items() if k in used}
    fact_conds = {k: v for k, v in G.REG["fact_conds"].items() if k in used}
    fact_ngroups = {k: v for k, v in G.REG["fact_ngroups"].items() if k in used}
    fact_witness = {k: v for k, v in G.REG["fact_witness"].items() if k in used}
    terms = []
    claim = cap(clause(spec, split, src, rng, terms)) + "."
    desc = description(sn, split, src, spec, distractor)
    rows, cells = G.render(sn, recs_table)
    plan = G.oracle_actions(spec, sn)
    public = {"case_id": case_id, "split": split, "schema": sn, "claim": claim, "description": desc, "budget": BUDGET, "max_actions": MAX_ACTIONS}
    public["prompt"] = first_prompt(claim, desc)
    ops = G.ops_in(spec)
    hidden = {"case_id": case_id, "verdict": verdict, "decisive": alts, "fact_cells": fact_cells, "fact_conds": fact_conds, "fact_ngroups": fact_ngroups, "fact_witness": fact_witness, "spec": spec, "distractor_rule": distractor, "margin_ratio": round(m, 3),
              "oracle_actions": plan, "ops": ops, "heldout_op": any(o in G.HELDOUT_OPS for o in ops), "source": src, "schema": sn,
              "n_rows": len(rows), "ctx": ctx, **tags}
    table = {"case_id": case_id, "schema": G.SCHEMAS[sn], "rows": rows, "cells": [[i, c, v] for (i, c), v in cells.items()],
             "rids": [r["rid"] for r in recs_table]}
    return public, hidden, table


# ---------------- BRCA (train)
def brca_table(rng, brca_by, lines_all, agents_all, focus_lines, focus_agents, wide):
    L = set(focus_lines) | set(rng.sample(lines_all, rng.randint(2, 4)))
    A = set(focus_agents) | set(rng.sample(agents_all, rng.randint(2, 4)))
    recs = [r for (l, a), rs in brca_by.items() if l in L and a in A for r in rs]
    if wide:
        recs = [r for r in recs if r["rep"] <= 4]
    return recs


def brca_atom(rng, op, verdict, brca_by, pairs, wide, cond=None, form=None):
    """-> (spec, focus line, focus agent) on full BRCA data for the chosen pair (table built afterwards)."""
    for _ in range(200):
        line, agent = rng.choice(pairs) if cond is None else (cond["line"], cond["agent"])
        rs = brca_by[(line, agent)]
        doses = sorted({r["dose"] for r in rs})
        if any(near_miss(d, doses) for d in doses):
            if cond is not None:
                raise G.Unresolvable("near-miss doses in pair")
            continue
        try:
            if op == "LEVEL":
                if verdict == "unresolved":
                    untested = [d for d in CLEAR_UNTESTED if logdist(d, doses) >= 0.15]
                    d = rng.choice(untested)
                    c = {"line": line, "agent": agent, "dose": d}
                    return make_level(rng, "brca", rs, c, verdict, 0.05, "GR", term=rng.random() < 0.3, term_pool=TERMS["brca"]), line, agent
                d = rng.choice(doses)
                c = {"line": line, "agent": agent, "dose": d}
                return make_level(rng, "brca", rs, c, verdict, 0.05, "GR", term=rng.random() < 0.3, term_pool=TERMS["brca"]), line, agent
            if op == "REPLICATE":
                byd = {d: [r for r in rs if r["dose"] == d] for d in doses}
                min_n = rng.choice([2, 3]) if verdict != "unresolved" else 3
                if verdict == "unresolved":
                    cand = [d for d in doses if 1 <= len(byd[d]) < min_n]
                    if not cand:
                        continue
                    d = rng.choice(cand)
                    return {"op": "REPLICATE", "cond": {"line": line, "agent": agent, "dose": d}, "measure": "GR",
                            "delta": rng.choice([0.05, 0.1, 0.15, 0.2]), "min_n": min_n}, line, agent
                cand = [d for d in doses if min_n <= len(byd[d]) <= 4]
                d = rng.choice(cand)
                v = [r["GR"] for r in byd[d] if r["GR"] is not None]
                rg = max(v) - min(v)
                mg = 0.03
                if verdict == "supported":
                    delta = round(rg + rng.uniform(1.3, 3) * mg, 2)
                else:
                    delta = round(rg - rng.uniform(1.3, 3) * mg, 2)
                    if delta < 0.02:
                        continue
                return {"op": "REPLICATE", "cond": {"line": line, "agent": agent, "dose": d}, "measure": "GR", "delta": delta, "min_n": min_n}, line, agent
            if op == "CTRL_RATIO":
                form = form or rng.choice(["vehicle", "netloss"])
                if verdict == "unresolved":
                    untested = [d for d in CLEAR_UNTESTED if logdist(d, doses) >= 0.15]
                    d = rng.choice(untested)
                    c = {"line": line, "agent": agent, "dose": d}
                    if form == "netloss":
                        return {"op": "CTRL_RATIO", "cond": c, "measure": "count", "control": {"kind": "column", "measure": "t0"}, "stat": "mean",
                                "form": "netloss", "cmp": "<", "T": 1.0}, line, agent
                    return {"op": "CTRL_RATIO", "cond": c, "measure": "count", "control": {"kind": "column", "measure": "ctrl"}, "stat": "mean",
                            "form": "ratio", "cmp": "<=", "T": rng.choice([0.5, 0.6, 0.7, 0.8])}, line, agent
                d = rng.choice(doses)
                c = {"line": line, "agent": agent, "dose": d}
                sub = [r for r in rs if r["dose"] == d]
                cnt = statistics.fmean([r["count"] for r in sub]);
                if form == "netloss":
                    t0 = statistics.fmean([r["t0"] for r in sub]); r_ = cnt / t0
                    cmp = rng.choice(["<", ">="])
                    T = 1.0
                    ok = G.CMP[cmp](r_, T)
                    if ok != (verdict == "supported") or abs(r_ - 1) < 0.08:
                        continue
                    return {"op": "CTRL_RATIO", "cond": c, "measure": "count", "control": {"kind": "column", "measure": "t0"}, "stat": "mean",
                            "form": "netloss", "cmp": cmp, "T": T}, line, agent
                ctl = statistics.fmean([r["ctrl"] for r in sub]); r_ = cnt / ctl
                cmp = rng.choice(["<=", ">"])
                cands = [t for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9) if abs(r_ - t) >= 0.06 and G.CMP[cmp](r_, t) == (verdict == "supported")]
                if not cands:
                    continue
                return {"op": "CTRL_RATIO", "cond": c, "measure": "count", "control": {"kind": "column", "measure": "ctrl"}, "stat": "mean",
                        "form": "ratio", "cmp": cmp, "T": rng.choice(cands)}, line, agent
        except (G.Unresolvable, IndexError, ValueError):
            continue
    raise G.Unresolvable(f"brca {op} {verdict}")


def build_train(n_target=200):
    rng = random.Random(SEEDS["train"])
    brca = load("brca")
    by = {}
    for r in brca:
        by.setdefault((r["line"], r["agent"]), []).append(r)
    pairs = sorted(k for k, v in by.items() if len({r["dose"] for r in v}) >= 5)
    lines_all = sorted({k[0] for k in pairs}); agents_all = sorted({k[1] for k in pairs})
    ctx = {"extra": {}, "margin_abs": {"GR": 0.05}, "ratio_margin": 0.05}
    plan = []
    for op in ("LEVEL", "CTRL_RATIO", "REPLICATE", "AND", "OR"):
        for v in ("supported", "refuted", "unresolved"):
            plan += [(op, v)] * (14 if op in ("AND", "OR") else 13)
    rng.shuffle(plan)
    pubs, hids, tabs = [], [], []
    i = 0
    for op, v in plan:
        if len(pubs) >= n_target:
            break
        for attempt in range(30):
            try:
                wide = rng.random() < 0.35
                sn = "brca_wide" if wide else "brca_long"
                if op in ("AND", "OR"):
                    pv = {("AND", "supported"): ["supported", "supported"], ("AND", "refuted"): [rng.choice(["supported", "refuted"]), "refuted"],
                          ("AND", "unresolved"): ["supported", "unresolved"], ("OR", "supported"): [rng.choice(["refuted", "unresolved"]), "supported"],
                          ("OR", "refuted"): ["refuted", "refuted"], ("OR", "unresolved"): ["refuted", "unresolved"]}[(op, v)]
                    rng.shuffle(pv)
                    kinds = ["LEVEL", "REPLICATE"] if wide else ["LEVEL", "REPLICATE", "CTRL_RATIO"]
                    k1, k2 = rng.choice(kinds), rng.choice(kinds)
                    s1, l1, a1 = brca_atom(rng, k1, pv[0], by, pairs, wide)
                    same = rng.random() < 0.5
                    s2, l2, a2 = brca_atom(rng, k2, pv[1], by, pairs, wide, cond=s1["cond"] if same else None)
                    spec = {"op": op, "parts": [s1, s2]}
                    fl, fa = [l1, l2], [a1, a2]
                else:
                    if wide and op == "CTRL_RATIO":
                        wide, sn = False, "brca_long"
                    spec, l1, a1 = brca_atom(rng, op, v, by, pairs, wide)
                    fl, fa = [l1], [a1]
                recs = brca_table(rng, by, lines_all, agents_all, fl, fa, wide)
                verdict, alts, _, m = G.evaluate(spec, recs, sn, ctx)
                if verdict != v or m < 1.0 or len(G.oracle_actions(spec, sn)) > BUDGET - 1:
                    continue
                dop = rng.choice([o for o in ("LEVEL", "CTRL_RATIO", "REPLICATE") if o not in G.ops_in(spec) and not (wide and o == "CTRL_RATIO")])
                dist, _, _ = brca_atom(rng, dop, "supported", by, pairs, wide)
                cid = f"v2tr_{i:03d}"
                p, h, t = finish(cid, "train", "brca", sn, recs, spec, rng, ctx, dist, {"axis": "train", "target": v})
                pubs.append(p); hids.append(h); tabs.append(t); i += 1
                break
            except (G.Unresolvable, IndexError, ValueError):
                continue
    return pubs, hids, tabs


# ---------------- multi-center growth (test)
def build_mc(rng, n_by_spec, start):
    mc = load("mc")
    ctx = {"extra": {}, "margin_abs": {"GR": 0.05}, "ratio_margin": 0.05}
    sites = ["Center 2", "Center 3", "Center 4", "Center 5"]
    agents = sorted({r["agent"] for r in mc})
    doses_at = {}
    for r in mc:
        doses_at.setdefault((r["site"], r["agent"]), set()).add(r["dose"])
    out = []
    i = start

    def ambiguous(a, d):
        return any(near_miss(d, doses_at[(t, a)]) for t in sites)

    def cond_any(rng, site=None, need_reps=1):
        for _ in range(100):
            s = site or rng.choice(sites); a = rng.choice(agents)
            d = rng.choice(sorted(doses_at[(s, a)]))
            if ambiguous(a, d):
                continue
            n = len(G.sel(mc, {"site": s, "agent": a, "dose": d}))
            if n >= need_reps:
                return {"site": s, "agent": a, "dose": d}
        raise G.Unresolvable("cond")

    def untested(rng):
        for _ in range(100):
            s = rng.choice(sites); a = rng.choice(agents)
            others = sorted(set().union(*[doses_at[(t, a)] for t in sites if t != s]) - doses_at[(s, a)])
            others = [d for d in others if logdist(d, doses_at[(s, a)]) >= 0.15 and not ambiguous(a, d)]
            if others:
                return {"site": s, "agent": a, "dose": rng.choice(others)}
        raise G.Unresolvable("untested")

    def atom(op, v, rng):
        if op == "LEVEL":
            c = untested(rng) if v == "unresolved" else cond_any(rng)
            return make_level(rng, "mc", mc, c, v, 0.05, "GR", term=rng.random() < 0.35, term_pool=TERMS["mc"])
        if op == "CTRL_RATIO":
            if v == "unresolved":
                c = untested(rng)
                return {"op": "CTRL_RATIO", "cond": c, "measure": "count", "control": {"kind": "column", "measure": "ctrl"}, "stat": "mean",
                        "form": "ratio", "cmp": "<=", "T": rng.choice([0.5, 0.6, 0.7])}
            for _ in range(200):
                c = cond_any(rng)
                sub = G.sel(mc, c)
                if rng.random() < 0.5:
                    r_ = statistics.fmean([r["count"] for r in sub]) / statistics.fmean([r["t0"] for r in sub])
                    cmp = rng.choice(["<", ">="])
                    if abs(r_ - 1) >= 0.08 and G.CMP[cmp](r_, 1.0) == (v == "supported"):
                        return {"op": "CTRL_RATIO", "cond": c, "measure": "count", "control": {"kind": "column", "measure": "t0"}, "stat": "mean",
                                "form": "netloss", "cmp": cmp, "T": 1.0}
                else:
                    r_ = statistics.fmean([r["count"] for r in sub]) / statistics.fmean([r["ctrl"] for r in sub])
                    cmp = rng.choice(["<=", ">"])
                    cands = [t for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9) if abs(r_ - t) >= 0.06 and G.CMP[cmp](r_, t) == (v == "supported")]
                    if cands:
                        return {"op": "CTRL_RATIO", "cond": c, "measure": "count", "control": {"kind": "column", "measure": "ctrl"}, "stat": "mean",
                                "form": "ratio", "cmp": cmp, "T": rng.choice(cands)}
            raise G.Unresolvable("mc ratio")
        if op == "REPLICATE":
            if v == "unresolved":
                c = cond_any(rng, site="Center 2")
                return {"op": "REPLICATE", "cond": c, "measure": "GR", "delta": rng.choice([0.05, 0.1, 0.15]), "min_n": 2}
            for _ in range(200):
                c = cond_any(rng, site=rng.choice(sites[1:]), need_reps=2)
                vv = [r["GR"] for r in G.sel(mc, c)]
                rg = max(vv) - min(vv)
                delta = round(rg + rng.uniform(1.3, 3) * 0.03, 2) if v == "supported" else round(rg - rng.uniform(1.3, 3) * 0.03, 2)
                if delta >= 0.02:
                    return {"op": "REPLICATE", "cond": c, "measure": "GR", "delta": delta, "min_n": 2}
            raise G.Unresolvable("mc rep")
        if op == "TREND":
            for _ in range(300):
                s = "Center 2" if v == "unresolved" else rng.choice(sites[1:])
                a = rng.choice(agents)
                ds = sorted(doses_at[(s, a)])
                k = rng.randint(3, 5)
                j = rng.randint(0, len(ds) - k)
                lo, hi = ds[j], ds[j + k - 1]
                spec = {"op": "TREND", "cond": {"site": s, "agent": a}, "measure": "GR", "lo": lo, "hi": hi, "eps": 0.05, "min_n": 2}
                gs = G.dose_groups(G.sel(mc, spec["cond"]), "GR", lo, hi)
                if v == "unresolved":
                    return spec
                means = [statistics.fmean(x) for _, x, _ in gs]
                ups = [means[q + 1] - means[q] for q in range(len(means) - 1)]
                for eps in rng.sample([0.02, 0.05, 0.08, 0.1, 0.15], 5):
                    if min(abs(u - eps) for u in ups) < 0.03:
                        continue
                    if (max(ups) <= eps) == (v == "supported"):
                        spec["eps"] = eps
                        return spec
            raise G.Unresolvable("trend")
        if op in ("CONSISTENCY", "AT_LEAST_K"):
            for _ in range(300):
                a = rng.choice(agents)
                if v == "unresolved" and op == "CONSISTENCY":
                    only = [d for d in doses_at[("Center 5", a)] if all(logdist(d, doses_at[(t, a)]) >= 0.15 for t in sites[:3]) and not ambiguous(a, d)]
                    if not only:
                        continue
                    d = rng.choice(only)
                    st, cmp = rng.choice(["mean", "median"]), rng.choice(["<", ">"])
                    return {"op": "CONSISTENCY", "cond": {"agent": a, "dose": d}, "by": "site", "measure": "GR", "stat": st, "cmp": cmp,
                            "T": round(rng.uniform(0.2, 0.8), 2), "min_groups": 2}
                common = sorted(d for d in set.intersection(*[doses_at[(t, a)] for t in sites[:3]]) if not ambiguous(a, d))
                if not common:
                    continue
                d = rng.choice(common)
                st, cmp = rng.choice(["mean", "median"]), rng.choice(["<", "<=", ">", ">="])
                gs = G.group_vals(mc, {"cond": {"agent": a, "dose": d}, "by": "site", "measure": "GR"})
                xs = sorted(stat(x, st) for _, x, _ in gs)
                if op == "CONSISTENCY":
                    below = cmp in ("<", "<=")
                    if v == "supported":
                        T = (xs[-1] if below else xs[0]) + (1 if below else -1) * rng.uniform(1.3, 3) * 0.05
                    else:
                        lo_, hi_ = xs[0], xs[-1]
                        if hi_ - lo_ < 0.12:
                            continue
                        T = rng.uniform(lo_ + 0.055, hi_ - 0.055)
                    T = round(T, 2)
                    spec = {"op": "CONSISTENCY", "cond": {"agent": a, "dose": d}, "by": "site", "measure": "GR", "stat": st, "cmp": cmp, "T": T,
                            "min_groups": 2}
                else:
                    groups = sites if rng.random() < 0.6 else sites[:3]
                    k = rng.choice([2, 3]) if len(groups) == 4 else 2
                    T = round(rng.uniform(xs[0] - 0.1, xs[-1] + 0.1), 2)
                    spec = {"op": "AT_LEAST_K", "cond": {"agent": a, "dose": d}, "by": "site", "groups": groups, "k": k, "measure": "GR",
                            "stat": st, "cmp": cmp, "T": T}
                vv, _, _, m = G.evaluate(spec, mc, "mc_long", ctx)
                if vv == v and m >= 1.0:
                    return spec
            raise G.Unresolvable(op)
        raise KeyError(op)

    for op, v, n in n_by_spec:
        made = 0
        tries = 0
        while made < n and tries < 400:
            tries += 1
            try:
                if op in ("AND", "OR"):
                    pv = {("AND", "refuted"): ["supported", "refuted"], ("AND", "unresolved"): ["supported", "unresolved"],
                          ("AND", "supported"): ["supported", "supported"], ("OR", "supported"): ["refuted", "supported"],
                          ("OR", "refuted"): ["refuted", "refuted"], ("OR", "unresolved"): ["refuted", "unresolved"]}[(op, v)]
                    rng.shuffle(pv)
                    spec = {"op": op, "parts": [atom(rng.choice(["LEVEL", "CTRL_RATIO", "REPLICATE"]), pv[0], rng),
                                                atom(rng.choice(["LEVEL", "CTRL_RATIO", "REPLICATE"]), pv[1], rng)]}
                else:
                    spec = atom(op, v, rng)
                verdict, alts, _, m = G.evaluate(spec, mc, "mc_long", ctx)
                if verdict != v or m < 1.0:
                    continue
                dop = rng.choice([o for o in ("LEVEL", "CTRL_RATIO", "REPLICATE", "TREND", "CONSISTENCY") if o not in G.ops_in(spec)])
                dist = atom(dop, "supported", rng)
                p, h, t = finish(f"v2te_{i:03d}", "test", "mc", "mc_long", mc, spec, rng, ctx, dist, {"axis": "heldout_op" if any(o in G.HELDOUT_OPS for o in G.ops_in(spec)) else "seen_op", "target": v})
                out.append((p, h, t)); i += 1; made += 1
            except (G.Unresolvable, IndexError, ValueError):
                continue
        if made < n:
            print("SHORTFALL mc", op, v, made, n, file=sys.stderr)
    return out, i


# ---------------- Cell Painting (test)
def build_cp(rng, n_by_spec, start):
    cp = load("cp")
    run_name = {("BR00112197", "Standard"): "original", ("BR00112197", "Repeat"): "repeat", ("BR00112197", "Binned"): "binned"}
    for r in cp:
        r["imaging"] = run_name.get((r["plate"], r["imaging"]), "original")
    acqs = sorted({(r["plate"], r["imaging"]) for r in cp})
    plates = sorted({p for p, _ in acqs})
    perts = sorted({r["pert"] for r in cp if r["role"] == "treatment"})
    ctx = {"extra": {"imaging": "original"}, "margin_abs": {"activity": 0.1}, "ratio_margin": 0.08}
    out, i = [], start

    def table(rng, must_plates, reimg_only=False):
        if reimg_only:
            keep = {("BR00112197", x) for x in ("original", "repeat", "binned")}
        else:
            extra = rng.sample(plates, rng.randint(2, 4))
            ps = set(must_plates) | set(extra)
            keep = {(p, "original") for p in ps}
            if "BR00112197" in ps or rng.random() < 0.5:
                keep |= {("BR00112197", "original"), ("BR00112197", rng.choice(["repeat", "binned"]))}
        return [r for r in cp if (r["plate"], r["imaging"]) in keep]

    def atom(op, v, rng, plate=None, pert=None):
        plate = plate or rng.choice(plates); pert = pert or rng.choice(perts)
        c = {"pert": pert, "plate": plate, "imaging": "original"}
        if op == "LEVEL":
            return make_level(rng, "cp", cp, c, v, 0.1, "activity", term=rng.random() < 0.4, term_pool=TERMS["cp"])
        if op == "CTRL_RATIO":
            st = rng.choice(["mean", "median"])
            ctl = {"kind": "rows", "cond": {"role": "negative control", "plate": plate, "imaging": "original"}, "measure": "activity"}
            if v == "unresolved":
                return {"op": "CTRL_RATIO", "cond": c, "measure": "activity", "control": ctl, "stat": st, "form": "ratio", "cmp": ">=",
                        "T": rng.choice([1.5, 2.0, 3.0])}
            a = stat(G.vals_cells(G.sel(cp, c), "activity")[0], st); b = stat(G.vals_cells(G.sel(cp, ctl["cond"]), "activity")[0], st)
            r_ = a / b
            cmp = rng.choice([">=", "<"])
            cands = [t for t in (1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0) if abs(r_ - t) >= max(0.12, 0.08 * t) and G.CMP[cmp](r_, t) == (v == "supported")]
            if not cands:
                raise G.Unresolvable("cp ratio")
            return {"op": "CTRL_RATIO", "cond": c, "measure": "activity", "control": ctl, "stat": st, "form": "ratio", "cmp": cmp, "T": rng.choice(cands)}
        if op == "REPLICATE":
            vv = G.vals_cells(G.sel(cp, c), "activity")[0]
            rg = max(vv) - min(vv)
            delta = sig(rg + rng.uniform(1.3, 3) * 0.06, 2) if v == "supported" else sig(rg - rng.uniform(1.3, 3) * 0.06, 2)
            if delta <= 0.05:
                raise G.Unresolvable("cp rep")
            return {"op": "REPLICATE", "cond": c, "measure": "activity", "delta": delta, "min_n": 3}
        raise KeyError(op)

    for op, v, n in n_by_spec:
        made = tries = 0
        while made < n and tries < 500:
            tries += 1
            try:
                if op in ("CONSISTENCY", "AT_LEAST_K"):
                    pert = rng.choice(perts)
                    st = rng.choice(["mean", "median"]); cmp = rng.choice([">", ">=", "<", "<="])
                    if op == "CONSISTENCY" and v == "unresolved":
                        recs = table(rng, [], reimg_only=True)
                        x = stat(G.vals_cells(G.sel(recs, {"pert": pert, "plate": "BR00112197", "imaging": "original"}), "activity")[0], st)
                        T = round(x + (-1 if cmp in (">", ">=") else 1) * rng.uniform(0.2, 0.5), 2)  # looks supported if re-imagings are counted
                        spec = {"op": "CONSISTENCY", "cond": {"pert": pert, "imaging": "original"}, "by": "plate", "measure": "activity", "stat": st,
                                "cmp": cmp, "T": T, "min_groups": 2}
                    else:
                        recs = table(rng, rng.sample(plates, 3))
                        gs = G.group_vals(recs, {"cond": {"pert": pert, "imaging": "original"}, "by": "plate", "measure": "activity"})
                        xs = sorted(stat(x, st) for _, x, _ in gs)
                        if op == "CONSISTENCY":
                            below = cmp in ("<", "<=")
                            if v == "supported":
                                T = (xs[-1] if below else xs[0]) + (1 if below else -1) * rng.uniform(1.3, 3) * 0.1
                            else:
                                if xs[-1] - xs[0] < 0.25:
                                    continue
                                T = rng.uniform(xs[0] + 0.11, xs[-1] - 0.11)
                            spec = {"op": "CONSISTENCY", "cond": {"pert": pert, "imaging": "original"}, "by": "plate", "measure": "activity",
                                    "stat": st, "cmp": cmp, "T": round(T, 2), "min_groups": 2}
                        else:
                            pl = sorted({p for p, _ in {(r["plate"], r["imaging"]) for r in recs}})
                            groups = rng.sample(pl, min(len(pl), rng.choice([3, 4])))
                            if v == "unresolved":
                                missing = [p for p in plates if p not in pl]
                                groups = sorted(groups[:-1] + [rng.choice(missing)])
                            groups = sorted(groups)
                            k = rng.choice(range(2, len(groups)))
                            T = round(rng.uniform(xs[0] - 0.2, xs[-1] + 0.2), 2)
                            spec = {"op": "AT_LEAST_K", "cond": {"pert": pert, "imaging": "original"}, "by": "plate", "groups": groups, "k": k,
                                    "measure": "activity", "stat": st, "cmp": cmp, "T": T}
                elif op in ("AND", "OR"):
                    pv = {("AND", "unresolved"): ["supported", "unresolved"], ("OR", "supported"): ["refuted", "supported"],
                          ("AND", "refuted"): ["supported", "refuted"], ("OR", "refuted"): ["refuted", "refuted"]}[(op, v)]
                    rng.shuffle(pv)
                    plate = rng.choice(plates)
                    pert = rng.choice(perts)
                    parts = []
                    for pvv in pv:
                        if pvv == "unresolved":
                            parts.append({"__unres_plate__": True})
                        else:
                            parts.append(atom(rng.choice(["LEVEL", "CTRL_RATIO", "REPLICATE"]), pvv, rng, plate=plate, pert=pert))
                    recs = table(rng, [plate])
                    pl_in = {r["plate"] for r in recs}
                    missing = [p for p in plates if p not in pl_in]
                    for j, pp in enumerate(parts):
                        if "__unres_plate__" in pp:
                            mp = rng.choice(missing)
                            parts[j] = make_level(rng, "cp", cp, {"pert": pert, "plate": mp, "imaging": "original"}, "unresolved", 0.1, "activity")
                    spec = {"op": op, "parts": parts}
                else:
                    plate = rng.choice(plates)
                    if v == "unresolved":
                        recs = table(rng, [])
                        pl_in = {r["plate"] for r in recs}
                        missing = [p for p in plates if p not in pl_in]
                        if not missing:
                            continue
                        plate = rng.choice(missing)
                        if op == "LEVEL":
                            spec = make_level(rng, "cp", cp, {"pert": rng.choice(perts), "plate": plate, "imaging": "original"}, "unresolved", 0.1, "activity")
                        elif op == "CTRL_RATIO":
                            spec = atom("CTRL_RATIO", "unresolved", rng, plate=plate)
                        else:
                            spec = {"op": "REPLICATE", "cond": {"pert": rng.choice(perts), "plate": plate, "imaging": "original"}, "measure": "activity",
                                    "delta": 0.5, "min_n": 3}
                    else:
                        spec = atom(op, v, rng, plate=plate)
                        recs = table(rng, [plate])
                verdict, alts, _, m = G.evaluate(spec, recs, "cp_long", ctx)
                if verdict != v or m < 1.0:
                    continue
                dop = rng.choice([o for o in ("LEVEL", "CTRL_RATIO", "REPLICATE", "CONSISTENCY") if o not in G.ops_in(spec)])
                if dop == "CONSISTENCY":
                    dist = {"op": "CONSISTENCY", "cond": {"pert": "x", "imaging": "original"}, "by": "plate", "measure": "activity", "stat": "median",
                            "cmp": ">", "T": 1.5, "min_groups": rng.choice([2, 3])}
                else:
                    dist = atom(dop, "supported", rng)
                p, h, t = finish(f"v2te_{i:03d}", "test", "cp", "cp_long", recs, spec, rng, ctx, dist,
                                 {"axis": "heldout_op" if any(o in G.HELDOUT_OPS for o in G.ops_in(spec)) else "seen_op", "target": v})
                out.append((p, h, t)); i += 1; made += 1
            except (G.Unresolvable, IndexError, ValueError, ZeroDivisionError):
                continue
        if made < n:
            print("SHORTFALL cp", op, v, made, n, file=sys.stderr)
    return out, i


MC_PLAN = [("LEVEL", "supported", 1), ("LEVEL", "refuted", 1), ("LEVEL", "unresolved", 1),
           ("CTRL_RATIO", "supported", 1), ("CTRL_RATIO", "refuted", 1), ("CTRL_RATIO", "unresolved", 1),
           ("REPLICATE", "supported", 1), ("REPLICATE", "unresolved", 1),
           ("AND", "refuted", 1), ("OR", "supported", 1),
           ("TREND", "supported", 2), ("TREND", "refuted", 2), ("TREND", "unresolved", 1),
           ("CONSISTENCY", "supported", 2), ("CONSISTENCY", "refuted", 2), ("CONSISTENCY", "unresolved", 1),
           ("AT_LEAST_K", "supported", 1), ("AT_LEAST_K", "refuted", 2), ("AT_LEAST_K", "unresolved", 1)]
CP_PLAN = [("LEVEL", "supported", 1), ("LEVEL", "refuted", 1),
           ("CTRL_RATIO", "supported", 1), ("CTRL_RATIO", "refuted", 1), ("CTRL_RATIO", "unresolved", 1),
           ("REPLICATE", "supported", 1), ("REPLICATE", "refuted", 1),
           ("AND", "unresolved", 1),
           ("CONSISTENCY", "supported", 1), ("CONSISTENCY", "refuted", 1), ("CONSISTENCY", "unresolved", 2),
           ("AT_LEAST_K", "supported", 2), ("AT_LEAST_K", "refuted", 1), ("AT_LEAST_K", "unresolved", 1)]


def build_test():
    rng = random.Random(SEEDS["test"])
    mc_items, i = build_mc(rng, MC_PLAN, 0)
    cp_items, i = build_cp(rng, CP_PLAN, i)
    items = mc_items + cp_items
    return [x[0] for x in items], [x[1] for x in items], [x[2] for x in items]


def write(split, pubs, hids, tabs):
    PILOT.mkdir(parents=True, exist_ok=True)
    (PILOT / "tables").mkdir(exist_ok=True)
    for name, rows in (("public", pubs), ("hidden", hids)):
        with open(PILOT / f"{split}_{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    for t in tabs:
        (PILOT / "tables" / f"{t['case_id']}.json").write_text(json.dumps(t, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    which = sys.argv[1:] or ["train", "test"]
    rep = {}
    if "train" in which:
        p, h, t = build_train()
        write("train", p, h, t)
        rep["train"] = {"n": len(p)}
    if "test" in which:
        p, h, t = build_test()
        write("test", p, h, t)
        rep["test"] = {"n": len(p)}
    from collections import Counter
    for split in which:
        hs = [json.loads(l) for l in open(PILOT / f"{split}_hidden.jsonl")]
        rep[split].update(verdicts=Counter(h["verdict"] for h in hs), ops=Counter("+".join(h["ops"]) for h in hs),
                          axis=Counter(h["axis"] for h in hs), source=Counter(h["source"] for h in hs))
    print(json.dumps(rep, indent=1, default=str))
