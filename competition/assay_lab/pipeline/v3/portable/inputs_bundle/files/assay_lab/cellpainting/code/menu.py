"""SPEC v0.2 port for the Cell Painting family (Stage-0 Amendment 1; was v0.1): the public menu (names, kinds, args, costs), the shared
family preamble (dataset description), the case description (which carries the published measurement rules), action validation (SPEC JSON ->
canonical engine action), canonical evidence refs, and deterministic plain-text observations. Everything SPEC-specific lives in this one file
so the port is easy to adjust.

v0.2 changes: inspection budget B = 3 cost units and at most 3 non-verdict actions, then ONE FREE VERDICT TURN (v4's 3 actions + verdict);
MAX_ACTIONS = 4 = assistant turns including that verdict turn (the SPEC signature default). The measurement rules moved from the preamble into
the case description, unchanged in wording; by default the description carries the rules of ALL claim types (identical for every case, so it
does not reveal the claim type); description(claim_type=...) is the single switch for the alternative per-claim-type reading.

SPEC actions accepted (one JSON object per assistant turn):
  {"action": "inspect",  "target": "acquisitions" | "layout"}
  {"action": "analysis", "name": <analysis name>, "args": {...}}
  {"action": "control",  "name": "position" | "position_all_pairs" | "dmso", "args": {...}}
  {"action": "verdict",  "verdict": "supported|refuted|unresolved", "evidence": [{"ref": .., "field": .., "value": ..}], "note": ".."}
"""
from __future__ import annotations
import json

BUDGET = 3        # inspection budget B: cost units per case, identical for every system
MAX_ACTIONS = 4   # assistant turns INCLUDING the free verdict turn -> at most MAX_ACTIONS - 1 = 3 non-verdict actions (invalid ones count)
VERDICTS = ("supported", "refuted", "unresolved")

# name -> (kind, engine action, fixed engine params, public args {name: description}, cost, description)
MENU = {
    "acquisitions": ("inspect", "inspect_acquisitions", {}, {}, 1,
                     "List the supplied acquisitions (imaging runs): Acquisition_ID, Batch (imaging batch), Assay_Plate_Barcode (identifies the "
                     "physical plate), Cell_type, Seeding_density, Perturbation_type, number of wells; plus n_acquisitions and n_distinct_physical_plates."),
    "layout": ("inspect", "inspect_layout", {}, {}, 1,
               "Where perturbations sit: n_perturbations; treatment and DMSO wells per acquisition; min/median/max well positions a perturbation occupies "
               "within one acquisition; min/median/max number of acquisitions a perturbation appears in; min/median/max distinct well positions a "
               "perturbation occupies across all acquisitions; min/max DMSO wells per acquisition."),
    "retrieval": ("analysis", "retrieval", {"exclude_same_position": False}, {"acquisition_a": "Acquisition_ID", "acquisition_b": "Acquisition_ID (may equal acquisition_a)"}, 1,
                  "Top-1 same-perturbation retrieval: for each treatment well of one acquisition, is the most cosine-similar treatment well of the other "
                  "acquisition treated with the same perturbation? Both directions; exact ties count as misses. If acquisition_a equals acquisition_b, each "
                  "well is matched against the OTHER wells of that acquisition. value = hits / n_queries; n_eligible_queries = queries that had at least "
                  "one same-perturbation candidate."),
    "position": ("control", "retrieval", {"exclude_same_position": True}, {"acquisition_a": "Acquisition_ID", "acquisition_b": "Acquisition_ID (may equal acquisition_a)"}, 1,
                 "Position control for retrieval: the same top-1 retrieval, but candidate wells at the query's own well position are removed. "
                 "value = hits / n_queries; n_eligible_queries = queries that still had at least one same-perturbation candidate."),
    "retrieval_all_pairs": ("analysis", "retrieval_all_pairs", {"exclude_same_position": False}, {}, 2,
                            "The retrieval analysis averaged over every pair of different supplied acquisitions."),
    "position_all_pairs": ("control", "retrieval_all_pairs", {"exclude_same_position": True}, {}, 2,
                           "The position-controlled retrieval averaged over every pair of different supplied acquisitions."),
    "same_position_match_rate": ("analysis", "same_position_match_rate", {}, {"acquisition_a": "Acquisition_ID", "acquisition_b": "Acquisition_ID (different)"}, 1,
                                 "Fraction of treatment wells whose most cosine-similar treatment well in the other acquisition sits at the same well position "
                                 "(whatever its perturbation); both directions."),
    "replicate_similarity": ("analysis", "replicate_similarity", {}, {"acquisition_a": "Acquisition_ID", "acquisition_b": "Acquisition_ID (may equal acquisition_a)"}, 1,
                             "Median cosine similarity between wells of the same perturbation minus that between wells of different perturbations."),
    "activity_fraction": ("analysis", "activity_fraction", {"reference": "dmso_median"}, {"acquisition": "all | Acquisition_ID (default all)"}, 1,
                          "Per-well activity = mean absolute normalised feature value. Fraction of treatment wells whose activity exceeds the MEDIAN DMSO-well "
                          "activity of their acquisition (one acquisition, or pooled over all); also DMSO-well counts."),
    "dmso": ("control", "activity_fraction", {"reference": "dmso_p95"}, {"acquisition": "all | Acquisition_ID (default all)"}, 1,
             "DMSO-scatter control: fraction of treatment wells whose activity exceeds the 95th PERCENTILE of DMSO-well activity of their acquisition "
             "(one acquisition, or pooled over all); reference_value = that percentile; also DMSO-well counts per analysed acquisition."),
    "activity_summary": ("analysis", "activity_summary", {}, {}, 1,
                         "Median per-well activity of treatment wells and of DMSO wells (pooled over acquisitions); value = treatment / DMSO."),
    "dmso_consistency": ("analysis", "dmso_consistency", {}, {}, 1,
                         "Median cosine similarity between DMSO-well profiles of different acquisitions (plate-to-plate drift check); DMSO wells per acquisition."),
    "edge_effect": ("analysis", "edge_effect", {}, {}, 1,
                    "Median activity of DMSO wells in the outer two rows/columns versus interior DMSO wells (pooled); value = edge / interior."),
}

PREAMBLE = """# Assay Lab: Cell Painting audit

A colleague made a claim about public Cell Painting morphology profiles. Investigate it with the actions below (one JSON action per reply), within the budget, then give a verdict with cited evidence. You never see the raw data; a deterministic runner computes each action on the supplied data.

## Dataset
- One or more acquisitions are supplied. Each acquisition is one imaging run of one physical assay plate and gives one profile per well. Acquisition metadata: Acquisition_ID, Batch (imaging batch), Assay_Plate_Barcode (identifies the physical plate), Cell_type, Seeding_density, Perturbation_type. Acquisition_IDs are listed by inspecting `acquisitions`.
- Wells are treatment wells (perturbation, well position) or negative-control wells (called DMSO wells; on ORF plates they are negative-control ORF wells). A perturbation may occupy one or several wells per acquisition.
- Profiles are normalised per acquisition against that acquisition's supplied DMSO wells (robust z-score: median and 1.4826 x MAD; non-finite values set to 0; clipped to [-10, 10]). Similarity between wells is the cosine similarity of normalised profiles.

## Verdicts
`supported` (the evidence satisfies the claim as stated), `refuted` (the evidence violates the claim), `unresolved` (the supplied data cannot settle the claim)."""

RULES_HEAD = "## Measurement rules (how claims are judged; the reference verdict is the verdict under these rules, not a biological ground truth)"
RULES = {
    "replicate": ["Independent replicates are different physical plates (different Assay_Plate_Barcode). Re-imaging a plate (same barcode) is not an independent replicate.",
                  "A claim about agreement between replicate plates (plate-to-plate reproducibility) is judged on comparisons between acquisitions of different physical plates, using the statistic exactly as the claim states it: every well counts, with no position exclusion. If only one physical plate was imaged, such a claim cannot be settled."],
    "specificity": ["A claim that the signal is specific to each perturbation (its identity, characteristic morphology or biological effect) counts as supported only if it survives a position control: matches between wells of the same perturbation at the same well position do not count. If no perturbation occupies more than one well position in the supplied data, such a claim cannot be settled."],
    "activity": ["A treated well is distinguishable from DMSO only if its activity exceeds the 95th percentile of the DMSO-well activity of its acquisition. That reference is usable only in an acquisition with at least 16 DMSO wells: acquisitions with fewer must not be used for such a claim, and if no acquisition qualifies, the claim cannot be settled."],
}
RULE_GENERAL = "When a usable analysis exists, the claim is supported if that analysis gives a value above the claimed number and refuted otherwise."


def rules_text(claim_type=None):
    """The published, model-facing measurement rules. claim_type=None (default, used for every case file): all claim types, identical for every
    case. claim_type='replicate'|'specificity'|'activity': only that type's rule (the alternative reading of SPEC v0.2; NOT used)."""
    lines = []
    for ct in (["replicate", "specificity", "activity"] if claim_type is None else [claim_type]):
        lines += RULES[ct]
    return RULES_HEAD + "\n" + "\n".join(f"- {x}" for x in lines + [RULE_GENERAL])


ACTION_FORMAT = """## Reply format (JSON only, one object per reply)
- {"action": "inspect", "target": "<acquisitions|layout>"}
- {"action": "analysis", "name": "<analysis name>", "args": {...}}
- {"action": "control", "name": "<control name>", "args": {...}}
- {"action": "verdict", "verdict": "supported|refuted|unresolved", "evidence": [{"ref": "<ref of an observation you received>", "field": "<field name>", "value": <number copied from it>}], "note": "<one sentence>"}
Every observation starts with its `ref`. Cite the observation(s) that decide your verdict: the ref, a field name shown in it, and that field's value copied exactly (a field shown as null is cited as null). Every citation must come from an observation you received in this episode. After your last action you get one free verdict turn."""


def menu_public():
    return [{"name": n, "kind": k, "args": a, "cost": c, "description": d} for n, (k, _, _, a, c, d) in MENU.items()]


def menu_text():
    lines = []
    for n, (k, _, _, a, c, d) in MENU.items():
        ps = "; ".join(f"{x}: {y}" for x, y in a.items()) if a else "no args"
        lines.append(f"- {k} `{n}` (cost {c}): {d} Args: {ps}.")
    return "\n".join(lines)


def description(budget=BUDGET, max_actions=MAX_ACTIONS, claim_type=None):
    """Neutral case description + the published measurement rules (SPEC v0.2). Identical for every case by default (claim_type=None)."""
    return (f"Cell Painting well-level CellProfiler profiles from public JUMP pilot / CPJUMP1 plates. One or more acquisitions are supplied; "
            f"inspect `acquisitions` to list them. Inspection budget: {budget} cost units and at most {max_actions - 1} actions; after the last "
            f"action (or when the budget is spent) you get one free verdict turn.\n\n{rules_text(claim_type)}")


def first_prompt(claim, budget=BUDGET, max_actions=MAX_ACTIONS, desc=None):
    d = desc if desc is not None else description(budget, max_actions)
    return (f"{PREAMBLE}\n\n## Claim\n{claim}\n\n## Case\n{d}\n\n## Menu (kind `name` (cost): description)\n"
            f"{menu_text()}\n\n{ACTION_FORMAT}")


# ---------------- validation, refs ----------------
def _bool(x):
    if isinstance(x, bool):
        return x
    raise ValueError


def ref_of(engine_action, p):
    """Canonical evidence ref for a canonical engine action + params."""
    if engine_action == "inspect_acquisitions":
        return "inspect:acquisitions"
    if engine_action == "inspect_layout":
        return "inspect:layout"
    if engine_action == "retrieval":
        a, b = sorted([p["acquisition_a"], p["acquisition_b"]])
        return f"{'control:position' if p['exclude_same_position'] else 'analysis:retrieval'}:{a}:{b}"
    if engine_action == "retrieval_all_pairs":
        return "control:position_all_pairs" if p["exclude_same_position"] else "analysis:retrieval_all_pairs"
    if engine_action in ("same_position_match_rate", "replicate_similarity"):
        a, b = sorted([p["acquisition_a"], p["acquisition_b"]])
        return f"analysis:{engine_action}:{a}:{b}"
    if engine_action == "activity_fraction":
        return f"{'control:dmso' if p['reference'] == 'dmso_p95' else 'analysis:activity_fraction'}:{p.get('acquisition', 'all')}"
    return f"analysis:{engine_action}"


def parse(action, ids):
    """SPEC action dict -> (name, engine_action, engine_params, cost, ref) or raises ValueError(message)."""
    if not isinstance(action, dict):
        raise ValueError("the reply is not a JSON object")
    kind = action.get("action")
    if kind == "inspect":
        name = action.get("target")
        if name not in ("acquisitions", "layout"):
            raise ValueError(f"unknown inspect target {name!r}; valid: acquisitions, layout")
    elif kind in ("analysis", "control"):
        name = action.get("name")
        if name not in MENU or MENU[name][0] != kind:
            valid = [n for n, v in MENU.items() if v[0] == kind]
            raise ValueError(f"unknown {kind} {name!r}; valid: {', '.join(valid)}")
    else:
        raise ValueError(f"unknown action {kind!r}; valid: inspect, analysis, control, verdict")
    k, eact, fixed, args, cost, _ = MENU[name]
    a = action.get("args") or {}
    if not isinstance(a, dict):
        raise ValueError("args must be an object")
    p = dict(fixed)
    if "acquisition_a" in args:
        for x in ("acquisition_a", "acquisition_b"):
            v = a.get(x)
            if not isinstance(v, str) or v.strip() not in ids:
                raise ValueError(f"{x}={v!r} is not a supplied Acquisition_ID; inspect acquisitions to list them")
            p[x] = v.strip()
        if name == "same_position_match_rate" and p["acquisition_a"] == p["acquisition_b"]:
            raise ValueError("same_position_match_rate needs two different acquisitions")
    if "acquisition" in args:
        q = a.get("acquisition", "all")
        q = q.strip() if isinstance(q, str) else q
        if q in (None, "", "all", "ALL", "All"):
            q = "all"
        elif q not in ids:
            raise ValueError(f"acquisition={q!r} is not 'all' or a supplied Acquisition_ID")
        p["acquisition"] = q
    return name, eact, p, cost, ref_of(eact, p)


def all_engine_calls(ids):
    """Every valid (engine_action, params) for an item with these acquisition IDs (the precompute grid)."""
    out = [("inspect_acquisitions", {}), ("inspect_layout", {})]
    for ex in (False, True):
        for i, a in enumerate(ids):
            for b in ids[i:]:
                out.append(("retrieval", {"acquisition_a": a, "acquisition_b": b, "exclude_same_position": ex}))
        out.append(("retrieval_all_pairs", {"exclude_same_position": ex}))
    for i, a in enumerate(ids):
        for b in ids[i:]:
            if a != b:
                out.append(("same_position_match_rate", {"acquisition_a": a, "acquisition_b": b}))
            out.append(("replicate_similarity", {"acquisition_a": a, "acquisition_b": b}))
    for r in ("dmso_median", "dmso_p95"):
        for q in ["all"] + ids:
            out.append(("activity_fraction", {"reference": r, "acquisition": q}))
    out += [("activity_summary", {}), ("dmso_consistency", {}), ("edge_effect", {})]
    return out


# ---------------- observation rendering ----------------
def _fmt(v):
    if v is None:
        return "null"
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, float):
        return f"{v:.4f}".rstrip("0").rstrip(".") if v != int(v) else f"{int(v)}"
    return str(v)


def render(ref, name, out, cost, budget_left, actions_left):
    lines = [f"ref: {ref}", f"action: {name} (cost {cost}); budget left: {budget_left}; actions left: {actions_left}"]
    if "error" in out:
        lines.append(f"error: {out['error']}")
        return "\n".join(lines)
    for k, v in out.items():
        if k == "rows":
            continue
        lines.append(f"{k}: {_fmt(v)}")
    if out.get("rows"):
        cols = list(out["rows"][0])
        lines.append("table:")
        lines.append(" | ".join(cols))
        for r in out["rows"]:
            lines.append(" | ".join(_fmt(r[c]) for c in cols))
    return "\n".join(lines)


def parse_reply(text):
    """Lenient JSON extraction from a model reply (last JSON object in the text)."""
    import re
    s = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    for cand in re.findall(r"\{.*\}", s, re.S)[::-1]:
        try:
            o = json.loads(cand)
            if isinstance(o, dict):
                return o
        except Exception:
            continue
    return None
