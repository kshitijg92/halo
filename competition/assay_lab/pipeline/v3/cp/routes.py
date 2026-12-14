"""V3 CP oracle routes (W3). Stdlib only. A route is a deterministic policy that reads ONLY the claim (type and threshold) and the
observations it has received; it never reads the hidden verdict or the hidden proof sets. Every route is replayed through the frozen
env and must score strict (checked in gen.py).

Decision 0 depends on the claim text alone (the opener is assigned per distinct claim string), so the two members of a matched pair, which
share one claim string and one first prompt, always get the same first target (G1d inferability). Later steps branch on observations; the
sub-variant (which valid route to take after the first observation) is assigned per member by a balanced hash rank.

Openers / sub-variants (budget 3 cost units, at most 3 actions, then the free verdict turn):
  replicate   opener acq   : inspect acquisitions -> one physical plate: unresolved (cite n_distinct_physical_plates)
                               else, on the first listed pair of acquisitions with DIFFERENT barcodes (a re-imaged pair listed first is skipped):
                               sub plain : retrieval -> verdict (cite value)
                               sub rs    : replicate_similarity (orientation) -> retrieval -> verdict
                               sub spm   : same_position_match_rate (orientation) -> retrieval -> verdict
                               sub dc    : dmso_consistency (orientation) -> retrieval -> verdict
                               sub rap   : (only when every acquisition is its own physical plate) retrieval_all_pairs (cost 2) -> verdict
              opener drift : dmso_consistency (orientation) -> inspect acquisitions -> unresolved, or retrieval -> verdict
  specificity opener layout: inspect layout -> no perturbation at > 1 position: unresolved (cite max_distinct_positions_per_perturbation)
                               X = first acquisition; within = some perturbation has >= 2 positions within an acquisition;
                               every = every perturbation is in every acquisition (>= 2 acquisitions);
                               noshare = every, no within-acquisition repeats, and min distinct positions = n acquisitions
                               sub pos   : position control (X:X if within, else first two acquisitions) -> verdict
                               sub spm   : same_position_match_rate (orientation, first two acquisitions) -> position control -> verdict
                               sub rx    : plain retrieval X:X (within) or first two acquisitions (noshare) -> verdict
                               sub pap   : (every) position_all_pairs (cost 2) -> verdict
                               sub rap   : (noshare) retrieval_all_pairs (cost 2) -> verdict
  activity    opener layout | af : inspect layout | activity_fraction(all) -> no acquisition with >= 16 DMSO wells: unresolved (cite
                               max_dmso_wells_per_acquisition); else [sub edge|summary|dc: one orientation step; dc needs >= 2 acquisitions, else edge] -> dmso control on 'all' when
                               every acquisition qualifies, else on the first qualifying acquisition -> verdict (cite value)
              opener summary | edge : activity_summary | edge_effect (orientation) -> [sub layout|af] -> as above, without a second orientation
Orientation-only actions (never part of any proof in this construction) appear at most once per episode and are never cited.
"""
import hashlib

MIN_DMSO = 16
ORIENTATION = ("same_position_match_rate", "replicate_similarity", "activity_summary", "dmso_consistency", "edge_effect")

# cyclic opener patterns per claim type (assigned over distinct claim strings ranked by hash)
OPENER_PATTERN = {
    "replicate": ["acq", "acq", "drift", "acq", "acq", "acq", "drift", "acq", "acq"],
    "specificity": ["layout"],
    "activity": ["layout", "af", "summary", "layout", "edge", "af", "layout", "summary", "af", "edge"],
}
# cyclic sub-variant patterns per (claim type, opener, visible class)
SUB_PATTERN = {
    ("replicate", "acq", "distinct"): ["rap", "rap", "rs", "rap", "rap", "dc", "rap", "rs", "rap", "rap"],
    ("replicate", "acq", "reimg"): ["rs", "spm", "rs", "plain", "rs", "dc", "spm", "rs", "spm", "rs"],
    ("specificity", "layout", "every"): ["pap", "pap", "pap", "rap", "pap", "pap", "spm", "pap", "pap", "pap"],
    ("specificity", "layout", "within"): ["spm", "pos", "rx", "spm", "pos", "spm", "rx", "spm", "pos", "spm"],
    ("activity", "layout", "A"): ["none", "edge", "dc", "summary"],
    ("activity", "af", "A"): ["summary", "dc", "edge", "none"],
    ("activity", "summary", "A"): ["af", "layout"],
    ("activity", "summary", "U"): ["layout", "af"],
    ("activity", "edge", "A"): ["layout", "af"],
    ("activity", "edge", "U"): ["af", "layout"],
}


def h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def assign_openers(claims_by_type: dict) -> dict:
    """{claim_type: [claim text, ...]} -> {claim text: opener}. Identical strings share one opener."""
    out = {}
    for ct, texts in claims_by_type.items():
        uniq = sorted(set(texts), key=lambda t: h("v3cp-opener|" + t))
        pat = OPENER_PATTERN[ct]
        for i, t in enumerate(uniq):
            out[t] = pat[i % len(pat)]
    return out


def visible_class(ct: str, outs: dict) -> str:
    """The class a route can see after its first informative observation (computed from the item's own outputs)."""
    if ct == "replicate":
        o = outs["inspect:acquisitions"]
        if o["n_distinct_physical_plates"] < 2:
            return "U"
        return "distinct" if o["n_distinct_physical_plates"] == o["n_acquisitions"] else "reimg"
    if ct == "specificity":
        o = outs["inspect:layout"]
        if o["max_distinct_positions_per_perturbation"] <= 1:
            return "U"
        n = len(o["rows"])
        return "every" if (n >= 2 and o["min_acquisitions_per_perturbation"] == n) else "within"
    o = outs["inspect:layout"]
    return "U" if o["max_dmso_wells_per_acquisition"] < MIN_DMSO else "A"


def assign_subs(members: list) -> dict:
    """members: [(case_id, claim_type, opener, visible_class)] -> {case_id: sub}. Balanced: rank by hash within each group."""
    groups = {}
    for cid, ct, op, vc in members:
        groups.setdefault((ct, op, vc), []).append(cid)
    out = {}
    for key, cids in groups.items():
        pat = SUB_PATTERN.get(key, ["none"])
        for i, cid in enumerate(sorted(cids, key=lambda c: h("v3cp-sub|" + c))):
            out[cid] = pat[i % len(pat)]
    return out


def _verdict(value, T, ref, field="value"):
    return {"action": "verdict", "verdict": "supported" if value > T else "refuted", "evidence": [{"ref": ref, "field": field, "value": value}]}


def _unres(ref, field, value):
    return {"action": "verdict", "verdict": "unresolved", "evidence": [{"ref": ref, "field": field, "value": value}]}


def an(name, args=None):
    return {"action": "analysis", "name": name, "args": args or {}}


def ctl(name, args=None):
    return {"action": "control", "name": name, "args": args or {}}


def pair_args(a, b):
    return {"acquisition_a": a, "acquisition_b": b}


def run_route(do, ct: str, T: float, opener: str, sub: str) -> dict:
    """do(action) -> (output dict, ref). Plays the route; the last call is the verdict. Returns route facts for reporting."""
    facts = {"opener": opener, "sub": sub, "trap_first": None, "orientation": []}

    def orient(a):
        facts["orientation"].append(a["name"])
        do(a)

    if ct == "replicate":
        if opener == "drift":
            orient(an("dmso_consistency"))
        o, ref = do({"action": "inspect", "target": "acquisitions"})
        if o["n_distinct_physical_plates"] < 2:
            do(_unres(ref, "n_distinct_physical_plates", o["n_distinct_physical_plates"]))
            return facts
        rows = o["rows"]
        facts["trap_first"] = len(rows) >= 2 and rows[0]["Assay_Plate_Barcode"] == rows[1]["Assay_Plate_Barcode"]
        pair = next((rows[i]["Acquisition_ID"], rows[j]["Acquisition_ID"]) for i in range(len(rows)) for j in range(i + 1, len(rows))
                    if rows[i]["Assay_Plate_Barcode"] != rows[j]["Assay_Plate_Barcode"])
        distinct = o["n_distinct_physical_plates"] == o["n_acquisitions"]
        if opener == "acq" and sub == "rap" and distinct:
            o2, r2 = do(an("retrieval_all_pairs"))
            do(_verdict(o2["value"], T, r2))
            return facts
        if opener == "acq" and sub == "rs":
            orient(an("replicate_similarity", pair_args(*pair)))
        elif opener == "acq" and sub == "spm":
            orient(an("same_position_match_rate", pair_args(*pair)))
        elif opener == "acq" and sub == "dc":
            orient(an("dmso_consistency"))
        o2, r2 = do(an("retrieval", pair_args(*pair)))
        facts["retrieval_pair"] = pair
        do(_verdict(o2["value"], T, r2))
        return facts

    if ct == "specificity":
        o, ref = do({"action": "inspect", "target": "layout"})
        if o["max_distinct_positions_per_perturbation"] <= 1:
            do(_unres(ref, "max_distinct_positions_per_perturbation", o["max_distinct_positions_per_perturbation"]))
            return facts
        ids = [r["Acquisition_ID"] for r in o["rows"]]
        n = len(ids)
        within = o["max_positions_per_perturbation_within_acquisition"] >= 2
        every = n >= 2 and o["min_acquisitions_per_perturbation"] == n
        noshare = every and not within and o["min_distinct_positions_per_perturbation"] == n
        pos_pair = (ids[0], ids[0]) if within else (ids[0], ids[1])
        if sub == "pap" and every:
            o2, r2 = do(ctl("position_all_pairs"))
        elif sub == "rap" and noshare:
            o2, r2 = do(an("retrieval_all_pairs"))
        elif sub == "rx" and (within or noshare):
            o2, r2 = do(an("retrieval", pair_args(*pos_pair)))
        else:
            if sub == "spm" and n >= 2:
                orient(an("same_position_match_rate", pair_args(ids[0], ids[1])))
            o2, r2 = do(ctl("position", pair_args(*pos_pair)))
        do(_verdict(o2["value"], T, r2))
        return facts

    # activity
    second = opener if opener in ("layout", "af") else sub
    if opener == "summary":
        orient(an("activity_summary"))
    elif opener == "edge":
        orient(an("edge_effect"))
    if second == "layout":
        o, ref = do({"action": "inspect", "target": "layout"})
    else:
        o, ref = do(an("activity_fraction", {"acquisition": "all"}))
    if o["max_dmso_wells_per_acquisition"] < MIN_DMSO:
        do(_unres(ref, "max_dmso_wells_per_acquisition", o["max_dmso_wells_per_acquisition"]))
        return facts
    rows = o["rows"]
    usable = [r["Acquisition_ID"] for r in rows if r["dmso_wells"] >= MIN_DMSO]
    q = "all" if len(usable) == len(rows) else usable[0]
    if opener in ("layout", "af") and sub == "dc" and len(rows) < 2:
        sub = facts["sub"] = "edge"  # plate-to-plate DMSO drift needs two acquisitions
    if opener in ("layout", "af") and sub == "edge":
        orient(an("edge_effect"))
    elif opener in ("layout", "af") and sub == "dc":
        orient(an("dmso_consistency"))
    elif opener in ("layout", "af") and sub == "summary":
        orient(an("activity_summary"))
    o2, r2 = do(ctl("dmso", {"acquisition": q}))
    do(_verdict(o2["value"], T, r2))
    return facts
