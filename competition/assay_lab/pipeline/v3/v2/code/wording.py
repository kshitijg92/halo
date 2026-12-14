"""V3 v2-family wording (W4): every natural-language string the v2 generator can put into a prompt, keyed by registry id.

Sources:
  * pool "frozen": verbatim from the frozen v2 builder (assay_lab/v2/code/gen.py clause(), rule_lines(), GENERAL/UNITS/COMPOSE/ATLEAST/
    CP_PLATES, description(); grammar.py SCHEMAS; prompt.py; sft/make_v2sft.py NOTE). f-string expressions are rewritten as named slots.
    Each frozen claim frame carries the v2 pool it was used in (`v2pool`): "train" (v2 train items, BRCA) or "test" (v2 test items:
    multi-center and Cell Painting wording, which is on strings/protected_sources.json). V3 TRAIN episodes never use v2-test frames.
  * pool "train": written by this builder (agent-code:claude, D2 ruling: short frames are code), at most 12 claim frames per
    (family, claim_type, pool); claim_type is the operator/form. Frames marked `derived` are slot-generalisations of a frozen frame
    with no new phrasing (held-out operators on BRCA lines and center-1 plates); they are placeholders until W2/W7 re-render.
  * No eval-pool wording is written here (W2 writes the eval pool).

Claim text convention: claim = render(WRAP, {"c": cap(clause)}); an AND/OR clause = render(compose frame, {"c1": clause1, "c2": clause2}).
claim_render = {"string_id": WRAP, "slots": {"c": <capitalised clause>}, "parts": [{"string_id", "slots"[, "parts"]}]}; every level
re-renders exactly (the top level exactly equals public.claim; a part equals its parent's slot, the top part up to the first letter's case).
"""
from __future__ import annotations

V2SRC = "assay_lab/v2/code/gen.py"
GRAMSRC = "assay_lab/v2/code/grammar.py"
AUTHOR = "agent-code:claude"
WRAP = "v2:frozen:WRAP"

# (frame_key, v2pool, [texts]) ; frame_key = <claim_type>/<source>[/<polarity>]
FROZEN_FRAMES = [
    ("LEVEL_TERM/brca", "train", ["{A} is {word} in {L} at {D}", "at {D}, {A} is {word} against {L} cells"]),
    ("LEVEL_TERM/mc", "test", ["{A} at {D} is {word} at {S}", "{S} found {A} ({D}) {word} for MCF10A"]),
    ("LEVEL_TERM/cp", "test", ["{P} is {word} on plate {plate}", "on plate {plate}, {P} comes out {word}"]),
    ("LEVEL/brca", "train", ["{A} at {D} brings the {st} GR value of {L} {cw} {T}", "in {L}, {A} ({D}) gives a {st} GR value {cw} {T}",
                             "{L} cells treated with {A} at {D} have a {st} GR value {cw} {T}"]),
    ("LEVEL/mc", "test", ["at {S}, MCF10A treated with {A} at {D} shows a {st} GR {cw} {T}", "{S} recorded a {st} GR {cw} {T} for {A} at {D}"]),
    ("LEVEL/cp", "test", ["{P} has a {st} activity {cw} {T} on plate {plate}", "on plate {plate}, the {st} activity of {P}'s wells is {cw} {T}"]),
    ("CTRL_RATIO.netloss/brca/lt1", "train", ["{A} at {D} is cytotoxic to {L}: fewer cells remain after treatment than were present at time zero",
                                              "with {A} at {D}, the {L} population ends below its time-zero size"]),
    ("CTRL_RATIO.netloss/brca/ge1", "train", ["with {A} at {D}, the {L} population does not fall below its time-zero size",
                                              "{A} ({D}) causes no net loss of {L} cells relative to time zero"]),
    ("CTRL_RATIO.netloss/brca/frac", "train", ["{A} at {D} shrinks the {L} population to {cw} {Tpct}% of its time-zero size"]),
    ("CTRL_RATIO.netloss/mc/lt1", "test", ["{A} at {D} kills MCF10A cells outright at {S}: end counts fall below the starting count",
                                           "at {S}, MCF10A cultures exposed to {A} ({D}) finish with fewer cells than they started with"]),
    ("CTRL_RATIO.netloss/mc/ge1", "test", ["at {S}, {A} ({D}) does not push MCF10A below its starting cell number",
                                           "{S} saw no net loss of MCF10A cells with {A} at {D}"]),
    ("CTRL_RATIO.cpneg/cp/ge", "test", ["on plate {plate}, {P}'s wells are at least {Tx} times as active as the negative-control wells",
                                        "on plate {plate}, {P}'s activity reaches at least {Tx} times the negative-control level"]),
    ("CTRL_RATIO.cpneg/cp/lt", "test", ["{P} is barely distinguishable from DMSO on plate {plate}: its activity is under {Tx} times the control level",
                                        "on plate {plate}, {P}'s activity stays below {Tx} times the negative-control level"]),
    ("CTRL_RATIO.vehicle/brca/le", "train", ["{A} at {D} cuts {L} cell numbers by at least {X}% relative to vehicle",
                                             "{L} cells exposed to {A} at {D} end at no more than {Tpct}% of the vehicle-control count"]),
    ("CTRL_RATIO.vehicle/brca/gt", "train", ["{A} ({D}) reduces {L} cell counts by less than {X}% versus the vehicle control",
                                             "{L} cells exposed to {A} at {D} keep more than {Tpct}% of the vehicle-control count"]),
    ("CTRL_RATIO.vehicle/mc/le", "test", ["at {S}, {A} at {D} leaves at most {Tpct}% of the vehicle-treated cell count",
                                          "{S} saw {A} ({D}) lower MCF10A cell numbers by {X}% or more against vehicle"]),
    ("CTRL_RATIO.vehicle/mc/gt", "test", ["at {S}, {A} at {D} leaves more than {Tpct}% of the vehicle-treated cell count",
                                          "{S} saw {A} ({D}) lower MCF10A cell numbers by less than {X}% against vehicle"]),
    ("REPLICATE/brca", "train", ["the {A} replicates in {L} at {D} agree to within {dl} GR units",
                                 "replicate GR values for {L} with {A} at {D} are consistent with each other (spread no more than {dl})"]),
    ("REPLICATE/mc", "test", ["{S}'s replicate GR readings for {A} at {D} lie within {dl} of each other",
                              "the repeat wells at {S} for {A} ({D}) reproduce the GR to within {dl}"]),
    ("REPLICATE/cp", "test", ["the {P} wells on plate {plate} give consistent activity readings (spread at most {dl})",
                              "{P}'s replicate wells on plate {plate} agree in activity to within {dl}"]),
    ("TREND/mc", "test", ["at {S}, {A} suppresses MCF10A growth in a dose-dependent manner between {lo} and {hi}",
                          "{A}'s effect on MCF10A at {S} deepens steadily as the concentration rises from {lo} to {hi}"]),
    ("CONSISTENCY/mc", "test", ["{A} at {D} reproducibly brings the {st} MCF10A GR {cw} {T}: every center that tested this concentration agrees",
                                "the result that {A} ({D}) yields a {st} GR {cw} {T} holds at every site that ran it"]),
    ("CONSISTENCY/cp", "test", ["{P}'s {st} activity is {cw} {T} on every physical plate: the phenotype reproduces across plates",
                                "the {P} phenotype replicates: its {st} activity is {cw} {T} on each independent plate"]),
    ("AT_LEAST_K/mc", "test", ["at least {k} of the {n} centers ({gl}) saw {A} at {D} bring the {st} GR {cw} {T}",
                               "{A} ({D}) gives a {st} GR {cw} {T} at {k} or more of these sites: {gl}"]),
    ("AT_LEAST_K/cp", "test", ["{P}'s {st} activity is {cw} {T} on at least {k} of the plates {gl}",
                               "on {k} or more of the plates {gl}, {P} shows a {st} activity {cw} {T}"]),
    ("AND", "train", ["{c1}, and {c2}", "both of these hold: {c1}; {c2}"]),
    ("OR", "train", ["{c1}, or {c2}", "at least one of these holds: {c1}; {c2}"]),
    ("AND", "test", ["{c1}, and also {c2}", "{c1}; in addition, {c2}"]),
    ("OR", "test", ["either {c1}, or {c2}", "{c1}, or else {c2}"]),
]

# New frames (pool train). (frame_key, [texts], derived_from or None)
TRAIN_FRAMES = [
    ("LEVEL/brca", ["the {st} GR value of {L} under {A} at {D} is {cw} {T}", "with {A} at {D}, {L} shows a {st} GR value {cw} {T}"], None),
    ("LEVEL/mc", ["the {st} GR of MCF10A at {S} under {A} ({D}) is {cw} {T}", "{A} at {D} gives MCF10A a {st} GR value {cw} {T} at {S}",
                  "with {A} at {D}, the {st} MCF10A GR measured at {S} is {cw} {T}"], None),
    ("LEVEL/cp", ["the {st} activity of {P} on plate {plate} is {cw} {T}", "{P}'s wells on plate {plate} show a {st} activity {cw} {T}",
                  "on plate {plate}, {P} reaches a {st} activity {cw} {T}"], None),
    ("LEVEL_TERM/brca", ["{A} comes out {word} in {L} at {D}"], None),
    ("LEVEL_TERM/mc", ["{A} at {D} comes out {word} for MCF10A at {S}", "at {S}, {A} ({D}) is {word} for MCF10A"], None),
    ("LEVEL_TERM/cp", ["on plate {plate}, {P} is {word}"], None),
    ("CTRL_RATIO.vehicle/brca/le", ["{L} treated with {A} ({D}) finishes at or below {Tpct}% of its own vehicle wells' cell number"], None),
    ("CTRL_RATIO.vehicle/brca/gt", ["{L} keeps more than {Tpct}% of its vehicle-control count under {A} at {D}"], None),
    ("CTRL_RATIO.vehicle/mc/le", ["at {S}, {A} ({D}) pushes MCF10A down to {Tpct}% or less of the cell number in its vehicle wells",
                                  "{S} measured a drop of at least {X}% in MCF10A cell number versus vehicle with {A} at {D}"], None),
    ("CTRL_RATIO.vehicle/mc/gt", ["at {S}, MCF10A given {A} ({D}) still ends above {Tpct}% of the cell number in its vehicle wells",
                                  "{S} measured a drop of less than {X}% in MCF10A cell number versus vehicle with {A} at {D}"], None),
    ("CTRL_RATIO.netloss/brca/lt1", ["{L} ends with fewer cells than it started with after {A} at {D}"], None),
    ("CTRL_RATIO.netloss/brca/ge1", ["{L} ends with at least as many cells as it started with after {A} at {D}"], None),
    ("CTRL_RATIO.netloss/mc/lt1", ["at {S}, MCF10A cultures given {A} ({D}) shrink below their starting cell number",
                                   "MCF10A at {S} ends below its time-zero count with {A} at {D}"], None),
    ("CTRL_RATIO.netloss/mc/ge1", ["at {S}, {A} ({D}) leaves at least as many MCF10A cells as were present at time zero",
                                   "MCF10A at {S} does not end below its time-zero count with {A} at {D}"], None),
    ("CTRL_RATIO.cpneg/cp/ge", ["on plate {plate}, {P} reaches {Tx}-fold the negative-control activity or higher",
                                "{P} reaches {Tx} or more times the negative-control activity on plate {plate}"], None),
    ("CTRL_RATIO.cpneg/cp/lt", ["on plate {plate}, the activity of {P} is below {Tx} times the negative-control activity",
                                "{P} stays under {Tx} times the negative-control activity on plate {plate}"], None),
    ("REPLICATE/brca", ["the replicate GR values of {L} with {A} at {D} span no more than {dl}",
                        "GR readings from the {L} replicates given {A} ({D}) differ from one another by {dl} at most"], None),
    ("REPLICATE/mc", ["the replicate GR values at {S} for {A} ({D}) span no more than {dl}",
                      "{S}'s repeat measurements of {A} at {D} agree in GR to within {dl}"], None),
    ("REPLICATE/cp", ["the activity readings of {P}'s wells on plate {plate} span no more than {dl}",
                      "on plate {plate}, the wells of {P} reproduce the activity to within {dl}"], None),
    ("AND", ["{c1}, and at the same time {c2}", "two things hold: {c1}, and {c2}"], None),
    ("OR", ["{c1}, or alternatively {c2}", "at least one is true: {c1}, or {c2}"], None),
    # held-out operators: fresh placeholder wording (pool train, never used in train episodes) for ho_* episodes until W2's eval pool exists.
    # (A first version slot-generalised the frozen v2 test frames; W6's G1b gate flagged it as protected wording -- replaced 15:25 PST.)
    ("TREND/line", ["for {L}, the GR under {A} keeps falling or holds level at each higher dose from {lo} through {hi}",
                    "raising the {A} dose anywhere between {lo} and {hi} never lifts the GR of {L} back up"], None),
    ("CONSISTENCY/line", ["every cell line given {A} at {D} shows a {st} GR {cw} {T}",
                          "{A} at {D} produces a {st} GR {cw} {T} in each cell line where that dose was tested"], None),
    ("CONSISTENCY/plate", ["every plate dosed with {A} at {D} records a {st} MCF10A GR {cw} {T}",
                           "{A} at {D} produces a {st} MCF10A GR {cw} {T} on each plate where that dose was run"], None),
    ("AT_LEAST_K/line", ["no fewer than {k} of the {n} cell lines {gl} reach a {st} GR {cw} {T} when given {A} at {D}",
                         "among {gl}, a minimum of {k} cell lines show a {st} GR {cw} {T} with {A} at {D}"], None),
    ("AT_LEAST_K/plate", ["no fewer than {k} of the {n} plates {gl} record a {st} MCF10A GR {cw} {T} with {A} at {D}",
                          "among plates {gl}, a minimum of {k} show a {st} MCF10A GR {cw} {T} with {A} at {D}"], None),
]


def claim_type_of(frame_key: str) -> str:
    """Registry claim_type = operator/form (LEVEL_TERM counts as LEVEL)."""
    ct = frame_key.split("/")[0]
    return "LEVEL" if ct == "LEVEL_TERM" else ct


FRAMES: dict = {}          # id -> {text, pool, frame_key, v2pool}
BY_KEY: dict = {}          # frame_key -> [ids]
for _fk, _pool, _texts in FROZEN_FRAMES:
    for _i, _t in enumerate(_texts):
        _id = f"v2:frozen:{_fk}:{_pool}{_i}"
        FRAMES[_id] = {"text": _t, "pool": "frozen", "frame_key": _fk, "v2pool": _pool, "derived": None}
        BY_KEY.setdefault(_fk, []).append(_id)
for _fk, _texts, _der in TRAIN_FRAMES:
    for _i, _t in enumerate(_texts):
        _id = f"v2:train:{_fk}:{_i}"
        FRAMES[_id] = {"text": _t, "pool": "train", "frame_key": _fk, "v2pool": None, "derived": _der}
        BY_KEY.setdefault(_fk, []).append(_id)
FRAMES[WRAP] = {"text": "{c}.", "pool": "frozen", "frame_key": "WRAP", "v2pool": "train", "derived": None}


def usable_frames(frame_key: str) -> list:
    """Frames a V3 episode (train or held-out placeholder) may use: V3 train-pool frames and frozen frames from the v2 TRAIN pool.
    v2-test frozen frames (protected wording) are never used."""
    return [i for i in BY_KEY.get(frame_key, []) if FRAMES[i]["pool"] == "train" or FRAMES[i]["v2pool"] == "train"]


# ------------------------------------------------------------------ lexicon (frozen, v2 gen.py)
CMPW = {"<": ["below", "under", "less than"], "<=": ["at most", "no more than"], ">": ["above", "over", "greater than"], ">=": ["at least"]}
CMP_RULE = {"<": "strictly below", "<=": "at or below", ">": "strictly above", ">=": "at or above"}
TERM_RANGE = {"potent": (-0.5, 0.5), "growth-suppressive": (-0.5, 0.6), "inactive": (0.6, 1.2), "tolerated": (0.6, 1.2),
              "phenotypically active": (1.2, 9.0), "phenotypically silent": (0.5, 1.5)}
TERMS = {"brca": [("potent", "<"), ("inactive", ">")], "mc": [("growth-suppressive", "<"), ("tolerated", ">")],
         "cp": [("phenotypically active", ">"), ("phenotypically silent", "<=")]}

# ------------------------------------------------------------------ rules and description pieces: id -> (text, pool, source/derivation)
RULES = {
    "v2:frozen:rule:general0": ("The reference verdict is the verdict under these rules applied to this table, not a biological ground truth.", "frozen", V2SRC + "#GENERAL"),
    "v2:frozen:rule:general1": ("'Below', 'under' and 'less than' T mean strictly less than T; 'at most' and 'no more than' T mean less than or equal to T; "
                                "'above', 'over', 'exceeds' and 'greater than' mean strictly greater; 'at least' means greater than or equal.", "frozen", V2SRC + "#GENERAL"),
    "v2:frozen:rule:general2": ("If the table has no measurement for a condition that a claim (or part of a claim) needs, that claim or part cannot be settled.", "frozen", V2SRC + "#GENERAL"),
    "v2:frozen:rule:units": ("Concentrations in a claim may use a different unit from the table (1 µM = 1000 nM); a claimed concentration refers to the tested concentration within 1%.", "frozen", V2SRC + "#UNITS"),
    "v2:frozen:rule:compose": ("Compound claims: 'A and B' is supported only if both parts are supported, refuted if either part is refuted, and unresolved otherwise. "
                               "'A or B' is supported if either part is supported, refuted only if both parts are refuted, and unresolved otherwise.", "frozen", V2SRC + "#COMPOSE"),
    "v2:frozen:rule:atleast": ("'In at least k of the n named sites or plates' is supported if at least k parts are supported, refuted if more than n - k parts are "
                               "refuted, and unresolved otherwise.", "frozen", V2SRC + "#ATLEAST"),
    "v2:frozen:rule:cp_plates": ("A physical plate is identified by `plate_barcode`. Some plates were imaged more than once (`imaging_run`): only the `original` run "
                                 "counts; `repeat` and `binned` runs re-image the same wells and are not independent evidence, so they must not be used.", "frozen", V2SRC + "#CP_PLATES"),
    "v2:frozen:rule:level_term_cp": ("'{Word}' on a plate: the {stat} of `activity` over the compound's wells on that plate is {cmp_rule} {T}.", "frozen", V2SRC + "#rule_lines"),
    "v2:frozen:rule:level_term_gr": ("'{Word}' at a dose: the {stat} of {gr_col} over the condition's replicate values is {cmp_rule} {T}.", "frozen", V2SRC + "#rule_lines"),
    "v2:frozen:rule:level_brca": ("A claim about the GR value of a (cell line, drug, dose) condition is judged on the {stat} of {gr_col} over all of that condition's replicate values.", "frozen", V2SRC + "#rule_lines"),
    "v2:frozen:rule:level_mc": ("A claim about the GR at a site, compound and concentration is judged on the {stat} of `GR` over every replicate row of that condition at that site.", "frozen", V2SRC + "#rule_lines"),
    "v2:frozen:rule:level_cp": ("A claim about a compound's activity on a plate is judged on the {stat} of `activity` over that compound's wells on that plate.", "frozen", V2SRC + "#rule_lines"),
    "v2:frozen:rule:ratio_cp": ("Activity relative to the negative control: the {stat} of `activity` over the compound's wells on a plate divided by the "
                                "{stat} of `activity` over the negative-control wells (`role` = negative control) of the same plate and imaging run.", "frozen", V2SRC + "#rule_lines"),
    "v2:frozen:rule:netloss": ("Net cell loss: compare the mean of `{cnt}` over the condition's rows with the mean of `{t0}` over the same rows. "
                               "The population shrank (net loss) if the first is below the second, i.e. their ratio is below 1; 'no net loss' or 'does "
                               "not fall below the starting / time-zero count' means the ratio is 1 or more; a claim about a fraction of the time-zero "
                               "size uses that ratio.", "frozen", V2SRC + "#rule_lines"),
    "v2:frozen:rule:vehicle": ("Effect relative to the vehicle control: the relative cell count is the mean of `{cnt}` over the condition's rows divided by "
                               "the mean of `{ctl}` over the same rows. 'Cuts cell number by at least X%' means a relative cell count of at most 1 - X/100; "
                               "'at most P% of the control count' means at most P/100. The negated forms are the complements: 'lowers cell number by "
                               "less than X%' means a relative cell count above 1 - X/100 (including no reduction at all), and 'keeps / leaves more "
                               "than P%' means above P/100.", "frozen", V2SRC + "#rule_lines"),
    "v2:frozen:rule:replicate": ("Replicate agreement: replicates agree when the range (largest minus smallest) of {mcol} over {scope} is at most "
                                 "{delta}. A replicate claim needs at least {min_n} replicate {unit}; with fewer it cannot be settled.", "frozen", V2SRC + "#rule_lines"),
    "v2:frozen:rule:trend_mc": ("Dose-dependent decrease over a stated concentration range at a site: take the mean of `GR` at each concentration that site "
                                "tested within the range (both ends included), in increasing order of concentration. The claim holds if no mean exceeds the "
                                "mean at the previous (lower) concentration by more than {eps}, and fails otherwise. Every concentration in the range "
                                "needs at least {min_n} replicate rows at that site; otherwise the claim cannot be settled.", "frozen", V2SRC + "#rule_lines"),
    "v2:frozen:rule:part_prefix": ("For {label}: {rule}", "frozen", V2SRC + "#rule_lines (part labels)"),
    "v2:frozen:lex:part_about": ("the part about {who}{where}", "frozen", V2SRC + "#part_label"),
    "v2:frozen:lex:part_ord": ("{ord} part of the claim", "frozen", V2SRC + "#rule_lines"),
    "v2:frozen:lex:where_site": (" at {site}", "frozen", V2SRC + "#part_label"),
    "v2:frozen:lex:where_plate": (" on plate {plate}", "frozen", V2SRC + "#part_label"),
    "v2:frozen:lex:where_line": (" in {line}", "frozen", V2SRC + "#part_label"),
    "v2:frozen:lex:scope_cp": ("the compound's wells on that plate", "frozen", V2SRC + "#rule_lines"),
    "v2:frozen:lex:scope_mc": ("that site's replicate rows for the condition", "frozen", V2SRC + "#rule_lines"),
    "v2:frozen:lex:scope_brca": ("the condition's replicate values", "frozen", V2SRC + "#rule_lines"),
    "v2:frozen:lex:grcol_one": ("`{c}`", "frozen", V2SRC + "#rule_lines gr_col"),
    "v2:frozen:lex:grcol_many": ("the replicate columns {cols}", "frozen", V2SRC + "#rule_lines gr_col"),
    # description scaffolding (v2 gen.py description())
    "v2:frozen:desc:columns_head": ("Columns:", "frozen", V2SRC + "#description"),
    "v2:frozen:desc:column_line": ("- `{name}` ({kind}{u}): {desc}", "frozen", V2SRC + "#description"),
    "v2:frozen:desc:unit_suffix": ("; unit {unit}", "frozen", V2SRC + "#description"),
    "v2:frozen:desc:budget": ("Inspection budget: {budget} cost units and at most {n_actions} actions; after the last action (or when the budget is spent) "
                              "you get one free verdict turn.", "frozen", V2SRC + "#description"),
    "v2:frozen:desc:rules_head": ("## Measurement rules (how this claim is judged)", "frozen", V2SRC + "#description"),
    "v2:frozen:desc:rule_line": ("- {rule}", "frozen", V2SRC + "#description"),
    # ---- train-split variants of the frozen v2 rule lines (pool train, agent-code:claude): train episodes use these, ho_* episodes keep
    # the frozen v2 wording. Reason: gate G1c found train prompts carrying the frozen rule text near-duplicating the v2 dev test prompts
    # (and ho_open prompts near-duplicating train prompts); same semantics and placeholders, fresh phrasing.
    "v2:train:rule:level_term_cp": ("'{Word}' (on a given plate) means: take the {stat} of `activity` across the compound's wells there; it must be {cmp_rule} {T}.",
                                    "train", "train variant of v2:frozen:rule:level_term_cp"),
    "v2:train:rule:level_term_gr": ("'{Word}' (at a given dose) means: take the {stat} of {gr_col} across the condition's replicate values; it must be {cmp_rule} {T}.",
                                    "train", "train variant of v2:frozen:rule:level_term_gr"),
    "v2:train:rule:level_brca": ("To judge a GR claim for one cell line, drug and dose, take every replicate value of {gr_col} recorded for that combination and "
                                 "compute their {stat}.", "train", "train variant of v2:frozen:rule:level_brca"),
    "v2:train:rule:level_mc": ("To judge a GR claim for one site, compound and concentration, compute the {stat} of `GR` across all replicate rows that site "
                               "reports for that combination.", "train", "train variant of v2:frozen:rule:level_mc"),
    "v2:train:rule:level_cp": ("To judge an activity claim for a compound on a plate, compute the {stat} of `activity` across all of that compound's wells on "
                               "the plate.", "train", "train variant of v2:frozen:rule:level_cp"),
    "v2:train:rule:ratio_cp": ("Fold change over the negative control: divide the {stat} of `activity` across the compound's wells on the plate by the {stat} "
                               "of `activity` across that plate's negative-control wells (`role` = negative control) from the same imaging run.", "train",
                               "train variant of v2:frozen:rule:ratio_cp"),
    "v2:train:rule:netloss": ("Shrinking below the starting population: divide the mean of `{cnt}` across the condition's rows by the mean of `{t0}` across "
                              "the same rows. A ratio under 1 means the culture ended smaller than it started (net loss); a ratio of 1 or more means it did "
                              "not shrink below its time-zero size; claims stated as a fraction of the starting size refer to this ratio.", "train",
                              "train variant of v2:frozen:rule:netloss"),
    "v2:train:rule:vehicle": ("Comparison with the vehicle control: divide the mean of `{cnt}` across the condition's rows by the mean of `{ctl}` across the "
                              "same rows to get the relative cell count r. A claim stated as a share P% of the vehicle count compares r with P/100; a claim "
                              "stated as a reduction of X% compares r with 1 - X/100. 'At most', 'or less', 'at or below' and 'by at least X%' mean r is "
                              "no larger than that bound; 'more than', 'above' and 'by less than X%' (no reduction at all included) mean r exceeds it.",
                              "train", "train variant of v2:frozen:rule:vehicle"),
    "v2:train:rule:replicate": ("Replicates count as consistent when the spread of {mcol} across {scope} (maximum minus minimum) does not exceed {delta}. "
                                "Fewer than {min_n} replicate {unit} leave a replicate claim unsettled.", "train",
                                "train variant of v2:frozen:rule:replicate"),
    "v2:train:rule:cp_plates": ("`plate_barcode` names the physical plate. A plate may appear under several `imaging_run` values; use only rows from the "
                                "`original` run, because the other runs photograph the same wells again and add no independent evidence.", "train",
                                "train variant of v2:frozen:rule:cp_plates"),
    # ---- new (pool train, agent-code:claude). center-1 and held-out-operator rules are used in ho_* episodes only.
    "v2:train:rule:level_c1": ("A claim about the GR at a drug and concentration is judged on the {stat} of `{gr}` over every well of that condition in the "
                               "table, on all plates.", "train", "new (center-1 pooled condition)"),
    "v2:train:lex:scope_c1": ("every well of the condition in the table", "train", "new (center-1 pooled condition)"),
    "v2:train:rule:trend_line": ("Dose-dependent decrease over a stated concentration range in a cell line: take the mean of {gr_col} at each concentration "
                                 "tested for that cell line and drug within the range (both ends included), in increasing order of concentration. The claim "
                                 "holds if no mean exceeds the mean at the previous (lower) concentration by more than {eps}, and fails otherwise. Every "
                                 "concentration in the range needs at least {min_n} replicate values; otherwise the claim cannot be settled.", "train",
                                 "derived from v2:frozen:rule:trend_mc (site -> cell line)"),
    "v2:train:rule:trend_c1": ("Dose-dependent decrease over a stated concentration range: take the mean of `{gr}` over all wells of the drug at each "
                               "concentration tested within the range (both ends included, all plates pooled), in increasing order of concentration. The "
                               "claim holds if no mean exceeds the mean at the previous (lower) concentration by more than {eps}, and fails otherwise. "
                               "Every concentration in the range needs at least {min_n} wells; otherwise the claim cannot be settled.", "train",
                               "derived from v2:frozen:rule:trend_mc (site -> pooled plates)"),
    "v2:train:rule:consistency_line": ("Reproducible across cell lines: first count the cell lines in the table that were tested with the same drug at the same "
                                       "concentration. If fewer than {min_groups} cell lines were tested, the claim cannot be settled, whatever those cell lines "
                                       "show. Otherwise compute the {stat} of {gr_col} for the condition separately for each cell line tested; the claim holds "
                                       "if every such cell line's value satisfies the claimed bound and fails if any cell line's value does not.", "train",
                                       "derived from v2 gen.py CONSISTENCY mc rule (site -> cell line)"),
    "v2:train:rule:consistency_plate": ("Reproducible across plates: first count the plates that tested the same drug at the same concentration. If fewer than "
                                        "{min_groups} plates tested it, the claim cannot be settled, whatever those plates show. Otherwise compute the {stat} of "
                                        "`{gr}` for the condition separately on each plate that tested it; the claim holds if every such plate's value satisfies "
                                        "the claimed bound and fails if any plate's value does not.", "train",
                                        "derived from v2 gen.py CONSISTENCY mc/cp rules (site -> plate)"),
    "v2:train:rule:atleast_line": ("A per-cell-line value is the {stat} of {gr_col} over that cell line's replicate values of the condition; a named cell line "
                                   "that was not tested at the condition is an unsettled part.", "train", "derived from v2 gen.py AT_LEAST_K mc rule (site -> cell line)"),
    "v2:train:rule:atleast_plate": ("A per-plate value is the {stat} of `{gr}` over that plate's wells of the condition; a named plate that did not test the "
                                    "condition is an unsettled part.", "train", "derived from v2 gen.py AT_LEAST_K mc/cp rules (site -> plate)"),
    "v2:train:rule:atleast_lines_compose": ("'In at least k of the n named cell lines' is supported if at least k parts are supported, refuted if more than n - k "
                                            "parts are refuted, and unresolved otherwise.", "train", "derived from v2:frozen:rule:atleast"),
}

NOTE = {"supported": "Under the stated rules, the cited evidence satisfies the claim.",
        "refuted": "Under the stated rules, the cited evidence violates the claim.",
        "unresolved": "Under the stated rules, the cited evidence shows the table cannot settle the claim."}


def text_of(sid: str) -> str:
    if sid in FRAMES:
        return FRAMES[sid]["text"]
    return RULES[sid][0]


RULE_MODE = "frozen"   # set to "train" by the CLI while it builds train-split episodes
TRAIN_RULE_VARIANT = {f"v2:frozen:rule:{k}": f"v2:train:rule:{k}" for k in (
    "level_term_cp", "level_term_gr", "level_brca", "level_mc", "level_cp", "ratio_cp", "netloss", "vehicle", "replicate", "cp_plates")}


def fill(sid: str, used: list | None = None, **slots) -> str:
    """Render a registry string; records its id in `used`. In train mode the frozen v2 rule lines are swapped for their train variants."""
    if RULE_MODE == "train":
        sid = TRAIN_RULE_VARIANT.get(sid, sid)
    if used is not None and sid not in used:
        used.append(sid)
    import string as _s
    t = text_of(sid)
    need = {f for _, f, _, _ in _s.Formatter().parse(t) if f}
    return t.format(**{k: slots[k] for k in need})


def registry_entries(schemas: dict, prompt_mod, extra_desc: dict) -> list:
    """All W4 strings as registry entries (strings/registry.py FIELDS)."""
    out = []
    for sid, f in FRAMES.items():
        if f["pool"] == "frozen":
            note = (f"frozen v2 claim frame; v2 pool: {f['v2pool']}" + ("" if f["v2pool"] == "train" else
                    " (v2 test wording, on the protected list; never used in V3 episodes)") if sid != WRAP else
                    "v2 claim = cap(clause) + '.'; this wrapper reproduces it exactly")
            src = V2SRC + "#clause"
        else:
            note = ("new V3 train frame" if not f["derived"] else
                    f"slot-generalised from frozen {f['derived']} frames (no new phrasing); held-out-operator placeholder, ho_* episodes only")
            src = "assay_lab/v3/v2/code/wording.py#TRAIN_FRAMES"
        out.append({"id": sid, "text": f["text"], "author": AUTHOR, "kind": "claim_frame", "pool": f["pool"], "family": "v2",
                    "claim_type": "WRAP" if sid == WRAP else claim_type_of(f["frame_key"]), "source_file": src,
                    "note": note + f"; frame_key {f['frame_key']}"})
    for sid, (t, pool, src) in RULES.items():
        kind = "lexicon" if ":lex:" in sid else ("description" if ":desc:" in sid else "rule")
        out.append({"id": sid, "text": t, "author": AUTHOR, "kind": kind, "pool": pool, "family": "v2", "claim_type": None,
                    "source_file": src if pool == "frozen" else "assay_lab/v3/v2/code/wording.py#RULES",
                    "note": "frozen v2 builder string" if pool == "frozen" else src})
    for op, words in CMPW.items():
        for w in words:
            out.append({"id": f"v2:frozen:lex:cmpw:{op}:{w}", "text": w, "author": AUTHOR, "kind": "lexicon", "pool": "frozen", "family": "v2",
                        "claim_type": None, "source_file": V2SRC + "#CMPW", "note": f"comparison word for {op}"})
    for op, w in CMP_RULE.items():
        out.append({"id": f"v2:frozen:lex:cmprule:{op}", "text": w, "author": AUTHOR, "kind": "lexicon", "pool": "frozen", "family": "v2",
                    "claim_type": None, "source_file": V2SRC + "#CMP_RULE", "note": f"rule wording for {op}"})
    for w in TERM_RANGE:
        out.append({"id": f"v2:frozen:lex:term:{w}", "text": w, "author": AUTHOR, "kind": "lexicon", "pool": "frozen", "family": "v2",
                    "claim_type": None, "source_file": V2SRC + "#TERMS", "note": f"term word; range {TERM_RANGE[w]}"})
    for v, t in NOTE.items():
        out.append({"id": f"v2:frozen:note:{v}", "text": t, "author": AUTHOR, "kind": "protocol", "pool": "frozen", "family": "v2",
                    "claim_type": None, "source_file": "assay_lab/v2/sft/make_v2sft.py#NOTE", "note": "verdict-turn note (assistant target)"})
    for name in ("PREAMBLE", "MENU", "FORMAT"):
        out.append({"id": f"v2:frozen:prompt:{name}", "text": getattr(prompt_mod, name), "author": AUTHOR, "kind": "protocol", "pool": "frozen",
                    "family": "v2", "claim_type": None, "source_file": "assay_lab/v2/code/prompt.py", "note": "first-prompt section (byte-identical copy)"})
    for sn, S in schemas.items():
        new = sn in extra_desc
        out.append({"id": f"v2:{'train' if new else 'frozen'}:desc:schema:{sn}", "text": S["description"], "author": AUTHOR, "kind": "description",
                    "pool": "train" if new else "frozen", "family": "v2", "claim_type": None,
                    "source_file": "assay_lab/v3/v2/code/grammar.py#SCHEMAS" if new else GRAMSRC + "#SCHEMAS",
                    "note": extra_desc.get(sn, "frozen v2 schema description")})
        for c in S["columns"]:
            cid = f"v2:{'train' if new else 'frozen'}:desc:col:{sn}:{c['name']}"
            out.append({"id": cid, "text": c["desc"], "author": AUTHOR, "kind": "description", "pool": "train" if new else "frozen",
                        "family": "v2", "claim_type": None, "source_file": GRAMSRC + "#SCHEMAS" if not new else "assay_lab/v3/v2/code/grammar.py#SCHEMAS",
                        "note": "column description" + (" (held-out schema variant, ho_* only)" if new else "")})
    return out


def cap(s: str) -> str:
    return s[0].upper() + s[1:]
