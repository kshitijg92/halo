"""V3 kill-test generator (W5): mechanics M1 (protocol document), M2 (budget pressure), M3 growth-QC and M4 (compute the statistic),
regenerated under the V3 unit ledger. Library used by assay_lab/v3/kill/gen.py (CLI) and report.py.

This file replaces the copied v2 kill generator. engine.py, kengine.py, koracle.py, kprompt.py, prompt.py, grammar.py and gen.py in this
folder are byte-identical copies of assay_lab/v2/kill/code/ (the frozen env, scorer and pilot helpers); they are loaded here by file path
so the CLI's own name (gen.py) cannot shadow the pilot's gen.py.

Sources: BRCA canon (assay_lab/v2/data/canon_brca.json), lines filtered by the V3 ledger label of the split; Cell Painting train plates
(assay_lab/v3/v2/data/canon_cp_train.json, W4; JUMP-MOA Stain3 plates only, train split only). CP dev data is never opened.
Every prompt string comes from the template table S (registered in strings/registry.d/kill.jsonl); each episode logs the templates it
rendered (strings_render) and its claim_render."""
from __future__ import annotations

import bisect
import hashlib
import importlib.util
import itertools
import json
import math
import random
import statistics
import sys
from collections import Counter, OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent            # assay_lab/v3/kill/code
KILL3 = HERE.parent
V3 = KILL3.parent
ROOT = V3.parents[1]
if str(V3) not in sys.path:
    sys.path.insert(0, str(V3))
import guard  # noqa: E402

guard.install()
sys.dont_write_bytecode = True


def _load(name, path):
    if name in sys.modules and getattr(sys.modules[name], "__file__", None) == str(path):
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


E = _load("engine", HERE / "engine.py")
G = _load("grammar", HERE / "grammar.py")
P = _load("prompt", HERE / "prompt.py")
GN = _load("gen", HERE / "gen.py")
KP = _load("kprompt", HERE / "kprompt.py")
KE = _load("kengine", HERE / "kengine.py")
KO = _load("koracle", HERE / "koracle.py")
LG = _load("ledger", V3 / "ledger" / "ledger.py")
RG = _load("registry", V3 / "strings" / "registry.py")
AX = _load("axes", V3 / "contract" / "axes.py")

BRCA_FILE = ROOT / "assay_lab/v2/data/canon_brca.json"
CP_FILE = V3 / "v2/data/canon_cp_train.json"
FROZEN_FILES = ["engine.py", "kengine.py", "koracle.py", "kprompt.py", "prompt.py", "grammar.py", "gen.py"]
MAX_ROW_CHARS = 9800          # 2,800 estimated tokens at chars/3.5
CTX_B = {"extra": {}, "margin_abs": {"GR": 0.05}, "ratio_margin": 0.05}
CTX_C = {"extra": {"imaging": "original"}, "margin_abs": {"activity": 0.1}, "ratio_margin": 0.08}
mean = statistics.fmean
MECH_AXIS = {"M1": "M1", "M2": "M2", "M3": "M3_growth_qc", "M4": "M4"}

# extra schemas (this process only; same column objects as the frozen brca_long)
G.SCHEMAS["brca_counts"] = {"name": "brca_counts", "layout": "long",
                            "description": ("Dose-response cell counts from the HMS LINCS breast-cancer cell-line profiling screen (one site, 72 h drug "
                                            "exposure). One row per replicate measurement of a (cell line, drug, concentration) condition. GR values "
                                            "are not stored in this export; they are computed from the counts (see the measurement rules)."),
                            "columns": [c for c in G.SCHEMAS["brca_long"]["columns"] if c["name"] != "GRvalue"]}
G.SCHEMAS["brca_gr"] = {"name": "brca_gr", "layout": "long", "description": G.SCHEMAS["brca_long"]["description"],
                        "columns": [c for c in G.SCHEMAS["brca_long"]["columns"] if c["dim"] in ("line", "agent", "dose", "rep", "GR")]}

# =================================================================== strings (single source for every prompt string)
S = OrderedDict()
SRC = {"kgen": "assay_lab/v2/kill/code/kgen.py", "gen": "assay_lab/v2/kill/code/gen.py", "kprompt": "assay_lab/v2/kill/code/kprompt.py",
       "prompt": "assay_lab/v2/kill/code/prompt.py", "grammar": "assay_lab/v2/kill/code/grammar.py", "koracle": "assay_lab/v2/kill/code/koracle.py",
       "new": "assay_lab/v3/kill/code/kgen.py"}
LOG: list = []


def esc(t):
    return t.replace("{", "{{").replace("}", "}}")


def reg(sid, text, kind, pool, ct, src, note=""):
    assert sid not in S, sid
    S[sid] = {"id": "kill:" + sid, "text": text, "author": "agent-code:claude", "kind": kind, "pool": pool, "family": "kill",
              "claim_type": ct, "source_file": SRC[src], "note": note}


def R(sid, **slots):
    e = S[sid]
    need = sorted(RG.slots_of(e["text"]))
    sl = {k: slots[k] for k in need}
    txt = RG.render(e["text"], sl)
    LOG.append({"string_id": e["id"], "slots": sl})
    return txt


# ---- frozen prompt blocks (kprompt.py / prompt.py)
reg("fz:first_prompt", "{pre}\n\n## Claim\n{claim}\n\n## Case\n{desc}\n\n{menu}\n\n{fmt}", "description", "frozen", "all", "prompt",
    "first_prompt layout (prompt.py / kprompt.py)")
reg("fz:preamble", esc(P.PREAMBLE), "description", "frozen", "all", "prompt")
reg("fz:preamble_m1", esc(KP.PRE_M1), "description", "frozen", "M1", "kprompt")
reg("fz:menu", esc(P.MENU), "description", "frozen", "all", "prompt")
reg("fz:menu_m1", esc(KP.MENU_M1), "description", "frozen", "M1", "kprompt")
reg("fz:menu_m4", esc(KP.MENU_M4), "description", "frozen", "M4", "kprompt")
reg("fz:format", esc(P.FORMAT), "description", "frozen", "all", "prompt")
reg("fz:format_m4", esc(KP.FORMAT_M4), "description", "frozen", "M4", "kprompt")
# ---- schema text (grammar.py; brca_counts from kgen.py)
reg("fz:schema:brca", esc(G.SCHEMAS["brca_long"]["description"]), "description", "frozen", "all", "grammar")
reg("fz:schema:brca_counts", esc(G.SCHEMAS["brca_counts"]["description"]), "description", "frozen", "M4", "kgen")
reg("fz:schema:cp_long", esc(G.SCHEMAS["cp_long"]["description"]), "description", "frozen", "all", "grammar")
for _c in G.SCHEMAS["brca_long"]["columns"] + G.SCHEMAS["cp_long"]["columns"]:
    reg(f"fz:col:{_c['name']}", esc(_c["desc"]), "description", "frozen", "all", "grammar", "column description")
reg("fz:unit:uM", "; unit uM (micromolar)", "description", "frozen", "all", "grammar")
reg("fz:col_line", "- `{name}` ({kind}{unit}): {desc}", "description", "frozen", "all", "kgen", "describe() column line")
reg("fz:columns", "Columns:", "description", "frozen", "all", "kgen")
reg("fz:budget", "Inspection budget: {budget_units} and at most {action_units}; after the last action (or when the budget is spent) you get "
                 "one free verdict turn.", "description", "frozen", "all", "kgen", "budget_line()")
reg("fz:hdr:rules", "## Measurement rules (how this claim is judged)", "description", "frozen", "all", "kgen")
reg("fz:hdr:general", "## General rules", "description", "frozen", "M1", "kgen")
reg("fz:hdr:toc", "## Protocol document (sections; read one with inspect protocol, cost 1 each)", "description", "frozen", "M1", "kgen")
reg("fz:toc_line", "- Section {id}: {title}", "description", "frozen", "M1", "kgen")
reg("fz:bullet", "- {x}", "description", "frozen", "all", "kgen")
# ---- frozen rules (gen.py / kgen.py)
for _i, _t in enumerate(GN.GENERAL):
    reg(f"fz:rule:general{_i + 1}", esc(_t), "rule", "frozen", "all", "gen")
reg("fz:rule:units", esc(GN.UNITS), "rule", "frozen", "all", "gen")
reg("fz:rule:compose", esc(GN.COMPOSE), "rule", "frozen", "M2", "gen")
reg("fz:rule:atleast_lines", esc(GN.ATLEAST.replace("sites or plates", "cell lines")), "rule", "frozen", "M2", "kgen")
reg("fz:rule:cp_plates", esc(GN.CP_PLATES), "rule", "frozen", "all", "gen")
reg("fz:rule:m1_pointer", "The measurement rules for the claim's terms are defined in the protocol document below, not here.", "rule", "frozen",
    "M1", "kgen")
reg("fz:rule:level_brca", "A claim about the GR value of a (cell line, drug, dose) condition is judged on the {stat} of `GRvalue` over all of "
                          "that condition's replicate values.", "rule", "frozen", "all", "gen", "rule_lines LEVEL brca")
reg("fz:rule:ratio_vehicle", esc(
    "Effect relative to the vehicle control: the relative cell count is the mean of `cell_count` over the condition's rows divided by "
    "the mean of `cell_count__ctrl` over the same rows. 'Cuts cell number by at least X%' means a relative cell count of at most 1 - X/100; "
    "'at most P% of the control count' means at most P/100. The negated forms are the complements: 'lowers cell number by "
    "less than X%' means a relative cell count above 1 - X/100 (including no reduction at all), and 'keeps / leaves more "
    "than P%' means above P/100."), "rule", "frozen", "all", "gen", "rule_lines CTRL_RATIO vehicle")
reg("fz:rule:netloss", esc(
    "Net cell loss: compare the mean of `cell_count` over the condition's rows with the mean of `cell_count__time0` over the same rows. "
    "The population shrank (net loss) if the first is below the second, i.e. their ratio is below 1; 'no net loss' or 'does "
    "not fall below the starting / time-zero count' means the ratio is 1 or more; a claim about a fraction of the time-zero "
    "size uses that ratio."), "rule", "frozen", "all", "gen", "rule_lines CTRL_RATIO netloss")
reg("fz:rule:replicate", "Replicate agreement: replicates agree when the range (largest minus smallest) of `GRvalue` over the condition's "
                         "replicate values is at most {delta}. A replicate claim needs at least {min_n} replicate rows; with fewer it cannot "
                         "be settled.", "rule", "frozen", "all", "gen", "rule_lines REPLICATE brca")
reg("fz:rule:cp_ratio", "Activity relative to the negative control: the {stat} of `activity` over the compound's wells on a plate divided by "
                        "the {stat} of `activity` over the negative-control wells (`role` = negative control) of the same plate and imaging run.",
    "rule", "frozen", "all", "gen", "rule_lines CTRL_RATIO cp")
reg("fz:rule:cp_level", "A claim about a compound's activity on a plate is judged on the {stat} of `activity` over that compound's wells on "
                        "that plate.", "rule", "frozen", "all", "gen", "rule_lines LEVEL cp")
reg("fz:rule:gr_formula", esc(
    "GR from counts: for one replicate row, GR = 2 ^ ( log2(cell_count / cell_count__time0) / log2(cell_count__ctrl / "
    "cell_count__time0) ) - 1. The condition's GR is the mean of this per-row GR over the condition's replicate rows."),
    "rule", "frozen", "M4", "kgen", "GR_FORMULA")
reg("fz:rule:gr_cmp", "'At most' T means the condition's GR is at most T; 'above' T means strictly greater.", "rule", "frozen", "M4", "kgen")
reg("fz:rule:kofn_value", "A per-line value is that line's relative cell count: the mean of `cell_count` over the line's rows of the condition "
                          "divided by the mean of `cell_count__ctrl` over the same rows. 'Leaves at most P% of the vehicle-control count' "
                          "means a relative cell count at most P/100; 'more than P%' means above P/100. A named line that did not test the "
                          "condition is an unsettled part.", "rule", "frozen", "M2", "kgen", "k-of-n per-line rule (held-out AT_LEAST_K)")
# ---- new rules (train pool)
reg("rule:polarity", "A claim that a condition is not potent, not inactive, not cytotoxic, does not strongly inhibit, or is not reproducible "
                     "is supported when the protocol's call fails, refuted when the call holds, and cannot be settled when the call cannot be "
                     "made.", "rule", "train", "M1", "new")
reg("rule:compose3", "Claims with several parts: an 'and' claim (all of the parts hold) is supported only if every part is supported, "
                     "refuted if any part is refuted, and unresolved otherwise; an 'or' claim (at least one part holds) is supported if any "
                     "part is supported, refuted only if every part is refuted, and unresolved otherwise.", "rule", "train", "M2", "new")
reg("rule:lines_in_table", "Cell lines in this table: {lines}.", "rule", "train", "M2", "new")
reg("rule:doses_in_table", "Concentrations in this table (uM): {doses}.", "rule", "train", "M2", "new")
reg("rule:plates_in_table", "Plates in this table: {plates}.", "rule", "train", "M2", "new")
reg("rule:qc_ratio", "Control-growth QC: GR values and comparisons with the vehicle control are valid only if the vehicle-control wells grew "
                     "enough. A condition passes QC only if the mean of `cell_count__ctrl` over its rows is at least {q} times the mean of "
                     "`cell_count__time0` over the same rows. A claim about a condition that fails QC cannot be settled, so a verdict that "
                     "uses a condition's values needs its QC status.", "rule", "train", "M3", "new", "templated threshold (old GROWTH_QC had 2.0)")
reg("rule:qc_doublings", "Control-growth QC: GR values and comparisons with the vehicle control are valid only if the vehicle-control wells "
                         "completed at least {d} population doublings, i.e. log2(mean `cell_count__ctrl` / mean `cell_count__time0`, over the "
                         "condition's rows) is at least {d}. A claim about a condition that fails QC cannot be settled, so a verdict that uses "
                         "a condition's values needs its QC status.", "rule", "train", "M3", "new")
reg("rule:qc_percent", "Control-growth QC: GR values and comparisons with the vehicle control are valid only if the mean of "
                       "`cell_count__ctrl` over the condition's rows exceeds the mean of `cell_count__time0` over the same rows by at least "
                       "{p}%. A claim about a condition that fails QC cannot be settled, so a verdict that uses a condition's values needs its "
                       "QC status.", "rule", "train", "M3", "new")
reg("rule:min_rows", "A call needs at least {m} replicate rows for the condition; with fewer rows it cannot be settled.", "rule", "train",
    "M4", "new")
reg("rule:pooled", "A claim about all tested concentrations of an agent in a cell line is judged on the mean of `GRvalue` over every "
                   "replicate row of that (cell line, agent) pair in this table, at every concentration.", "rule", "train", "M4", "new")
reg("rule:cp_level_m4", "A claim about a compound's activity on a plate is judged on the {stat} of `activity` over that compound's wells on "
                        "that plate (original imaging run).", "rule", "train", "M4", "new")

# ---- M1 protocol sections (kind protocol). v1 = frozen kgen.py m1_protocol text; v2 = new shorter text (train).
reg("m1:title:scope", "Scope and data handling", "protocol", "frozen", "M1:protocol", "kgen", "section title")
reg("m1:title:rep", "Replicate agreement", "protocol", "frozen", "M1:protocol", "kgen", "section title")
reg("m1:title:pot", "Potency and inactivity calls", "protocol", "frozen", "M1:protocol", "kgen", "section title")
reg("m1:title:cnt", "Strong inhibition and cytotoxicity (cell counts)", "protocol", "train", "M1:protocol", "new",
    "replaces the old title the auditors flagged (it did not mention inhibition)")
reg("m1:title:qc", "Plate QC and exclusions", "protocol", "frozen", "M1:protocol", "kgen", "section title")
reg("m1:title:am", "Amendments (take precedence over sections 1-5 where they apply)", "protocol", "frozen", "M1:protocol", "kgen")
reg("m1:sec:scope:1", esc(
    "This protocol governs claims about the breast-cancer cell-line dose-response table (72 h drug exposure, one row per replicate "
    "measurement). `GRvalue` is the growth-rate-normalised response: 1 = growth as in the vehicle control, 0 = no net growth, below 0 = "
    "net cell loss. `cell_count`, `cell_count__ctrl` and `cell_count__time0` are the viable-cell count of the treated well, the mean count "
    "of the plate's vehicle-control wells at the end of treatment, and the count at the time of drug addition. A claim about a "
    "concentration refers to the tested concentration within 1%; values are reported to 4 significant figures."),
    "protocol", "frozen", "M1:protocol", "kgen")
reg("m1:sec:scope:2", "Applies to claims about the breast-cancer dose-response table (72 h drug exposure; one row per replicate). A claimed "
                      "concentration means the tested concentration within 1%. Where this protocol says a call cannot be made, the claim cannot "
                      "be settled.", "protocol", "train", "M1:protocol", "new")
reg("m1:sec:rep:1", "Replicates of a condition agree (the replicate measurements are 'reproducible') when the range (largest minus smallest) "
                    "of `GRvalue` over the condition's replicate values is at most {delta}. A reproducibility call needs at least {min_rep} "
                    "replicate values; with fewer it cannot be made.", "protocol", "frozen", "M1:protocol", "kgen")
reg("m1:sec:rep:2", "'Reproducible': the range (largest minus smallest) of `GRvalue` over the condition's replicate rows is at most {delta}. "
                    "The call needs at least {min_rep} replicate values; with fewer it cannot be made.", "protocol", "train", "M1:protocol", "new")
reg("m1:sec:pot:1", "A condition is 'potent' when the {st} of `GRvalue` over its replicate values is at or below {T_pot}. It is 'inactive' "
                    "when the {st} of `GRvalue` over its replicate values is at or above {T_inact}. A potency or inactivity call needs at "
                    "least {min_call} replicate values; with fewer it cannot be made.", "protocol", "frozen", "M1:protocol", "kgen")
reg("m1:sec:pot:2", "'Potent': the {st} of `GRvalue` over the condition's replicate values is at or below {T_pot}. 'Inactive': that {st} is "
                    "at or above {T_inact}. Either call needs at least {min_call} replicate values; with fewer it cannot be made.",
    "protocol", "train", "M1:protocol", "new")
reg("m1:sec:cnt:1", "Relative cell count = mean of `cell_count` / mean of `cell_count__ctrl` over the condition's rows. A condition 'strongly "
                    "inhibits' growth (relative to vehicle) when its relative cell count is at or below {P_inhib}. A condition is 'cytotoxic' "
                    "when the mean of `cell_count` over its rows is below {c_tox} times the mean of `cell_count__time0` over the same rows. "
                    "These calls need at least {min_call} replicate rows; with fewer they cannot be made.", "protocol", "frozen",
    "M1:protocol", "kgen")
reg("m1:sec:cnt:2", "'Strongly inhibits' (relative to vehicle): mean `cell_count` / mean `cell_count__ctrl` over the condition's rows is at or "
                    "below {P_inhib}. 'Cytotoxic': mean `cell_count` is below {c_tox} times mean `cell_count__time0` over the same rows. Both "
                    "calls need at least {min_call} replicate rows; with fewer they cannot be made.", "protocol", "train", "M1:protocol", "new")
reg("m1:sec:qc:1", "Plates that failed plate QC were removed before export, so every row in this table passed QC and no further exclusions "
                   "apply. Replicate numbers are assigned within a condition in plate order and carry no other meaning.", "protocol", "frozen",
    "M1:protocol", "kgen")
reg("m1:sec:qc:2", "Failed plates were removed before export, so every row passed plate QC. Any further validity checks are set by amendment. "
                   "Replicate numbers carry no meaning beyond order.", "protocol", "train", "M1:protocol", "new")
reg("m1:sec:am:1", "Amendments take precedence over sections 1-5 wherever they apply; an amendment applies only to the agents, cell lines or "
                   "concentrations it names.", "protocol", "frozen", "M1:protocol", "kgen")
reg("m1:sec:am:2", "Amendments override sections 1-5 where they apply; each applies only to the agents, cell lines or concentrations it "
                   "names.", "protocol", "train", "M1:protocol", "new")
reg("m1:am:entry", "A{n} ({date}): {text}", "protocol", "frozen", "M1:protocol", "kgen", "amendment entry layout")
reg("m1:am:param", "For {tgt}, {pname} is {value} instead of the value given there.", "protocol", "frozen", "M1:protocol", "kgen",
    "m1_amend_text numeric")
reg("m1:am:stat", "For {tgt}, potency and inactivity calls (section {s}) use the {value} GRvalue instead of the statistic given there.",
    "protocol", "train", "M1:protocol", "new", "section number is now a slot (sections are shuffled)")
reg("m1:am:qc_ratio", "For {tgt}, a call is valid only if the mean of `cell_count__ctrl` over the condition's rows is at least {q} times the "
                      "mean of `cell_count__time0` over the same rows; otherwise the claim cannot be settled.", "protocol", "train",
    "M1:protocol", "new")
reg("m1:am:qc_doublings", "For {tgt}, a call is valid only if the vehicle-control wells completed at least {d} population doublings "
                          "(log2 of mean `cell_count__ctrl` / mean `cell_count__time0` over the condition's rows); otherwise the claim cannot "
                          "be settled.", "protocol", "train", "M1:protocol", "new")
for _k, _t in {"T_pot": "the potency cut-off of section {s}", "T_inact": "the inactivity cut-off of section {s}",
               "min_call": "the minimum number of replicate values for the calls of sections {s} and {s2}",
               "P_inhib": "the strong-inhibition cut-off for the relative cell count in section {s}",
               "c_tox": "the cytotoxicity cut-off for the end-count / time-zero-count ratio in section {s}",
               "delta": "the replicate-agreement tolerance of section {s}",
               "min_rep": "the minimum number of replicate values for a replicate-agreement call in section {s}"}.items():
    reg(f"m1:pname:{_k}", _t, "protocol", "train", "M1:protocol", "new", "parameter name (old PNAME with the section as a slot)")
for _k, _t in {"agent": "the agent {x}", "agents": "the agents {x}", "line": "the cell line {x}", "lines": "the cell lines {x}",
               "below": "concentrations below {c} µM", "above": "concentrations of {c} µM and above"}.items():
    reg(f"m1:tgt:{_k}", _t, "protocol", "frozen", "M1:protocol", "kgen", "m1_target_text")

# ---- claim frames.  ct = registry claim_type (mechanic:subtype); first char of each standalone frame is a capital or a capitalised slot.
FRAMES = {}


def frame(ct, fid, text, pool, src, tags=()):
    reg(f"frame:{ct}:{fid}", text, "claim_frame", pool, ct, src)
    FRAMES.setdefault(ct, []).append((f"frame:{ct}:{fid}", set(tags)))


# M1 terms (standalone sentences). pos/neg tags.
for _t, _fs in {
    "potent": [("f1", "{A} is potent against {L} at {D}.", "frozen", "pos"),
               ("n1", "At {D}, {A} is potent in {L} cells.", "train", "pos"),
               ("n2", "{A} at {D} qualifies as potent against {L}.", "train", "pos"),
               ("n3", "In {L}, {A} at {D} meets the protocol's definition of potent.", "train", "pos"),
               ("n4", "Under the lab protocol, {A} is potent against {L} at {D}.", "train", "pos"),
               ("x1", "{A} is not potent against {L} at {D}.", "train", "neg"),
               ("x2", "At {D}, {A} does not qualify as potent in {L} cells.", "train", "neg"),
               ("x3", "In {L}, {A} at {D} falls short of the protocol's definition of potent.", "train", "neg")],
    "inactive": [("f1", "{A} is inactive in {L} at {D}.", "frozen", "pos"),
                 ("n1", "At {D}, {A} is inactive against {L} cells.", "train", "pos"),
                 ("n2", "{A} at {D} counts as inactive in {L}.", "train", "pos"),
                 ("n3", "In {L}, {A} at {D} meets the protocol's definition of inactive.", "train", "pos"),
                 ("n4", "Under the lab protocol, {A} is inactive in {L} at {D}.", "train", "pos"),
                 ("x1", "{A} is not inactive in {L} at {D}.", "train", "neg"),
                 ("x2", "At {D}, {A} does not count as inactive in {L} cells.", "train", "neg"),
                 ("x3", "In {L}, {A} at {D} falls short of the protocol's definition of inactive.", "train", "neg")],
    "cytotoxic": [("f1", "{A} at {D} is cytotoxic to {L} cells.", "frozen", "pos"),
                  ("n1", "At {D}, {A} is cytotoxic to {L}.", "train", "pos"),
                  ("n2", "{A} is cytotoxic in {L} at {D}.", "train", "pos"),
                  ("n3", "In {L} cells, {A} at {D} meets the protocol's definition of cytotoxic.", "train", "pos"),
                  ("n4", "Under the lab protocol, {A} at {D} counts as cytotoxic for {L}.", "train", "pos"),
                  ("x1", "{A} at {D} is not cytotoxic to {L} cells.", "train", "neg"),
                  ("x2", "At {D}, {A} does not qualify as cytotoxic in {L}.", "train", "neg"),
                  ("x3", "In {L} cells, {A} at {D} falls short of the protocol's definition of cytotoxic.", "train", "neg")],
    "inhibitory": [("f1", "{A} at {D} strongly inhibits {L} growth relative to vehicle.", "frozen", "pos"),
                   ("n1", "At {D}, {A} strongly inhibits {L} growth relative to the vehicle control.", "train", "pos"),
                   ("n2", "Relative to vehicle, {A} at {D} strongly inhibits the growth of {L}.", "train", "pos"),
                   ("n3", "In {L}, {A} at {D} meets the protocol's definition of strong inhibition relative to vehicle.", "train", "pos"),
                   ("n4", "Under the lab protocol, {A} at {D} strongly inhibits {L} relative to vehicle.", "train", "pos"),
                   ("x1", "{A} at {D} does not strongly inhibit {L} growth relative to vehicle.", "train", "neg"),
                   ("x2", "At {D}, {A} does not strongly inhibit {L} relative to the vehicle control.", "train", "neg"),
                   ("x3", "In {L}, {A} at {D} falls short of the protocol's definition of strong inhibition.", "train", "neg")],
    "reproducible": [("f1", "The replicate GR measurements of {L} with {A} at {D} are reproducible.", "frozen", "pos"),
                     ("n1", "{L} replicates treated with {A} at {D} are reproducible.", "train", "pos"),
                     ("n2", "The replicate GR values for {A} at {D} in {L} are reproducible under the protocol.", "train", "pos"),
                     ("n3", "At {D}, the {A} replicates in {L} meet the protocol's definition of reproducible.", "train", "pos"),
                     ("x1", "The replicate GR measurements of {L} with {A} at {D} are not reproducible.", "train", "neg"),
                     ("x2", "{L} replicates treated with {A} at {D} are not reproducible.", "train", "neg"),
                     ("x3", "At {D}, the {A} replicates in {L} fall short of the protocol's definition of reproducible.", "train", "neg")]}.items():
    for _fid, _txt, _pool, _tag in _fs:
        frame(f"M1:{_t}", _fid, _txt, _pool, "kgen" if _pool == "frozen" else "new", (_tag,))

# atom clause frames (used inside compositions and, if tagged "init", as the first clause). Tags: cmp kind, init.
for _ct, _fs in {
    "atom:level": [("f1", "{A} at {D} brings the {st} GR value of {L} {cw} {T}", "frozen", ("init",)),
                   ("f2", "{L} cells treated with {A} at {D} have a {st} GR value {cw} {T}", "frozen", ("init",)),
                   ("n1", "{L} shows a {st} GR value {cw} {T} with {A} at {D}", "train", ("init",)),
                   ("n2", "{A} ({D}) leaves {L} with a {st} GR value {cw} {T}", "train", ("init",)),
                   ("n3", "the {st} GR value of {L} with {A} at {D} is {cw} {T}", "train", ())],
    "atom:ratio": [("f1", "{A} at {D} cuts {L} cell numbers by at least {X}% relative to vehicle", "frozen", ("init", "le")),
                   ("n3", "{L} cells exposed to {A} at {D} end at {P}% or less of their vehicle-control count", "train", ("init", "le")),
                   ("f3", "{A} ({D}) reduces {L} cell counts by less than {X}% versus the vehicle control", "frozen", ("init", "gt")),
                   ("n4", "{L} cells exposed to {A} at {D} retain over {P}% of their vehicle-control count", "train", ("init", "gt")),
                   ("n1", "{A} at {D} leaves {L} at most {P}% of its vehicle-control cell count", "train", ("init", "le")),
                   ("n2", "{L} keeps more than {P}% of its vehicle-control count under {A} at {D}", "train", ("init", "gt"))],
    "atom:netloss": [("f1", "{A} at {D} is cytotoxic to {L}: fewer cells remain after treatment than were present at time zero", "frozen",
                      ("init", "lt")),
                     ("f2", "with {A} at {D}, the {L} population ends below its time-zero size", "frozen", ("lt",)),
                     ("f3", "with {A} at {D}, the {L} population does not fall below its time-zero size", "frozen", ("ge",)),
                     ("f4", "{A} ({D}) causes no net loss of {L} cells relative to time zero", "frozen", ("init", "ge")),
                     ("n1", "{A} at {D} drives the {L} count under its time-zero value", "train", ("init", "lt")),
                     ("n2", "{L} cells stay at or above their time-zero count with {A} at {D}", "train", ("init", "ge"))],
    "atom:replicate": [("f1", "the {A} replicates in {L} at {D} agree to within {dl} GR units", "frozen", ()),
                       ("f2", "replicate GR values for {L} with {A} at {D} are consistent with each other (spread no more than {dl})", "frozen", ()),
                       ("n1", "{L} replicates with {A} at {D} agree to within {dl} GR units", "train", ("init",)),
                       ("n2", "{A} at {D} gives {L} replicate GR values that lie at most {dl} apart", "train", ("init",))],
    "atom:cp_ratio": [("n1", "{pert}'s activity on plate {plate} is at least {T}-fold that of the plate's negative-control wells", "train", ("init", "ge")),
                      ("n2", "{pert}'s activity on plate {plate} is below {T}-fold that of the plate's negative-control wells", "train", ("init", "lt")),
                      ("n3", "on plate {plate}, the activity of {pert} relative to the negative controls is at least {T}", "train", ("ge",)),
                      ("n4", "on plate {plate}, the activity of {pert} relative to the negative controls is under {T}", "train", ("lt",))],
    "atom:cp_level": [("n1", "{pert}'s {st} activity on plate {plate} is {cw} {T}", "train", ("init",)),
                      ("n2", "on plate {plate}, {pert} shows a {st} activity {cw} {T}", "train", ())],
    "M4:gr_counts": [("f1", "Computed from the cell counts, the mean GR of {L} treated with {A} at {D} is {wt} {T}.", "frozen", ()),
                     ("f2", "{A} at {D} gives {L} a count-derived mean GR {wt} {T}.", "frozen", ()),
                     ("n1", "From the raw counts, {L} with {A} at {D} has a mean GR {wt} {T}.", "train", ())],
    "M4:pooled": [("n1", "Averaged over all {n} tested concentrations, {A} gives {L} a mean GR value {cw} {T}.", "train", ()),
                  ("n2", "Across every tested concentration of {A}, the mean GR value of {L} is {cw} {T}.", "train", ()),
                  ("n3", "{L}'s mean GR value over all {n} concentrations of {A} tested here is {cw} {T}.", "train", ())],
    "M2:kofn": [("f1", "{A} at {D} leaves {wt} {P} of the vehicle-control cell count in at least {k} of the {n} cell lines {nl}.", "frozen", ()),
                ("f2", "In {k} or more of these cell lines ({nl}), {A} ({D}) leaves {wt} {P} of the vehicle-control count.", "frozen", ())],
}.items():
    for _fid, _txt, _pool, _tags in _fs:
        frame(_ct, _fid, _txt, _pool, "gen" if _pool == "frozen" and not _ct.startswith(("M4", "M2")) else ("kgen" if _pool == "frozen" else "new"),
              _tags)
# compositions (P1.. are rendered clauses)
for _ct, _fs in {
    "comp:single": [("n1", "{P1}.", ("init1",))],
    "comp:and2": [("n1", "Both of these hold: {P1}; {P2}.", ()), ("n2", "{P1}, and {P2}.", ("init1",)),
                  ("n3", "Each of the following is true: {P1}; {P2}.", ())],
    "comp:or2": [("n1", "At least one of these holds: {P1}; {P2}.", ()), ("n2", "{P1}, or {P2}.", ("init1",))],
    "comp:and3": [("n1", "All of the following hold: {P1}; {P2}; {P3}.", ()), ("n2", "{P1}; {P2}; and {P3}.", ("init1",))],
    "comp:or3": [("n1", "At least one of the following holds: {P1}; {P2}; {P3}.", ()), ("n2", "{P1}; or {P2}; or {P3}.", ("init1",))],
    "comp:and4": [("n1", "All of the following hold: {P1}; {P2}; {P3}; {P4}.", ())],
    "comp:or4": [("n1", "At least one of the following holds: {P1}; {P2}; {P3}; {P4}.", ())],
}.items():
    for _fid, _txt, _tags in _fs:
        frame(_ct, _fid, _txt, "train", "new", _tags)
# oracle verdict notes (trajectory targets, not prompt text)
reg("note:m1", "Section {ts} defines the term and section {am} lists the amendments; {how}; under the effective rule the claim is {v}.",
    "rule", "train", "M1", "new", "oracle verdict note")
reg("note:m1:applies", "amendment A{n} applies", "rule", "train", "M1", "new", "oracle verdict note part")
reg("note:m1:none", "no amendment applies", "rule", "train", "M1", "new", "oracle verdict note part")
reg("note:m2", "Checked the parts the budget allows; the decisive values settle the claim as {v}.", "rule", "train", "M2", "new")
reg("note:m2:skip", "Skipped the part(s) about a cell line or concentration this table does not list; the parts checked settle the claim as "
                    "{v}.", "rule", "train", "M2", "new")
reg("note:m3", "Control-growth QC {qc} for this condition; under the QC and measurement rules the claim is {v}.", "rule", "train", "M3", "new")
reg("note:m4", "Computed the rule's statistic from the cited rows{extra}; the claim is {v}.", "rule", "frozen", "M4", "koracle",
    "koracle note_for M4")
reg("note:untested", "The condition has no rows in this table, so the claim cannot be settled.", "rule", "train", "all", "new")
reg("note:floor", "The condition has fewer replicate rows than the rule requires, so the claim cannot be settled.", "rule", "train", "all",
    "new")


def frames_for(ct, need=(), avoid=()):
    return [fid for fid, tags in FRAMES[ct] if all(t in tags for t in need) and not any(t in tags for t in avoid)]


def registry_entries():
    return [dict(v) for v in S.values()]


# =================================================================== text helpers
def units_txt(n, w):
    return f"{n} {w}" if n == 1 else f"{n} {w}s"


def join_and(xs):
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def g3(x):
    return GN.g3(x)


def dtext(d, rng):
    return GN.dtext(d, rng)


def pct(x):
    return f"{g3(x * 100)}%"


# =================================================================== sources
class Brca:
    def __init__(self, split):
        d = json.loads(BRCA_FILE.read_text())
        self.origin = d.get("origin")
        lab = LG.load()["brca_lines"]
        self.split = split
        self.by = {}
        for r in d["records"]:
            if lab.get(r["line"]) != split or not (r["agent"][0].isupper() or r["agent"][0].isdigit()):
                continue
            r = dict(r)
            r["dose"] = r.pop("dose_uM")
            self.by.setdefault((r["line"], r["agent"]), []).append(r)
        self.lines = sorted({l for l, _ in self.by})
        self.agents = sorted({a for _, a in self.by})
        self.pairs = sorted(k for k, v in self.by.items() if len({r["dose"] for r in v}) >= 5
                            and not any(GN.near_miss(x, sorted({r["dose"] for r in v})) for x in {r["dose"] for r in v}))
        self.doses = {k: sorted({r["dose"] for r in v}) for k, v in self.by.items()}

    def cond_recs(self, cond):
        return G.sel(self.by.get((cond["line"], cond["agent"]), []), cond)

    def table(self, rng, focus_pairs, n_lines=(1, 2), n_agents=(1, 2), exclude_lines=()):
        L = sorted({l for l, _ in focus_pairs})
        A = sorted({a for _, a in focus_pairs})
        ol = [l for l in self.lines if l not in L and l not in exclude_lines]
        oa = [a for a in self.agents if a not in A]
        Ls = set(L) | set(rng.sample(ol, min(len(ol), rng.randint(*n_lines))))
        As = set(A) | set(rng.sample(oa, min(len(oa), rng.randint(*n_agents))))
        return [r for (l, a), rs in self.by.items() if l in Ls and a in As for r in rs]


class CP:
    """JUMP-MOA Stain3 train plates from W4's canon (train split only). BR00115130 is left out (its DMSO wells fail the plate-QC bound)."""
    BAD = ("BR00115130",)

    def __init__(self):
        d = json.loads(CP_FILE.read_text())
        self.origin = d.get("origin")
        self.recs = []
        for r in d["records"]:
            if r["group"] != "moa3" or r["plate"] in self.BAD:
                continue
            r = dict(r)
            r["imaging"] = r["imaging_run"]
            self.recs.append(r)
        self.plates = sorted({r["plate"] for r in self.recs})
        self.perts = sorted({r["pert"] for r in self.recs if r["role"] == "treatment"})
        self.reimaged = sorted({r["plate"] for r in self.recs if r["imaging"] == "repeat"})
        self.broad = {r["pert"]: r["broad"] for r in self.recs if r["role"] == "treatment"}

    def table(self, plates, with_repeat=True, perts=None):
        keep = {(p, "original") for p in plates} | ({(p, "repeat") for p in plates} if with_repeat else set())
        return [r for r in self.recs if (r["plate"], r["imaging"]) in keep and (perts is None or r["role"] != "treatment" or r["pert"] in perts)]


# =================================================================== tables (permuted columns, compact storage)
def permuted_schema(sn, split, rng):
    S_ = G.SCHEMAS[sn]
    names = [c["name"] for c in S_["columns"]]
    want = "train" if split == "train" else "heldout"
    for _ in range(500):
        order = names[:]
        rng.shuffle(order)
        if AX.generic_order_class(sn, order) == want:
            break
    else:
        raise RuntimeError("no column order")
    cols = {c["name"]: c for c in S_["columns"]}
    return {"name": sn, "layout": S_["layout"], "description": S_["description"], "columns": [dict(cols[n]) for n in order]}, order


def render_table(sn, schema, recs):
    rows, _ = G.render(sn, recs)
    names = [c["name"] for c in schema["columns"]]
    return {"schema": schema, "rows": [[r[n] for n in names] for r in rows], "rids": [r["rid"] for r in recs]}


def table_obj(t):
    names = [c["name"] for c in t["schema"]["columns"]]
    rows = [dict(zip(names, a)) for a in t["rows"]]
    cells = {}
    for i, (rid, r) in enumerate(zip(t["rids"], rows)):
        for c in t["schema"]["columns"]:
            if c["kind"] == "measure" and r[c["name"]] is not None:
                cells[(i, c["name"])] = f"{rid}|{c['dim']}"
    return E.Table(t["schema"], rows, cells)


def make_env(public, table):
    return KE.KEnv(public, table_obj(table))


# =================================================================== description and prompt
def describe(schema, sn, budget, max_actions, rules, header="fz:hdr:rules", tail=None):
    lines = [R("fz:schema:brca" if sn in ("brca_long", "brca_gr") else f"fz:schema:{sn}"), "", R("fz:columns")]
    for c in schema["columns"]:
        lines.append(R("fz:col_line", name=c["name"], kind=c["kind"], unit=R("fz:unit:uM") if c.get("unit") else "",
                       desc=R(f"fz:col:{c['name']}")))
    lines += ["", R("fz:budget", budget_units=units_txt(budget, "cost unit"), action_units=units_txt(max_actions - 1, "action")), "", R(header)]
    lines += [R("fz:bullet", x=x) for x in rules]
    if tail:
        lines += [""] + tail
    return "\n".join(lines)


def first_prompt(mech, claim, desc):
    pre = R("fz:preamble_m1") if mech == "M1" else R("fz:preamble")
    menu = R({"M1": "fz:menu_m1", "M4": "fz:menu_m4"}.get(mech, "fz:menu"))
    fmt = R("fz:format_m4") if mech == "M4" else R("fz:format")
    p = R("fz:first_prompt", pre=pre, claim=claim, desc=desc, menu=menu, fmt=fmt)
    assert p == KP.first_prompt(mech, claim, desc)
    return p


def render_claim(parts, comp_ct, rng, first_needs_init=True):
    """parts: list of (claim_type, slots, need_tags). -> (claim text, claim_render list, pools)."""
    comp_choices = frames_for(comp_ct)
    comp = rng.choice(comp_choices)
    comp_init = "init1" in dict(FRAMES[comp_ct])[comp]
    rend, texts, pools = [], [], []
    for j, (ct, slots, need) in enumerate(parts):
        need = tuple(need) + (("init",) if (j == 0 and comp_init) else ())
        fid = rng.choice(frames_for(ct, need))
        e = S[fid]
        sl = {k: slots[k] for k in sorted(RG.slots_of(e["text"]))}
        texts.append(RG.render(e["text"], sl))
        rend.append({"string_id": e["id"], "slots": sl, "fills": f"P{j + 1}"})
        pools.append(e["pool"])
    ce = S[comp]
    csl = {f"P{j + 1}": t for j, t in enumerate(texts)}
    claim = RG.render(ce["text"], csl)
    pools.append(ce["pool"])
    return claim, [{"string_id": ce["id"], "slots": csl}] + rend, pools


def render_single(ct, slots, rng, need=()):
    fid = rng.choice(frames_for(ct, need))
    e = S[fid]
    sl = {k: slots[k] for k in sorted(RG.slots_of(e["text"]))}
    return RG.render(e["text"], sl), {"string_id": e["id"], "slots": sl}, [e["pool"]]


def check_claim_render(claim, cr):
    reg_ = {v["id"]: v for v in S.values()}
    if isinstance(cr, dict):
        return RG.render(reg_[cr["string_id"]], cr["slots"]) == claim
    head = RG.render(reg_[cr[0]["string_id"]], cr[0]["slots"]) == claim
    return head and all(RG.render(reg_[p["string_id"]], p["slots"]) == cr[0]["slots"][p["fills"]] for p in cr[1:])


# =================================================================== evaluation helpers
def ratio_alts(ca, cb, st="mean"):
    return [[G.pair_key(f"ratio_{st}", ca, cb)], [G.pair_key(f"ratio_{st}", cb, ca)], [G.cell_key(st, ca), G.cell_key(st, cb)]]


def n_alts(rs, measures):
    out = []
    for m in measures:
        _, cc = G.vals_cells(rs, m)
        if cc:
            out.append([G.cell_key("n", cc)])
    return out


def product(lists, cap=300):
    out = []
    for combo in itertools.product(*lists):
        merged = []
        for a in combo:
            for x in a:
                if x not in merged:
                    merged.append(x)
        out.append(merged)
        if len(out) >= cap:
            break
    return out


def where_b(cond, sn="brca_long"):
    return G.where_of(sn, cond)


def qc_ratio(rs):
    vc, cc = G.vals_cells(rs, "ctrl")
    vt, ct = G.vals_cells(rs, "t0")
    return mean(vc) / mean(vt), cc, ct


QC_GRID = {"ratio": [round(1.3 + 0.1 * k, 1) for k in range(48)],
           "doublings": [0.5, 0.6, 0.75, 0.8, 0.9, 1.0, 1.1, 1.2, 1.25, 1.3, 1.4, 1.5, 1.6, 1.7, 1.75, 1.8, 1.9, 2.0, 2.1, 2.2, 2.25, 2.4, 2.5],
           "percent": list(range(30, 520, 10))}


def qc_threshold(form, v):
    return {"ratio": v, "doublings": 2 ** v, "percent": 1 + v / 100}[form]


def pick_qc(rng, q, passing, near, forms=("ratio", "doublings", "percent")):
    """-> (form, grid value, ratio threshold) so the condition passes / fails with a 2% margin; 'near' keeps the margin within 10%."""
    for form in rng.sample(list(forms), len(forms)):
        c = []
        for v in QC_GRID[form]:
            T = qc_threshold(form, v)
            r = q / T if passing else T / q
            if r >= 1.02 and r <= (1.10 if near else 1.45) and (near or r > 1.10):
                c.append(v)
        if c:
            v = rng.choice(c)
            return form, v, qc_threshold(form, v)
    return None


# =================================================================== episode assembly
class Reject(Exception):
    pass


REJ = Counter()   # rejection reasons during generation (dedup hits are counted under "near-duplicate condition")


def finish(mech, split, sn, schema, recs, claim, desc, verdict, alts, plan, budget, max_actions, hidden_extra, public_extra=None):
    used = {x for a in alts for x in a}
    hidden = {"case_id": None, "mech": mech, "split": split, "verdict": verdict, "decisive": alts,
              "fact_cells": {k: v for k, v in G.REG["fact_cells"].items() if k in used},
              "fact_conds": {k: v for k, v in G.REG["fact_conds"].items() if k in used},
              "fact_ngroups": {k: v for k, v in G.REG["fact_ngroups"].items() if k in used},
              "fact_witness": {k: v for k, v in G.REG["fact_witness"].items() if k in used},
              "oracle_actions": plan, "schema": sn, **hidden_extra}
    missing = [x for x in used if not (x in hidden["fact_cells"] or x in hidden["fact_conds"] or x in hidden["fact_ngroups"])]
    if missing:
        raise Reject(f"unregistered facts {missing[:2]}")
    table = render_table(sn, schema, recs)
    public = {"case_id": None, "split": split, "mech": mech, "schema": sn, "claim": claim, "description": desc, "budget": budget,
              "max_actions": max_actions, **(public_extra or {})}
    public["prompt"] = first_prompt(mech, claim, desc)
    return public, hidden, table


def schema_absence_cite(env, cond):
    """A schema observation whose values[col] list lacks the condition's value for that column (scorer rule (c)) -> citation or None."""
    for st in env.trajectory:
        a = st.get("action") if isinstance(st.get("action"), dict) else {}
        if st["kind"] != "action" or a.get("action") != "inspect" or a.get("target") != "schema":
            continue
        for c in env.t.schema["columns"]:
            f = f"values[{c['name']}]"
            if c["kind"] != "key" or c["dim"] not in cond or f not in st["fields"]:
                continue
            vals = E._listed(st["fields"][f])
            if vals is None:
                continue
            v = cond[c["dim"]]
            if c.get("numeric"):
                vv = float(v) * c.get("scale", 1.0)
                hit = any(E._isnum(x) and E.num_match(float(x), vv) for x in vals)
            else:
                hit = any(x.lower() == str(v).strip().lower() for x in vals)
            if not hit:
                return {"ref": st["ref"], "field": f, "value": st["fields"][f]}
    return None


def cite_any(alt, hidden, env, facts, rowcells):
    """koracle.cite_alt, plus absence proofs from a schema listing; groupby group lists are cited only when no schema proof exists."""
    ev = []
    for x in alt:
        if x in facts:
            ref, f, v = facts[x]
            e = {"ref": ref, "field": f, "value": v}
        elif hidden["fact_cells"].get(x) and all(c in rowcells for c in hidden["fact_cells"][x]["cells"]):
            sub = KO.cite_alt([x], hidden, facts, rowcells, ())
            for e in sub:
                if e not in ev:
                    ev.append(e)
            continue
        elif x in hidden["fact_conds"]:
            e = schema_absence_cite(env, hidden["fact_conds"][x])
            if e is None:
                sub = KO.cite_alt([x], hidden, facts, rowcells, env._gb)
                if sub is None:
                    return None
                for e in sub:
                    if e not in ev:
                        ev.append(e)
                continue
        else:
            return None
        if e not in ev:
            ev.append(e)
    return ev


def run_oracle(public, hidden, table, note):
    env = make_env(public, table)
    for a in hidden["oracle_actions"]:
        obs, done, info = env.step(a)
        if info.get("invalid") or done:
            raise Reject(f"oracle action invalid: {obs[:200]}")
    facts, rowcells = KO.observed_index(env)
    ev = None
    for alt in hidden["decisive"]:
        ev = cite_any(alt, hidden, env, facts, rowcells)
        if ev is not None:
            break
    if ev is None:
        raise Reject("no decisive alternative observed")
    verdict = {"action": "verdict", "verdict": hidden["verdict"], "evidence": ev, "note": note}
    env.step(verdict)
    sc = KE.kscore(env.trajectory, hidden, env.t)
    if not sc["strict"]:
        raise Reject(f"oracle not strict {sc}")
    return hidden["oracle_actions"] + [verdict], sc


def replay(public, hidden, table, trajectory):
    """Fresh env, every action parsed from its JSON text as a model reply would be; -> (score, messages)."""
    env = make_env(public, table)
    msgs = [{"role": "user", "content": public["prompt"]}]
    for a in trajectory:
        txt = json.dumps(a, ensure_ascii=False)
        msgs.append({"role": "assistant", "content": txt})
        obs, done, info = env.step(E.parse_action(txt))
        if done:
            break
        msgs.append({"role": "user", "content": obs})
    return KE.kscore(env.trajectory, hidden, env.t), msgs


ROW_TOKEN_CAP = 3000   # exact Qwen3 tokens of the whole multi-turn SFT row (Halo max_length 3,072, kept with a margin)
_HALO = []


def halo_counter():
    """W8a's tools, imported read-only: envs/_common.py (chat.jinja string render, canonical action order) and train/tokens.py (Halo's
    tokenizer wrapper, sha-pinned Qwen3 tokenizer). Needs transformers: run the generator with ~/agentenv-posttraining-lab/.venv/bin/python."""
    if not _HALO:
        for d in (V3 / "envs", V3 / "train"):
            if str(d) not in sys.path:
                sys.path.append(str(d))
        try:
            import _common as WC
            import tokens as WT
            H = WT.Halo()
        except ImportError as e:
            raise SystemExit(f"kill generator: the exact row-length gate needs transformers ({e}); run with "
                             "~/agentenv-posttraining-lab/.venv/bin/python -I -B")
        assert WC.file_sha(WC.TOKDIR / "tokenizer.json") == WT.TOK_SHA
        _HALO.extend([WC, H])
    return _HALO


def exact_row_tokens(msgs, trajectory):
    """Exact token count of the episode's SFT row as W8a renders it (envs/_engine.py sft_rows, multiturn): [user prompt, assistant a1,
    user obs1, ..., assistant verdict] under overnight_assay/chat.jinja, targets as json.dumps(canon_engine_action(a))."""
    WC, H = halo_counter()
    out, k = [], 0
    for m in msgs:
        if m["role"] == "assistant":
            out.append({"role": "assistant", "content": json.dumps(WC.canon_engine_action(trajectory[k]), ensure_ascii=False)})
            k += 1
        else:
            out.append(m)
    assert k == len(trajectory)
    return len(H.tok(WC.chat_jinja_render(out), add_special_tokens=False)["input_ids"])


CHAT_WRAP_CHARS = 18   # chat-template allowance per message (about 5 tokens: role header and end marker)


def row_chars(msgs):
    """chars of each decision row: every message before an assistant turn plus that assistant target, each message counted with
    CHAT_WRAP_CHARS for its chat-template wrapper (kprompt renders only the first user turn; later user turns are the env observations)."""
    out, acc = [], 0
    for m in msgs:
        if m["role"] == "assistant":
            out.append(acc + len(m["content"]) + CHAT_WRAP_CHARS)
        acc += len(m["content"]) + CHAT_WRAP_CHARS
    return out


def try_strict(public, hidden, table, actions, verdict_action):
    """strict score of an arbitrary plan (used for the M2 naive-order check): run actions, cite the first observed alternative."""
    env = make_env(public, table)
    for a in actions:
        obs, done, info = env.step(a)
        if done:
            break
    if env.done:
        return 0
    facts, rowcells = KO.observed_index(env)
    ev = None
    for alt in hidden["decisive"]:
        ev = KO.cite_alt(alt, hidden, facts, rowcells, env._gb)
        if ev is not None:
            break
    if ev is None:
        ev = [{"ref": r_, "field": f, "value": v} for (r_, f, v) in list(facts.values())[:1]] or [{"ref": "x", "field": "x", "value": 0}]
    env.step(dict(verdict_action, evidence=ev))
    return KE.kscore(env.trajectory, hidden, env.t)["strict"]


def plan_shape(plan):
    sig = []
    for a in plan[:-1]:
        if a["action"] == "inspect":
            sig.append(f"inspect:{a['target']}")
        else:
            sig.append(f"{a['action']}:{a.get('name')}")
    return ">".join(sig) + ">verdict"


_CODE_SHA = []


def code_sha():
    if not _CODE_SHA:
        # PORTABLE (sha): the pinned original's value, so generator.code_sha256 and the pinned episode files stay byte-identical; see portable/CODE_MAP.json
        _CODE_SHA.append("0e431304eb981153f76b02692b2b487dec11e040e73cf1b9b36be460663ded71")
    return _CODE_SHA[0]


def env_tag():
    return "kengine@" + hashlib.sha256((HERE / "kengine.py").read_bytes()).hexdigest()[:12]


# =================================================================== common packing
SCHEMA_ACT = {"action": "inspect", "target": "schema"}


def dose_absent_tablewide(recs, d):
    return not any(E.num_match(r["dose"], d) for r in recs)


def absence_route(rng, recs, cond, sn, col, p_schema):
    """One action that proves an untested (line, agent, dose) condition has no rows: the schema's concentration list when the dose is
    absent from the whole table (with probability p_schema), else a groupby of the line-agent pair by concentration."""
    if dose_absent_tablewide(recs, cond["dose"]) and rng.random() < p_schema:
        return SCHEMA_ACT, "schema"
    w = {k: v for k, v in G.where_of(sn, cond).items() if k != G.colname(sn, "dose")["name"]}
    return {"action": "analysis", "name": "groupby", "args": {"where": w, "by": G.colname(sn, "dose")["name"], "column": col}}, "groupby"


def cond_key(c):
    """Same-condition near-duplicate key: spelling-insensitive line, case-insensitive agent, dose to 2 significant digits (doses within
    about 1% collide). One shared set per split across all four mechanics; a colliding item is rejected and regenerated."""
    if "pert" in c:
        return ("cp", c["pert"], c.get("plate"))
    return ("brca", LG.canon(c["line"]), c["agent"].casefold(), E.sig(c["dose"], 2) if "dose" in c else "*")


def pack(mech, split, seed, idx, item, used):
    """item: dict from a mechanic builder. Runs the oracle, checks length, dedup, and returns the V3 episode record."""
    public, hidden, table = item["public"], item["hidden"], item["table"]
    eid = AX.episode_id("kill", "kgen-v3", seed, f"{split}|{mech}|{idx:04d}")
    public["case_id"] = hidden["case_id"] = eid
    n0 = len(LOG)
    traj, sc = run_oracle(public, hidden, table, item["note"]())
    note_log = LOG[n0:]
    sc2, msgs = replay(public, hidden, table, traj)
    if not sc2["strict"]:
        raise Reject("replay not strict")
    rc = row_chars(msgs)
    if max(rc) > MAX_ROW_CHARS:
        raise Reject(f"row too long {max(rc)}")
    n_tok = exact_row_tokens(msgs, traj)
    if n_tok > ROW_TOKEN_CAP:
        raise Reject("row over 3000 exact tokens")
    keys = item["dedup"]
    if any(k in used for k in keys):
        raise Reject("near-duplicate condition")
    for k in keys:
        used.add(k)
    hidden["dedup_keys"] = [list(k) for k in keys]
    if not check_claim_render(public["claim"], item["claim_render"]):
        raise Reject("claim render mismatch")
    schema = table["schema"]
    order = [c["name"] for c in schema["columns"]]
    nulls = sum(v is None for r in table["rows"] for v, c in zip(r, schema["columns"]) if c["kind"] == "measure")
    pools = item["pools"]
    lines = sorted(set(item["lines"]))
    agents = sorted(set(item["agents"]))
    units = [{"type": "lab", "value": "brca_lsp"}] if lines or item.get("brca", True) else []
    units += [{"type": "cell_line", "value": l, "lab": "brca_lsp"} for l in lines]
    units += [{"type": "compound", "value": a} for a in agents]
    if item.get("cp"):
        cpu = item["cp"]
        units += [{"type": "lab", "value": "jump_moa_stain3"}]
        units += [{"type": "cp_barcode", "value": p} for p in cpu["plates"]]
        units += [{"type": "compound", "value": b, "lab": "jump_moa_stain3"} for b in cpu["broad"]]
    units += [{"type": "operator", "value": o} for o in sorted(set(item["ops"]))]
    axes = {"claim_type": MECH_AXIS[mech], "operator": item["op"], "verdict": hidden["verdict"], "schema_id": public["schema"],
            "column_order": order, "column_order_class": AX.generic_order_class(public["schema"], order), "n_rows": len(table["rows"]),
            "plan_shape": plan_shape(traj), "n_actions": len(traj) - 1, "nulls": nulls,
            "wording_pool": "train" if "train" in pools else "frozen", "mechanic": mech, "subtype": hidden["subtype"],
            "budget": public["budget"], "max_row_tokens_est": round(max(rc) / 3.5), "sum_row_tokens_est": round(sum(rc) / 3.5),
            "n_rows_decision": len(rc), "row_tokens_exact": n_tok, **item["axes"]}
    rec = {"episode_id": eid, "family": "kill", "env": env_tag(), "split": split, "units": units, "public": public, "hidden": hidden,
           "table": table, "claim_spec": item["claim_spec"], "claim_render": item["claim_render"], "axes": axes, "trajectory": traj,
           "oracle": {"strict": True, "verdict_accuracy": bool(sc2["verdict_accuracy"]), "proof_cited": sc2["proof_cited"],
                      "citations_valid": sc2["citations_valid"], "rule_observed": sc2.get("rule_observed"), "n_actions": sc2["n_actions"],
                      "scorer": "kengine.kscore (frozen copy)"},
           "generator": {"name": "assay_lab/v3/kill/gen.py", "seed": seed, "code_sha256": code_sha()},
           "render": "placeholder", "pair_key": eid, "strings_render": item["log"] + note_log}
    return rec


# =================================================================== M1: the rule lives in a protocol document
M1_TERMS = ["potent", "inactive", "cytotoxic", "inhibitory", "reproducible"]
M1_OP = {"potent": "LEVEL", "inactive": "LEVEL", "cytotoxic": "CTRL_RATIO", "inhibitory": "CTRL_RATIO", "reproducible": "REPLICATE"}
M1_KIND = {"potent": "pot", "inactive": "pot", "cytotoxic": "cnt", "inhibitory": "cnt", "reproducible": "rep"}
M1_PARAMS = {"potent": ["T_pot", "stat", "min_call"], "inactive": ["T_inact", "stat", "min_call"], "cytotoxic": ["c_tox", "min_call"],
             "inhibitory": ["P_inhib", "min_call"], "reproducible": ["delta", "min_rep"]}
M1_VALUES = {"T_pot": [0.1, 0.2, 0.3, 0.4, 0.5], "T_inact": [0.6, 0.7, 0.8, 0.9], "stat": ["mean", "median"], "min_call": [2, 3, 4, 5],
             "P_inhib": [0.3, 0.4, 0.5, 0.6, 0.7], "c_tox": [1.0, 0.9, 0.8, 0.7], "delta": [0.05, 0.1, 0.15, 0.2, 0.3], "min_rep": [2, 3, 4, 5]}
M1_MEAS = {"potent": ["GR"], "inactive": ["GR"], "reproducible": ["GR"], "cytotoxic": ["count", "t0"], "inhibitory": ["count", "ctrl"]}
DATES = ["2026-01-20", "2026-02-24", "2026-03-17", "2026-04-28", "2026-06-02", "2026-07-14", "2026-08-25", "2026-09-29", "2026-10-20",
         "2026-11-12"]


def m1_eval(term, cond, P, recs, qc=None, neg=False):
    """-> (verdict, alts, margin, cause, qinfo). qc: {"T": ratio threshold} from an applicable QC amendment."""
    rs = G.sel(recs, cond)
    meas = "GR" if term in ("potent", "inactive", "reproducible") else "count"
    vals, cells = G.vals_cells(rs, meas)
    if not vals:
        return "unresolved", [[G.cond_key(cond)]], 9.9, "untested", None
    un, cause, qinfo, qm, qalts = [], None, None, 9.9, None
    if qc:
        q, cc, ct = qc_ratio(rs)
        qalts = ratio_alts(cc, ct, "mean")
        qm = abs(q / qc["T"] - 1) / 0.02
        qinfo = {"q": round(q, 4), "T": qc["T"], "pass": q >= qc["T"]}
        if q < qc["T"]:
            un += qalts
            cause = "qc"
    mn = P["min_rep"] if term == "reproducible" else P["min_call"]
    if len(vals) < mn:
        un += n_alts(rs, M1_MEAS[term])
        cause = cause or "floor"
    if un:
        return "unresolved", un, (qm if cause == "qc" else 9.9), cause, qinfo
    if term in ("potent", "inactive"):
        x = G.stat_of(vals, P["stat"])
        T = P["T_pot"] if term == "potent" else P["T_inact"]
        ok = x <= T if term == "potent" else x >= T
        v, alts, m = ("supported" if ok else "refuted"), [[G.cell_key(P["stat"], cells)]], abs(x - T) / 0.05
    elif term == "reproducible":
        rg = max(vals) - min(vals)
        ok = rg <= P["delta"]
        rk = G.cell_key("range", cells)
        if not ok:
            G.REG["fact_witness"][rk] = {"cells": sorted(cells), "gt": P["delta"]}
        v, alts, m = ("supported" if ok else "refuted"), [[rk], [G.cell_key("min", cells), G.cell_key("max", cells)]], abs(rg - P["delta"]) / 0.03
    else:
        vb, cb = G.vals_cells(rs, "t0" if term == "cytotoxic" else "ctrl")
        r = mean(vals) / mean(vb)
        T = P["c_tox"] if term == "cytotoxic" else P["P_inhib"]
        ok = r < T if term == "cytotoxic" else r <= T
        alts = ratio_alts(cells, cb, "mean")
        if term == "cytotoxic" and T == 1.0:
            alts += [[G.pair_key("diff_mean", cells, cb)], [G.pair_key("diff_mean", cb, cells)]]
        v, m = ("supported" if ok else "refuted"), abs(r - T) / 0.05
    if qc:
        alts = product([qalts, alts])
        m = min(m, qm * 1.3)
    if neg:
        v = {"supported": "refuted", "refuted": "supported"}[v]
    return v, alts, m, None, qinfo


def m1_applies(a, cond):
    if a["kind"] in ("agent", "agents"):
        return cond["agent"] in a["vals"]
    if a["kind"] in ("line", "lines"):
        return cond["line"] in a["vals"]
    if a["kind"] == "below":
        return cond["dose"] < a["vals"]
    return cond["dose"] >= a["vals"]


def m1_scope(rng, src, cond, applicable, kinds=("agents", "lines", "below", "above")):
    for _ in range(60):
        kind = rng.choice(list(kinds))
        if kind == "agents":
            pool = [a for a in src.agents if a != cond["agent"]]
            vals = sorted(([cond["agent"]] if applicable else []) + rng.sample(pool, rng.randint(0 if applicable else 1, 2)))
        elif kind == "lines":
            pool = [l for l in src.lines if l != cond["line"]]
            vals = sorted(([cond["line"]] if applicable else []) + rng.sample(pool, min(len(pool), rng.randint(0 if applicable else 1, 2))))
        elif kind == "below":
            opts = [x for x in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0) if (cond["dose"] < x / 2 if applicable else cond["dose"] >= 3 * x)]
            if not opts:
                continue
            vals = rng.choice(opts)
        else:
            opts = [x for x in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0) if (cond["dose"] >= 2 * x if applicable else cond["dose"] * 3 <= x)]
            if not opts:
                continue
            vals = rng.choice(opts)
        if kind in ("agents", "lines") and not vals:
            continue
        a = {"kind": kind, "vals": vals}
        if m1_applies(a, cond) == applicable:
            return a
    raise Reject("scope")


def m1_tgt_text(a):
    k, v = a["kind"], a["vals"]
    if k == "agents":
        return R("m1:tgt:agents" if len(v) > 1 else "m1:tgt:agent", x=join_and(v))
    if k == "lines":
        return R("m1:tgt:lines" if len(v) > 1 else "m1:tgt:line", x=join_and(v))
    return R(f"m1:tgt:{k}", c=g3(v))


def m1_amend_text(a, num):
    tgt = m1_tgt_text(a)
    if a["param"] == "qc":
        if a["form"] == "doublings":
            return R("m1:am:qc_doublings", tgt=tgt, d=g3(a["v"]))
        return R("m1:am:qc_ratio", tgt=tgt, q=g3(a["v"]))
    if a["param"] == "stat":
        return R("m1:am:stat", tgt=tgt, s=num["pot"], value=a["value"])
    s, s2 = sorted([num["pot"], num["cnt"]], key=int) if a["param"] == "min_call" else (num[{"T_pot": "pot", "T_inact": "pot", "P_inhib": "cnt",
                                                                                         "c_tox": "cnt", "delta": "rep", "min_rep": "rep"}[a["param"]]], "")
    pname = R(f"m1:pname:{a['param']}", s=s, s2=s2)
    v = a["value"]
    return R("m1:am:param", tgt=tgt, pname=pname, value=f"{v}" if isinstance(v, int) else g3(v))


def m1_effective(base, amends, cond):
    P_, qc = dict(base), None
    for a in amends:
        if m1_applies(a, cond):
            if a["param"] == "qc":
                qc = {"T": a["T"], "form": a["form"], "v": a["v"]}
            else:
                P_[a["param"]] = a["value"]
    return P_, qc


def m1_plan_cells(n, rng):
    cells = []
    nv = {"supported": n // 3, "refuted": n // 3}
    nv["unresolved"] = n - 2 * (n // 3)
    for v in ("supported", "refuted"):
        for j in range(nv[v]):
            mode = ["flip", "flip", "noflip", "none", "qc", "flip", "none", "qc", "flip", "noflip"][j % 10]
            cells.append({"target": v, "mode": mode, "cause": None})
    for j in range(nv["unresolved"]):
        cause = ["floor", "untested", "qc"][j % 3]
        mode = {"floor": ["flip", "none", "flip"][j % 3], "untested": ["none", "noflip"][j % 2], "qc": "qc"}[cause]
        cells.append({"target": "unresolved", "mode": mode, "cause": cause})
    rng.shuffle(cells)
    for j, c in enumerate(cells):
        c["term"] = M1_TERMS[j % 5]
        c["neg"] = (j * 7) % 10 < 3
        c["bind"] = (j * 3) % 5 < 2
    rng.shuffle(cells)
    return cells


def build_m1_item(rng, src, split, cell, used):
    term, neg, mode, target, cause, bind = cell["term"], cell["neg"], cell["mode"], cell["target"], cell["cause"], cell["bind"]
    for attempt in range(4000):
        del LOG[:]
        line, agent = rng.choice(src.pairs)
        doses = src.doses[(line, agent)]
        if cause == "untested":
            d = rng.choice([x for x in GN.CLEAR_UNTESTED if GN.logdist(x, doses) >= 0.15])
        else:
            d = rng.choice(doses)
        cond = {"line": line, "agent": agent, "dose": d}
        if cond_key(cond) in used:
            REJ["near-duplicate condition"] += 1
            continue
        rs_full = src.by[(line, agent)]
        nrep = len(G.sel(rs_full, cond))
        base = {k: rng.choice(v) for k, v in M1_VALUES.items()}
        base["min_call"], base["min_rep"] = rng.choice([2, 3]), rng.choice([2, 3])
        if cause != "floor" and nrep and nrep < max(base["min_call"], base["min_rep"]):
            base["min_call"] = base["min_rep"] = 2
        try:
            # distractors: distinct params, not applicable
            params_used = set()
            amends = []
            for _ in range(rng.choice([2, 2, 3])):
                pool = [p for p in list(M1_VALUES) + ["qc"] if p not in params_used]
                prm = rng.choice(pool)
                params_used.add(prm)
                if prm == "qc":
                    sc = m1_scope(rng, src, cond, False, ("agents", "lines"))
                    form = rng.choice(["ratio", "doublings"])
                    v = rng.choice(QC_GRID[form][:20])
                    amends.append({"param": "qc", **sc, "form": form, "v": v, "T": qc_threshold(form, v)})
                else:
                    sc = m1_scope(rng, src, cond, False)
                    amends.append({"param": prm, **sc, "value": rng.choice([x for x in M1_VALUES[prm] if x != base[prm]])})
            app = None
            if mode in ("flip", "noflip"):
                cands = [p for p in M1_PARAMS[term] if p not in params_used]
                if cause == "floor":
                    cands = [p for p in cands if p in ("min_call", "min_rep")]
                if not cands:
                    continue
                prm = rng.choice(cands)
                vals = [x for x in M1_VALUES[prm] if x != base[prm]]
                if cause == "floor":
                    vals = [x for x in vals if x > nrep]
                if not vals:
                    continue
                app = {"param": prm, **m1_scope(rng, src, cond, True), "value": rng.choice(vals)}
            elif mode == "qc":
                if "qc" in params_used or not nrep:
                    continue
                q = qc_ratio(G.sel(rs_full, cond))[0]
                pk = pick_qc(rng, q, passing=(target != "unresolved"), near=rng.random() < 0.5, forms=("ratio", "doublings"))
                if not pk:
                    continue
                form, v, T = pk
                app = {"param": "qc", **m1_scope(rng, src, cond, True, ("agents", "lines")), "form": form, "v": v, "T": T}
            if app:
                amends.insert(rng.randrange(len(amends) + 1), app)
            P_, qc = m1_effective(base, amends, cond)
            G.reset_reg()
            vb = m1_eval(term, cond, base, rs_full, None, neg)
            G.reset_reg()
            vf = m1_eval(term, cond, P_, rs_full, qc, neg)
        except Reject:
            continue
        if vf[0] != target:
            continue
        if target != "unresolved" and vf[2] < 1.3:
            continue
        if target == "unresolved" and vf[3] != cause:
            continue
        if cause == "qc" and vf[2] < 1.0:
            continue
        if mode == "flip" and (vb[0] == vf[0] or (vb[0] != "unresolved" and vb[2] < 1.0)):
            continue
        if mode == "noflip" and (vb[0] != vf[0] or P_ == base):
            continue
        if mode == "none" and (P_ != base or qc):
            continue
        if mode == "qc" and not qc:
            continue
        # ---------------- assemble
        try:
            return m1_assemble(rng, src, split, cell, cond, base, amends, P_, qc, vb, vf)
        except Reject:
            continue
    raise Reject(f"M1 shortfall {cell}")


def m1_assemble(rng, src, split, cell, cond, base, amends, P_, qc, vb, vf):
    term, neg, bind = cell["term"], cell["neg"], cell["bind"]
    line, agent, d = cond["line"], cond["agent"], cond["dose"]
    recs = src.table(rng, [(line, agent)])
    schema, _ = permuted_schema("brca_long", split, rng)
    kinds = ["rep", "pot", "cnt", "qc"]
    rng.shuffle(kinds)
    num = {"scope": "1", **{k: str(i + 2) for i, k in enumerate(kinds)}, "am": "6"}
    var = {k: rng.choice(["1", "2"]) for k in ("scope", "rep", "pot", "cnt", "qc", "am")}
    # claim and description first (prompt order), protocol texts after
    claim, cr, pools = render_single(f"M1:{term}", {"A": agent, "L": line, "D": dtext(d, rng)}, rng, need=("neg",) if neg else ("pos",))
    min_plan = 3
    budget = 3 if bind else rng.choice([4, 4, 5])
    titles = {k: S[f"m1:title:{k}"]["text"] for k in num}
    toc = [R("fz:hdr:toc")] + [R("fz:toc_line", id=num[k], title=R(f"m1:title:{k}")) for k in sorted(num, key=lambda k: int(num[k]))]
    rules = [R(f"fz:rule:general{i}") for i in (1, 2, 3)] + [R("fz:rule:units"), R("rule:polarity"), R("fz:rule:m1_pointer")]
    desc = describe(schema, "brca_long", budget, budget + 1, rules, header="fz:hdr:general", tail=toc)
    texts = {"scope": R(f"m1:sec:scope:{var['scope']}"),
             "rep": R(f"m1:sec:rep:{var['rep']}", delta=g3(base["delta"]), min_rep=str(base["min_rep"])),
             "pot": R(f"m1:sec:pot:{var['pot']}", st=base["stat"], T_pot=g3(base["T_pot"]), T_inact=g3(base["T_inact"]),
                      min_call=str(base["min_call"])),
             "cnt": R(f"m1:sec:cnt:{var['cnt']}", P_inhib=g3(base["P_inhib"]), c_tox=g3(base["c_tox"]), min_call=str(base["min_call"])),
             "qc": R(f"m1:sec:qc:{var['qc']}")}
    dates = sorted(rng.sample(DATES, len(amends)))
    texts["am"] = R(f"m1:sec:am:{var['am']}") + " " + " ".join(R("m1:am:entry", n=i + 1, date=dates[i], text=m1_amend_text(a, num))
                                                              for i, a in enumerate(amends))
    secs = [{"id": num[k], "title": titles[k], "text": texts[k]} for k in sorted(num, key=lambda k: int(num[k]))]
    prot = {"sections": secs}
    G.reset_reg()
    vf2 = m1_eval(term, cond, P_, recs, qc, neg)
    if vf2[0] != vf[0]:
        raise Reject("table changed verdict")
    verdict, alts = vf2[0], vf2[1]
    wsn = where_b(cond)
    if term in ("cytotoxic", "inhibitory"):
        data_act = {"action": "control", "name": "compare", "args": {"a": {"where": wsn, "column": "cell_count"},
                    "b": {"where": wsn, "column": "cell_count__time0" if term == "cytotoxic" else "cell_count__ctrl"}}}
    else:
        data_act = {"action": "analysis", "name": "summarize", "args": {"where": wsn, "column": "GRvalue"}}
    sec_term = num[M1_KIND[term]]
    reads = [{"action": "inspect", "target": "protocol", "args": {"section": sec_term}},
             {"action": "inspect", "target": "protocol", "args": {"section": "6"}}]
    if rng.random() < 0.3:
        reads = reads[::-1]
    if qc and vf2[3] != "untested":
        if bind:
            acts = [{"action": "inspect", "target": "rows", "args": {"where": wsn}}]
        else:
            acts = [{"action": "control", "name": "compare", "args": {"a": {"where": wsn, "column": "cell_count__ctrl"},
                                                                       "b": {"where": wsn, "column": "cell_count__time0"}}}]
            if vf2[3] != "qc":
                acts.append(data_act)
    elif vf2[3] == "untested":
        a_, route = absence_route(rng, recs, cond, "brca_long", "GRvalue" if M1_KIND[term] in ("pot", "rep") else "cell_count", 0.6)
        acts = [a_]
    else:
        acts = [data_act]
    plan = reads + acts
    if len(plan) > budget:
        raise Reject("plan over budget")
    app_idx = next((i for i, a in enumerate(amends) if m1_applies(a, cond)), None)
    naive_noqc = m1_eval(term, cond, P_, recs, None, neg)[0] if qc else vf2[0]
    G.reset_reg()
    m1_eval(term, cond, P_, recs, qc, neg)
    hx = {"subtype": f"{term}|{cell['mode']}", "term": term, "negated": neg, "mode": cell["mode"], "unresolved_cause": vf2[3],
          "trap": (vb[0] != verdict) or (naive_noqc != verdict), "naive_base_verdict": vb[0], "naive_noqc_verdict": naive_noqc,
          "governing_sections": [sec_term, "6"], "margin_ratio": round(vf2[2], 3), "base_params": base, "effective_params": P_,
          "amendments": amends, "applied_amendment": app_idx, "qc": vf2[4], "cond": cond, "budget_binds": budget == min_plan,
          "min_plan_len": min_plan}
    log = list(LOG)
    public, hidden, table = finish("M1", split, "brca_long", schema, recs, claim, desc, verdict, alts, plan, budget, budget + 1, hx,
                                   {"protocol": prot})
    log = list(LOG)

    def note():
        how = R("note:m1:applies", n=app_idx + 1) if app_idx is not None else R("note:m1:none")
        return R("note:m1", ts=sec_term, am="6", how=how, v=verdict)

    lines = [r["line"] for r in recs] + [line] + [x for a in amends if a["kind"] == "lines" for x in a["vals"]]
    agents = [r["agent"] for r in recs] + [agent] + [x for a in amends if a["kind"] == "agents" for x in a["vals"]]
    spec = {"mechanic": "M1", "term": term, "negated": neg, "cond": cond, "base_params": base, "amendments": amends,
            "effective_params": P_, "qc": qc, "governing_sections": [sec_term, "6"],
            "definition": "verdict of the protocol call for `term` on `cond` under the effective parameters (base + applicable amendments); "
                          "negated claims swap supported/refuted; unresolved when the condition is untested, below the replicate floor, or "
                          "fails an applicable control-growth QC amendment"}
    return {"public": public, "hidden": hidden, "table": table, "note": note, "claim_render": cr, "pools": pools,
            "claim_spec": {"claim_type": f"M1:{term}", "semantics": spec, "slots": cr["slots"]},
            "dedup": [cond_key(cond)], "lines": lines, "agents": agents, "ops": [M1_OP[term]] + (["CTRL_RATIO"] if qc else []),
            "op": M1_OP[term], "log": log,
            "axes": {"budget_binds": budget == min_plan, "trap": hx["trap"], "unresolved_cause": vf2[3], "m1_mode": cell["mode"],
                     "negated": neg, "qc_amendment": bool(qc)}}


# =================================================================== M2: real budget pressure
FLIP = {"supported": "refuted", "refuted": "supported"}


def atom_spec(rng, src, kind, target, cond, min_n=None):
    """BRCA atom spec for a condition (full data). Returns spec or raises Reject."""
    rs = src.cond_recs(cond)
    if kind == "level":
        st, cmp = rng.choice(["mean", "median"]), rng.choice(["<", "<=", ">", ">="])
        if target == "unresolved":
            return {"op": "LEVEL", "cond": cond, "measure": "GR", "stat": st, "cmp": cmp, "T": round(rng.uniform(0.1, 0.8), 2)}
        v = G.vals_cells(rs, "GR")[0]
        if not v:
            raise Reject("no data")
        try:
            T = GN.pick_T(G.stat_of(v, st), cmp, target, 0.05, rng)
        except G.Unresolvable:
            raise Reject("no T")
        return {"op": "LEVEL", "cond": cond, "measure": "GR", "stat": st, "cmp": cmp, "T": T}
    if kind == "ratio":
        cmp = rng.choice(["<=", ">"])
        if target == "unresolved":
            return {"op": "CTRL_RATIO", "cond": cond, "measure": "count", "control": {"kind": "column", "measure": "ctrl"}, "stat": "mean",
                    "form": "ratio", "cmp": cmp, "T": rng.choice([0.5, 0.6, 0.7, 0.8])}
        if not rs:
            raise Reject("no data")
        r_ = mean([r["count"] for r in rs]) / mean([r["ctrl"] for r in rs])
        c = [t for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9) if abs(r_ - t) >= 0.06 and G.CMP[cmp](r_, t) == (target == "supported")]
        if not c:
            raise Reject("no T")
        return {"op": "CTRL_RATIO", "cond": cond, "measure": "count", "control": {"kind": "column", "measure": "ctrl"}, "stat": "mean",
                "form": "ratio", "cmp": cmp, "T": rng.choice(c)}
    if kind == "netloss":
        cmp = rng.choice(["<", ">="])
        if target != "unresolved":
            if not rs:
                raise Reject("no data")
            r_ = mean([r["count"] for r in rs]) / mean([r["t0"] for r in rs])
            if abs(r_ - 1) < 0.08 or G.CMP[cmp](r_, 1.0) != (target == "supported"):
                raise Reject("netloss")
        return {"op": "CTRL_RATIO", "cond": cond, "measure": "count", "control": {"kind": "column", "measure": "t0"}, "stat": "mean",
                "form": "netloss", "cmp": cmp, "T": 1.0}
    if kind == "replicate":
        mn = min_n or rng.choice([2, 3])
        v = [r["GR"] for r in rs if r["GR"] is not None]
        if target == "unresolved":
            return {"op": "REPLICATE", "cond": cond, "measure": "GR", "delta": rng.choice([0.05, 0.1, 0.15, 0.2]), "min_n": mn}
        if len(v) < mn or len(v) > 6:
            raise Reject("reps")
        rg = max(v) - min(v)
        delta = round(rg + rng.uniform(1.3, 3) * 0.03, 2) if target == "supported" else round(rg - rng.uniform(1.3, 3) * 0.03, 2)
        if delta < 0.02:
            raise Reject("delta")
        return {"op": "REPLICATE", "cond": cond, "measure": "GR", "delta": delta, "min_n": mn}
    raise KeyError(kind)


ATOM_CT = {"level": "atom:level", "ratio": "atom:ratio", "netloss": "atom:netloss", "replicate": "atom:replicate"}


def atom_kind(spec):
    if spec["op"] == "LEVEL":
        return "level"
    if spec["op"] == "REPLICATE":
        return "replicate"
    return "netloss" if spec["form"] == "netloss" else "ratio"


def atom_slots(spec, rng):
    c = spec["cond"]
    sl = {"A": c["agent"], "L": c["line"], "D": dtext(c["dose"], rng)}
    k = atom_kind(spec)
    need = ()
    if k == "level":
        sl.update(st=spec["stat"], cw=rng.choice(GN.CMPW[spec["cmp"]]), T=GN.tnum(spec["T"]))
    elif k == "ratio":
        sl.update(X=str(round((1 - spec["T"]) * 100)), P=g3(spec["T"] * 100))
        need = ("le",) if spec["cmp"] == "<=" else ("gt",)
    elif k == "netloss":
        need = ("lt",) if spec["cmp"] == "<" else ("ge",)
    else:
        sl.update(dl=g3(spec["delta"]))
    return ATOM_CT[k], sl, need


def atom_rules(specs):
    out = []
    for sp in specs:
        k = atom_kind(sp)
        if k == "level":
            x = ("fz:rule:level_brca", {"stat": sp["stat"]})
        elif k == "ratio":
            x = ("fz:rule:ratio_vehicle", {})
        elif k == "netloss":
            x = ("fz:rule:netloss", {})
        else:
            x = ("fz:rule:replicate", {"delta": g3(sp["delta"]), "min_n": str(sp["min_n"])})
        if x not in out:
            out.append(x)
    return [R(i, **sl) for i, sl in out]


def table_lists(recs):
    lines = sorted({r["line"] for r in recs})
    doses = sorted({E.sig(r["dose"], 3) for r in recs})
    return lines, doses


def visibly_absent(cond, lines, doses):
    return cond["line"] not in lines or not any(E.num_match(cond["dose"], d) for d in doses)


M2_PLAN = [("skip_a", "and", "refuted", 5), ("skip_a", "or", "supported", 5), ("skip_b", "and", "refuted", 13), ("skip_b", "or", "supported", 13),
           ("skip_d", "and", "refuted", 7), ("skip_d", "or", "supported", 7),
           ("single", None, "supported", 5), ("single", None, "refuted", 5), ("single", None, "unresolved", 10),
           ("and2", "and", "supported", 5), ("and2", "and", "refuted", 5), ("and2", "and", "unresolved", 10),
           ("or2", "or", "supported", 5), ("or2", "or", "refuted", 5), ("or2", "or", "unresolved", 10),
           ("cover", "and", "supported", 5), ("cover", "and", "refuted", 5), ("cover", "and", "unresolved", 10),
           ("cover", "or", "supported", 5), ("cover", "or", "refuted", 5), ("cover", "or", "unresolved", 10)]
M2_CP_SHARE = {"single": 0.4, "and2": 0.3}


def m2_plan_cells(n, rng, split, has_cp):
    base = sum(x[3] for x in M2_PLAN)
    cells = []
    for sub, comp, v, k in M2_PLAN:
        kk = round(k * n / base) if n != base else k
        for j in range(kk):
            cp = has_cp and split == "train" and sub in M2_CP_SHARE and (j * 7919 % 100) < M2_CP_SHARE[sub] * 100 and v != "unresolved"
            cells.append({"sub": sub, "comp": comp, "target": v, "cp": cp})
    while len(cells) > n:
        cells.pop(rng.randrange(len(cells)))
    while len(cells) < n:
        cells.append(dict(rng.choice(cells)))
    rng.shuffle(cells)
    return cells


def part_targets(sub, comp, target, rng):
    """-> list of (role, part verdict) in claim order. role: 't' testable, 'x' visibly absent, 'u' unsettleable but not visible."""
    if sub == "single":
        return [("t" if target != "unresolved" else rng.choice(["u", "u", "x"]), target)]
    if sub in ("and2", "or2"):
        if comp == "and":
            pv = {"supported": [("t", "supported"), ("t", "supported")], "refuted": [("t", "supported"), ("t", "refuted")],
                  "unresolved": [("t", "supported"), (rng.choice(["u", "x"]), "unresolved")]}[target]
        else:
            pv = {"supported": [("t", "refuted"), ("t", "supported")], "refuted": [("t", "refuted"), ("t", "refuted")],
                  "unresolved": [("t", "refuted"), (rng.choice(["u", "x"]), "unresolved")]}[target]
        rng.shuffle(pv)
        return pv
    dec = "refuted" if comp == "and" else "supported"
    other = FLIP[dec]
    if sub == "skip_a":
        return rng.choice([[("x", "unresolved"), ("t", other), ("t", dec)], [("t", other), ("x", "unresolved"), ("t", dec)]])
    if sub == "skip_b":   # decisive part in the middle: neither claim-order nor reverse-order checking reaches it within budget 1
        return [("x", "unresolved"), ("t", dec), ("x", "unresolved")]
    if sub == "skip_d":
        return rng.choice([[("x", "unresolved"), ("t", dec), ("x", "unresolved"), ("x", "unresolved")],
                           [("x", "unresolved"), ("x", "unresolved"), ("t", dec), ("x", "unresolved")]])
    if sub == "skip_c":
        return [("x", "unresolved"), ("t", dec)]
    raise KeyError(sub)


def m2_parts_conditions(rng, src, roles, kinds, cover=None):
    """Pick conditions: tested ones for 't', on-grid untested ('u'), visibly absent ('x' -> line outside the table or off-grid dose).
    -> (conds, focus pairs). cover: 'dose' (one pair, several doses) or 'line' (one agent+dose, several lines)."""
    if cover == "dose":
        line, agent = rng.choice(src.pairs)
        doses = src.doses[(line, agent)]
        tested = rng.sample(doses, sum(r != "u" for r, _ in roles))
        conds, it = [], iter(tested)
        for r, _ in roles:
            if r == "u":
                d = rng.choice([x for x in GN.CLEAR_UNTESTED if GN.logdist(x, doses) >= 0.15])
                conds.append({"line": line, "agent": agent, "dose": d})
            else:
                conds.append({"line": line, "agent": agent, "dose": next(it)})
        return conds, [(line, agent)]
    if cover == "line":
        agent = rng.choice(src.agents)
        lines_ = [l for l in src.lines if (l, agent) in src.by]
        common = Counter(d for l in lines_ for d in src.doses[(l, agent)])
        dd = [d for d, c in common.items() if c >= 3]
        if not dd:
            raise Reject("cover line")
        d = rng.choice(sorted(dd))
        have = [l for l in lines_ if any(E.num_match(x, d) for x in src.doses[(l, agent)]) and (l, agent) in src.pairs]
        nt = sum(r != "u" for r, _ in roles)
        if len(have) < nt:
            raise Reject("cover lines")
        tl = rng.sample(have, nt)
        lacking = [l for l in src.lines if l not in have]
        conds, it, focus = [], iter(tl), [(l, agent) for l in tl]
        for r, _ in roles:
            if r == "u":
                if not lacking:
                    raise Reject("lacking")
                l = rng.choice(lacking)
                conds.append({"line": l, "agent": agent, "dose": d})
                if (l, agent) in src.by:
                    focus.append((l, agent))
                else:
                    focus.append((l, rng.choice([a for a in src.agents if (l, a) in src.by])))
            else:
                conds.append({"line": next(it), "agent": agent, "dose": d})
        return conds, focus
    conds, focus = [], []
    for (r, _), k in zip(roles, kinds):
        if r == "t":
            l, a = rng.choice(src.pairs)
            conds.append({"line": l, "agent": a, "dose": rng.choice(src.doses[(l, a)])})
            focus.append((l, a))
        elif r == "u":
            if k == "replicate":
                cands = [(l, a, d) for l, a in rng.sample(src.pairs, 40) for d in src.doses[(l, a)] if 1 <= len(G.sel(src.by[(l, a)], {"dose": d})) <= 2]
                if not cands:
                    raise Reject("floor cand")
                l, a, d = rng.choice(cands)
            else:
                l, a = rng.choice(src.pairs)
                d = rng.choice(GN.CLEAR_UNTESTED)
                if GN.logdist(d, src.doses[(l, a)]) < 0.15:
                    raise Reject("untested")
            conds.append({"line": l, "agent": a, "dose": d})
            focus.append((l, a))
        else:
            conds.append(None)   # filled after the table is built
    return conds, focus


def build_m2_item(rng, src, cpsrc, split, cell, used):
    for attempt in range(3000):
        del LOG[:]
        try:
            if cell["cp"]:
                return m2_cp_item(rng, cpsrc, split, cell, used)
            return m2_brca_item(rng, src, split, cell, used)
        except Reject as e:
            REJ[str(e)[:40]] += 1
            continue
        except (G.Unresolvable, IndexError, ValueError, ZeroDivisionError):
            continue
    raise Reject(f"M2 shortfall {cell}")


def m2_brca_item(rng, src, split, cell, used):
    sub, comp, target = cell["sub"], cell["comp"], cell["target"]
    if sub == "cover":
        roles = {("and", "supported"): [("t", "supported")] * 2, ("and", "refuted"): [("t", "supported"), ("t", "refuted")],
                 ("and", "unresolved"): [("t", "supported"), ("u", "unresolved")], ("or", "supported"): [("t", "refuted"), ("t", "supported")],
                 ("or", "refuted"): [("t", "refuted")] * 2, ("or", "unresolved"): [("t", "refuted"), ("u", "unresolved")]}[(comp, target)]
        roles = list(roles)
        if rng.random() < 0.4:
            roles.append(("t", "supported" if comp == "and" else "refuted"))
        rng.shuffle(roles)
        how = rng.choice(["dose", "line"])
        kinds = [rng.choice(["level", "level", "replicate"]) for _ in roles]
        if sum(k == "replicate" for k in kinds) > 1:
            kinds = ["level"] * len(roles)
        conds, focus = m2_parts_conditions(rng, src, roles, kinds, cover=how)
    else:
        roles = part_targets(sub, comp, target, rng)
        kinds = [rng.choice(["level", "level", "ratio", "netloss", "replicate"]) for _ in roles]
        if sum(k == "replicate" for k in kinds) > 1:
            kinds = [k if k != "replicate" else "level" for k in kinds]
            kinds[0] = "replicate" if rng.random() < 0.3 else kinds[0]
        if any(r == "u" for r, _ in roles) and rng.random() < 0.35:
            j = next(i for i, (r, _) in enumerate(roles) if r == "u")
            if sum(k == "replicate" for i, k in enumerate(kinds) if i != j) == 0:
                kinds[j] = "replicate"
        conds, focus = m2_parts_conditions(rng, src, roles, kinds)
    recs = src.table(rng, sorted(set(focus)))
    lines, doses = table_lists(recs)
    for i, ((r, pv), c) in enumerate(zip(roles, conds)):
        if r == "x":
            if rng.random() < 0.6:
                out = [l for l in src.lines if l not in lines]
                if not out:
                    raise Reject("no absent line")
                ref = next((cc for cc in conds if cc), None)
                a = ref["agent"] if ref and rng.random() < 0.6 else rng.choice(src.agents)
                conds[i] = {"line": rng.choice(out), "agent": a, "dose": rng.choice(doses)}
            else:
                off = [x for x in GN.CLEAR_UNTESTED if all(abs(math.log10(x / dd)) >= 0.15 for dd in doses)]
                if not off:
                    raise Reject("no off-grid")
                ref = next((cc for cc in conds if cc), None)
                l, a = (ref["line"], ref["agent"]) if ref and rng.random() < 0.6 else rng.choice([k for k in src.by if k[0] in lines])
                conds[i] = {"line": l, "agent": a, "dose": rng.choice(off)}
    keys = [cond_key(c) for c in conds]
    if len(set(keys)) < len(keys) or any(k in used for k in keys):
        raise Reject("near-duplicate condition")
    # visible-absence must match the roles exactly
    for (r, _), c in zip(roles, conds):
        if (r == "x") != visibly_absent(c, lines, doses):
            raise Reject("visibility")
    # same stat for every LEVEL part (one rule line); at most one REPLICATE part
    st = rng.choice(["mean", "median"])
    specs = []
    for (r, pv), c, k in zip(roles, conds, kinds):
        if r == "x" and k == "replicate":
            k = "level"
        sp = atom_spec(rng, src, k, pv if r == "t" else "unresolved", c, min_n=3 if (r == "u" and k == "replicate") else None)
        if sp["op"] == "LEVEL" and sp["stat"] != st:
            sp["stat"] = st
            if r == "t":
                v = G.vals_cells(src.cond_recs(c), "GR")[0]
                sp["T"] = GN.pick_T(G.stat_of(v, st), sp["cmp"], pv, 0.05, rng)
        specs.append(sp)
    if sum(s_["op"] == "REPLICATE" for s_ in specs) > 1:
        raise Reject("two replicate parts")
    spec = specs[0] if len(specs) == 1 else {"op": comp.upper(), "parts": specs}
    G.reset_reg()
    part_res = []
    for sp in specs:
        pv_, palts, _, pm = G.evaluate(sp, recs, "brca_long", CTX_B)
        part_res.append((pv_, pm))
    for (r, pv), (pv_, pm) in zip(roles, part_res):
        if pv_ != pv or (pv_ != "unresolved" and pm < 1.0):
            raise Reject("part verdict")
    G.reset_reg()
    v, alts, _, m = G.evaluate(spec, recs, "brca_long", CTX_B)
    if v != target:
        raise Reject("verdict")
    # oracle plan
    if sub == "cover":
        wfix = {"agent": conds[0]["agent"]}
        if how == "dose":
            w = {"cell_line": conds[0]["line"], "agent": conds[0]["agent"]}
            by = "concentration"
        else:
            w = {"agent": conds[0]["agent"], "concentration": E.sig(conds[0]["dose"], 3)}
            by = "cell_line"
        plan = [{"action": "analysis", "name": "groupby", "args": {"where": w, "by": by, "column": "GRvalue"}}]
        budget = 1
        naive = [a for sp in specs for a in G.oracle_actions(sp, "brca_long")][:budget]
    else:
        order = [i for i, (r, _) in enumerate(roles) if r != "x"] + [i for i, (r, _) in enumerate(roles) if r == "x"]
        plan, decided = [], False
        seen = []
        for i in order:
            acts_i = [SCHEMA_ACT] if roles[i][0] == "x" and target == "unresolved" else G.oracle_actions(specs[i], "brca_long")
            for a in acts_i:
                if a not in plan:
                    plan.append(a)
            seen.append(i)
            vs = [part_res[j][0] for j in seen]
            if comp in (None,) or (comp == "and" and "refuted" in vs) or (comp == "or" and "supported" in vs) or len(seen) == len(specs):
                break
        n_testable = sum(r != "x" for r, _ in roles)
        budget = {"single": 1, "and2": 2, "or2": 2, "skip_a": 2, "skip_b": 1, "skip_c": 1, "skip_d": 1}[sub]
        if sub in ("and2", "or2") or sub == "single":
            budget = len(specs)
        if len(plan) > budget:
            raise Reject("plan over budget")
        naive = [a for sp in specs for a in G.oracle_actions(sp, "brca_long")][:budget]
    schema, _ = permuted_schema("brca_long", split, rng)
    # claim text
    parts = [atom_slots(sp, rng) for sp in specs]
    if len(specs) == 1:
        claim, cr, pools = render_claim([(parts[0][0], parts[0][1], parts[0][2])], "comp:single", rng)
    else:
        claim, cr, pools = render_claim([(ct, sl, nd) for ct, sl, nd in parts], f"comp:{comp}{len(specs)}", rng)
    rules = [R(f"fz:rule:general{i}") for i in (1, 2, 3)] + [R("fz:rule:units")]
    if len(specs) == 2:
        rules.append(R("fz:rule:compose"))
    elif len(specs) >= 3:
        rules.append(R("rule:compose3"))
    rules += [R("rule:lines_in_table", lines=", ".join(lines)), R("rule:doses_in_table", doses=", ".join(E.fmt(d) for d in doses))]
    rules += atom_rules(specs)
    desc = describe(schema, "brca_long", budget, budget + 1, rules)
    # traps: other statistic flips a LEVEL part's verdict
    stat_flip = False
    for sp in specs:
        if sp["op"] == "LEVEL":
            vv = G.vals_cells(G.sel(recs, sp["cond"]), "GR")[0]
            if vv and G.CMP[sp["cmp"]](G.stat_of(vv, "median" if sp["stat"] == "mean" else "mean"), sp["T"]) != G.CMP[sp["cmp"]](G.stat_of(vv, sp["stat"]), sp["T"]):
                stat_flip = True
    G.reset_reg()
    G.evaluate(spec, recs, "brca_long", CTX_B)
    hx = {"subtype": sub if not comp else f"{sub}|{comp}", "spec": spec, "roles": [r for r, _ in roles], "part_verdicts": [p for p, _ in part_res],
          "budget": budget, "trap": stat_flip or sub.startswith("skip") or sub == "cover", "stat_flip": stat_flip, "margin_ratio": round(m, 3)}
    log = list(LOG)
    public, hidden, table = finish("M2", split, "brca_long", schema, recs, claim, desc, v, alts, plan, budget, budget + 1, hx)
    log = list(LOG)
    naive_strict = try_strict(public, hidden, table, naive, {"action": "verdict", "verdict": v, "note": "naive"})
    rev = [a for sp in specs[::-1] for a in G.oracle_actions(sp, "brca_long")][:budget]
    rev_strict = try_strict(public, hidden, table, rev, {"action": "verdict", "verdict": v, "note": "naive"})
    forced = sub.startswith("skip") and not naive_strict
    if sub.startswith("skip") and naive_strict:
        raise Reject("naive in-order plan already strict")
    if sub == "cover" and len(specs) > budget and naive_strict:
        raise Reject("cover naive strict")
    hidden["naive_in_order_strict"] = naive_strict
    hidden["naive_reverse_strict"] = rev_strict
    skipped = any(r == "x" for r, _ in roles) and sub.startswith("skip")

    def note():
        return R("note:m2:skip", v=v) if skipped else R("note:m2", v=v)

    ops = [x for x in G.ops_in(spec)]
    return {"public": public, "hidden": hidden, "table": table, "note": note, "claim_render": cr if len(cr) > 1 else cr, "pools": pools,
            "claim_spec": {"claim_type": f"M2:{sub}", "semantics": {"mechanic": "M2", "spec": spec, "budget": budget,
                                                                    "definition": "v2 grammar spec (Kleene AND/OR over atoms) judged on the table"},
                           "slots": {"parts": [p[1] for p in parts]}},
            "dedup": keys, "lines": [r["line"] for r in recs] + [c["line"] for c in conds],
            "agents": [r["agent"] for r in recs] + [c["agent"] for c in conds], "ops": ops, "op": spec["op"], "log": log,
            "axes": {"budget_binds": len(plan) == budget, "choice_forced": forced, "trap": hx["trap"], "stat_flip": stat_flip,
                     "naive_in_order_strict": bool(naive_strict), "naive_reverse_strict": bool(rev_strict), "n_parts": len(specs),
                     "cover": sub == "cover"}}


def cp_ratio_spec(rng, recs, pert, plate, target):
    c = {"pert": pert, "plate": plate, "imaging": "original"}
    st = rng.choice(["mean", "median"])
    ctl = {"kind": "rows", "cond": {"role": "negative control", "plate": plate, "imaging": "original"}, "measure": "activity"}
    if target == "unresolved":
        return {"op": "CTRL_RATIO", "cond": c, "measure": "activity", "control": ctl, "stat": st, "form": "ratio", "cmp": ">=",
                "T": rng.choice([1.5, 2.0, 3.0])}
    a = G.stat_of(G.vals_cells(G.sel(recs, c), "activity")[0], st)
    b = G.stat_of(G.vals_cells(G.sel(recs, ctl["cond"]), "activity")[0], st)
    r_ = a / b
    cmp = rng.choice([">=", "<"])
    c_ = [t for t in (1.2, 1.5, 1.8, 2.0, 2.5, 3.0, 4.0, 5.0) if abs(r_ - t) >= max(0.12, 0.08 * t) and G.CMP[cmp](r_, t) == (target == "supported")]
    if not c_:
        raise Reject("cp T")
    return {"op": "CTRL_RATIO", "cond": c, "measure": "activity", "control": ctl, "stat": st, "form": "ratio", "cmp": cmp, "T": rng.choice(c_)}


def cp_traps(spec, recs):
    """verdicts under the naive readings: pooled imaging runs; the other statistic."""
    c = spec["cond"]
    out = {}
    pooled_a = G.vals_cells(G.sel(recs, {"pert": c["pert"], "plate": c["plate"]}), "activity")[0]
    pooled_b = G.vals_cells(G.sel(recs, {"role": "negative control", "plate": c["plate"]}), "activity")[0]
    st = spec["stat"]
    out["pooled_runs"] = "supported" if G.CMP[spec["cmp"]](G.stat_of(pooled_a, st) / G.stat_of(pooled_b, st), spec["T"]) else "refuted"
    o = "median" if st == "mean" else "mean"
    a = G.vals_cells(G.sel(recs, c), "activity")[0]
    b = G.vals_cells(G.sel(recs, spec["control"]["cond"]), "activity")[0]
    out["other_stat"] = "supported" if G.CMP[spec["cmp"]](G.stat_of(a, o) / G.stat_of(b, o), spec["T"]) else "refuted"
    return out


def m2_cp_item(rng, cp, split, cell, used):
    sub, comp, target = cell["sub"], cell["comp"], cell["target"]
    pert = rng.choice(cp.perts)
    n_parts = 1 if sub == "single" else 2
    pv = [target] if n_parts == 1 else {("and", "supported"): ["supported", "supported"], ("and", "refuted"): ["supported", "refuted"],
                                        ("or", "supported"): ["refuted", "supported"], ("or", "refuted"): ["refuted", "refuted"]}[(comp, target)]
    pv = list(pv)
    rng.shuffle(pv)
    plates = rng.sample(cp.plates, n_parts)
    if not any(p in cp.reimaged for p in plates) and rng.random() < 0.7:
        plates[0] = rng.choice(cp.reimaged)
        if len(set(plates)) < len(plates):
            raise Reject("plates")
    extra = rng.sample([p for p in cp.plates if p not in plates], rng.randint(0, 1))
    tplates = sorted(set(plates) | set(extra))
    keys = [cond_key({"pert": pert, "plate": p}) for p in plates]
    if any(k in used for k in keys):
        raise Reject("near-duplicate condition")
    perts_keep = set(rng.sample(cp.perts, 6)) | {pert}
    recs = cp.table(tplates, with_repeat=True, perts=perts_keep)
    specs = [cp_ratio_spec(rng, recs, pert, p, v) for p, v in zip(plates, pv)]
    if n_parts == 2:
        specs[1]["stat"] = specs[0]["stat"]
        r2 = cp_ratio_spec(rng, recs, pert, plates[1], pv[1])
        if r2["stat"] != specs[0]["stat"]:
            raise Reject("stat")
        specs[1] = r2
    spec = specs[0] if n_parts == 1 else {"op": comp.upper(), "parts": specs}
    G.reset_reg()
    for sp, v_ in zip(specs, pv):
        vv, _, _, mm = G.evaluate(sp, recs, "cp_long", CTX_C)
        if vv != v_ or mm < 1.0:
            raise Reject("cp part")
    G.reset_reg()
    v, alts, _, m = G.evaluate(spec, recs, "cp_long", CTX_C)
    if v != target:
        raise Reject("cp verdict")
    traps = [cp_traps(sp, recs) for sp in specs]
    trap = any(t["pooled_runs"] != p or t["other_stat"] != p for t, p in zip(traps, pv))
    plan = []
    for sp, pvv in zip(specs, pv):
        for a in G.oracle_actions(sp, "cp_long"):
            plan.append(a)
        if (comp == "and" and pvv == "refuted") or (comp == "or" and pvv == "supported"):
            break
    budget = n_parts
    schema, _ = permuted_schema("cp_long", split, rng)
    parts = []
    for sp in specs:
        parts.append(("atom:cp_ratio", {"pert": pert, "plate": sp["cond"]["plate"], "T": g3(sp["T"])}, ("ge",) if sp["cmp"] == ">=" else ("lt",)))
    claim, cr, pools = render_claim(parts, "comp:single" if n_parts == 1 else f"comp:{comp}2", rng)
    rules = [R(f"fz:rule:general{i}") for i in (1, 2, 3)] + [R("fz:rule:cp_plates")]
    if n_parts == 2:
        rules.append(R("fz:rule:compose"))
    rules += [R("rule:plates_in_table", plates=", ".join(tplates)), R("fz:rule:cp_ratio", stat=specs[0]["stat"])]
    desc = describe(schema, "cp_long", budget, budget + 1, rules)
    G.reset_reg()
    G.evaluate(spec, recs, "cp_long", CTX_C)
    hx = {"subtype": f"{sub}_cp" + (f"|{comp}" if comp else ""), "spec": spec, "part_verdicts": pv, "budget": budget, "trap": trap,
          "naive_cp": traps, "margin_ratio": round(m, 3)}
    log = list(LOG)
    public, hidden, table = finish("M2", split, "cp_long", schema, recs, claim, desc, v, alts, plan, budget, budget + 1, hx)
    log = list(LOG)
    broad = sorted({cp.broad[r["pert"]] for r in recs if r["role"] == "treatment"})
    return {"public": public, "hidden": hidden, "table": table, "note": lambda: R("note:m2", v=v), "claim_render": cr, "pools": pools,
            "claim_spec": {"claim_type": f"M2:{sub}_cp", "semantics": {"mechanic": "M2", "spec": spec, "budget": budget,
                                                                       "definition": "v2 grammar spec on Cell Painting train plates"},
                           "slots": {"parts": [p[1] for p in parts]}},
            "dedup": keys, "lines": [], "agents": [], "brca": False, "cp": {"plates": tplates, "broad": broad},
            "ops": G.ops_in(spec), "op": spec["op"], "log": log,
            "axes": {"budget_binds": len(plan) == budget, "choice_forced": False, "trap": trap, "stat_flip": any(t["other_stat"] != p for t, p in zip(traps, pv)),
                     "run_flip": any(t["pooled_runs"] != p for t, p in zip(traps, pv)), "n_parts": n_parts, "cover": False}}


# =================================================================== M3: control-growth QC (per-item threshold and rule form)
def m3_plan_cells(n, rng):
    nv = {"supported": n // 3, "refuted": n // 3}
    nv["unresolved"] = n - 2 * (n // 3)
    cells = []
    for v, k in nv.items():
        for j in range(k):
            cause = None if v != "unresolved" else ("untested" if j % 8 == 7 else "qc")
            cells.append({"target": v, "cause": cause, "near": j % 2 == 0})
    rng.shuffle(cells)
    kinds = ["level", "level", "ratio", "netloss", "replicate", "level", "ratio", "replicate", "level", "netloss"]
    forms = ["ratio", "doublings", "ratio", "percent"]
    for j, c in enumerate(cells):
        c["kind"] = kinds[j % 10]
        c["form"] = forms[(j * 3) % 4]
        c["slack"] = j % 3 == 0
        c["orient"] = j % 12 == 0
    rng.shuffle(cells)
    return cells


def m3_assign_thresholds(cells, src, rng):
    """The QC threshold is drawn per cell from one distribution whatever the target verdict, so its value does not predict pass/fail.
    The range is the split's own ctrl/t0 spread (10th-90th percentile, pulled in by 12%) so both outcomes stay reachable; the builder
    then searches for a condition whose ratio lands on the required side (near: 2-10% from the threshold, else 10-45%)."""
    qs = sorted(qc_ratio(G.sel(src.by[k], {"dose": d}))[0] for k in src.pairs for d in src.doses[k]
                if len(G.sel(src.by[k], {"dose": d})) >= 2)
    lo, hi = qs[int(0.10 * len(qs))] * 1.12, qs[int(0.90 * len(qs))] / 1.12

    def n_in(a, b):
        return bisect.bisect_right(qs, b) - bisect.bisect_left(qs, a)

    def feasible(T, near):   # enough conditions on both sides of T inside the required gap window
        if near:
            return n_in(T * 1.02, T * 1.10) >= 8 and n_in(T / 1.10, T / 1.02) >= 8
        return n_in(T * 1.10, T * 1.45) >= 8 and n_in(T / 1.45, T / 1.10) >= 8

    rngs = {(f, nr): [v for v in QC_GRID[f] if lo <= qc_threshold(f, v) <= hi and feasible(qc_threshold(f, v), nr)]
            for f in QC_GRID for nr in (True, False)}
    for c in cells:
        c["qc_v"] = rng.choice(rngs[(c["form"], c["near"])])
    return {"ratio_lo": round(lo, 3), "ratio_hi": round(hi, 3)}


def build_m3_item(rng, src, split, cell, used):
    for attempt in range(4000):
        del LOG[:]
        try:
            return m3_item(rng, src, split, cell, used)
        except Reject as e:
            REJ[str(e)[:40]] += 1
            continue
        except (G.Unresolvable, IndexError, ValueError, ZeroDivisionError):
            continue
    raise Reject(f"M3 shortfall {cell}")


def m3_item(rng, src, split, cell, used):
    target, cause, kind = cell["target"], cell["cause"], cell["kind"]
    line, agent = rng.choice(src.pairs)
    doses = src.doses[(line, agent)]
    if cause == "untested":
        d = rng.choice([x for x in GN.CLEAR_UNTESTED if GN.logdist(x, doses) >= 0.15])
    else:
        d = rng.choice(doses)
    cond = {"line": line, "agent": agent, "dose": d}
    if cond_key(cond) in used:
        raise Reject("near-duplicate condition")
    rs = src.cond_recs(cond)
    form, v_ = cell["form"], cell["qc_v"]
    T = qc_threshold(form, v_)
    if cause == "untested":
        spec = atom_spec(rng, src, kind, "unresolved", cond)
        q = None
    else:
        if len(rs) < 2:
            raise Reject("reps")
        q = qc_ratio(rs)[0]
        r_ = q / T if target != "unresolved" else T / q
        if not (1.02 <= r_ <= 1.10 if cell["near"] else 1.10 < r_ <= 1.45):
            raise Reject("qc window")
        naive_t = target if target != "unresolved" else rng.choice(["supported", "refuted"])
        spec = atom_spec(rng, src, kind, naive_t, cond)
    recs = src.table(rng, [(line, agent)])
    G.reset_reg()
    vn, salts, _, m = G.evaluate(spec, recs, "brca_long", CTX_B)
    if cause == "untested":
        if vn != "unresolved":
            raise Reject("untested")
        verdict, alts = "unresolved", salts
    else:
        if vn == "unresolved" or m < 1.0:
            raise Reject("naive")
        q2, cc, ct = qc_ratio(G.sel(recs, cond))
        qalts = ratio_alts(cc, ct, "mean")
        if q2 >= T:
            verdict, alts = vn, product([qalts, salts])
        else:
            verdict, alts = "unresolved", qalts
    if verdict != target:
        raise Reject("verdict")
    wsn = where_b(cond)
    qc_act = {"action": "control", "name": "compare", "args": {"a": {"where": wsn, "column": "cell_count__ctrl"},
                                                               "b": {"where": wsn, "column": "cell_count__time0"}}}
    plan = [qc_act] + ([] if verdict == "unresolved" else G.oracle_actions(spec, "brca_long"))
    if cause == "untested" and rng.random() < 0.8:
        plan = [absence_route(rng, recs, cond, "brca_long", "cell_count__ctrl", 0.6)[0]]
    if rng.random() < 0.25 and verdict != "unresolved":
        plan = plan[::-1]
    min_plan = len(plan)
    budget = 2 + (1 if cell["slack"] else 0)
    if budget - len(plan) >= 1 and cell.get("orient"):
        plan = [SCHEMA_ACT] + plan      # orientation: read the table's key values first
    schema, _ = permuted_schema("brca_long", split, rng)
    ct_, sl, need = atom_slots(spec, rng)
    claim, cr, pools = render_claim([(ct_, sl, need)], "comp:single", rng)
    qrule = {"ratio": lambda: R("rule:qc_ratio", q=g3(v_)), "doublings": lambda: R("rule:qc_doublings", d=g3(v_)),
             "percent": lambda: R("rule:qc_percent", p=str(v_))}[form]()
    rules = [R(f"fz:rule:general{i}") for i in (1, 2, 3)] + [R("fz:rule:units"), qrule] + atom_rules([spec])
    desc = describe(schema, "brca_long", budget, budget + 1, rules)
    G.reset_reg()
    G.evaluate(spec, recs, "brca_long", CTX_B)
    if q is not None:
        ratio_alts(cc, ct, "mean")
    qinfo = {"form": form, "value": v_, "T": round(T, 4), "q": round(q, 4) if q is not None else None,
             "rel_gap": round(abs(q / T - 1), 4) if q is not None else None}
    hx = {"subtype": f"{kind}|{'untested' if cause == 'untested' else ('qc_fail' if verdict == 'unresolved' else 'qc_pass')}", "spec": spec,
          "qc": qinfo, "naive_noqc_verdict": vn, "trap": vn != verdict, "budget": budget, "cond": cond, "margin_ratio": round(m, 3)}
    log = list(LOG)
    public, hidden, table = finish("M3", split, "brca_long", schema, recs, claim, desc, verdict, alts, plan, budget, budget + 1, hx)
    log = list(LOG)
    status = "fails" if verdict == "unresolved" and cause != "untested" else "passes"

    def note():
        if cause == "untested":
            return R("note:untested")
        return R("note:m3", qc=status, v=verdict)

    return {"public": public, "hidden": hidden, "table": table, "note": note, "claim_render": cr, "pools": pools,
            "claim_spec": {"claim_type": f"M3:{kind}", "semantics": {"mechanic": "M3_growth_qc", "spec": spec, "qc": qinfo,
                                                                    "definition": "unresolved if mean ctrl / mean t0 over the condition's rows is "
                                                                                  "below T (T from the rule form); otherwise the atom's verdict"},
                           "slots": {"parts": [sl]}},
            "dedup": [cond_key(cond)], "lines": [r["line"] for r in recs] + [line], "agents": [r["agent"] for r in recs] + [agent],
            "ops": G.ops_in(spec) + ["CTRL_RATIO"], "op": spec["op"], "log": log,
            "axes": {"budget_binds": min_plan == budget, "orient_schema": plan[0] == SCHEMA_ACT and min_plan < len(plan), "trap": vn != verdict,
                     "qc_form": form, "qc_rel_gap": qinfo["rel_gap"],
                     "qc_near": qinfo["rel_gap"] is not None and qinfo["rel_gap"] <= 0.10, "unresolved_cause": cause or (
                         "qc" if verdict == "unresolved" else None), "line": line}}


# =================================================================== M4: the model computes the statistic from raw rows (runner shows 30)
M4_PLAN = [("level", 28), ("ratio", 14), ("netloss", 10), ("gr_counts", 18), ("pooled", 30), ("untested", 25), ("floor", 25)]
M4_CP = {"level": 5, "ratio": 5}


def m4_plan_cells(n, rng, split, has_cp):
    base = sum(k for _, k in M4_PLAN)
    cells = []
    for sub, k in M4_PLAN:
        kk = round(k * n / base) if n != base else k
        for j in range(kk):
            tgt = "unresolved" if sub in ("untested", "floor") else ["supported", "refuted"][j % 2]
            cp = has_cp and split == "train" and sub in M4_CP and j < M4_CP[sub] * (n / base)
            cells.append({"sub": sub, "target": tgt, "cp": bool(cp)})
    while len(cells) > n:
        cells.pop(rng.randrange(len(cells)))
    while len(cells) < n:
        cells.append(dict(rng.choice([c for c in cells if not c["cp"]])))
    rng.shuffle(cells)
    for j, c in enumerate(cells):
        c["slack"] = j % 2 == 0
        c["orient"] = j % 6 == 0
    return cells


def straddles(vals, T):
    return min(vals) < T < max(vals)


def gr_row(r):
    return 2 ** (math.log2(r["count"] / r["t0"]) / math.log2(r["ctrl"] / r["t0"])) - 1


def build_m4_item(rng, src, cpsrc, split, cell, used):
    for attempt in range(4000):
        del LOG[:]
        try:
            if cell["cp"]:
                return m4_cp_item(rng, cpsrc, split, cell, used)
            return m4_item(rng, src, split, cell, used)
        except Reject as e:
            REJ[str(e)[:40]] += 1
            continue
        except (G.Unresolvable, IndexError, ValueError, ZeroDivisionError):
            continue
    raise Reject(f"M4 shortfall {cell}")


def m4_item(rng, src, split, cell, used):
    sub, target = cell["sub"], cell["target"]
    line, agent = rng.choice(src.pairs)
    rs_all = src.by[(line, agent)]
    doses = src.doses[(line, agent)]
    m_rows = rng.choice([2, 3, 3, 4])
    if sub == "pooled":
        cond = {"line": line, "agent": agent}
        if len(rs_all) <= 30:
            raise Reject("pooled small")
        sn = "brca_gr"
    else:
        if sub == "untested":
            d = rng.choice([x for x in GN.CLEAR_UNTESTED if GN.logdist(x, doses) >= 0.15])
        else:
            d = rng.choice(doses)
        cond = {"line": line, "agent": agent, "dose": d}
    if cond_key(cond) in used:
        raise Reject("near-duplicate condition")
    rs = G.sel(rs_all, cond)
    if sub == "floor":
        if not rs or len(rs) >= 4:
            raise Reject("floor")
        m_rows = rng.choice([x for x in (2, 3, 4) if x > len(rs)])
    elif sub not in ("untested", "pooled"):
        if len(rs) < max(3, m_rows) or len(rs) > 10:
            raise Reject("rows")
    recs = src.table(rng, [(line, agent)])
    if sub in ("ratio", "netloss", "gr_counts"):
        sn = "brca_counts"
    elif sub in ("untested", "floor"):
        sn = rng.choice(["brca_gr", "brca_long", "brca_counts"])
    elif sub == "level":
        sn = rng.choice(["brca_gr", "brca_gr", "brca_long"])
    kind = {"level": "level", "pooled": "level", "ratio": "ratio", "netloss": "netloss", "gr_counts": "gr_counts"}.get(sub)
    if sub in ("untested", "floor"):
        kind = rng.choice(["level", "level"]) if sn != "brca_counts" else rng.choice(["ratio", "netloss", "gr_counts"])
    G.reset_reg()
    extra_rules, trapinfo, sv = [], {}, None
    meas = [c["dim"] for c in G.SCHEMAS[sn]["columns"] if c["kind"] == "measure"]
    if sub in ("untested", "floor"):
        if kind == "level":
            spec = {"op": "LEVEL", "cond": cond, "measure": "GR", "stat": rng.choice(["mean", "median"]), "cmp": rng.choice(["<", "<=", ">", ">="]),
                    "T": round(rng.uniform(-0.2, 0.9), 2)}
        elif kind in ("ratio", "netloss"):
            spec = atom_spec(rng, src, kind, "unresolved", cond)
        else:
            spec = {"op": "GR_COUNTS", "cond": cond, "cmp": rng.choice(["<=", ">"]), "T": round(rng.choice(range(-40, 110, 5)) / 100, 2)}
        if sub == "untested":
            verdict, alts = "unresolved", [[G.cond_key(cond)]]
        else:
            verdict, alts = "unresolved", n_alts(G.sel(recs, cond), meas)
    elif kind == "level":
        st = rng.choice(["mean", "median"]) if sub == "level" else "mean"
        cmp = rng.choice(["<", "<=", ">", ">="])
        vals = G.vals_cells(rs, "GR")[0]
        x = G.stat_of(vals, st)
        if sub == "level":
            good = [T for T in [round(k / 100, 2) for k in range(-50, 120)] if straddles(vals, T) and abs(x - T) >= 0.065 and
                    G.CMP[cmp](x, T) == (target == "supported") and all(abs(y - T) >= 0.01 for y in vals)]
        else:
            good = [T for T in [round(k / 100, 2) for k in range(-50, 120)] if 0.04 <= abs(x - T) <= 0.25 and
                    G.CMP[cmp](x, T) == (target == "supported")]
        if not good:
            raise Reject("T")
        spec = {"op": "LEVEL", "cond": cond, "measure": "GR", "stat": st, "cmp": cmp, "T": rng.choice(good)}
        verdict, alts, _, mm = G.evaluate(spec, recs, sn, CTX_B)
        if verdict != target:
            raise Reject("v")
        sv = round(x, 4)
        nsup = sum(G.CMP[cmp](y, spec["T"]) for y in vals)
        trapinfo = {"naive_majority_verdict": "supported" if nsup * 2 > len(vals) else ("refuted" if nsup * 2 < len(vals) else "tie"),
                    "naive_other_stat_verdict": "supported" if G.CMP[cmp](G.stat_of(vals, "median" if st == "mean" else "mean"), spec["T"]) else "refuted"}
    elif kind in ("ratio", "netloss"):
        spec = atom_spec(rng, src, kind, target, cond)
        verdict, alts, _, mm = G.evaluate(spec, recs, sn, CTX_B)
        if verdict != target or mm < 1.2:
            raise Reject("v")
        cm = spec["control"]["measure"]
        per = [r["count"] / r[cm] for r in G.sel(recs, cond)]
        nsup = sum(G.CMP[spec["cmp"]](y, spec["T"]) for y in per)
        trapinfo = {"naive_majority_verdict": "supported" if nsup * 2 > len(per) else ("refuted" if nsup * 2 < len(per) else "tie")}
    else:   # gr_counts
        rows = G.sel(recs, cond)
        if not (3 <= len(rows) <= 4) or any(r["count"] is None or r["count"] <= 0 or r["ctrl"] / r["t0"] < 1.3 for r in rows):
            raise Reject("gr rows")
        grs = [gr_row(r) for r in rows]
        x = mean(grs)
        cmp = rng.choice(["<=", ">"])
        good = [T for T in [round(k / 100, 2) for k in range(-40, 110, 5)] if 0.08 <= abs(x - T) <= 0.3 and G.CMP[cmp](x, T) == (target == "supported")]
        if not good:
            raise Reject("T")
        T = rng.choice(good)
        spec = {"op": "GR_COUNTS", "cond": cond, "cmp": cmp, "T": T}
        cells = [c for m_ in ("count", "ctrl", "t0") for c in G.vals_cells(rows, m_)[1]]
        alts = [[G.cell_key("gr_mean", cells)]]
        verdict = "supported" if G.CMP[cmp](x, T) else "refuted"
        sv = round(x, 4)
        naive_ratio = "supported" if G.CMP[cmp](mean([r["count"] for r in rows]) / mean([r["ctrl"] for r in rows]), T) else "refuted"
        nsup = sum(G.CMP[cmp](y, T) for y in grs)
        trapinfo = {"naive_ratio_as_gr_verdict": naive_ratio,
                    "naive_majority_verdict": "supported" if nsup * 2 > len(grs) else ("refuted" if nsup * 2 < len(grs) else "tie")}
    if verdict != target:
        raise Reject("verdict")
    # plan
    wsn = G.where_of(sn, cond)
    if sub == "pooled":
        ds = sorted({E.sig(r["dose"], 3) for r in G.sel(recs, cond)})
        best = None
        for cut in range(1, len(ds)):
            a_, b_ = ds[:cut], ds[cut:]
            na = sum(1 for r in G.sel(recs, cond) if E.sig(r["dose"], 3) in a_)
            if na <= 30 and len(G.sel(recs, cond)) - na <= 30:
                best = (a_, b_)
                break
        if not best:
            raise Reject("split")
        plan = [{"action": "inspect", "target": "rows", "args": {"where": {**wsn, "concentration": list(best[0])}}},
                {"action": "inspect", "target": "rows", "args": {"where": {**wsn, "concentration": list(best[1])}}}]
    else:
        plan = [{"action": "inspect", "target": "rows", "args": {"where": wsn}}]
        if sub == "untested" and dose_absent_tablewide(recs, cond["dose"]) and rng.random() < 0.8:
            plan = [SCHEMA_ACT]
    min_plan = len(plan)
    budget = len(plan) + (1 if cell["slack"] else 0)
    if cell["slack"] and cell.get("orient") and plan[0] != SCHEMA_ACT:
        plan = [SCHEMA_ACT] + plan      # orientation: read the table's key values first
    n_cond_rows = len(G.sel(recs, cond))
    schema, _ = permuted_schema(sn, split, rng)
    D_ = dtext(cond["dose"], rng) if "dose" in cond else None
    if kind == "gr_counts":
        claim, cr, pools = render_single("M4:gr_counts", {"A": agent, "L": line, "D": D_, "wt": "at most" if spec["cmp"] == "<=" else "above",
                                                           "T": GN.tnum(spec["T"])}, rng)
    elif sub == "pooled":
        claim, cr, pools = render_single("M4:pooled", {"A": agent, "L": line, "n": str(len({r["dose"] for r in G.sel(recs, cond)})),
                                                        "cw": rng.choice(GN.CMPW[spec["cmp"]]), "T": GN.tnum(spec["T"])}, rng)
    else:
        ct_, sl, need = atom_slots(spec, rng)
        sl["D"] = D_
        claim, cr, pools = render_claim([(ct_, sl, need)], "comp:single", rng)
    rules = [R(f"fz:rule:general{i}") for i in (1, 2, 3)] + [R("fz:rule:units"), R("rule:min_rows", m=str(m_rows))]
    if kind == "gr_counts":
        rules += [R("fz:rule:gr_formula"), R("fz:rule:gr_cmp")]
    elif sub == "pooled":
        rules += [R("rule:pooled")]
    else:
        rules += atom_rules([spec])
    desc = describe(schema, sn, budget, budget + 1, rules)
    G.reset_reg()
    if sub == "untested":
        G.cond_key(cond)
    elif sub == "floor":
        n_alts(G.sel(recs, cond), meas)
    elif kind == "gr_counts":
        G.cell_key("gr_mean", [c for m_ in ("count", "ctrl", "t0") for c in G.vals_cells(G.sel(recs, cond), m_)[1]])
    else:
        G.evaluate(spec, recs, sn, CTX_B)
    trap = any(v_ not in (verdict, None) for v_ in trapinfo.values())
    hx = {"subtype": f"{sub}|{kind}" if sub in ("untested", "floor") else sub, "spec": spec, "min_rows": m_rows, "stat_value": sv,
          "trap": trap, **trapinfo, "cond": cond, "n_condition_rows": n_cond_rows, "budget": budget}
    log = list(LOG)
    public, hidden, table = finish("M4", split, sn, schema, recs, claim, desc, verdict, alts, plan, budget, budget + 1, hx,
                                   {"mode": "raw", "rows_shown": 30})
    log = list(LOG)
    naive_unsplit = None
    if sub == "pooled":
        naive_unsplit = bool(try_strict(public, hidden, table, [{"action": "inspect", "target": "rows", "args": {"where": wsn}}],
                                        {"action": "verdict", "verdict": verdict, "note": "naive"}))
        if naive_unsplit:
            raise Reject("pooled item solvable from one 30-row view")
        hidden["naive_unsplit_rows_strict"] = naive_unsplit

    def note():
        if sub == "untested":
            return R("note:untested")
        if sub == "floor":
            return R("note:floor")
        return R("note:m4", extra=f" (computed statistic {sv})" if sv is not None else "", v=verdict)

    op = {"level": "LEVEL", "ratio": "CTRL_RATIO", "netloss": "CTRL_RATIO", "gr_counts": "LEVEL"}[kind]
    return {"public": public, "hidden": hidden, "table": table, "note": note, "claim_render": cr, "pools": pools,
            "claim_spec": {"claim_type": f"M4:{sub}", "semantics": {"mechanic": "M4", "spec": spec, "min_rows": m_rows, "rows_shown": 30,
                                                                    "definition": "statistic computed by the solver from raw rows; unresolved if the "
                                                                                  "condition has no rows or fewer than min_rows rows"},
                           "slots": cr["slots"] if isinstance(cr, dict) else {"parts": [p["slots"] for p in cr[1:]]}},
            "dedup": [cond_key(cond)], "lines": [r["line"] for r in recs] + [line], "agents": [r["agent"] for r in recs] + [agent],
            "ops": [op], "op": op, "log": log,
            "axes": {"budget_binds": min_plan == budget, "orient_schema": min_plan < len(plan), "row_cap_binds": n_cond_rows > 30,
                     "naive_unsplit_rows_strict": naive_unsplit, "trap": trap,
                     "unresolved_cause": sub if sub in ("untested", "floor") else None, "min_rows": m_rows}}


def m4_cp_item(rng, cp, split, cell, used):
    sub, target = cell["sub"], cell["target"]
    pert = rng.choice(cp.perts)
    plate = rng.choice(cp.reimaged if rng.random() < 0.6 else cp.plates)
    c = {"pert": pert, "plate": plate, "imaging": "original"}
    if cond_key(c) in used:
        raise Reject("near-duplicate condition")
    tplates = sorted({plate} | set(rng.sample(cp.plates, 1)))
    recs = cp.table(tplates, with_repeat=True, perts=set(rng.sample(cp.perts, 6)) | {pert})
    vals = G.vals_cells(G.sel(recs, c), "activity")[0]
    st = rng.choice(["mean", "median"])
    m_rows = rng.choice([2, 3])
    if sub == "level":
        cmp = rng.choice([">", "<", ">=", "<="])
        x = G.stat_of(vals, st)
        good = [T for T in [round(k / 20, 2) for k in range(10, 80)] if straddles(vals, T) and abs(x - T) >= 0.13 and
                G.CMP[cmp](x, T) == (target == "supported")]
        if not good:
            raise Reject("T")
        spec = {"op": "LEVEL", "cond": c, "measure": "activity", "stat": st, "cmp": cmp, "T": rng.choice(good)}
        plan = [{"action": "inspect", "target": "rows", "args": {"where": {"treatment": pert, "plate_barcode": plate, "imaging_run": "original"}}}]
        o = "median" if st == "mean" else "mean"
        nsup = sum(G.CMP[cmp](y, spec["T"]) for y in vals)
        pooled = G.vals_cells(G.sel(recs, {"pert": pert, "plate": plate}), "activity")[0]
        trapinfo = {"naive_other_stat_verdict": "supported" if G.CMP[cmp](G.stat_of(vals, o), spec["T"]) else "refuted",
                    "naive_majority_verdict": "supported" if nsup * 2 > len(vals) else ("refuted" if nsup * 2 < len(vals) else "tie"),
                    "naive_pooled_runs_verdict": "supported" if G.CMP[cmp](G.stat_of(pooled, st), spec["T"]) else "refuted"}
    else:
        spec = cp_ratio_spec(rng, recs, pert, plate, target)
        st = spec["stat"]
        plan = [{"action": "inspect", "target": "rows", "args": {"where": {"treatment": pert, "plate_barcode": plate, "imaging_run": "original"}}},
                {"action": "inspect", "target": "rows", "args": {"where": {"role": "negative control", "plate_barcode": plate, "imaging_run": "original"}}}]
        t = cp_traps(spec, recs)
        trapinfo = {"naive_other_stat_verdict": t["other_stat"], "naive_pooled_runs_verdict": t["pooled_runs"]}
    G.reset_reg()
    verdict, alts, _, mm = G.evaluate(spec, recs, "cp_long", CTX_C)
    if verdict != target or mm < 1.0:
        raise Reject("cp v")
    trap = any(v_ not in (verdict, None) for v_ in trapinfo.values())
    if not trap:
        raise Reject("cp item decided by every naive reading")
    budget = len(plan) + (1 if cell["slack"] else 0)
    schema, _ = permuted_schema("cp_long", split, rng)
    if sub == "level":
        claim, cr, pools = render_claim([("atom:cp_level", {"pert": pert, "plate": plate, "st": st, "cw": rng.choice(GN.CMPW[spec["cmp"]]),
                                                            "T": GN.tnum(spec["T"])}, ())], "comp:single", rng)
        krule = R("rule:cp_level_m4", stat=st)
    else:
        claim, cr, pools = render_claim([("atom:cp_ratio", {"pert": pert, "plate": plate, "T": g3(spec["T"])},
                                          ("ge",) if spec["cmp"] == ">=" else ("lt",))], "comp:single", rng)
        krule = R("fz:rule:cp_ratio", stat=st)
    rules = [R(f"fz:rule:general{i}") for i in (1, 2, 3)] + [R("fz:rule:cp_plates"), R("rule:min_rows", m=str(m_rows)), krule]
    desc = describe(schema, "cp_long", budget, budget + 1, rules)
    G.reset_reg()
    G.evaluate(spec, recs, "cp_long", CTX_C)
    hx = {"subtype": f"{sub}_cp", "spec": spec, "min_rows": m_rows, "trap": trap, **trapinfo, "cond": c, "budget": budget}
    log = list(LOG)
    public, hidden, table = finish("M4", split, "cp_long", schema, recs, claim, desc, verdict, alts, plan, budget, budget + 1, hx,
                                   {"mode": "raw", "rows_shown": 30})
    log = list(LOG)
    broad = sorted({cp.broad[r["pert"]] for r in recs if r["role"] == "treatment"})
    return {"public": public, "hidden": hidden, "table": table, "note": lambda: R("note:m4", extra="", v=verdict), "claim_render": cr,
            "pools": pools, "claim_spec": {"claim_type": f"M4:{sub}_cp", "semantics": {"mechanic": "M4", "spec": spec, "min_rows": m_rows,
                                                                                     "rows_shown": 30}, "slots": {"parts": [p["slots"] for p in cr[1:]]}},
            "dedup": [cond_key(c)], "lines": [], "agents": [], "brca": False, "cp": {"plates": tplates, "broad": broad},
            "ops": G.ops_in(spec), "op": spec["op"], "log": log,
            "axes": {"budget_binds": len(plan) == budget, "row_cap_binds": False, "trap": trap, "unresolved_cause": None, "min_rows": m_rows}}


BUILDERS = {"M1": lambda rng, b, c, split, cell, used: build_m1_item(rng, b, split, cell, used),
            "M2": build_m2_item,
            "M3": lambda rng, b, c, split, cell, used: build_m3_item(rng, b, split, cell, used),
            "M4": build_m4_item}


def plan_cells(mech, n, rng, split, has_cp):
    if mech == "M1":
        return m1_plan_cells(n, rng)
    if mech == "M2":
        return m2_plan_cells(n, rng, split, has_cp)
    if mech == "M3":
        return m3_plan_cells(n, rng)
    return m4_plan_cells(n, rng, split, has_cp)


# =================================================================== held-out plans (25 per mechanic; BRCA held-out lines only)
M2_PLAN_HO = [("skip_a", "and", "refuted", 2), ("skip_a", "or", "supported", 2), ("skip_b", "and", "refuted", 1), ("skip_b", "or", "supported", 1),
              ("skip_d", "and", "refuted", 1), ("skip_d", "or", "supported", 1), ("single", None, "supported", 1), ("single", None, "refuted", 1),
              ("single", None, "unresolved", 2), ("and2", "and", "supported", 1), ("and2", "and", "unresolved", 2), ("or2", "or", "refuted", 1),
              ("or2", "or", "unresolved", 2), ("cover", "and", "refuted", 1), ("cover", "or", "unresolved", 1), ("cover", "and", "supported", 1),
              ("kofn", None, "supported", 1), ("kofn", None, "refuted", 1), ("kofn", None, "unresolved", 2)]
M4_PLAN_HO = [("level", 4), ("ratio", 3), ("netloss", 2), ("gr_counts", 3), ("pooled", 5), ("untested", 4), ("floor", 4)]


def ho_plan_cells(mech, n, rng):
    if mech == "M2":
        cells = [{"sub": sub, "comp": comp, "target": v, "cp": False} for sub, comp, v, k in M2_PLAN_HO for _ in range(k)]
    elif mech == "M4":
        cells = []
        j = 0
        for sub, k in M4_PLAN_HO:
            for _ in range(k):
                cells.append({"sub": sub, "target": "unresolved" if sub in ("untested", "floor") else ["supported", "refuted"][j % 2], "cp": False})
                if sub not in ("untested", "floor"):
                    j += 1
        for i, c in enumerate(cells):
            c["slack"] = i % 2 == 0
    elif mech == "M1":
        return m1_plan_cells(n, rng)
    else:
        return m3_plan_cells(n, rng)
    assert len(cells) == n, (mech, len(cells))
    rng.shuffle(cells)
    return cells


def m2_kofn_item(rng, src, split, cell, used):
    """k-of-n named cell lines (AT_LEAST_K, a held-out operator: held-out episodes only)."""
    assert split != "train"
    target = cell["target"]
    agent = rng.choice(src.agents)
    pairs = [(l, a) for (l, a) in src.pairs if a == agent]
    if len(pairs) < 4:
        raise Reject("kofn pairs")
    common = Counter(d for l, a in pairs for d in src.doses[(l, a)])
    dd = sorted(d for d, c in common.items() if c >= 4)
    if not dd:
        raise Reject("kofn doses")
    d = rng.choice(dd)
    tested = [l for l, a in pairs if any(E.num_match(x, d) for x in src.doses[(l, a)])]
    nmiss = 0 if target != "unresolved" else 1
    n_named = min(5, len(tested) + nmiss)
    if len(tested) < n_named - nmiss:
        raise Reject("kofn tested")
    named = sorted(rng.sample(tested, n_named - nmiss))
    # unresolved: one named line whose rows for this agent are not in the table (it appears with another agent only)
    others = [l for l in src.lines if l not in named and any(k[0] == l and k[1] != agent for k in src.by)]
    if nmiss and len(others) < nmiss:
        raise Reject("kofn missing")
    missing = sorted(rng.sample(others, nmiss)) if nmiss else []
    named_all = sorted(named + missing)
    k = 3 if len(named_all) >= 5 else 2
    P_ = rng.choice([0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8])
    cmp = rng.choice(["<=", ">"])
    conds = [{"line": l, "agent": agent, "dose": d} for l in named_all]
    keys = [cond_key(c) for c in conds]
    if any(x in used for x in keys):
        raise Reject("near-duplicate condition")
    recs = [r for l in named for r in src.by[(l, agent)]]
    for l in missing:
        oa = [a for a in src.agents if (l, a) in src.by and a != agent]
        recs += src.by[(l, rng.choice(oa))]
    G.reset_reg()
    parts = []
    for c in conds:
        rs = G.sel(recs, c)
        ca, cb = G.vals_cells(rs, "count")[1], G.vals_cells(rs, "ctrl")[1]
        if not ca:
            parts.append((c["line"], "unresolved", [[G.cond_key(c)]]))
            continue
        r_ = mean(G.vals_cells(rs, "count")[0]) / mean(G.vals_cells(rs, "ctrl")[0])
        if abs(r_ - P_) < 0.06:
            raise Reject("kofn margin")
        parts.append((c["line"], "supported" if G.CMP[cmp](r_, P_) else "refuted", ratio_alts(ca, cb)))
    n = len(parts)
    ns = sum(p[1] == "supported" for p in parts)
    nr = sum(p[1] == "refuted" for p in parts)
    if ns >= k:
        v = "supported"
        alts = []
        for combo in itertools.combinations([p for p in parts if p[1] == "supported"], k):
            alts += product([p[2] for p in combo], cap=60)
    elif nr > n - k:
        v = "refuted"
        alts = []
        for combo in itertools.combinations([p for p in parts if p[1] == "refuted"], n - k + 1):
            alts += product([p[2] for p in combo], cap=60)
    else:
        v, alts = "unresolved", product([p[2] for p in parts], cap=300)
    alts = alts[:300]
    if v != target:
        raise Reject("kofn verdict")
    w = {"agent": agent, "concentration": E.sig(d, 3)}
    plan = [{"action": "analysis", "name": "groupby", "args": {"where": w, "by": "cell_line", "column": "cell_count"}},
            {"action": "analysis", "name": "groupby", "args": {"where": w, "by": "cell_line", "column": "cell_count__ctrl"}}]
    budget = 2
    schema, _ = permuted_schema("brca_long", split, rng)
    lines, doses = table_lists(recs)
    claim, cr, pools = render_single("M2:kofn", {"A": agent, "D": dtext(d, rng), "wt": "at most" if cmp == "<=" else "more than", "P": pct(P_),
                                                  "k": str(k), "n": str(n), "nl": join_and(named_all)}, rng)
    rules = [R(f"fz:rule:general{i}") for i in (1, 2, 3)] + [R("fz:rule:units"), R("fz:rule:atleast_lines"),
                                                              R("rule:lines_in_table", lines=", ".join(lines)),
                                                              R("rule:doses_in_table", doses=", ".join(E.fmt(x) for x in doses)), R("fz:rule:kofn_value")]
    desc = describe(schema, "brca_long", budget, budget + 1, rules)
    spec = {"op": "AT_LEAST_K", "cond": {"agent": agent, "dose": d}, "by": "line", "groups": named_all, "k": k, "measure": "relative count",
            "cmp": cmp, "T": P_}
    # hidden["spec"] carries the exact v2-operator equivalent of AT_LEAST_K over per-line vehicle ratios (Kleene OR over every k-subset of
    # an AND of CTRL_RATIO atoms: supported iff >= k parts supported, refuted iff every k-subset has a refuted part, i.e. > n-k refuted),
    # so v2's independent verifier can re-derive the label; the AT_LEAST_K form is kept as spec_at_least_k.
    atoms = {g: {"op": "CTRL_RATIO", "cond": {"line": g, "agent": agent, "dose": d}, "measure": "count",
                 "control": {"kind": "column", "measure": "ctrl"}, "stat": "mean", "form": "ratio", "cmp": cmp, "T": P_} for g in named_all}
    dnf = {"op": "OR", "parts": [{"op": "AND", "parts": [atoms[g] for g in combo]} for combo in itertools.combinations(named_all, k)]}
    hx = {"subtype": "kofn", "spec": dnf, "spec_at_least_k": spec, "part_verdicts": [p[1] for p in parts], "budget": budget, "trap": True}
    log = list(LOG)
    public, hidden, table = finish("M2", split, "brca_long", schema, recs, claim, desc, v, alts, plan, budget, budget + 1, hx)
    log = list(LOG)
    return {"public": public, "hidden": hidden, "table": table, "note": lambda: R("note:m2", v=v), "claim_render": cr, "pools": pools,
            "claim_spec": {"claim_type": "M2:kofn", "semantics": {"mechanic": "M2", "spec": spec, "budget": budget, "spec_v2_equivalent": dnf,
                                                                 "definition": "AT_LEAST_K over named lines (held-out operator); per-line value = mean "
                                                                               "cell_count / mean cell_count__ctrl at the agent and concentration"},
                           "slots": cr["slots"]},
            "dedup": keys, "lines": [r["line"] for r in recs] + named_all, "agents": [r["agent"] for r in recs] + [agent],
            "ops": ["AT_LEAST_K"], "op": "AT_LEAST_K", "log": log,
            "axes": {"budget_binds": True, "choice_forced": False, "trap": True, "stat_flip": False, "naive_in_order_strict": None,
                     "naive_reverse_strict": None, "n_parts": n, "cover": False}}


_m2_build = build_m2_item


def build_m2_item(rng, src, cpsrc, split, cell, used):   # noqa: F811
    if cell["sub"] != "kofn":
        return _m2_build(rng, src, cpsrc, split, cell, used)
    for attempt in range(3000):
        del LOG[:]
        try:
            return m2_kofn_item(rng, src, split, cell, used)
        except Reject as e:
            REJ[str(e)[:40]] += 1
        except (G.Unresolvable, IndexError, ValueError, ZeroDivisionError):
            continue
    raise Reject(f"M2 shortfall {cell}")


BUILDERS["M2"] = build_m2_item


def plan_cells_split(mech, n, rng, split, has_cp, src):
    cells = plan_cells(mech, n, rng, split, has_cp) if split == "train" else ho_plan_cells(mech, n, rng)
    if mech == "M3":
        m3_assign_thresholds(cells, src, rng)
    return cells
