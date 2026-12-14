"""W4b ALMANAC adapter: writes sources_almanac/ADAPTER.json (field mapping, almanac_long schema, operator spec and rule lines for
W4's v2 generator, line usability, per-split capacity, ledger checks, and a consumability check through the FROZEN v2 grammar and
engine, imported read-only and patched only in memory). Sealed-half records are only counted, never printed or run.
Run: python3 -I -B adapter.py"""
import sys
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3"); import guard; guard.install()
sys.dont_write_bytecode = True
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3/ledger")
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v2/code")
import copy, gzip, json, statistics, time
from collections import Counter, defaultdict
from pathlib import Path
import ledger as L
import grammar as G          # frozen v2 code (read-only import)
from engine import Env, Table, score_trajectory

HERE = Path(__file__).resolve().parent
CANON = HERE / "canon_almanac.jsonl.gz"
STATS = json.loads((HERE / "work" / "canon_stats.json").read_text())
OUT = HERE / "ADAPTER.json"
t0 = time.time()

recs = [json.loads(l) for l in gzip.open(CANON, "rt")]
assert len(recs) == STATS["n_records"]

# ------------------------------------------------------------------ the almanac_long schema (grammar.col format)
col = G.col
ALMANAC_LONG = {
    "name": "almanac_long", "layout": "long",
    "description": ("NCI-ALMANAC growth screen: single drugs and two-drug combinations on NCI-60 cancer cell lines. One row per plate, cell "
                    "line, treatment and concentration(s); values are plate-level means. Drugs are NSC numbers; single-drug rows have an "
                    "empty `conc2_uM`. Repeat plates of one lab are separate rows (`repeat`)."),
    "columns": [col("plate", "key", "plate", "plate label"),
                col("cell_line", "key", "line", "cell line"),
                col("treatment", "key", "agent", "drug ('NSC n') or drug pair ('NSC a + NSC b')"),
                col("conc1_uM", "key", "dose", "concentration of the first (or only) drug", True, 1.0, "uM (micromolar)"),
                col("conc2_uM", "key", "dose2", "concentration of the second drug (empty for single drugs)", True, 1.0, "uM (micromolar)"),
                col("repeat", "key", "rep", "n-th plate of this lab with the same cell line, treatment and concentrations", True),
                col("PercentGrowth", "measure", "PG", "percent growth as reported, time-zero based: 100 = as the vehicle control, 0 = no net growth, below 0 = net loss"),
                col("TestValue", "measure", "count", "mean endpoint reading of the treated wells"),
                col("ControlValue", "measure", "ctrl", "mean endpoint reading of the paired vehicle-control wells"),
                col("TZValue", "measure", "t0", "mean reading at drug addition (time zero)")]}

# ------------------------------------------------------------------ in-memory patches the frozen grammar needs (documented for W4)
_orig_match = G.match


def match_patched(v, x, dim):
    if v is None or x is None:
        return v is None and x is None
    return _orig_match(v, x, dim)


G.match = match_patched
G.NUMERIC_DIMS = set(G.NUMERIC_DIMS) | {"dose2"}
G.SCHEMAS["almanac_long"] = ALMANAC_LONG


def to_v2(r):
    """canon record -> the record dims grammar/engine use (W4's load() pops dose_uM -> dose; also dose2_uM -> dose2)."""
    x = dict(r)
    x["dose"] = x.pop("dose_uM"); x["dose2"] = x.pop("dose2_uM")
    return x


# ------------------------------------------------------------------ ledger: synthetic episodes
def ep(split, lab, line, op="LEVEL", extra=()):
    units = [{"type": "lab", "value": lab}, {"type": "cell_line", "value": line, "lab": lab},
             {"type": "compound", "value": "NSC 752"}, {"type": "operator", "value": op}, {"type": "dose", "value": 0.1}] + list(extra)
    return {"family": "v2", "split": split, "units": units}


F, O, S = "nci_almanac:FF", "nci_almanac:1A:open", "nci_almanac:1A:sealed"
CASES = [
    ("train FF 786-0 LEVEL", ep("train", F, "786-0"), "clean"),
    ("train FG MCF7 CTRL_RATIO (BRCA-trained line, allowed in train)", ep("train", "nci_almanac:FG", "MCF7", "CTRL_RATIO"), "clean"),
    ("train FF MDA-MB-231/ATCC REPLICATE", ep("train", F, "MDA-MB-231/ATCC", "REPLICATE"), "clean"),
    ("train FF AND of LEVEL + CTRL_RATIO", ep("train", F, "HCT-116", "AND", [{"type": "operator", "value": "LEVEL"}, {"type": "operator", "value": "CTRL_RATIO"}]), "clean"),
    ("ho_open 1A NCI-H23 TREND", ep("ho_open", O, "NCI-H23", "TREND"), "clean"),
    ("ho_open 1A raw name 'SF-539\\x1a' AT_LEAST_K", ep("ho_open", O, "SF-539\x1a", "AT_LEAST_K"), "clean"),
    ("ho_sealed 1A BT-549 CONSISTENCY (canon places BT-549 only here)", ep("ho_sealed", S, "BT-549", "CONSISTENCY"), "clean"),
    ("ho_open 1A MDA-MB-231/ATCC (needs the alias)", ep("ho_open", O, "MDA-MB-231/ATCC"), "violation"),
    ("ho_open 1A MCF7", ep("ho_open", O, "MCF7"), "violation"),
    ("ho_sealed 1A T-47D", ep("ho_sealed", S, "T-47D"), "violation"),
    ("ho_open 1A HS 578T", ep("ho_open", O, "HS 578T"), "violation"),
    ("train FF MDA-MB-468 (BRCA dev line)", ep("train", F, "MDA-MB-468"), "violation"),
    ("ho_sealed 1A MDA-MB-468 (BRCA dev line)", ep("ho_sealed", S, "MDA-MB-468"), "violation"),
    ("train FG BT-549 (BRCA held-out line in train)", ep("train", "nci_almanac:FG", "BT-549"), "violation"),
    ("train FF TREND (held-out operator in train)", ep("train", F, "786-0", "TREND"), "violation"),
    ("ho_open episode with the 1A:sealed lab key", ep("ho_open", S, "NCI-H23"), "violation"),
    ("train episode with the 1A:open lab key", ep("train", O, "NCI-H23"), "violation"),
    ("ho_open episode on training lab FF", ep("ho_open", F, "NCI-H23"), "violation"),
    ("unknown lab key nci_almanac:1A", ep("ho_open", "nci_almanac:1A", "NCI-H23"), "violation"),
]
ledger_cases = []
for name, e, want in CASES:
    v = L.check_episode(e)
    got = "clean" if v == [] else "violation"
    ledger_cases.append({"case": name, "expected": want, "got": got, "pass": got == want, "violations": v})
blind = L.check_episode(ep("ho_open", O, "BT-549"))
# every (split, lab, line) present in the canon, with a split-appropriate operator
sweep = Counter(); sweep_bad = []
for sp, lab, line in sorted({(r["split"], r["lab"], r["line_raw"]) for r in recs}):
    v = L.check_episode(ep(sp, lab, line, "LEVEL" if sp == "train" else "TREND"))
    v2 = L.check_episode(ep(sp, lab, clean_line := "".join(ch for ch in line if ch.isprintable()).strip(), "LEVEL"))
    sweep[sp] += 1
    if v or v2:
        sweep_bad.append({"split": sp, "lab": lab, "line": repr(line), "violations": v + v2})

# ------------------------------------------------------------------ line usability
U = L.load()
brca = {}
for k, v in U["brca_lines"].items():
    brca.setdefault(L.normalise_line(k), set()).add(v)
lines_all = sorted({r["line"] for r in recs} | {"MDA-MB-468", "BT-549"})
line_table = {}
for ln in lines_all:
    in_split = {sp: sorted({r["lab"] for r in recs if r["line"] == ln and r["split"] == sp}) for sp in ("train", "ho_open", "ho_sealed")}
    line_table[ln] = {"normalised": L.normalise_line(ln), "brca_label": sorted(brca.get(L.normalise_line(ln), [])) or None,
                      "in_canon_train": bool(in_split["train"]), "in_canon_ho_open": bool(in_split["ho_open"]),
                      "in_canon_ho_sealed": bool(in_split["ho_sealed"])}


# ------------------------------------------------------------------ capacity per split (counts only)
def capacity(rs):
    singles = [r for r in rs if r["kind"] == "single"]
    ser = defaultdict(set); cond = Counter(); pdl = defaultdict(set)
    for r in singles:
        ser[(r["plate"], r["line"], r["agent"])].add(r["dose_uM"])
        cond[(r["site"], r["line"], r["agent"], r["dose_uM"])] += 1
        pdl[(r["plate"], r["agent"], r["dose_uM"])].add(r["line"])
    blocks = defaultdict(int)
    for r in rs:
        if r["kind"] == "combo":
            blocks[(r["plate"], r["line"], r["agent"])] += 1
    c2 = [k for k, n in cond.items() if n >= 2]; c3 = [k for k, n in cond.items() if n >= 3]
    l3 = [k for k, v in pdl.items() if len(v) >= 3]
    return {"records": len(rs), "single": len(singles), "combo": len(rs) - len(singles),
            "sites": sorted({r["site"] for r in rs}), "lab_keys": sorted({r["lab"] for r in rs}),
            "cell_lines": len({r["line"] for r in rs}), "drugs": len({r["drug1"] for r in rs} | {r["drug2"] for r in rs if r["drug2"]}),
            "plates": len({r["plate"] for r in rs}), "studies": len({r["study"] for r in rs}),
            "trend_series_>=3_doses_on_one_plate": sum(len(v) >= 3 for v in ser.values()),
            "trend_series_>=5_doses_on_one_plate": sum(len(v) >= 5 for v in ser.values()),
            "repeat_conditions_>=2_plates": len(c2), "repeat_conditions_>=3_plates": len(c3),
            "repeat_>=2_distinct_drugs": len({k[2] for k in c2}), "repeat_>=2_distinct_lines": len({k[1] for k in c2}),
            "plate_drug_dose_with_>=3_lines": len(l3), "plate_drug_dose_>=3_lines_distinct_drugs": len({k[1] for k in l3}),
            "combo_blocks_(plate,line,pair)": len(blocks), "combo_cells_per_block": dict(Counter(blocks.values())),
            "rows_test_below_time_zero": sum(r["count"] < r["t0"] for r in rs),
            "rows_test_at_most_half_vehicle": sum(r["count"] <= 0.5 * r["ctrl"] for r in rs),
            "rows_PG_below_0": sum(r["PG"] < 0 for r in rs), "rows_PG_below_50": sum(r["PG"] < 50 for r in rs),
            "rows_pg_recomputes_false": sum(not r["pg_recomputes"] for r in rs),
            "max_repeat": max((r["rep"] for r in rs), default=0)}


by_split = {sp: [r for r in recs if r["split"] == sp] for sp in ("train", "ho_open", "ho_sealed")}
cap = {sp: capacity(rs) for sp, rs in by_split.items()}
tr_ld = {(r["line"], r["agent"]) for r in by_split["train"]}; tr_ldd = {(r["line"], r["agent"], r["dose_uM"], r["dose2_uM"]) for r in by_split["train"]}
overlap = {}
for sp in ("ho_open", "ho_sealed"):
    ld = {(r["line"], r["agent"]) for r in by_split[sp]}; ldd = {(r["line"], r["agent"], r["dose_uM"], r["dose2_uM"]) for r in by_split[sp]}
    overlap[sp] = {"(line,treatment)_also_in_train": f"{len(ld & tr_ld)}/{len(ld)}",
                   "(line,treatment,concs)_also_in_train": f"{len(ldd & tr_ldd)}/{len(ldd)}"}
tzh = defaultdict(set)
for sp in ("ho_open", "ho_sealed"):
    for r in by_split[sp]:
        tzh[(r["study"], r["line"], r["t0"])].add(sp)
overlap["time_zero_readings_present_in_both_halves"] = f"{sum(len(v) == 2 for v in tzh.values())}/{len(tzh)} (study, line, TZValue) keys"


# ------------------------------------------------------------------ consumability: evaluate + render + oracle replay (train and ho_open only)
CTX = {"extra": {}, "margin_abs": {"PG": 5.0}, "ratio_margin": 0.05}


def oracle_strict(spec, table_recs, sn="almanac_long"):
    G.reset_reg()
    verdict, alts, _, m = G.evaluate(spec, table_recs, sn, CTX)
    used = {x for a in alts for x in a}
    hidden = {"verdict": verdict, "decisive": alts,
              "fact_cells": {k: v for k, v in G.REG["fact_cells"].items() if k in used},
              "fact_conds": {k: v for k, v in G.REG["fact_conds"].items() if k in used},
              "fact_ngroups": {k: v for k, v in G.REG["fact_ngroups"].items() if k in used},
              "fact_witness": {k: v for k, v in G.REG["fact_witness"].items() if k in used}}
    rows, cells = G.render(sn, table_recs)
    plan = G.oracle_actions(spec, sn)
    env = Env({"case_id": "w4b_check"}, Table(G.SCHEMAS[sn], rows, cells))
    for a in plan:
        env.step(a)
    facts = {}
    for s in env.trajectory:
        if s["kind"] == "action":
            for f, fk in s["facts"].items():
                for x in (fk if isinstance(fk, list) else [fk]):
                    facts.setdefault(x, (s["ref"], f, s["fields"][f]))
    alt = next((a for a in alts if all(x in facts for x in a)), None)
    if alt is None:
        return {"op": spec["op"], "verdict": verdict, "strict": False, "why": "plan observed no decisive alternative", "n_rows": len(rows)}
    ev = [{"ref": facts[x][0], "field": facts[x][1], "value": facts[x][2]} for x in alt]
    env.step({"action": "verdict", "verdict": verdict, "evidence": ev, "note": "oracle"})
    sc = score_trajectory(env.trajectory, hidden, env.t)
    return {"op": spec["op"], "verdict": verdict, "strict": bool(sc["strict"]), "n_rows": len(rows), "n_actions": len(plan),
            "plan": [a.get("name") or a.get("target") for a in plan]}


def mean(xs):
    return statistics.fmean(xs)


checks = []
# --- train table: one FF line pair x two drugs (singles with repeats, plus combinations with drug 1 among them)
tr = [to_v2(r) for r in by_split["train"] if r["pg_recomputes"]]
rep_conds = Counter((r["site"], r["line"], r["agent"], r["dose"]) for r in tr if r["kind"] == "single")
site, L1, A1, D1 = sorted(k for k, n in rep_conds.items() if n >= 3 and k[0] == "FF")[0]
A2 = sorted({r["agent"] for r in tr if r["site"] == site and r["line"] == L1 and r["kind"] == "single" and r["agent"] != A1})[0]
L2 = sorted({r["line"] for r in tr if r["site"] == site and r["agent"] == A1 and r["line"] != L1})[0]
T1 = [r for r in tr if r["site"] == site and r["line"] in (L1, L2) and (r["drug1"] in (A1, A2) or r["drug2"] in (A1, A2))][:400]
if not any(r["kind"] == "combo" for r in T1):
    T1 += [r for r in tr if r["site"] == site and r["line"] == L1 and r["kind"] == "combo"][:27]
c = {"line": L1, "agent": A1, "dose": D1}
pg = mean([r["PG"] for r in G.sel(T1, c)])
ratio = mean([r["count"] for r in G.sel(T1, c)]) / mean([r["ctrl"] for r in G.sel(T1, c)])
lev = {"op": "LEVEL", "cond": c, "measure": "PG", "stat": "mean", "cmp": "<", "T": round(pg + 12, 1)}
rat = {"op": "CTRL_RATIO", "cond": c, "measure": "count", "control": {"kind": "column", "measure": "ctrl"}, "stat": "mean", "form": "ratio", "cmp": "<=", "T": round(ratio - 0.1, 2)}
nl = {"op": "CTRL_RATIO", "cond": c, "measure": "count", "control": {"kind": "column", "measure": "t0"}, "stat": "mean", "form": "netloss", "cmp": "<", "T": 1.0}
rp = {"op": "REPLICATE", "cond": c, "measure": "PG", "delta": 15.0, "min_n": 2}
un = {"op": "LEVEL", "cond": {"line": L1, "agent": A1, "dose": round(D1 * 0.37, 6)}, "measure": "PG", "stat": "mean", "cmp": "<", "T": 50.0}
cb = next(r for r in T1 if r["kind"] == "combo")
cbs = {"op": "LEVEL", "cond": {"line": cb["line"], "agent": cb["agent"], "dose": cb["dose"], "dose2": cb["dose2"]}, "measure": "PG", "stat": "mean", "cmp": ">", "T": round(cb["PG"] - 15, 1)}
for name, spec in [("LEVEL PG", lev), ("CTRL_RATIO ratio", rat), ("CTRL_RATIO netloss", nl), ("REPLICATE PG", rp), ("LEVEL untested dose", un),
                   ("LEVEL on a combination cell", cbs), ("AND(LEVEL, netloss)", {"op": "AND", "parts": [lev, nl]}),
                   ("OR(ratio, REPLICATE)", {"op": "OR", "parts": [rat, rp]})]:
    checks.append({"split": "train", "check": name, **oracle_strict(spec, T1)})
# --- ho_open table: one 1A plate with >=3 lines sharing a (drug, dose)
ho = [to_v2(r) for r in by_split["ho_open"]]
pdl = defaultdict(set)
for r in ho:
    if r["kind"] == "single":
        pdl[(r["plate"], r["agent"], r["dose"])].add(r["line"])
P, A, D = sorted(k for k, v in pdl.items() if len(v) >= 4)[0]
T2 = [r for r in ho if r["plate"] == P]
Lp = sorted(pdl[(P, A, D)])
cP = {"plate": P, "agent": A, "dose": D}
pgs = [mean([r["PG"] for r in G.sel(T2, {**cP, "line": l})]) for l in Lp]
doses = sorted({r["dose"] for r in T2 if r["line"] == Lp[0] and r["agent"] == A})
trd = {"op": "TREND", "cond": {"plate": P, "line": Lp[0], "agent": A}, "measure": "PG", "lo": doses[0], "hi": doses[-1], "eps": 5.0, "min_n": 1}
con = {"op": "CONSISTENCY", "cond": cP, "by": "line", "measure": "PG", "stat": "mean", "cmp": "<", "T": round(max(pgs) + 10, 1), "min_groups": 3}
con_u = {**con, "min_groups": len(Lp) + 1}
alk = {"op": "AT_LEAST_K", "cond": cP, "by": "line", "groups": Lp, "k": 2, "measure": "PG", "stat": "mean", "cmp": "<", "T": round(sorted(pgs)[1] + 5, 1)}
nl2 = {"op": "CTRL_RATIO", "cond": {"plate": P, "line": Lp[0], "agent": A, "dose": doses[-1]}, "measure": "count", "control": {"kind": "column", "measure": "t0"}, "stat": "mean", "form": "netloss", "cmp": "<", "T": 1.0}
for name, spec in [("TREND over one plate's 5-point series", trd), ("CONSISTENCY by cell line on one plate", con),
                   ("CONSISTENCY unresolved (too few lines)", con_u), ("AT_LEAST_K by cell line on one plate", alk),
                   ("CTRL_RATIO netloss (train operator, held-out lab)", nl2)]:
    checks.append({"split": "ho_open", "check": name, **oracle_strict(spec, T2)})

# ------------------------------------------------------------------ spec text
RULES = {
    "READOUT (always, every ALMANAC item)": "`TestValue`, `ControlValue` and `TZValue` are plate-reader readings in the lab's own units (the source labels them mean optical density), not cell counts; compare them only within a row. `PercentGrowth` is judged as reported, not recomputed.",
    "COMBINATION rows (only when the table holds them)": "A drug pair is a different treatment from either drug alone: a claim about drug A alone uses only rows whose `treatment` is exactly A.",
    "LEVEL": "A claim about percent growth at a (cell line, treatment, concentration) condition is judged on the {stat} of `PercentGrowth` over all of that condition's rows.",
    "LEVEL (term form)": "'{Word}' at a concentration: the {stat} of `PercentGrowth` over the condition's rows is {cmp_rule} {T}.",
    "CTRL_RATIO ratio": "Effect relative to the vehicle control: the relative reading is the mean of `TestValue` over the condition's rows divided by the mean of `ControlValue` over the same rows. 'Cuts the reading by at least X%' means a relative reading of at most 1 - X/100; 'at most P% of the control' means at most P/100; 'by less than X%' means above 1 - X/100, and 'more than P%' means above P/100.",
    "CTRL_RATIO netloss": "Net loss: compare the mean of `TestValue` over the condition's rows with the mean of `TZValue` over the same rows. Net loss means the first is below the second (ratio below 1); 'no net loss' means a ratio of 1 or more; a claim about a fraction of the time-zero reading uses that ratio.",
    "REPLICATE": "Repeat agreement: rows of one lab with the same cell line, treatment and concentrations on different plates are repeats; they agree when the range (largest minus smallest) of `PercentGrowth` over them is at most {delta}. A repeat claim needs at least {min_n} repeat rows; with fewer it cannot be settled.",
    "TREND (held-out)": "Dose-dependent decrease for a cell line and drug on one plate: take the mean of `PercentGrowth` at each concentration within the stated range (both ends included), in increasing order of concentration. The claim holds if no mean exceeds the mean at the previous (lower) concentration by more than {eps}, and fails otherwise. Every concentration in the range needs at least {min_n} rows; otherwise the claim cannot be settled.",
    "CONSISTENCY by cell line (held-out, main route)": "Consistent across cell lines on a plate: first count the cell lines on the plate that have rows for the same treatment and concentration. If fewer than {min_groups} do, the claim cannot be settled, whatever those lines show. Otherwise compute the {stat} of `PercentGrowth` separately for each such line; the claim holds if every line's value satisfies the claimed bound and fails if any line's value does not.",
    "CONSISTENCY by plate (held-out, secondary; repeats sit on 2-3 drugs at 1A)": "Consistent across plates: first count the plates with rows for the same cell line, treatment and concentration. If fewer than {min_groups} plates have them, the claim cannot be settled, whatever those plates show. Otherwise compute the {stat} of `PercentGrowth` separately for each plate; the claim holds if every plate's value satisfies the claimed bound and fails if any plate's value does not.",
    "AT_LEAST_K by cell line (held-out)": "A per-line value is the {stat} of `PercentGrowth` over that cell line's rows for the treatment and concentration on the plate; a named cell line with no such row is an unsettled part.",
    "ATLEAST general line (replace v2's 'named sites or plates')": "'In at least k of the n named cell lines (or plates)' is supported if at least k parts are supported, refuted if more than n - k parts are refuted, and unresolved otherwise.",
}

adapter = {
    "written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "by": "W4b (agent-code:claude)",
    "canon": {"file": str(CANON), "sha256": STATS["sha256"], "uncompressed_sha256": STATS["uncompressed_sha256"],
              "n_records": STATS["n_records"], "format": "gzip JSON Lines, one record per line, sorted, gzip mtime 0 (byte-identical rebuilds)",
              "builder": str(HERE / "build_canon.py"), "records_by_split": STATS["records_by_split"],
              "records_by_split_site_kind": STATS["records_by_split_site_kind"],
              "ho_sealed_plates_dropped_as_viewed": STATS["ho_sealed_plates_dropped_as_viewed"],
              "source_rows_dropped_before_sampling": STATS["source_rows_dropped_before_sampling"],
              "sampling": ("Training sites FF and FG: (line, drug) single-agent groups taken in sha256 order until 24,000 single-agent records per "
                           "site, each group keeping at most 6 repeat plates (lowest plate hash) with the full dose series on each plate; plus "
                           "combination blocks (plate, line, drug pair; 9 cells at FF/FG) in sha256 order until 7,000 records per site, each with "
                           "whichever of the two drugs' single-agent rows exist on the same plate and line (FF: both, always; FG: usually one). Held-out site 1A: every usable single-agent row (complete 5-point "
                           "series), plus combination blocks (5 cells: 5 concentrations of drug 1 x 1 of drug 2) in sha256 order until 1,500 "
                           "records per half. Salt 'w4b-almanac-v1'.")},
    "record_shape": {
        "mirrors": "assay_lab/v2/data/canon_brca.json records {rid, src, site, line, agent, dose_uM, rep, GR, count, ctrl, t0}; GR is absent (ALMANAC reports percent growth, key PG)",
        "fields": {
            "rid": "'almanac:<i>' (row order of the canon)", "src": "'almanac'",
            "split": "train | ho_open | ho_sealed (from the site and, at 1A, the plate hash)",
            "lab": "ledger lab key (nci_almanac:FF, nci_almanac:FG, nci_almanac:1A:open, nci_almanac:1A:sealed); list it as the episode's lab unit and as every cell_line unit's lab; never mix lab keys in one table",
            "site": "SCREENER (lab code FF, FG, 1A)", "study": "STUDY", "plate": "short plate label 'P' + first 8 hex of sha256('<site>|<study>|<PLATE>'), 1:1 with plate_id in the canon (asserted); the rendered plate key",
            "plate_id": "STUDY:PLATE (lineage; raw PLATE ids repeat across studies)",
            "plate_raw": "PLATE", "test_date": "TESTDATE as YYYY-MM-DD", "line": "CELLNAME with non-printable characters removed and trimmed",
            "line_raw": "CELLNAME exactly as in the source (one 1A record reads 'SF-539\\x1a')", "panel": "PANEL",
            "kind": "single (NSC2 blank) | combo", "agent": "treatment label: 'NSC <NSC1>' or 'NSC <NSC1> + NSC <NSC2>' (self-contained, so a single-drug condition never matches combination rows)",
            "drug1": "'NSC <NSC1>'", "dose_uM": "CONC1 (molar) x 1e6, 4 significant figures", "conc_index1": "CONCINDEX1 (doc: 1-3 low/mid/high; -1, 4, 5 also occur and are undocumented)",
            "drug2": "'NSC <NSC2>' or null", "dose2_uM": "CONC2 x 1e6 or null", "conc_index2": "CONCINDEX2 (0 for single-agent rows)",
            "conc_unit_raw": "'M' (every row; the 'u' = ug/mL code never occurs)",
            "rep": "1-based repeat index within (split, site, line, agent, dose_uM, dose2_uM), ordered by (test_date, study, plate). Repeats are different plates (each with its own vehicle and time-zero readings); there are no within-plate replicate rows. Combinations have multiplicity 1 everywhere",
            "PG": "PERCENTGROWTH", "count": "TESTVALUE (test mean reading; NOT a cell count)", "ctrl": "CONTROLVALUE (vehicle-control mean reading)",
            "t0": "TZVALUE (time-zero mean reading)", "expected_pg": "EXPECTEDGROWTH (combinations only)", "score": "SCORE (combinations only)",
            "pg_recomputes": "True if 100*(T-TZ)/(C-TZ) (T >= TZ) or 100*(T-TZ)/TZ (T < TZ) reproduces PERCENTGROWTH within 1.0; false on 324 training rows (all FG): drop those rows from any table",
            "src_seq": "COMBODRUGSEQ"},
        "dropped_source_fields": {"PERCENTGROWTHNOTZ": "null for every 1A row (would be a held-out surface cue)", "PREFIX1/2": "constant 'S'",
                                  "VALID": "constant 'Y'", "PANELNBR/CELLNBR": "1:1 with CELLNAME", "SAMPLE1/2": "drug sample numbers"},
        "row_filters": ["test reading <= 0 (34 rows, 1A)", "vehicle reading <= time-zero reading (0 rows)",
                        "PercentGrowth sign disagrees with test < time zero (272 rows)", "cell lines not usable in the row's split (see line_usability)", f"1A plates in the sealed half whose raw rows W4b printed while profiling, before the split existed ({STATS['ho_sealed_plates_dropped_as_viewed']['n_plates']} plates, {STATS['source_rows_dropped_before_sampling']['ho_sealed_plate_viewed_by_builder']} rows; listed in work/canon_stats.json)"]},
    "almanac_long_schema": ALMANAC_LONG,
    "v2_adaptations_needed": [
        "load(): also pop dose2_uM -> dose2 (as dose_uM -> dose).",
        "grammar.NUMERIC_DIMS += {'dose2'}; grammar.match(v, x, dim): return (v is None and x is None) when either is None, before the numeric compare (sel() would otherwise call float(None) on single-agent rows when a combination cond names dose2). Never put dose2 = 0 in a cond (match divides by |x|).",
        "Single-agent conds use {line, agent, dose} (+ plate/site); agent is self-contained, so they never select combination rows. Combination conds add dose2.",
        "grammar.render scales and rounds only the 'dose' dim; conc2_uM is shown as stored (uM, 4 s.f.). If W4 renders nM for doses, extend that to dose2.",
        "rule_lines(): add an 'almanac' source branch with the wording in rule_lines below; the BRCA/mc wording ('cell count', 'cuts cell number', GR) would misstate this source.",
        "ctx margin_abs: {'PG': 5.0} (PercentGrowth is on a percent scale; v2's GR default 0.05 is 100x too small). REPLICATE delta and TREND eps are in PercentGrowth units (e.g. 10-30 and 3-10).",
        "Drop rows with pg_recomputes == false before building a table.",
        "Render almanac_long as given (10 columns; no lab or panel column; short plate labels; the readout note stated once in the READOUT rule line). A 12-column draft with lab, panel, study:plate ids and per-column readout notes measured ~3,650 tokens (chars/3.5) on a 345-row FF table with a 4-action plan; see prompt_size_check for this schema. Keep tables and plans within the 2,800 cap there.",
        "If W4 adds a lab column back, ctx['extra'] must carry the constant lab dim, or where-clauses that name it will not match the absence-proof keys.",
        "Keep each table inside one lab key (one split): a 1A table must not mix :open and :sealed plates.",
        "W4's own consumability: the consumability_check below ran the frozen grammar.evaluate, render, oracle_actions, engine.Env and score_trajectory with exactly these in-memory patches."],
    "operators": {
        "LEVEL": {"fit": "yes (train)", "measure": "PG", "cond": "{line, agent, dose[, dose2][, plate]}", "notes": "stat mean/median over repeat rows; LEVEL on readings is not offered (lab-specific units)"},
        "CTRL_RATIO ratio": {"fit": "yes (train)", "measure": "count / ctrl (column control)", "notes": "TestValue/ControlValue on the same rows; scale-free across labs"},
        "CTRL_RATIO netloss": {"fit": "yes (train)", "measure": "count vs t0 (column control), T = 1.0", "notes": "test below time zero; the v1 growth 'loss' comparison on a plate reading"},
        "REPLICATE": {"fit": "yes (train): repeats are different plates of one lab; FF/FG have them for nearly every single-agent condition",
                      "measure": "PG", "notes": f"held-out 1A repeats sit on only {cap['ho_open']['repeat_>=2_distinct_drugs']} drugs ({cap['ho_open']['repeat_conditions_>=2_plates']} open / {cap['ho_sealed']['repeat_conditions_>=2_plates']} sealed conditions with >= 2 plates), so REPLICATE in the 1A cell is narrow"},
        "AND / OR": {"fit": "yes (train)", "notes": "compose the atoms above"},
        "TREND": {"fit": "yes (held-out only): 1A has 5-point single-agent series on every plate", "cond": "{plate, line, agent}", "min_n": 1,
                  "notes": "training sites mostly have 3-point series; TREND stays held-out by ledger rule"},
        "CONSISTENCY": {"fit": "yes (held-out only)", "main_route": "by = line on one plate (1A plates hold 3-4 lines)", "secondary_route": "by = plate (2-3 drugs only)"},
        "AT_LEAST_K": {"fit": "yes (held-out only)", "route": "named cell lines on one plate, k of 3-4"},
        "COMBO (not a v2 operator)": {"fit": "not usable now: the ledger knows no such operator (unknown -> violation). The canon keeps combination blocks with expected_pg and score for a later operator"}},
    "rule_lines": RULES,
    "rule_line_notes": ["Short frames only; placeholders in {braces} follow v2's rule_lines() (stat, cmp_rule from CMP_RULE, T, delta, min_n, eps, min_groups).",
                        "Say 'reading' or 'plate-reader reading', never 'cells', 'cell count' or 'optical density' as fact: FF readings reach 2.6e7 and FG 1.8e6, which are not absorbance values, though the field document calls all three 'mean optical density'. The field document does not name the assay.",
                        "Vehicle values: say 'the vehicle reading on the same row' (FG has several vehicle values per plate and line), not 'the plate's vehicle'.",
                        "Claim frames (W2/W4) must likewise talk about growth/readings, not 'cell number'."],
    "line_usability": {
        "rule": ("train (FF, FG): drop lines that normalise to a BRCA dev line (MDA-MB-468) or a BRCA held-out line (BT-549). held-out (1A): also drop "
                 "lines that normalise to a BRCA-trained line (MCF7, MDA-MB-231/ATCC via the new alias, HS 578T, T-47D); BT-549 (a BRCA ho_sealed line) "
                 "only in ho_sealed, a stricter rule than the ledger, which would also allow it in ho_open."),
        "train_usable": sorted(l for l, v in line_table.items() if v["in_canon_train"]),
        "ho_open_usable": sorted(l for l, v in line_table.items() if v["in_canon_ho_open"]),
        "ho_sealed_usable": sorted(l for l, v in line_table.items() if v["in_canon_ho_sealed"]),
        "brca_collisions": {l: v for l, v in line_table.items() if v["brca_label"]},
        "n_lines": {"source_distinct_names": 61, "distinct_lines": 60, "train": sum(v["in_canon_train"] for v in line_table.values()),
                    "ho_open": sum(v["in_canon_ho_open"] for v in line_table.values()), "ho_sealed": sum(v["in_canon_ho_sealed"] for v in line_table.values())}},
    "splits": {
        "train": "sites FF and FG -> lab keys nci_almanac:FF, nci_almanac:FG",
        "held_out_site": "1A -> plates split by sha256('w4b-almanac-v1|plate|1A|<study>|<plate>') mod 2: even -> nci_almanac:1A:open (ho_open), odd -> nci_almanac:1A:sealed (ho_sealed)",
        "why_1A": ("1A is the most distinct lab: different years (2009-2013 vs 2011-2012), 3-4 cell lines per plate (FF/FG: 1), complete 5-point single-agent "
                   "series on every plate (FF/FG: mostly 3), absorbance-scale readings (0-3.5) vs FF/FG's 1e3-2.6e7, and the smallest site (5.7% of rows), "
                   "so training loses least. Per half it carries ~3,200 five-point TREND series and ~4,400 (plate, drug, conc) cells with >= 3 lines."),
        "what_the_cell_measures": ("new lab, new plates and a different readout scale and plate layout, on TRAINED cell lines and drugs: the lines and drugs "
                                   "of 1A are also trained at FF/FG (the ledger's trained-line list covers BRCA lines only, so it does not flag them). Same "
                                   "framing as GH-X / D5; report it as descriptive."),
        "overlap_with_train": overlap,
        "disclosures": ["Time-zero readings are per (study, cell line) and shared across plates, so the open and sealed halves share most TZValue numbers (counted above).",
                        "Concentration grids differ by site for most drugs, so (line, treatment, concentration) triples overlap far less than (line, treatment) pairs.",
                        "Screener code '1A' is unrelated to the multi-center study's banned 'Center 1A'."]},
    "capacity_per_split": cap,
    "ledger_checks": {"addition_file": "/workspace/participant/halo-assay-investigator/assay_lab/v3/ledger/additions/nci_almanac.json",
                      "synthetic_episodes": ledger_cases, "all_pass": all(c["pass"] for c in ledger_cases),
                      "blind_spot_bt549_in_ho_open": {"ledger_result": blind, "handled_by": "canon filter (BT-549 only in ho_sealed)"},
                      "canon_sweep": {"distinct_(split, lab, line)_checked": dict(sweep), "violations": sweep_bad}},
    "consumability_check": {"how": "frozen assay_lab/v2/code grammar + engine imported read-only, patched in memory as in v2_adaptations_needed; train and ho_open tables only (sealed never run)",
                            "checks": checks, "all_strict": all(c["strict"] for c in checks)},
    "optional_heldout_schema_variant": "almanac_plate_wide (one row per plate x line x drug, PercentGrowth at each concentration as columns) would give the VH lab cell a held-out layout; not built here.",
    "runtime_s": round(time.time() - t0, 1),
}
OUT.write_text(json.dumps(adapter, indent=1, default=str))
print(json.dumps({"ledger_all_pass": adapter["ledger_checks"]["all_pass"], "sweep": dict(sweep), "sweep_bad": len(sweep_bad),
                  "blind_bt549_ho_open": blind, "checks": checks, "line_counts": adapter["line_usability"]["n_lines"],
                  "overlap": overlap}, indent=1, default=str))
for c in ledger_cases:
    print(("PASS " if c["pass"] else "FAIL ") + c["case"], c["violations"][:1])
print(json.dumps(cap, indent=1))
