"""W4b ALMANAC: add "summary" and "fit_judgment" to PROFILE.json, built from PROFILE.json's own measured sections
(profile.py, profile2.py, capacity.py) plus the frozen growth RULE_TEXT. Run: python3 -I -B summarize_profile.py"""
import sys
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3"); import guard; guard.install()
import json, re, time
from pathlib import Path

OUT = Path(__file__).resolve().parent / "PROFILE.json"
GROWTH = Path("/workspace/participant/halo-assay-investigator/overnight_assay/growth_stage0/growth.py")
p = json.loads(OUT.read_text())
st = p["structure"]["per_screener"]
rule = re.search(r'RULE_TEXT = \(\s*"([^"]+)"', GROWTH.read_text()).group(1)
pats = p["record_kinds"]["patterns"]
q = lambda s, k: p["screeners"][s][k]
ex = p["exact"]   # from exact_stats.py (run it first)
summary = {
    "fields": {"csv_header": p["fields"],
               "documented_in_ALMANAC_DataFields.txt": "all 29 header fields (case differs: doc uses CamelCase), plus the ExpectedGrowth and Score rules",
               "readout_fields": {"TESTVALUE": "test mean (doc: 'test mean optical density')", "CONTROLVALUE": "vehicle-control mean (doc: 'vehicle control mean optical density')",
                                  "TZVALUE": "time-zero mean (doc: 'time zero mean optical density')", "PERCENTGROWTH": "percent growth using time zero",
                                  "PERCENTGROWTHNOTZ": "percent growth without time zero (null per lab: " + json.dumps(ex["percentgrowthnotz_null_per_lab"]) + ")"}},
    "screening_labs": {"n": len(p["screeners"]), "codes": sorted(p["screeners"]),
                       "per_lab": {s: {"records": v["records"], "single_agent": v["single_agent_records"], "combination": v["combination_records"],
                                       "studies": v["studies"], "plates": v["plates_study_plate"], "cell_lines": v["cell_lines"],
                                       "test_dates": v["test_dates"], "lines_per_plate": st[s]["lines_per_plate"]} for s, v in p["screeners"].items()},
                       "note": "Lab names are not in the files; only the codes FF, FG, 1A. '1A' is unrelated to the multi-center study's 'Center 1A'."},
    "plates": {"distinct_(lab, study, plate)": p["plates"]["distinct_screener_study_plate"], "distinct_raw_plate_ids": p["plates"]["distinct_raw_plate_ids"],
               "raw_plate_ids_shared_between_labs": p["plates"]["raw_plate_ids_used_by_more_than_one_screener"],
               "layout": "FF and FG: one cell line per plate. 1A: mostly 4 (some 3) cell lines per plate, each with its own vehicle and time-zero values.",
               "vehicle_values": f"one per (plate, line) at FF and 1A; at FG {ex['(plate,line)_with_>1_vehicle_value']['FG']} of 8,404 (plate, line) pairs carry more than one vehicle value (max {ex['max_distinct_vehicle_values_per_(plate,line)']['FG']}), so use the value on each row",
               "time_zero_values": "one per (plate, line); at 1A the same time-zero value recurs across plates of one study for a line (see ADAPTER.json splits.overlap_with_train)"},
    "cell_lines_and_panels": {"distinct_names": p["cell_lines"]["n"], "distinct_lines": p["cell_lines"]["n"] - 1,
                              "odd_name": "'SF-539\\x1a' (one 1A record; same line as 'SF-539')", "panels": p["cell_lines"]["panels"],
                              "suffixed_names": ["A549/ATCC", "MDA-MB-231/ATCC"]},
    "single_vs_combination": {"single_agent": p["record_kinds"]["single_agent_records"], "combination": p["record_kinds"]["combination_records"],
                              "coding": "single-agent rows have NSC2 blank and CONCINDEX2 = 0; CONCINDEX1 is never 0 in this file (the doc's 'drug 2 alone' code is unused)",
                              "concindex1_values_seen": sorted({k.split()[0].split("=")[1] for k in pats}) + ["-1, 4, 5 inside 'other' (undocumented)"],
                              "combination_design": "FF, FG: 3x3 blocks per (plate, line, pair). In the sampled canon, FF blocks always have both drugs' single-agent rows on the same plate; FG blocks usually have one (503 of 661), sometimes both (75) or none (83). 1A: 5 concentrations of drug 1 x 1 of drug 2 per (plate, line, pair); in the plate inspected the other drug-2 concentrations sat on neighbouring plates, and single-agent series sit on separate plates"},
    "concentrations_and_units": {"units": p["concentrations"]["unit_counts"], "note": "every row is molar ('M'); the doc's 'u' (ug/mL) code never occurs",
                                 "per_drug": "FF: 3 concentrations per drug (2 drugs 6); FG: 3 (4 drugs 4, 1 drug 6); 1A: 5 (2 drugs 7 or 10); at 1A the indexes are -1, 1, 2, 3, -1: two extra concentrations around the 3-point grid",
                                 "grids_identical_across_labs": f"{p['structure']['drugs_with_identical_single_agent_conc_grid_across_screeners']} of {p['structure']['drugs_single_agent']} drugs"},
    "readout_scales": {"exact_min_max": ex["readout_min_max"], "max_decimals": ex["readout_max_decimals"],
                       "quantiles_from_1_in_50_sample": {s: {"TESTVALUE": q(s, "TESTVALUE_quantiles_1in50"), "CONTROLVALUE": q(s, "CONTROLVALUE_quantiles_1in50"), "TZVALUE": q(s, "TZVALUE_quantiles_1in50")} for s in p["screeners"]}},
    "percent_growth_recomputation": p["percent_growth_check"]["by_screener"],
    "replicate_structure": {"within_plate": "none: each row is a plate-level mean over the treated wells; no well-level values",
                            "repeats_across_plates": {s: {"single_agent_conditions": st[s]["single_agent_conditions"],
                                                          ">=2_plates": st[s]["single_agent_conditions_with_>=2_repeats"],
                                                          ">=3_plates": st[s]["single_agent_conditions_with_>=3_repeats"]} for s in st},
                            "combinations": "multiplicity 1 for every (lab, line, drug1, conc1, drug2, conc2)"},
    "missing_values": p["missing_numeric"], "valid_flag": p["valid"],
}
fit = {
    "question": "Can ALMANAC feed the frozen growth env, whose rule text says: " + json.dumps(rule[:120] + "..."),
    "judgment": "CONFIRMED that it would misstate the measurement; v2 family only.",
    "evidence": [
        "The readout fields are plate-level means of a plate reading, documented as 'mean optical density' (ALMANAC_DataFields.txt). They are not cell counts, so 'Counts are cells' is false for all three labs.",
        f"Only 1A is on an absorbance scale (TESTVALUE {ex['readout_min_max']['1A:TESTVALUE'][0]} to {ex['readout_min_max']['1A:TESTVALUE'][1]}, 3 decimals). FF ({ex['readout_min_max']['FF:TESTVALUE'][0]:.0f} to {ex['readout_min_max']['FF:TESTVALUE'][1]:.3g}, integers) and FG ({ex['readout_min_max']['FG:TESTVALUE'][0]:.0f} to {ex['readout_min_max']['FG:TESTVALUE'][1]:.3g}, 3 decimals) cannot be literal optical densities, so the files do not support 'SRB optical density' for them either. The files never name the assay or the dye (exact full-pass ranges in PROFILE.exact).",
        "'shown to two decimal places or fewer' also fails (FG and 1A carry 3 decimals).",
        "The growth env's RULE_TEXT is frozen (DESIGN_V3 §2.0 point 5), so it cannot gain a per-source line. The v2 family carries a per-source description and rule lines, so ALMANAC can be stated truthfully there: 'plate-reader readings in the lab's own units (source label: mean optical density)'."],
    "unverified": "A recollection (not checked; no fetch was authorised) that the ALMANAC paper describes a luminescent endpoint at two sites would explain FF/FG's scale. Do not state it as fact."}
p["summary"] = summary; p["fit_judgment"] = fit
p["heldout_capacity"]["note"] = "source-level counts before validity filters and sampling (proposed alias applied); the canon's own per-split counts are in ADAPTER.json capacity_per_split"
p["summary_written"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
OUT.write_text(json.dumps(p, indent=1, default=str))
print(json.dumps(fit, indent=1)); print(summary["single_vs_combination"]["concindex1_values_seen"])
