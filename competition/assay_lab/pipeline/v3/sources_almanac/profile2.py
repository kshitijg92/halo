"""W4b ALMANAC profile, part 2: plate layout, replicate structure, concentration grids, combination blocks.
Merges into sources_almanac/PROFILE.json under key "structure". Read-only on the raw zip (untrusted).
Run: python3 -I -B profile2.py"""
import sys
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3"); import guard; guard.install()
import csv, io, json, math, time, zipfile
from collections import Counter, defaultdict
from pathlib import Path

RAW = Path("/workspace/participant/halo-assay-investigator/assay_lab/sources/raw/nci_almanac")
ZIP = RAW / "ComboDrugGrowth_Nov2017.zip"
OUT = Path(__file__).resolve().parent / "PROFILE.json"
t0 = time.time()


def fnum(s):
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


lines_per_plate = defaultdict(Counter)        # scr -> hist
plate_line_ctrl = defaultdict(set); plate_line_tz = defaultdict(set)
plate_drugs = defaultdict(set)                 # (scr, study, plate, line) -> drugs on that plate/line
plate_lines = defaultdict(set)
plate_scr = {}
study_plates = defaultdict(set)
single_ser = defaultdict(set)                  # (scr, study, plate, line, nsc) -> concs
combo_blk = defaultdict(set)                   # (scr, study, plate, line, nsc1, nsc2) -> (c1, c2)
conc_grid = defaultdict(set)                   # (scr, nsc) -> concs (single agent, molar)
conc_grid_any = defaultdict(set)               # nsc -> concs over all screeners
rep_single = defaultdict(Counter)              # scr -> multiplicity hist of (line, nsc, conc)
rep_single_keys = defaultdict(Counter)
rep_combo_keys = defaultdict(Counter)
lines_by_scr = defaultdict(set)
pg_1a = []; pg_1a_bad = 0; pg_1a_n = 0
neg_test = Counter(); netloss = Counter(); half = Counter(); n_scr = Counter()
ci_other = Counter()
odd_names = Counter()
dates_by_study = defaultdict(set)

with zipfile.ZipFile(ZIP) as z:
    name = z.infolist()[0].filename
    with z.open(name) as f:
        r = csv.reader(io.TextIOWrapper(f, encoding="utf-8", newline=""))
        h = next(r); ix = {k: i for i, k in enumerate(h)}
        I = lambda k: ix[k]
        iS, iSt, iP, iL, iN1, iN2, iC1, iC2, iCI1, iCI2, iT, iCt, iZ, iPG, iD = (I("SCREENER"), I("STUDY"), I("PLATE"), I("CELLNAME"), I("NSC1"), I("NSC2"),
            I("CONC1"), I("CONC2"), I("CONCINDEX1"), I("CONCINDEX2"), I("TESTVALUE"), I("CONTROLVALUE"), I("TZVALUE"), I("PERCENTGROWTH"), I("TESTDATE"))
        for row in r:
            s, st, p, l = row[iS], row[iSt], row[iP], row[iL]
            n_scr[s] += 1
            if not l.isprintable() or l != l.strip():
                odd_names[(s, repr(l))] += 1
            lines_by_scr[s].add(l)
            pk = (s, st, p)
            plate_lines[pk].add(l); study_plates[(s, st)].add(p); dates_by_study[(s, st)].add(row[iD])
            plate_line_ctrl[pk + (l,)].add(row[iCt]); plate_line_tz[pk + (l,)].add(row[iZ])
            n1, n2, ci1, ci2 = row[iN1], row[iN2], row[iCI1], row[iCI2]
            if ci1 not in ("0", "1", "2", "3") or ci2 not in ("0", "1", "2", "3", ""):
                ci_other[(s, ci1, ci2)] += 1
            single = n2.strip() == "" or ci1 == "0"
            if single:
                nsc, c = (n1, row[iC1]) if ci1 != "0" else (n2, row[iC2])
                single_ser[pk + (l, nsc)].add(c)
                conc_grid[(s, nsc)].add(c); conc_grid_any[nsc].add(c)
                rep_single_keys[s][(l, nsc, c)] += 1
                plate_drugs[pk + (l,)].add(nsc)
            else:
                combo_blk[pk + (l, n1, n2)].add((row[iC1], row[iC2]))
                rep_combo_keys[s][(l, n1, row[iC1], n2, row[iC2])] += 1
                plate_drugs[pk + (l,)].update((n1, n2))
            T, C, Z, PG = fnum(row[iT]), fnum(row[iCt]), fnum(row[iZ]), fnum(row[iPG])
            if None not in (T, C, Z):
                if T < Z:
                    netloss[s] += 1
                if 2 * T <= C:
                    half[s] += 1
                if T < 0:
                    neg_test[s] += 1
            if s == "1A" and None not in (T, C, Z, PG) and C != Z and Z != 0:
                calc = (T - Z) / (C - Z) * 100 if T >= Z else (T - Z) / Z * 100
                pg_1a_n += 1
                if abs(calc - PG) > max(0.05, 0.002 * abs(PG)):
                    pg_1a_bad += 1
                    if len(pg_1a) < 12:
                        pg_1a.append({"T": T, "C": C, "Z": Z, "PG": PG, "calc": round(calc, 3), "study": st})

S = {}
for s in sorted(n_scr):
    lpp = Counter(len(v) for k, v in plate_lines.items() if k[0] == s)
    ser = Counter(len(v) for k, v in single_ser.items() if k[0] == s)
    blk = Counter(len(v) for k, v in combo_blk.items() if k[0] == s)
    ctrl_per = Counter(len(v) for k, v in plate_line_ctrl.items() if k[0] == s)
    tz_per = Counter(len(v) for k, v in plate_line_tz.items() if k[0] == s)
    grid = Counter(len(v) for k, v in conc_grid.items() if k[0] == s)
    drugs_pp = Counter(len(v) for k, v in plate_drugs.items() if k[0] == s)
    pps = Counter(len(v) for k, v in study_plates.items() if k[0] == s)
    dps = Counter(len(v) for k, v in dates_by_study.items() if k[0] == s)
    rs = Counter(rep_single_keys[s].values()); rc = Counter(rep_combo_keys[s].values())
    S[s] = {"lines_per_plate": dict(sorted(lpp.items())),
            "single_agent_concs_per_series_(plate,line,drug)": dict(sorted(ser.items())),
            "combination_cells_per_block_(plate,line,pair)": dict(sorted(blk.items())[:12]),
            "distinct_CONTROLVALUE_per_(plate,line)": dict(sorted(ctrl_per.items())[:8]),
            "distinct_TZVALUE_per_(plate,line)": dict(sorted(tz_per.items())[:8]),
            "distinct_single_agent_concs_per_drug": dict(sorted(grid.items())),
            "drugs_per_(plate,line)": dict(sorted(drugs_pp.items())[:12]),
            "plates_per_study": dict(sorted(pps.items())[:15]), "test_dates_per_study": dict(sorted(dps.items())),
            "single_agent_repeat_multiplicity_(line,drug,conc)": dict(sorted(rs.items())[:25]),
            "single_agent_conditions": len(rep_single_keys[s]),
            "single_agent_conditions_with_>=2_repeats": sum(v >= 2 for v in rep_single_keys[s].values()),
            "single_agent_conditions_with_>=3_repeats": sum(v >= 3 for v in rep_single_keys[s].values()),
            "combination_repeat_multiplicity_(line,d1,c1,d2,c2)": dict(sorted(rc.items())[:10]),
            "records_test_below_time_zero": netloss[s], "records_test_at_most_half_vehicle": half[s], "records_negative_test_value": neg_test[s],
            "records": n_scr[s]}
same = sum(1 for nsc, cs in conc_grid_any.items() if len({frozenset(conc_grid[(s, nsc)]) for s in n_scr if (s, nsc) in conc_grid}) == 1)
struct = {"written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "per_screener": S,
          "line_name_sets": {"only_in_" + s: sorted(repr(x) for x in lines_by_scr[s] - set.union(*[lines_by_scr[t] for t in n_scr if t != s])) for s in n_scr},
          "non_printable_or_padded_line_names": {f"{a}:{b}": c for (a, b), c in odd_names.items()},
          "unusual_concindex": {f"{a}:{b}:{c}": n for (a, b, c), n in ci_other.most_common(10)},
          "drugs_with_identical_single_agent_conc_grid_across_screeners": same, "drugs_single_agent": len(conc_grid_any),
          "example_conc_grids_molar": {nsc: {s: sorted(conc_grid[(s, nsc)], key=float) for s in n_scr if (s, nsc) in conc_grid} for nsc in sorted(conc_grid_any)[:4]},
          "pg_1A": {"checked": pg_1a_n, "mismatch": pg_1a_bad, "examples": pg_1a},
          "runtime_s": round(time.time() - t0, 1)}
prof = json.loads(OUT.read_text())
prof["structure"] = struct
OUT.write_text(json.dumps(prof, indent=1, default=str))
print(json.dumps(struct, indent=1, default=str)[:20000])
