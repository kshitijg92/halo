"""W4b ALMANAC profile: one streaming pass over ComboDrugGrowth_Nov2017.csv inside the zip (never extracted).
Writes sources_almanac/PROFILE.json. Read-only on assay_lab/sources/raw/nci_almanac/ (untrusted).
Run: python3 -I -B profile.py"""
import sys
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3"); import guard; guard.install()
import csv, hashlib, io, json, math, statistics, time, zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/workspace/participant/halo-assay-investigator")
RAW = ROOT / "assay_lab/sources/raw/nci_almanac"
ZIP = RAW / "ComboDrugGrowth_Nov2017.zip"
ZIP_SHA = "69367a8b654908ebf70a752548c8d240fda2b751336eff0241a5986628696100"
OUT = Path(__file__).resolve().parent / "PROFILE.json"
t_start = time.time()


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


assert sha(ZIP) == ZIP_SHA, "zip sha256 mismatch"


def fnum(s):
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def quant(xs, qs=(0, 0.01, 0.1, 0.5, 0.9, 0.99, 1)):
    if not xs:
        return None
    xs = sorted(xs)
    return {str(q): xs[min(len(xs) - 1, int(q * (len(xs) - 1)))] for q in qs}


n = 0
header = None
by_screener = Counter()
scr_studies = defaultdict(set); scr_plates = defaultdict(set); scr_lines = defaultdict(set); scr_dates = defaultdict(set)
scr_nsc = defaultdict(set)
plate_rows = Counter()                     # (screener, study, plate)
plate_screeners = defaultdict(set)         # raw plate id -> screeners
plate_lines = defaultdict(set)             # (screener, study, plate) -> lines
plate_ctrl = defaultdict(set); plate_tz = defaultdict(set)
line_panel = defaultdict(set); line_nbr = defaultdict(set); line_rows = Counter(); panel_lines = defaultdict(set)
kind = Counter()                           # record kind patterns
pattern = Counter()
units = Counter(); conc_vals = Counter()
valid = Counter(); prefix = Counter()
missing = Counter()
samp = defaultdict(list)                   # screener -> sample of (test, ctrl, tz) (every 50th row)
pg_check = Counter(); pg_err = []
rep_key = Counter()                        # (screener, line, nsc1, conc1, nsc2, conc2) multiplicity
single_series = defaultdict(set)           # (screener, study, plate, line, nsc) -> set(conc) for single-agent records
single_series_rows = Counter()
combo_by_scr = Counter(); single_by_scr = Counter()
studies_per_line_drug = defaultdict(set)
nsc_all = set()
first_rows = []

with zipfile.ZipFile(ZIP) as z:
    info = z.infolist()
    assert len(info) == 1
    with z.open(info[0].filename) as f:
        r = csv.reader(io.TextIOWrapper(f, encoding="utf-8", errors="strict", newline=""))
        header = next(r)
        ix = {h: i for i, h in enumerate(header)}
        for row in r:
            n += 1
            g = lambda k: row[ix[k]]
            scr, study, plate, line, panel = g("SCREENER"), g("STUDY"), g("PLATE"), g("CELLNAME"), g("PANEL")
            nsc1, nsc2 = g("NSC1"), g("NSC2")
            ci1, ci2 = g("CONCINDEX1"), g("CONCINDEX2")
            c1, c2 = g("CONC1"), g("CONC2")
            u1, u2 = g("CONCUNIT1"), g("CONCUNIT2")
            by_screener[scr] += 1
            scr_studies[scr].add(study); scr_plates[scr].add((study, plate)); scr_lines[scr].add(line); scr_dates[scr].add(g("TESTDATE"))
            pk = (scr, study, plate)
            plate_rows[pk] += 1; plate_screeners[plate].add(scr); plate_lines[pk].add(line)
            plate_ctrl[pk].add(g("CONTROLVALUE")); plate_tz[pk].add(g("TZVALUE"))
            line_panel[line].add(panel); line_nbr[line].add((g("PANELNBR"), g("CELLNBR"))); line_rows[line] += 1; panel_lines[panel].add(line)
            has2 = nsc2.strip() != ""
            pat = (f"ci1={ci1 if ci1 in ('0','1','2','3','') else 'other'}", f"nsc2={'set' if has2 else 'blank'}",
                   f"ci2={ci2 if ci2 in ('0','1','2','3','') else 'other'}", f"conc2={'set' if c2.strip() else 'blank'}")
            pattern[pat] += 1
            single = (not has2) or ci1 == "0"
            if single:
                single_by_scr[scr] += 1
            else:
                combo_by_scr[scr] += 1
            units[("1", u1)] += 1
            if has2:
                units[("2", u2)] += 1
            valid[g("VALID")] += 1; prefix[(g("PREFIX1"), g("PREFIX2"))] += 1
            nsc_all.add(nsc1)
            if has2:
                nsc_all.add(nsc2)
            scr_nsc[scr].add(nsc1)
            for k in ("TESTVALUE", "CONTROLVALUE", "TZVALUE", "PERCENTGROWTH", "PERCENTGROWTHNOTZ", "EXPECTEDGROWTH", "SCORE", "CONC1"):
                if fnum(g(k)) is None:
                    missing[k] += 1
            T, C, Z, PG = fnum(g("TESTVALUE")), fnum(g("CONTROLVALUE")), fnum(g("TZVALUE")), fnum(g("PERCENTGROWTH"))
            if n % 50 == 0:
                samp[scr].append((T, C, Z))
            if None not in (T, C, Z, PG) and C != Z and Z != 0:
                calc = (T - Z) / (C - Z) * 100 if T >= Z else (T - Z) / Z * 100
                ok = abs(calc - PG) <= max(0.05, 0.002 * abs(PG))
                pg_check[(scr, ok)] += 1
                if not ok and len(pg_err) < 15:
                    pg_err.append({"scr": scr, "T": T, "C": C, "Z": Z, "PG": PG, "calc": round(calc, 3)})
            if single:
                d_nsc, d_c, d_u = (nsc1, c1, u1) if ci1 != "0" else (nsc2, c2, u2)
                key = (scr, study, plate, line, d_nsc)
                single_series[key].add((d_c, d_u)); single_series_rows[key] += 1
                rep_key[(scr, line, d_nsc, d_c, "", "")] += 1
            else:
                rep_key[(scr, line, nsc1, c1, nsc2, c2)] += 1
            if len(first_rows) < 3:
                first_rows.append(row)
            if n % 500000 == 0:
                print(n, round(time.time() - t_start, 1), "s", flush=True)

# summaries
prof = {"written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "source_zip": str(ZIP), "zip_sha256": ZIP_SHA,
        "csv_member": info[0].filename, "csv_bytes": info[0].file_size, "n_records": n, "fields": header}
scr_sum = {}
for s in sorted(by_screener):
    T = [x[0] for x in samp[s] if x[0] is not None]; C = [x[1] for x in samp[s] if x[1] is not None]; Z = [x[2] for x in samp[s] if x[2] is not None]
    dates = sorted(scr_dates[s], key=lambda d: (d[-4:], d[:2], d[3:5]))
    scr_sum[s] = {"records": by_screener[s], "single_agent_records": single_by_scr[s], "combination_records": combo_by_scr[s],
                  "studies": len(scr_studies[s]), "plates_study_plate": len(scr_plates[s]), "cell_lines": len(scr_lines[s]),
                  "drugs_nsc1": len(scr_nsc[s]), "test_dates": [dates[0], dates[-1]], "n_test_dates": len(dates),
                  "TESTVALUE_quantiles_1in50": quant(T), "CONTROLVALUE_quantiles_1in50": quant(C), "TZVALUE_quantiles_1in50": quant(Z)}
prof["screeners"] = scr_sum
prof["plates"] = {"distinct_screener_study_plate": len(plate_rows), "distinct_raw_plate_ids": len(plate_screeners),
                  "raw_plate_ids_used_by_more_than_one_screener": sum(len(v) > 1 for v in plate_screeners.values()),
                  "rows_per_plate_quantiles": quant(list(plate_rows.values())),
                  "lines_per_plate": dict(Counter(len(v) for v in plate_lines.values())),
                  "distinct_CONTROLVALUE_per_plate": dict(Counter(len(v) for v in plate_ctrl.values()).most_common(8)),
                  "distinct_TZVALUE_per_plate": dict(Counter(len(v) for v in plate_tz.values()).most_common(8)),
                  "example_plate_ids": sorted(plate_screeners)[:5]}
prof["cell_lines"] = {"n": len(line_rows), "lines": {l: {"panel": sorted(line_panel[l]), "panelnbr_cellnbr": sorted(line_nbr[l]), "records": line_rows[l]}
                                                      for l in sorted(line_rows)},
                      "lines_with_multiple_panels_or_ids": [l for l in line_rows if len(line_panel[l]) > 1 or len(line_nbr[l]) > 1],
                      "panels": {p: len(v) for p, v in sorted(panel_lines.items())},
                      "lines_per_screener": {s: sorted(v) for s, v in scr_lines.items()}}
prof["record_kinds"] = {"patterns": {" ".join(k): v for k, v in pattern.most_common()},
                        "single_agent_rule": "NSC2 blank, or CONCINDEX1 == 0 (field doc: 0 = record is drug 2 alone)",
                        "single_agent_records": sum(single_by_scr.values()), "combination_records": sum(combo_by_scr.values())}
prof["drugs"] = {"distinct_nsc": len(nsc_all)}
prof["concentrations"] = {"unit_counts": {f"drug{a}:{u!r}": c for (a, u), c in units.most_common()}}
ss_n = Counter(len(v) for v in single_series.values())
prof["single_agent_series"] = {"series_key": "(screener, study, plate, cell line, nsc)", "n_series": len(single_series),
                               "distinct_concentrations_per_series": dict(sorted(ss_n.items())),
                               "rows_per_series": dict(Counter(single_series_rows.values()).most_common(10))}
rk = Counter(rep_key.values())
prof["replicates"] = {"key": "(screener, cell line, nsc1, conc1, nsc2, conc2); single agents keyed on the tested drug",
                      "distinct_conditions": len(rep_key), "multiplicity_histogram": dict(sorted(rk.items())[:20])}
prof["valid"] = dict(valid); prof["prefix"] = {f"{a}|{b}": c for (a, b), c in prefix.items()}
prof["missing_numeric"] = dict(missing)
prof["percent_growth_check"] = {"formula": "PG = 100*(T-TZ)/(C-TZ) if T >= TZ else 100*(T-TZ)/TZ",
                                "by_screener": {f"{s}:{'ok' if ok else 'mismatch'}": c for (s, ok), c in sorted(pg_check.items())},
                                "mismatch_examples": pg_err}
prof["runtime_s"] = round(time.time() - t_start, 1)
OUT.write_text(json.dumps(prof, indent=1, default=str))
print(json.dumps({k: v for k, v in prof.items() if k not in ("cell_lines",)}, indent=1, default=str)[:12000])
