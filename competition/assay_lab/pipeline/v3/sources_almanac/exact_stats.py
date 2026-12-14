"""W4b ALMANAC: exact (full-pass) readout min/max per lab, decimals, PERCENTGROWTHNOTZ nulls per lab, and the maximum number of
distinct vehicle values per (plate, line) per lab. Merges into PROFILE.json under "exact". Read-only on the raw zip.
Run: python3 -I -B exact_stats.py"""
import sys
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3"); import guard; guard.install()
import csv, io, json, math, time, zipfile
from collections import Counter, defaultdict
from pathlib import Path

ZIP = "/workspace/participant/halo-assay-investigator/assay_lab/sources/raw/nci_almanac/ComboDrugGrowth_Nov2017.zip"
OUT = Path(__file__).resolve().parent / "PROFILE.json"
mn = defaultdict(lambda: math.inf); mx = defaultdict(lambda: -math.inf)
dec = defaultdict(Counter); notz_null = Counter(); n = Counter()
veh = defaultdict(set)
with zipfile.ZipFile(ZIP) as z:
    with z.open(z.infolist()[0].filename) as f:
        r = csv.reader(io.TextIOWrapper(f, encoding="utf-8", newline=""))
        h = next(r); ix = {k: i for i, k in enumerate(h)}
        for row in r:
            s = row[ix["SCREENER"]]; n[s] += 1
            for k in ("TESTVALUE", "CONTROLVALUE", "TZVALUE"):
                v = row[ix[k]]
                x = float(v)
                mn[(s, k)] = min(mn[(s, k)], x); mx[(s, k)] = max(mx[(s, k)], x)
                dec[(s, k)][len(v.split(".")[1]) if "." in v else 0] += 1
            if row[ix["PERCENTGROWTHNOTZ"]].strip() == "":
                notz_null[s] += 1
            veh[(s, row[ix["STUDY"]], row[ix["PLATE"]], row[ix["CELLNAME"]])].add(row[ix["CONTROLVALUE"]])
ex = {"written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "records_per_lab": dict(n),
      "readout_min_max": {f"{s}:{k}": [mn[(s, k)], mx[(s, k)]] for (s, k) in sorted(mn)},
      "readout_max_decimals": {f"{s}:{k}": max(c) for (s, k), c in sorted(dec.items())},
      "percentgrowthnotz_null_per_lab": {s: f"{notz_null[s]}/{n[s]}" for s in sorted(n)},
      "max_distinct_vehicle_values_per_(plate,line)": {s: max(len(v) for k, v in veh.items() if k[0] == s) for s in sorted(n)},
      "(plate,line)_with_>1_vehicle_value": {s: sum(len(v) > 1 for k, v in veh.items() if k[0] == s) for s in sorted(n)}}
p = json.loads(OUT.read_text()); p["exact"] = ex
OUT.write_text(json.dumps(p, indent=1, default=str))
print(json.dumps(ex, indent=1))
