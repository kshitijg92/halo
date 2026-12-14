"""W4b ALMANAC: print a few raw examples of undocumented CONCINDEX codes and of one 1A plate. Read-only on the raw zip."""
import sys
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3"); import guard; guard.install()
import csv, io, zipfile
from collections import defaultdict
ZIP = "/workspace/participant/halo-assay-investigator/assay_lab/sources/raw/nci_almanac/ComboDrugGrowth_Nov2017.zip"
want = defaultdict(list)
keep = ("SCREENER", "STUDY", "PLATE", "CELLNAME", "NSC1", "CONCINDEX1", "CONC1", "NSC2", "CONCINDEX2", "CONC2", "PERCENTGROWTH", "TESTVALUE", "CONTROLVALUE", "TZVALUE", "SCORE")
plate1a = None; plate1a_rows = []; ff6 = []
with zipfile.ZipFile(ZIP) as z:
    with z.open(z.infolist()[0].filename) as f:
        r = csv.reader(io.TextIOWrapper(f, encoding="utf-8", newline=""))
        h = next(r); ix = {k: i for i, k in enumerate(h)}
        for row in r:
            s, ci1, ci2 = row[ix["SCREENER"]], row[ix["CONCINDEX1"]], row[ix["CONCINDEX2"]]
            k = (s, ci1, ci2)
            if (ci1 in ("-1", "4", "5") or ci2 not in ("0", "1", "2", "3", "")) and len(want[k]) < 2:
                want[k].append([row[ix[c]] for c in keep])
            if s == "1A" and plate1a is None and row[ix["NSC2"]] == "":
                plate1a = (row[ix["STUDY"]], row[ix["PLATE"]])
            if s == "1A" and plate1a == (row[ix["STUDY"]], row[ix["PLATE"]]) and len(plate1a_rows) < 60:
                plate1a_rows.append([row[ix[c]] for c in keep])
print(keep)
for k, v in sorted(want.items()):
    for x in v:
        print(k, x)
print("---- one 1A plate", plate1a)
for x in plate1a_rows:
    print(x)
