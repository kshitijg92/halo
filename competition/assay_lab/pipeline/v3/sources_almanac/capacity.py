"""W4b ALMANAC: held-out capacity per hashed plate half, for candidate held-out sites 1A and FG, after line exclusions.
Merges into PROFILE.json under "heldout_capacity". Read-only on the raw zip (untrusted). Run: python3 -I -B capacity.py"""
import sys
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3"); import guard; guard.install()
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3/ledger")
import csv, hashlib, io, json, time, zipfile
from collections import Counter, defaultdict
from pathlib import Path
import ledger as L

ZIP = "/workspace/participant/halo-assay-investigator/assay_lab/sources/raw/nci_almanac/ComboDrugGrowth_Nov2017.zip"
OUT = Path(__file__).resolve().parent / "PROFILE.json"
SALT = "w4b-almanac-v1"
ALIAS = {"MDA-MB-231/ATCC": "MDA-MB-231"}      # proposed addition (canon() alone maps it to MDAMB231ATCC)
t0 = time.time()


def clean(name):
    return "".join(ch for ch in name if ch.isprintable()).strip()


def norm(name):
    n = clean(name)
    return L.canon(ALIAS.get(n, L.load()["line_aliases"].get(n, n)))


U = L.load()
brca = {}
for k, v in U["brca_lines"].items():
    brca.setdefault(L.normalise_line(k), set()).add(v)
trained = {L.normalise_line(x) for x in U["trained_normalised_lines"]}


def usable(line, split):
    n = norm(line); labs = brca.get(n, set())
    if "dev_existing" in labs or "banned" in labs and not labs & {"train"}:
        return False
    if split == "train":
        return not (labs & {"ho_open", "ho_sealed"})
    if n in trained:
        return False
    if split == "ho_open" and labs & {"ho_sealed"}:
        return False                                  # BT-549: sealed BRCA line, allowed only in ho_sealed
    return True


def half(site, study, plate):
    h = int(hashlib.sha256(f"{SALT}|plate|{site}|{study}|{plate}".encode()).hexdigest(), 16)
    return "ho_open" if h % 2 == 0 else "ho_sealed"


# per candidate site: per half structures
ser = defaultdict(set)          # (site, half, study, plate, line, nsc) -> concs
cond_plates = defaultdict(set)  # (site, half, line, nsc, conc) -> plates
plate_cond_lines = defaultdict(set)  # (site, half, study, plate, nsc, conc) -> lines
tz_half = defaultdict(set)      # (site, study, line, tz) -> halves
recs = Counter()                # (site, half, kind)
train_ld = defaultdict(set); train_ldd = defaultdict(set)   # site -> {(line,nsc)}, {(line,nsc,conc)}
with zipfile.ZipFile(ZIP) as z:
    with z.open(z.infolist()[0].filename) as f:
        r = csv.reader(io.TextIOWrapper(f, encoding="utf-8", newline=""))
        h = next(r); ix = {k: i for i, k in enumerate(h)}
        iS, iSt, iP, iL, iN1, iN2, iC1, iZ, iCI1 = (ix[k] for k in ("SCREENER", "STUDY", "PLATE", "CELLNAME", "NSC1", "NSC2", "CONC1", "TZVALUE", "CONCINDEX1"))
        for row in r:
            s, st, p, line = row[iS], row[iSt], row[iP], clean(row[iL])
            single = row[iN2].strip() == ""
            nsc, c = row[iN1], row[iC1]
            n = norm(line)
            # training view (site as a training site)
            if usable(line, "train") and single:
                train_ld[s].add((n, nsc)); train_ldd[s].add((n, nsc, c))
            if s not in ("1A", "FG"):
                continue
            hv = half(s, st, p)
            if not usable(line, hv):
                continue
            recs[(s, hv, "single" if single else "combo")] += 1
            tz_half[(s, st, n, row[iZ])].add(hv)
            if single:
                ser[(s, hv, st, p, n, nsc)].add(c)
                cond_plates[(s, hv, n, nsc, c)].add((st, p))
                plate_cond_lines[(s, hv, st, p, nsc, c)].add(n)

cap = {"salt": SALT, "line_rule": "train: drop BRCA dev and BRCA held-out lines; ho: drop BRCA dev and BRCA-trained lines (MDA-MB-231/ATCC via the proposed alias); BT-549 only in ho_sealed",
       "per_site": {}}
for s in ("1A", "FG"):
    d = {}
    for hv in ("ho_open", "ho_sealed"):
        tr = [k for k, v in ser.items() if k[0] == s and k[1] == hv and len(v) >= 3]
        tr5 = [k for k, v in ser.items() if k[0] == s and k[1] == hv and len(v) >= 5]
        c2 = [k for k, v in cond_plates.items() if k[0] == s and k[1] == hv and len(v) >= 2]
        c3 = [k for k, v in cond_plates.items() if k[0] == s and k[1] == hv and len(v) >= 3]
        pl3 = [k for k, v in plate_cond_lines.items() if k[0] == s and k[1] == hv and len(v) >= 3]
        other = [x for x in ("1A", "FG", "FF") if x != s]
        tr_ld = set().union(*[train_ld[x] for x in other]); tr_ldd = set().union(*[train_ldd[x] for x in other])
        ho_ld = {(k[2], k[3]) for k in cond_plates if k[0] == s and k[1] == hv}
        ho_ldd = {(k[2], k[3], k[4]) for k in cond_plates if k[0] == s and k[1] == hv}
        d[hv] = {"single_records": recs[(s, hv, "single")], "combo_records": recs[(s, hv, "combo")],
                 "plates": len({(k[2], k[3]) for k in ser if k[0] == s and k[1] == hv}),
                 "lines": len({k[4] for k in ser if k[0] == s and k[1] == hv}),
                 "trend_series_>=3_concs_on_one_plate": len(tr), "trend_series_>=5_concs": len(tr5),
                 "trend_distinct_drugs": len({k[5] for k in tr}), "trend_distinct_lines": len({k[4] for k in tr}),
                 "conditions_>=2_plates": len(c2), "conditions_>=3_plates": len(c3),
                 "cond>=2_distinct_drugs": len({k[3] for k in c2}), "cond>=2_distinct_lines": len({k[2] for k in c2}),
                 "cond>=3_distinct_drugs": len({k[3] for k in c3}), "cond>=3_distinct_lines": len({k[2] for k in c3}),
                 "plate_drug_conc_with_>=3_lines": len(pl3), "plate_drug_conc_with_>=3_lines_distinct_drugs": len({k[4] for k in pl3}),
                 "shared_with_other_sites_as_train_(line,drug)": f"{len(ho_ld & tr_ld)}/{len(ho_ld)}",
                 "shared_with_other_sites_as_train_(line,drug,conc)": f"{len(ho_ldd & tr_ldd)}/{len(ho_ldd)}"}
    tzk = [k for k in tz_half if k[0] == s]
    d["time_zero_values_present_in_both_halves"] = f"{sum(len(tz_half[k]) == 2 for k in tzk)}/{len(tzk)} (study, line, TZValue) keys"
    cap["per_site"][s] = d
cap["runtime_s"] = round(time.time() - t0, 1)
prof = json.loads(OUT.read_text()); prof["heldout_capacity"] = cap
OUT.write_text(json.dumps(prof, indent=1, default=str))
print(json.dumps(cap, indent=1))
