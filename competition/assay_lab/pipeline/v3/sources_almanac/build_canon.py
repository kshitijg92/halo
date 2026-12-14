"""W4b ALMANAC canon: v3/sources_almanac/canon_almanac.jsonl.gz, one record per ALMANAC measurement (a plate-level mean for one
cell line x treatment), shaped like assay_lab/v2/data/canon_brca.json records so the v2 code can consume it.

Two streaming passes over the CSV inside the zip (never extracted); deterministic (sha256-keyed sampling, sorted output,
gzip mtime 0). Read-only on assay_lab/sources/raw/nci_almanac/ (untrusted). Prints counts only (no sealed record content).
Run: python3 -I -B build_canon.py            -> canon_almanac.jsonl.gz + work/canon_stats.json
Reads PROFILE.json (the printed 1A mismatch examples) to drop viewed sealed-half plates; run profile*.py first.
"""
import sys
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3"); import guard; guard.install()
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3/ledger")
import csv, gzip, hashlib, io, json, math, time, zipfile
from collections import Counter, defaultdict
from pathlib import Path
import ledger as L

HERE = Path(__file__).resolve().parent
ZIP = Path("/workspace/participant/halo-assay-investigator/assay_lab/sources/raw/nci_almanac/ComboDrugGrowth_Nov2017.zip")
ZIP_SHA = "69367a8b654908ebf70a752548c8d240fda2b751336eff0241a5986628696100"
OUT = HERE / "canon_almanac.jsonl.gz"
STATS = HERE / "work" / "canon_stats.json"
SALT = "w4b-almanac-v1"
TRAIN_SITES = ("FF", "FG")
HO_SITE = "1A"
LAB_KEY = {"FF": "nci_almanac:FF", "FG": "nci_almanac:FG"}
HO_LAB = {"ho_open": "nci_almanac:1A:open", "ho_sealed": "nci_almanac:1A:sealed"}
Q_TRAIN_SINGLE = 24000          # per training site: single-agent records, sampled by (line, drug) group
MAX_PLATES_PER_GROUP = 6        # per training (site, line, drug) group: repeat plates kept (full dose series on each)
Q_TRAIN_COMBO = 7000            # per training site: records from combination blocks (+ the two drugs' single rows on that plate)
Q_HO_COMBO = 1500               # per held-out half: combination records (1A blocks are 5 cells: 5 conc of drug 1 x 1 of drug 2)
SPLIT_ORDER = {"train": 0, "ho_open": 1, "ho_sealed": 2}
# 1A plates whose raw rows W4b printed during orientation (peek2.py), before the split existed. Those that hash to ho_sealed are
# dropped from the canon so the sealed half stays unseen by builders; the rows behind PROFILE.json's 12 printed 1A PercentGrowth
# mismatch examples (no plate id printed) are located by value in pass 1 and dropped the same way.
VIEWED_1A_PLATES = {("1305AC94", "8137"), ("1307AC42", "2998"), ("1307AC42", "2838"), ("1305AC94", "8152"), ("1305AC94", "8210"),
                    ("1305AC94", "8135"), ("1305AC94", "8193"), ("1305AC94", "8134"), ("1305AC94", "8192"), ("1305AC94", "8133"),
                    ("1305AC94", "8191")}
VIEWED_1A_VALUES = {(e["study"], e["T"], e["C"], e["Z"], e["PG"]) for e in
                    json.loads((HERE / "PROFILE.json").read_text())["structure"]["pg_1A"]["examples"]}
t_start = time.time()


def H(*parts):
    return int(hashlib.sha256("|".join((SALT,) + tuple(str(p) for p in parts)).encode()).hexdigest(), 16)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fnum(s):
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def clean(name):
    return "".join(ch for ch in name if ch.isprintable()).strip()


def sig(x, n=4):
    if x is None or x == 0:
        return x
    return round(x, -int(math.floor(math.log10(abs(x)))) + (n - 1))


U = L.load()
assert U["labs"].get("nci_almanac:FF") == "train", "ledger addition nci_almanac.json missing"
BRCA = {}
for k, v in U["brca_lines"].items():
    BRCA.setdefault(L.normalise_line(k), set()).add(v)
TRAINED = {L.normalise_line(x) for x in U["trained_normalised_lines"]}


def usable(line, split):
    """Line rule per split (the ledger check plus one stricter rule: BRCA ho_sealed lines are kept out of ho_open)."""
    n = L.normalise_line(line); labs = BRCA.get(n, set())
    if "dev_existing" in labs:
        return False
    if split == "train":
        return not (labs & {"ho_open", "ho_sealed"})
    if n in TRAINED:
        return False
    if split == "ho_open" and "ho_sealed" in labs:
        return False
    return True


def split_of(site, study, plate):
    if site in TRAIN_SITES:
        return "train"
    assert site == HO_SITE, site
    return "ho_open" if H("plate", site, study, plate) % 2 == 0 else "ho_sealed"


def validity(T, C, Z, PG):
    if None in (T, C, Z, PG):
        return "missing_value"
    if T <= 0:
        return "test_value_not_positive"
    if C <= Z:
        return "vehicle_not_above_time_zero"
    if (PG < 0) != (T < Z):
        return "percent_growth_sign_disagrees_with_test_vs_time_zero"
    return None


def rows():
    with zipfile.ZipFile(ZIP) as z:
        info = z.infolist(); assert len(info) == 1
        with z.open(info[0].filename) as f:
            r = csv.reader(io.TextIOWrapper(f, encoding="utf-8", newline=""))
            h = next(r)
            ix = {k: i for i, k in enumerate(h)}
            for row in r:
                yield ix, row


assert sha(ZIP) == ZIP_SHA, "zip sha256 mismatch"

# ---------------------------------------------------------------- pass 1: index
drops = Counter()
single_cnt = Counter()                 # (site, study, plate, line, drug) -> single rows (valid, usable)
group_plates = defaultdict(set)        # (site, line, drug) -> {(study, plate)} for training sites
block_cnt = Counter()                  # (site, study, plate, line, d1, d2) -> combo rows
ho_single_keys = set()
viewed = set(VIEWED_1A_PLATES)
for ix, row in rows():
    g = lambda k: row[ix[k]]
    if g("SCREENER") == HO_SITE and (g("STUDY"), fnum(g("TESTVALUE")), fnum(g("CONTROLVALUE")), fnum(g("TZVALUE")), fnum(g("PERCENTGROWTH"))) in VIEWED_1A_VALUES:
        viewed.add((g("STUDY"), g("PLATE")))
DROP_SEALED = sorted(p for p in viewed if split_of(HO_SITE, *p) == "ho_sealed")
DROP_SET = set(DROP_SEALED)
for ix, row in rows():
    g = lambda k: row[ix[k]]
    site, study, plate, line = g("SCREENER"), g("STUDY"), g("PLATE"), clean(g("CELLNAME"))
    sp = split_of(site, study, plate)
    if site == HO_SITE and (study, plate) in DROP_SET:
        drops["ho_sealed_plate_viewed_by_builder"] += 1
        continue
    if not usable(line, sp):
        drops[f"line_not_usable_in_{sp}"] += 1
        continue
    bad = validity(fnum(g("TESTVALUE")), fnum(g("CONTROLVALUE")), fnum(g("TZVALUE")), fnum(g("PERCENTGROWTH")))
    if bad:
        drops[bad] += 1
        continue
    if g("NSC2").strip() == "":
        k = (site, study, plate, line, g("NSC1"))
        single_cnt[k] += 1
        if sp == "train":
            group_plates[(site, line, g("NSC1"))].add((study, plate))
        else:
            ho_single_keys.add(k)
    else:
        block_cnt[(site, study, plate, line, g("NSC1"), g("NSC2"))] += 1

# ---------------------------------------------------------------- selection
sel_single, sel_block = set(), set()
budget = Counter()
for site in TRAIN_SITES:
    for key in sorted((k for k in group_plates if k[0] == site), key=lambda k: H("group", *k)):
        if budget[(site, "single")] >= Q_TRAIN_SINGLE:
            break
        s, line, drug = key
        plates = sorted(group_plates[key], key=lambda p: H("plate", s, *p))[:MAX_PLATES_PER_GROUP]
        for st, pl in plates:
            k = (s, st, pl, line, drug)
            if k not in sel_single:
                sel_single.add(k); budget[(site, "single")] += single_cnt[k]
    for key in sorted((k for k in block_cnt if k[0] == site), key=lambda k: H("block", *k)):
        if budget[(site, "combo")] >= Q_TRAIN_COMBO:
            break
        s, st, pl, line, d1, d2 = key
        sel_block.add(key); budget[(site, "combo")] += block_cnt[key]
        for d in (d1, d2):
            k = (s, st, pl, line, d)
            if k in single_cnt and k not in sel_single:
                sel_single.add(k); budget[(site, "combo")] += single_cnt[k]
sel_single |= ho_single_keys            # held-out site: every usable single-agent row (complete 5-point series on every plate)
for half in ("ho_open", "ho_sealed"):
    for key in sorted((k for k in block_cnt if k[0] == HO_SITE and split_of(k[0], k[1], k[2]) == half), key=lambda k: H("block", *k)):
        if budget[(half, "combo")] >= Q_HO_COMBO:
            break
        sel_block.add(key); budget[(half, "combo")] += block_cnt[key]

# ---------------------------------------------------------------- pass 2: emit
recs = []
for ix, row in rows():
    g = lambda k: row[ix[k]]
    site, study, plate, raw_line = g("SCREENER"), g("STUDY"), g("PLATE"), g("CELLNAME")
    line = clean(raw_line)
    single = g("NSC2").strip() == ""
    key = (site, study, plate, line, g("NSC1")) if single else (site, study, plate, line, g("NSC1"), g("NSC2"))
    if key not in (sel_single if single else sel_block):
        continue
    T, C, Z, PG = fnum(g("TESTVALUE")), fnum(g("CONTROLVALUE")), fnum(g("TZVALUE")), fnum(g("PERCENTGROWTH"))
    if validity(T, C, Z, PG):
        continue
    sp = split_of(site, study, plate)
    assert g("CONCUNIT1") == "M" and (single or g("CONCUNIT2") == "M")
    d1 = f"NSC {g('NSC1')}"
    d2 = None if single else f"NSC {g('NSC2')}"
    calc = 100 * (T - Z) / (C - Z) if T >= Z else 100 * (T - Z) / Z
    mm, dd, yy = g("TESTDATE").split("/")
    recs.append({
        "src": "almanac", "split": sp, "lab": LAB_KEY.get(site) or HO_LAB[sp], "site": site,
        "study": study, "plate": "P" + hashlib.sha256(f"{site}|{study}|{plate}".encode()).hexdigest()[:8].upper(),
        "plate_id": f"{study}:{plate}", "plate_raw": plate, "test_date": f"{yy}-{mm}-{dd}",
        "line": line, "line_raw": raw_line, "panel": g("PANEL"),
        "kind": "single" if single else "combo",
        "agent": d1 if single else f"{d1} + {d2}",
        "drug1": d1, "dose_uM": sig(float(g("CONC1")) * 1e6), "conc_index1": int(g("CONCINDEX1")),
        "drug2": d2, "dose2_uM": None if single else sig(float(g("CONC2")) * 1e6), "conc_index2": int(g("CONCINDEX2") or 0),
        "conc_unit_raw": "M",
        "PG": PG, "count": T, "ctrl": C, "t0": Z,
        "expected_pg": fnum(g("EXPECTEDGROWTH")), "score": fnum(g("SCORE")),
        "pg_recomputes": abs(calc - PG) <= 1.0,
        "src_seq": int(g("COMBODRUGSEQ")),
    })

recs.sort(key=lambda r: (SPLIT_ORDER[r["split"]], r["site"], r["line"], r["kind"] != "single", r["agent"], r["dose_uM"],
                         r["dose2_uM"] or 0.0, r["test_date"], r["study"], r["plate_id"], r["src_seq"]))
reps = Counter()
for i, r in enumerate(recs):
    k = (r["split"], r["site"], r["line"], r["agent"], r["dose_uM"], r["dose2_uM"])
    reps[k] += 1
    r["rep"] = reps[k]
    r["rid"] = f"almanac:{i}"
assert len({r["plate"] for r in recs}) == len({r["plate_id"] for r in recs}) == len({(r["plate"], r["plate_id"]) for r in recs}), "plate label collision"
ORDER = ["rid", "src", "split", "lab", "site", "study", "plate", "plate_id", "plate_raw", "test_date", "line", "line_raw", "panel", "kind", "agent",
         "drug1", "dose_uM", "conc_index1", "drug2", "dose2_uM", "conc_index2", "conc_unit_raw", "rep", "PG", "count", "ctrl", "t0",
         "expected_pg", "score", "pg_recomputes", "src_seq"]
raw = "".join(json.dumps({k: r[k] for k in ORDER}, separators=(",", ":")) + "\n" for r in recs).encode()
with open(OUT, "wb") as fo:
    with gzip.GzipFile(filename="", mode="wb", fileobj=fo, mtime=0, compresslevel=9) as gz:
        gz.write(raw)

# ---------------------------------------------------------------- stats (counts only)
by = Counter((r["split"], r["site"], r["kind"]) for r in recs)
stats = {"written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "file": str(OUT), "sha256": sha(OUT), "bytes": OUT.stat().st_size,
         "n_records": len(recs), "uncompressed_sha256": hashlib.sha256(raw).hexdigest(),
         "records_by_split_site_kind": {f"{a}|{b}|{c}": n for (a, b, c), n in sorted(by.items())},
         "records_by_split": dict(Counter(r["split"] for r in recs)),
         "selection_budget_counts_pass1": {f"{a}|{b}": n for (a, b), n in sorted(budget.items())},
         "source_rows_dropped_before_sampling": dict(drops),
         "ho_sealed_plates_dropped_as_viewed": {"n_plates": len(DROP_SEALED), "plates": [f"{a}:{b}" for a, b in DROP_SEALED],
                                                "viewed_1A_plates_total": len(viewed)},
         "pg_recomputes_false_by_split": dict(Counter(r["split"] for r in recs if not r["pg_recomputes"])),
         "params": {"salt": SALT, "Q_TRAIN_SINGLE": Q_TRAIN_SINGLE, "MAX_PLATES_PER_GROUP": MAX_PLATES_PER_GROUP,
                    "Q_TRAIN_COMBO": Q_TRAIN_COMBO, "Q_HO_COMBO": Q_HO_COMBO},
         "runtime_s": round(time.time() - t_start, 1)}
STATS.parent.mkdir(exist_ok=True)
STATS.write_text(json.dumps(stats, indent=1))
print(json.dumps(stats, indent=1))
