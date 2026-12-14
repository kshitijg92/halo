"""Independent growth test (GH-I), step 1: extract NCI-ALMANAC screener-1A single-agent rows from the W4b *open* half.

Reads the COPY of the untrusted download in indep/work/raw_copy/ (sha256-checked), streaming the CSV out of the zip with
zipfile + csv; nothing is extracted to disk and nothing from the download is executed. Run: python3 -I -B extract_1a.py

Kept rows (every filter is counted in the output's stats):
  - SCREENER == '1A' (absorbance-scale readings, 0-3.5, 3 decimals; the only ALMANAC site whose numbers fit 'optical density');
  - single agent: NSC2 blank (the growth table has one compound and one dose column);
  - plate in W4b's 1A OPEN half: sha256('w4b-almanac-v1|plate|1A|<study>|<plate>') % 2 == 0. The sealed half is never parsed
    beyond computing that hash (its rows are skipped before any value is read);
  - cell line not excluded (V3 training lines in any family, BRCA held-out/dev lines; see EXCLUDED_LINES);
  - T > 0, C > TZ, T < C (frozen growth_stage0 validity: 0 <= endpoint < vehicle), and PercentGrowth recomputes from T, C, TZ
    with the NCI-60 formula within 1.0 (sign agreement included).
Values are re-expressed exactly in milli-absorbance units (x 1000 with Decimal: 0.798 -> 798), so the frozen rule text's
'two decimal places or fewer' holds and every comparison (T < TZ, 2T <= C) is unchanged.
"""
import csv
import gzip
import hashlib
import io
import json
import sys
import zipfile
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ZIP = HERE / "work/raw_copy/ComboDrugGrowth_Nov2017.zip"
ZIP_SHA = "69367a8b654908ebf70a752548c8d240fda2b751336eff0241a5986628696100"
OUT = HERE / "work/almanac_1a_open_single.jsonl.gz"
STATS = HERE / "work/extract_stats.json"
SALT = "w4b-almanac-v1"

# V3 training cell lines that ALMANAC also screens (from the units of every family's rendered train file: growth/v2/kill
# BRCA lines, CP A549), plus BRCA held-out (BT-549, GH-L sealed) and dev (MDA-MB-468) lines. Excluding the line makes the
# 'no V3 training (cell line x compound) pair' rule hold whatever the NSC numbers map to.
EXCLUDED_LINES = {
    "A549/ATCC": "V3 train line (CP family: A549)",
    "HS 578T": "V3 train line (BRCA HS578T: growth, v2, kill)",
    "MCF7": "V3 train line (BRCA MCF7: growth, v2, kill)",
    "MDA-MB-231/ATCC": "V3 train line (BRCA MDAMB231: growth, v2, kill)",
    "T-47D": "V3 train line (BRCA T47D: growth, v2, kill)",
    "BT-549": "BRCA held-out line (GH-L sealed)",
    "MDA-MB-468": "BRCA dev line",
}


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def clean(name):
    return "".join(ch for ch in name if ch.isprintable()).strip()


def dec(s):
    try:
        d = Decimal(s.strip())
    except (InvalidOperation, AttributeError):
        return None
    return d if d.is_finite() else None


def half_of(study, plate):
    h = int(hashlib.sha256("|".join((SALT, "plate", "1A", study, plate)).encode()).hexdigest(), 16)
    return "open" if h % 2 == 0 else "sealed"


def pg_calc(T, C, Z):
    return Decimal(100) * (T - Z) / ((C - Z) if T >= Z else Z)


def sig4(d):
    return float(f"{float(d):.4g}")


def main():
    assert sha_file(ZIP) == ZIP_SHA, "zip copy sha256 mismatch"
    st = Counter()
    recs = []
    with zipfile.ZipFile(ZIP) as z:
        info = z.infolist()
        assert len(info) == 1
        with z.open(info[0].filename) as f:
            r = csv.reader(io.TextIOWrapper(f, encoding="utf-8", newline=""))
            h = next(r)
            ix = {k: i for i, k in enumerate(h)}
            for row in r:
                if row[ix["SCREENER"]] != "1A":
                    continue
                st["1A_rows"] += 1
                if row[ix["NSC2"]].strip() != "":
                    st["1A_combination_rows_skipped"] += 1
                    continue
                study, plate = row[ix["STUDY"]], row[ix["PLATE"]]
                if half_of(study, plate) != "open":
                    st["1A_single_sealed_half_skipped_unread"] += 1
                    continue
                st["open_single_rows"] += 1
                line = clean(row[ix["CELLNAME"]])
                if line in EXCLUDED_LINES:
                    st["drop_excluded_line"] += 1
                    continue
                T, C, Z, PG = (dec(row[ix[k]]) for k in ("TESTVALUE", "CONTROLVALUE", "TZVALUE", "PERCENTGROWTH"))
                conc = dec(row[ix["CONC1"]])
                if None in (T, C, Z, PG, conc) or row[ix["CONCUNIT1"]].strip() != "M":
                    st["drop_missing_or_unit"] += 1
                    continue
                if T <= 0:
                    st["drop_test_not_positive"] += 1
                    continue
                if C <= Z:
                    st["drop_vehicle_not_above_t0"] += 1
                    continue
                if (PG < 0) != (T < Z):
                    st["drop_pg_sign_disagrees"] += 1
                    continue
                if abs(pg_calc(T, C, Z) - PG) > 1:
                    st["drop_pg_does_not_recompute"] += 1
                    continue
                if not T < C:
                    st["drop_endpoint_not_below_vehicle"] += 1  # frozen build.py validity: 0 <= e < v
                    continue
                k = Decimal(1000)
                e, b, v = T * k, Z * k, C * k
                assert e == e.to_integral_value() and b == b.to_integral_value() and v == v.to_integral_value(), (T, C, Z)
                td = row[ix["TESTDATE"]]
                recs.append({
                    "src_seq": row[ix["COMBODRUGSEQ"]], "study": study, "plate_raw": plate,
                    "plate": "P" + hashlib.sha256(f"1A|{study}|{plate}".encode()).hexdigest()[:8].upper(),
                    "test_date": td, "line": line, "panel": row[ix["PANEL"]].strip(),
                    "nsc": row[ix["NSC1"]].strip(), "conc_index": row[ix["CONCINDEX1"]].strip(),
                    "conc_M": str(conc), "dose_uM": sig4(conc * Decimal(10) ** 6),
                    "T": str(T), "C": str(C), "TZ": str(Z), "PG": str(PG),
                    "endpoint": float(e), "time_zero": float(b), "vehicle": float(v),
                })
                st["kept"] += 1
    recs.sort(key=lambda x: (x["study"], x["plate_raw"], x["line"], x["nsc"], Decimal(x["conc_M"]), x["src_seq"]))
    raw = "".join(json.dumps(x, sort_keys=True) + "\n" for x in recs).encode()
    bio = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=bio, mtime=0, compresslevel=9) as gz:
        gz.write(raw)
    OUT.write_bytes(bio.getvalue())
    out = {"zip_copy": str(ZIP), "zip_sha256": ZIP_SHA, "out": str(OUT), "out_sha256": sha_file(OUT),
           "out_uncompressed_sha256": hashlib.sha256(raw).hexdigest(), "stats": dict(sorted(st.items())),
           "lines_kept": len({x["line"] for x in recs}), "drugs_kept": len({x["nsc"] for x in recs}),
           "plates_kept": len({x["plate"] for x in recs}), "excluded_lines": EXCLUDED_LINES}
    STATS.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
