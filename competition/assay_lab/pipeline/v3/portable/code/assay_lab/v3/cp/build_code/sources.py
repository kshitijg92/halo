"""Source registry for the Cell Painting family of Assay Lab (Stage 0).

Every acquisition (one imaging run of one physical 384-well plate) has a key "<group>:<barcode>:<imaging>".
Splits are disjoint in PHYSICAL PLATES (barcodes):
  train : v4 train sources (JUMP-MOA Stain3 + CPJUMP1 A549 compound density 80/120)
  dev   : v4 eval sources (JUMP-MOA Stain2 Standard + Repeat; CPJUMP1 A549 compound density 100; CPJUMP1 ORF) + three never-used
          non-final Stain2 acquisitions (Redone BR00113818/21, Binned re-imaging of BR00112197)
  final : untouched sources (JUMP-MOA Stain4 and Stain5; CPJUMP1 U2OS compound BR00117010-13; JUMP-Target-2 BR00121434/35/40)
`cond` = staining/seeding condition group: independent-replicate designs in dev and final pair physical plates only within one cond
(train relaxes this: every Stain3 plate is its own staining condition).
"""
from pathlib import Path

CP = Path(__file__).resolve().parents[1] / "work"  # PORTABLE (path): <v3>/cp/work; V3 W3 patch: was Path(__file__).resolve().parents[1]
_ROOT = Path(__file__).resolve().parents[4]  # PORTABLE (path): upstream raw profiles (not read by the train chain)
V4DL = _ROOT / "day1_tests/assay_v4/downloads/pilot"  # PORTABLE (path)
CIM = _ROOT / "upstream/crossed_position_source/task/input"  # PORTABLE (path): was ~/biology-eval-feasibility/continuation/...
CPJ = _ROOT / "upstream/cpjump1/profiles"  # PORTABLE (path): was ~/biology-eval-feasibility/data/cpjump1/profiles
DL = CP / "downloads/pilot"
DLD = CP / "downloads/pilot_dev"
PILOT_SHA = "c1a5dd9304d02c18605dab11aad1440f91eaa2e2"
CPJ_SHA = "0d64eabc8ca665b2c75a49a03bcdbd97924b1385"


def _moa(group, barcode, imaging, path, batch, cond, cell="U2OS"):
    return dict(key=f"{group}:{barcode}:{imaging}", group=group, barcode=barcode, imaging=imaging, path=str(path), batch=batch,
                cond=cond, cell=cell, pert="compound", density="standard", layout="JUMP-MOA", origin="pilot-data-public@" + PILOT_SHA)


def _cpj(group, barcode, imaging, batch, cond, cell, pert, density, layout):
    return dict(key=f"{group}:{barcode}:{imaging}", group=group, barcode=barcode, imaging=imaging,
                path=str(CPJ / batch / f"{barcode}.csv.gz"), batch=batch, cond=cond, cell=cell, pert=pert, density=density, layout=layout,
                origin="2024_Chandrasekaran_NatureMethods@" + CPJ_SHA)


def registry():
    R = {"train": [], "dev": [], "final": []}
    # ---------------- train ----------------
    S3, S3H = "2020_08_11_Stain3_Standard", "2020_08_11_Stain3_HighExp"
    for p in ["BR00115125", "BR00115126", "BR00115127", "BR00115128", "BR00115129", "BR00115130", "BR00115131", "BR00115134"]:
        R["train"].append(_moa("moa3", p, "Standard", V4DL / S3 / f"{p}_augmented.csv.gz", S3, f"S3-{p}"))
    for p in ["BR00115125", "BR00115126", "BR00115128"]:
        R["train"].append(_moa("moa3", p, "HighExp", V4DL / S3H / f"{p}_augmented.csv.gz", S3H, f"S3-{p}"))
    for p, d in [("BR00117008", 80), ("BR00117009", 80), ("BR00117054", 120), ("BR00117055", 120)]:
        R["train"].append(_cpj("cmptr", p, "Day0", "2020_11_04_CPJUMP1", f"A549-d{d}", "A549", "compound", d, "JUMP-Target-1"))
    # ---------------- dev ----------------
    S2, S2R, S2B, S2D = "2020_06_25_Stain2_Batch2_Standard", "2020_06_25_Stain2_Batch2_Repeat", "2020_06_25_Stain2_Batch2_Binned", "2020_06_25_Stain2_Batch2_Redone"
    R["dev"].append(_moa("moa2", "BR00112197", "Standard", CIM / "profiles/BR00112197_augmented.csv.gz", S2, "S2-std"))
    R["dev"].append(_moa("moa2", "BR00112198", "Standard", CIM / "profiles/BR00112198_augmented.csv.gz", S2, "S2-std"))
    for p, c in [("BR00112201", "S2-noHoechst"), ("BR00112202", "S2-Hoechst1"), ("BR00112204", "S2-Mito1.5")]:
        R["dev"].append(_moa("moa2", p, "Standard", V4DL / S2 / f"{p}_augmented.csv.gz", S2, c))
    R["dev"].append(_moa("moa2", "BR00112197", "Repeat", V4DL / S2R / "BR00112197_augmented.csv.gz", S2R, "S2-std"))
    R["dev"].append(_moa("moa2", "BR00112197", "Binned", DLD / S2B / "BR00112197_augmented.csv.gz", S2B, "S2-std"))
    for p in ["BR00113818", "BR00113821"]:
        R["dev"].append(_moa("moa2", p, "Redone", DLD / S2D / f"{p}_augmented.csv.gz", S2D, "S2-std"))
    for p in ["BR00117015", "BR00117016", "BR00117017", "BR00117019"]:
        R["dev"].append(_cpj("cmpdev", p, "Day0", "2020_11_04_CPJUMP1", "A549-d100", "A549", "compound", 100, "JUMP-Target-1"))
    ORF_B = {"Day0": "2020_11_04_CPJUMP1", "Day1": "2020_11_18_CPJUMP1_TimepointDay1", "Day4": "2020_11_19_TimepointDay4",
             "Week2": "2020_12_02_CPJUMP1_2WeeksTimePoint", "Week4": "2020_12_07_CPJUMP1_4WeeksTimePoint"}
    for t, b in ORF_B.items():
        for p in ["BR00117020", "BR00117021"]:
            R["dev"].append(_cpj("orf", p, t, b, "A549-orf", "A549", "orf", 100, "JUMP-Target-1-ORF"))
    # ---------------- final (untouched) ----------------
    S4 = {"Standard": "2020_09_22_Stain4_Standard", "HighExp": "2020_09_22_Stain4_HighExp", "Bray": "2020_09_22_Stain4_Bray",
          "Bray_HighExp": "2020_09_22_Stain4_Bray_HighExp"}
    s4cond = {"BR00116622": "S4-622", "BR00116625": "S4-a", "BR00116627": "S4-a", "BR00116628": "S4-a", "BR00116629": "S4-b",
              "BR00116630": "S4-b", "BR00116631": "S4-b", "BR00116620": "S4-bray", "BR00116621": "S4-bray", "BR00116624": "S4-bray"}
    for im, ps in [("Standard", ["BR00116622", "BR00116625", "BR00116627", "BR00116628", "BR00116629", "BR00116630", "BR00116631"]),
                   ("HighExp", ["BR00116625", "BR00116627", "BR00116628", "BR00116629", "BR00116630", "BR00116631"]),
                   ("Bray", ["BR00116620", "BR00116621", "BR00116624"]),
                   ("Bray_HighExp", ["BR00116620", "BR00116621", "BR00116622", "BR00116624"])]:
        for p in ps:
            R["final"].append(_moa("moa4", p, im, DL / S4[im] / f"{p}_augmented.csv.gz", S4[im], s4cond[p]))
    for i in range(523, 539):  # staining condition x reagent vendor (master table 'Reagent source'): Thermo 523-526/531-534, PE 527-530/535-538
        p = f"BR00120{i}"; c = ("S5-A" if i <= 530 else "S5-B") + ("-Thermo" if i in range(523, 527) or i in range(531, 535) else "-PE")
        R["final"].append(_moa("moa5ab", p, "Standard", DL / "Stain5_CondAB_Standard" / f"{p}_augmented.csv.gz", "Stain5_CondAB_Standard", c))
        R["final"].append(_moa("moa5ab", p, "Confocal", DL / "Stain5_CondAB_Confocal" / f"{p}_augmented.csv.gz", "Stain5_CondAB_Confocal", c))
    for i in range(270, 278):
        p = f"BR00120{i}"
        c = "S5-C-Thermo" if i <= 273 else "S5-C-PE"  # Thermo 270-273 (2021_02_26), PE 274-277 (2021_03_03)
        R["final"].append(_moa("moa5c", p, "Standard", DL / "Stain5_CondC_Standard" / f"{p}_augmented.csv.gz", "Stain5_CondC_Standard", c))
        if i <= 273:  # Confocal 274-277 excluded: not byte-identical to any CC0 Cell Painting Gallery file (data/cpg_match.json)
            R["final"].append(_moa("moa5c", p, "Confocal", DL / "Stain5_CondC_Confocal" / f"{p}_augmented.csv.gz", "Stain5_CondC_Confocal", c))
    for p in ["BR00117010", "BR00117011", "BR00117012", "BR00117013"]:  # experiment-metadata Anomaly: Mitotracker on 010/013, none on 011/012
        c = "U2OS-d100-mitoanomaly" if p in ("BR00117010", "BR00117013") else "U2OS-d100"
        R["final"].append(_cpj("cmpfin", p, "Day0", "2020_11_04_CPJUMP1", c, "U2OS", "compound", 100, "JUMP-Target-1"))
    for p in ["BR00121434", "BR00121435", "BR00121440"]:
        R["final"].append(dict(key=f"t2:{p}:Standard", group="t2", barcode=p, imaging="Standard", path=str(DL / "2021_04_20_Target2" / f"{p}_augmented.csv.gz"),
                               batch="2021_04_20_Target2", cond="T2-std", cell="U2OS", pert="compound", density="standard", layout="JUMP-Target-2",
                               origin="pilot-data-public@" + PILOT_SHA))
    # ---------------- V3 W3 (D6) held-out: CPJUMP1 A549 compound 24 h d100, never used by train/dev/final ----------------
    # Bleaching-batch re-imagings (suffix A/B) are acquisitions of the same physical plate (barcode = parent).
    HO = _ROOT / "assay_lab/v3/cp/downloads_20261204"  # PORTABLE (path)
    SIDES = {"ho_open": ["BR00116993", "BR00116994"], "ho_sealed": ["BR00116991", "BR00116992"]}  # = ledger/additions/cp_new_plates.json
    for side, plates in SIDES.items():
        R[side] = []
        for p in plates:
            for im, b, pb in [("Day0", "2020_11_04_CPJUMP1", p), ("BleachA", "2020_12_08_CPJUMP1_Bleaching", p + "A"),
                              ("BleachB", "2020_12_08_CPJUMP1_Bleaching", p + "B")]:
                R[side].append(dict(key=f"cmpho:{p}:{im}", group="cmpho", barcode=p, profile_barcode=pb, imaging=im,
                                    path=str(HO / b / f"{pb}.csv.gz"), batch=b, cond="A549-24h-d100", cell="A549", pert="compound",
                                    density=100, layout="JUMP-Target-1", origin="2024_Chandrasekaran_NatureMethods@" + CPJ_SHA))
    return R


def check_disjoint():
    R = registry()
    bc = {s: {x["barcode"] for x in v} for s, v in R.items()}
    assert not (bc["train"] & bc["dev"]) and not (bc["train"] & bc["final"]) and not (bc["dev"] & bc["final"]), bc
    for h in ("ho_open", "ho_sealed"):  # V3 W3
        assert all(not (bc[h] & bc[o]) for o in bc if o != h), (h, bc[h])
    keys = [x["key"] for v in R.values() for x in v]
    assert len(keys) == len(set(keys))
    return {s: sorted(v) for s, v in bc.items()}


if __name__ == "__main__":
    import json
    print(json.dumps({s: len(v) for s, v in registry().items()}), json.dumps({s: len(v) for s, v in check_disjoint().items()}))
