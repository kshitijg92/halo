"""Assay Lab V3 v2-family source loaders -> canonical records (v3/v2/data/canon_<source>.json). Read-only on every origin file.
Copied from assay_lab/v2/code/sources.py (frozen) and patched for V3 (W4):
  * output paths -> assay_lab/v3/v2/data;
  * BRCA keeps only lines the V3 ledger labels train / ho_open / ho_sealed (dev lines and the banned BRCA test line MCF10A dropped),
    and every record carries its ledger label (`split`);
  * multi-center keeps Centers 2-5 only (Center 1A and blank-center rows are banned) and carries the ledger lab (`lab`);
  * Cell Painting is built from the TRAIN cache (cellpainting/data/cache_train.pkl) with the same activity recipe the v2 builder used
    on the dev cache (robust z per acquisition against its DMSO wells, mean |z|); never from canon_cp.json or cache_dev.pkl;
  * new: HMS center-1 workbooks (Niepel 2019, scientists A/B/C) -> canon_center1.json, held-out labs only, with the count-triple
    overlap filter against the BRCA CSV that overnight_assay/cross_study/prepare_study.py applies.

Canonical growth record: {rid, src, site, line, agent, dose_uM, rep, GR, count, ctrl, t0, ...}
Canonical Cell Painting record: {rid, src, group, lab, plate, imaging, imaging_run, cond, cell, well, pert, broad, role, activity}

Usage (from assay_lab/v3):
  python3 -I -B v2/code/sources.py growth
  uv run --no-project --with pandas --with numpy python -I -B v2/code/sources.py cp
  uv run --no-project --with openpyxl==3.1.5 python -I -B v2/code/sources.py center1
"""
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

V3 = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))  # PORTABLE (path)
sys.path.insert(0, str(V3))
import guard  # noqa: E402

guard.install()
sys.dont_write_bytecode = True

ROOT = V3.parents[1]  # PORTABLE (path)
DATA = V3 / "v2/data"
UNITS = V3 / "ledger/units.json"
BRCA = ROOT / "overnight_assay/grvalues.csv"
BRCA_SHA = "e420c0a8efd73e2e49687378e8ee51f1fd5aa433c3b28568eddb28b1b6feb9be"   # overnight_assay/source_rl/protocol.json
MERGED = ROOT / "overnight_assay/source_rl/grvalues_merged.csv"
MERGED_SHA = "aaede3177caf1b6705c172240e86c5b6bb228cf4a74f8a0d6987e357c0739bd8"
CP_CACHE = ROOT / "assay_lab/cellpainting/data/cache_train"  # PORTABLE (cache): npz + json stem (was cache_train.pkl)
CENTERS = {"Center 2": "mc_center2", "Center 3": "mc_center3", "Center 4": "mc_center4", "Center 5": "mc_center5"}
XS = ROOT / "overnight_assay/cross_study"
WORKBOOKS = {  # scientist -> (accession, sha256 from cross_study/prepare_study.py DIGESTS, ledger lab)
    "A": ("20358", "00a91a627e3e1774146e2c989af67e12f66e0271bba851b21b2417b0081b3769", "hms_center1_sciA"),
    "B": ("20359", "7895af5f1885fe32ab82a805991ec1c1243d2dae9833b7cbe1bd50a4b3f98d39", "hms_center1_sciB"),
    "C": ("20360", "1e578619e9c7153cb5a82530ae5b0d893c4a27cc453bb6a1b8d442051b7833be", "hms_center1_sciC"),
}
CP_GROUP_LAB = {"moa3": "jump_moa_stain3", "cmptr": "cpjump1"}
CP_RUN = {"Standard": "original", "Day0": "original", "HighExp": "repeat"}   # HighExp = a repeat imaging of the same wells


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def no_final(p):
    assert "final" not in str(p).lower(), p


def sig(x, n=4):
    """Round to n significant figures (display precision)."""
    if x is None:
        return None
    x = float(x)
    if x == 0 or x != x:
        return 0.0 if x == 0 else None
    from math import floor, log10
    return round(x, -int(floor(log10(abs(x)))) + (n - 1))


def fnum(s):
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return v if v == v and abs(v) != float("inf") else None


def ledger_units():
    return json.loads(UNITS.read_text())


def load_brca():
    no_final(BRCA)
    assert sha_file(BRCA) == BRCA_SHA, "grvalues.csv changed"
    lab = ledger_units()["brca_lines"]
    rows = list(csv.DictReader(open(BRCA)))
    out, reps, dropped = [], defaultdict(int), Counter()
    for r in rows:
        split = lab.get(r["cell_line"], "unknown")
        if split not in ("train", "ho_open", "ho_sealed"):
            dropped[split] += 1
            continue
        if r["agent"] == "DMSO":
            dropped["DMSO"] += 1
            continue
        dose = fnum(r["concentration"])
        if dose is None or dose <= 0:
            dropped["dose<=0"] += 1
            continue
        key = (r["cell_line"], r["agent"], sig(dose, 3))
        reps[key] += 1
        out.append({"src": "brca", "site": "HMS LSP", "line": r["cell_line"], "agent": r["agent"], "dose_uM": sig(dose, 3),
                    "rep": reps[key], "GR": sig(fnum(r["GRvalue"])), "count": sig(fnum(r["cell_count"])),
                    "ctrl": sig(fnum(r["cell_count__ctrl"])), "t0": sig(fnum(r["cell_count__time0"])), "split": split})
    for i, r in enumerate(out):
        r["rid"] = f"brca:{i}"
    return out, dict(sorted(dropped.items()))


def snap_dose(d, tol=0.025):
    """Align a concentration to the nominal half-log series (1 or 3.16 x 10^k uM) when within `tol` log10 units (as v2)."""
    from math import floor, log10
    k = floor(log10(d))
    for base in (1.0, 3.16, 10.0):
        nom = base * 10 ** k
        if abs(log10(d / nom)) <= tol:
            return sig(nom, 3)
    return sig(d, 3)


def load_multicenter():
    no_final(MERGED)
    assert sha_file(MERGED) == MERGED_SHA, "grvalues_merged.csv changed"
    rows = list(csv.DictReader(open(MERGED)))
    out, reps, raw_by, dropped = [], defaultdict(int), {}, Counter()
    for r in rows:
        if r["center"] not in CENTERS:
            dropped[r["center"] or "(blank)"] += 1
            continue
        dose = fnum(r["concentration"])
        if dose is None or dose <= 0:
            dropped["dose<=0"] += 1
            continue
        key = (r["center"], r["agent"], snap_dose(dose))
        reps[key] += 1
        raw_by.setdefault(key, set()).add(dose)
        out.append({"src": "mc", "site": r["center"], "lab": CENTERS[r["center"]], "line": "MCF10A", "line_raw": r["cell_line"],
                    "agent": r["agent"], "dose_uM": snap_dose(dose), "dose_raw": dose, "rep": reps[key], "GR": sig(fnum(r["GRvalue"])),
                    "count": sig(fnum(r["cell_count"])), "ctrl": sig(fnum(r["cell_count__ctrl"])), "t0": sig(fnum(r["cell_count__time0"]))})
    collide = {k: v for k, v in raw_by.items() if len(v) > 1}
    assert not collide, "two raw doses of one site/agent snap to one nominal dose"
    for i, r in enumerate(out):
        r["rid"] = f"mc:{i}"
    return out, dict(sorted(dropped.items()))


def load_cp_train():
    """Per-well activity for the CP TRAIN acquisitions (JUMP-MOA Stain3 `moa3`, U2OS, 4 wells per compound per plate; CPJUMP1 A549
    `cmptr`, 1 well per compound per plate): robust z per acquisition against its DMSO (negcon) wells (median, 1.4826 x MAD;
    non-finite -> 0; clip [-10, 10]); activity = mean |z| over the cached features (exactly the v2 recipe). `excluded` wells
    (eval-partition compounds, relabelled by make_cache.py) and positive controls are dropped. Compound IDs are masked with a V3 salt;
    the real Broad id is kept in `broad` (hidden; ledger units only)."""
    import importlib.util  # PORTABLE (cache): npz + json via cp/build_code/cache_io.py instead of pickle
    import numpy as np
    no_final(CP_CACHE)
    spec = importlib.util.spec_from_file_location("v3_cp_cache_io", V3 / "cp/build_code/cache_io.py")
    cio = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cio)
    d = cio.load(CP_CACHE)
    assert d["split"] == "train"
    out, masks = [], {}
    for key, v in sorted(d["plates"].items()):
        info = v["info"]
        if info["group"] not in CP_GROUP_LAB:
            continue
        m, X = v["meta"], v["X"].astype(np.float64)
        ctrl = (m.Metadata_control_type == "negcon").to_numpy()
        med = np.nanmedian(X[ctrl], axis=0)
        mad = np.nanmedian(np.abs(X[ctrl] - med), axis=0) * 1.4826
        Z = (X - med) / mad
        Z[~np.isfinite(Z)] = 0
        Z = np.clip(Z, -10, 10)
        act = np.abs(Z).mean(axis=1)
        for i in range(len(m)):
            pt = m.Metadata_pert_type.iloc[i]
            if pt == "excluded":
                continue
            role = "negative control" if ctrl[i] else ("treatment" if pt == "trt" else None)
            if role is None:
                continue
            bs = str(m.Metadata_broad_sample.iloc[i]) if role == "treatment" else "DMSO"
            pert = "DMSO" if role != "treatment" else "CMP-" + hashlib.sha256(("v3train|" + bs).encode()).hexdigest()[:5].upper()
            assert masks.setdefault(pert, bs) == bs, "mask collision"
            out.append({"src": "cp", "group": info["group"], "lab": CP_GROUP_LAB[info["group"]], "plate": info["barcode"],
                        "imaging": info["imaging"], "imaging_run": CP_RUN[info["imaging"]], "cond": info["cond"], "cell": info["cell"],
                        "well": str(m.Metadata_Well.iloc[i]), "pert": pert, "broad": None if role != "treatment" else bs, "role": role,
                        "activity": sig(float(act[i]))})
    for i, r in enumerate(out):
        r["rid"] = f"cp:{i}"
    return out


def brca_count_triples():
    """Endpoint/baseline/vehicle count triples (2 dp) of every BRCA CSV row, with the line they come from (prepare_study.py key)."""
    out = {}
    with BRCA.open() as f:
        for r in csv.DictReader(f):
            try:
                k = tuple(round(float(r[x]), 2) for x in ("cell_count", "cell_count__time0", "cell_count__ctrl"))
            except ValueError:
                continue
            out.setdefault(k, r["cell_line"])
    return out


def load_center1():
    """HMS LINCS MCF 10A reproducibility study, center 1 (Niepel 2019), one workbook per scientist. One record per treatment well.
    Wells whose (endpoint, baseline, vehicle) count triple also occurs in the BRCA CSV are dropped (prepare_study.py's overlap
    filter), as are wells listed twice. Printed audit: counts only."""
    from openpyxl import load_workbook
    prior = brca_count_triples()
    out, audit = [], {}
    for sci, (acc, sha, lab) in WORKBOOKS.items():
        path, = XS.glob(f"Screen{acc}_*.xlsx")
        no_final(path)
        assert sha_file(path) == sha, f"workbook {acc} changed"
        book = load_workbook(path, read_only=True, data_only=True)
        try:
            data = iter(book["Data"].values)
            header = next(data)
            rows = [dict(zip(header, v)) for v in data]
        finally:
            book.close()
        wells = Counter((r["barcode"], r["well"]) for r in rows if r.get("Small Molecule"))
        a = Counter()
        hit_lines = Counter()
        reps = defaultdict(int)
        for r in rows:
            a["rows"] += 1
            if not r.get("Small Molecule") or r.get("role", "treatment") != "treatment":
                a["not_treatment"] += 1
                continue
            if wells[(r["barcode"], r["well"])] != 1:
                a["ambiguous_well"] += 1
                continue
            vals = [fnum(r.get(k)) for k in ("GRvalue", "cell_count", "cell_count__ctrl", "cell_count__time0", "concentration")]
            if any(v is None for v in vals) or vals[4] <= 0:
                a["missing"] += 1
                continue
            k = tuple(round(float(r[x]), 2) for x in ("cell_count", "cell_count__time0", "cell_count__ctrl"))
            if k in prior:
                a["brca_overlap"] += 1
                hit_lines[prior[k]] += 1
                continue
            dose = sig(vals[4], 3)
            key = (r["barcode"], r["agent"], dose)
            reps[key] += 1
            out.append({"src": "center1", "lab": lab, "sci": sci, "line": "MCF10A", "stock": r.get("cell_line"), "plate": r["barcode"],
                        "well": r["well"], "agent": r["agent"], "dose_uM": dose, "dose_raw": vals[4], "rep": reps[key],
                        "GR": sig(vals[0]), "count": sig(vals[1]), "ctrl": sig(vals[2]), "t0": sig(vals[3])})
            a["kept"] += 1
        audit[sci] = {"accession": acc, "lab": lab, "source_sha256": sha, **dict(a), "overlap_by_brca_line": dict(hit_lines)}
    for i, r in enumerate(out):
        r["rid"] = f"c1:{i}"
    return out, audit


def write(name, recs, origin):
    DATA.mkdir(parents=True, exist_ok=True)
    p = DATA / f"canon_{name}.json"
    p.write_text(json.dumps({"origin": origin, "records": recs}, separators=(",", ":")))
    print(name, len(recs), "records ->", p, sha_file(p)[:12])


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "growth":
        recs, dropped = load_brca()
        write("brca", recs, {"file": str(BRCA), "sha256": BRCA_SHA, "kept_ledger_labels": ["train", "ho_open", "ho_sealed"],
                             "dropped_rows": dropped, "builder": "v3/v2/code/sources.py load_brca"})
        print("brca by split", dict(Counter(r["split"] for r in recs)))
        recs, dropped = load_multicenter()
        write("mc", recs, {"file": str(MERGED), "sha256": MERGED_SHA, "centers": CENTERS, "dropped_rows": dropped,
                           "builder": "v3/v2/code/sources.py load_multicenter"})
        print("mc by site", dict(Counter(r["site"] for r in recs)))
    elif what == "cp":
        recs = load_cp_train()
        write("cp_train", recs, {"file": str(CP_CACHE) + ".npz", "sha256": sha_file(str(CP_CACHE) + ".npz"), "split": "train",  # PORTABLE (cache)
                                 "groups": CP_GROUP_LAB, "imaging_run": CP_RUN, "mask": "CMP- + sha256('v3train|' + broad_sample)[:5]",
                                 "builder": "v3/v2/code/sources.py load_cp_train (v2 load_cp recipe on cache_train)",
                                 "note": "moa3 = JUMP-MOA Stain3 (U2OS, 4 wells per compound per plate); cmptr = CPJUMP1 A549 (1 well per compound per plate)"})
        print("cp by group/plate", dict(Counter((r["group"], r["plate"], r["imaging"]) for r in recs)))
    elif what == "center1":
        recs, audit = load_center1()
        write("center1", recs, {"files": {s: f"Screen{a}" for s, (a, _, _) in WORKBOOKS.items()}, "audit": audit,
                                "builder": "v3/v2/code/sources.py load_center1",
                                "source_url": "https://lincs.hms.harvard.edu/_static/db/prod-20200624/ (per cross_study/protocol.json)"})
        print(json.dumps({s: {k: v for k, v in a.items() if k != "source_sha256"} for s, a in audit.items()}))
