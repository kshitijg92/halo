"""V3 growth-family episode generator (builder W1).

Builds strict, ledger-clean episodes for the FROZEN growth env (overnight_assay/growth_stage0/growth.py, loaded
read-only by path with bytecode writing off). `public`/`hidden` follow growth_stage0/build.py render() exactly
(re-implemented here: build.py reads its pre-registration at import, so it is never imported).

Sources (labels from ledger/units.json):
  train      BRCA LSP grvalues.csv, the 38 protocol train lines (replicate rows kept, replicate = order of appearance
             within line+compound+dose) + multi-center Centers 2-5 (grvalues_merged.csv; Center 1A / blank banned).
  ho_open    GH-L: BRCA ZR751 UACC893 AU565 HCC1395 BT474 CAL51.  GH-X: HMS center-1 scientist A (Screen20358).
  ho_sealed  GH-L: BRCA BT549 PDX1206 EFM19 HCC1419 HCC1954.      GH-X: HMS center-1 scientists B, C (20359, 20360).
             Dry run prints counts only; the real write happens only under guard.sealed_access into v3/sealed/.

CLI:  python3 -I -B gen.py --split train --out growth/train.jsonl
      uv run --with openpyxl==3.1.5 python -I -B gen.py --split ho_open --out growth/ho_open.jsonl
      uv run --with openpyxl==3.1.5 python -I -B gen.py --split ho_sealed --dry-run
Every choice comes from sha256(seed, key) (no `random`), so output bytes are identical across Python versions.

Train v2 (coordinator follow-up, Dec 4 ~15:00): either/supported and both/refuted teach the conditional stop rule
(80 stop-after-first / 70 first-not-deciding / 50 complete; 50/50 first control; >= 80% OR/AND-discriminative
two-control evidence, i.e. pass+fail or pass+null for either, fail+pass or fail+null for both; quotas.json 15:14); every two-control cell opens time_zero or vehicle first 50/50; one target per BRCA condition; wording mixes
W1 frames with the JM-R pool (--jmr-pool-share, default 0.5 of train-pool draws). Held-out splits are unchanged:
ho_open.jsonl was written by gen_ho_v1.py (the v1 file, kept byte-identical so its code_sha256 still matches), and
this file regenerates it identically apart from generator.code_sha256.
"""
import sys

V3 = str(__import__("pathlib").Path(__file__).resolve().parents[1])  # PORTABLE (path)
sys.path.insert(0, V3)
import guard  # noqa: E402

guard.install()
sys.dont_write_bytecode = True

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from decimal import Decimal, InvalidOperation  # noqa: E402
from itertools import permutations  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(guard.ROOT)
V3P = Path(V3)
OA = ROOT / "overnight_assay"
G0 = OA / "growth_stage0"
HERE = Path(__file__).resolve().parent
GEN_NAME = "assay_lab/v3/growth/gen.py"
SEED_DEFAULT = 20261205


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


G = _load("growth_stage0_growth_frozen", G0 / "growth.py")  # frozen env, read-only
assert Path(G.__file__).resolve() == (G0 / "growth.py").resolve()
AX = _load("v3_axes", V3P / "contract/axes.py")
REG = _load("v3_registry", V3P / "strings/registry.py")
LED = _load("v3_ledger", V3P / "ledger/ledger.py")
VAL = _load("v3_validate", V3P / "contract/validate.py")

ENV_SHA = hashlib.sha256((G0 / "growth.py").read_bytes()).hexdigest()
ENV = "growth_stage0@" + ENV_SHA[:12]
CODE_SHA = "dbe6c1633c127fe309a14005ae1ccc3a713b8e126f186f2da29fd56f798d7b66"  # PORTABLE (sha): the pinned original's value, so generator.code_sha256 and the pinned episode files stay byte-identical; see portable/CODE_MAP.json
INTENTS = ("loss", "half", "both", "either")
VERDICTS = ("supported", "refuted", "unresolved")
assert set(INTENTS) == set(G.KEYS) and tuple(VERDICTS) == tuple(G.LABELS)
K_OLD = ("cell_count", "cell_count__time0", "cell_count__ctrl")
COND_KEYS = ("cell_line", "compound", "dose_uM", "density", "replicate")  # build.py render() condition order
REFS = "ABCDEF"

# ---------------------------------------------------------------- wording (registry frames; no slots, no braces)
FROZEN_IDS = {i: f"w0:growth:regular:{i}" for i in INTENTS}
FRAMES = {
    "loss": [
        "Fewer cells were counted at the endpoint than at time zero.",
        "The endpoint count falls below the time-zero count.",
        "endpoint < time_zero",
        "Net cell loss: the final count is lower than the count at time zero.",
        "Treatment left fewer cells than were present when dosing began.",
        "The cell count dropped between time zero and the endpoint.",
        "Endpoint count < time-zero count.",
        "The population shrank during the assay, ending strictly below its time-zero count.",
        "Compared with the time-zero count, the endpoint count is smaller.",
        "There are fewer cells at the end of treatment than at its start.",
        "The time-zero count exceeds the endpoint count.",
        "Cells were lost outright: the endpoint is under the pre-treatment count.",
    ],
    "half": [
        "The endpoint count is no more than half of the matched vehicle endpoint.",
        "2 × endpoint ≤ vehicle",
        "Relative to its vehicle control, the treated count is reduced by at least 50%.",
        "The matched vehicle endpoint is at least twice the treated endpoint count.",
        "Endpoint ≤ 0.5 × vehicle endpoint.",
        "The treated count reached half or less of the vehicle control count.",
        "The ratio of endpoint to matched vehicle endpoint is 0.5 or lower.",
        "The cell count is cut at least in half versus the matched vehicle.",
        "At the endpoint, treated cells number at most 50% of the vehicle control.",
        "endpoint / vehicle ≤ 0.5",
        "Doubling the endpoint count gives a value no greater than the vehicle endpoint.",
        "Treatment held the count to one half or less of the matched control.",
    ],
    "both": [
        "The endpoint count is below the time-zero count, and it is also at most half of the matched vehicle endpoint.",
        "endpoint < time_zero and 2 × endpoint ≤ vehicle",
        "endpoint < time_zero ∧ 2 × endpoint ≤ vehicle",
        "Both hold: there are fewer cells than at time zero, and no more than half the vehicle control count.",
        "Cells were lost relative to time zero, and the endpoint is at most 50% of the matched vehicle.",
        "The count fell under its time-zero value while also reaching half or less of the vehicle endpoint.",
        "Net loss versus time zero, together with a reduction of at least 50% versus vehicle.",
        "Each of these is true: endpoint < time_zero; 2 × endpoint ≤ vehicle.",
        "The treated count is lower than at time zero and no greater than one half of the vehicle control.",
        "Endpoint ≤ 0.5 × vehicle, and endpoint < time-zero count; both hold.",
        "The cells declined below their time-zero count, and they also ended at or below half the vehicle level.",
        "Two conditions are met at once: fewer cells than at the start of treatment, and at most half the matched control endpoint.",
    ],
    "either": [
        "At least one holds: the endpoint count is below the time-zero count, or it is at most half of the matched vehicle endpoint.",
        "endpoint < time_zero or 2 × endpoint ≤ vehicle (or both)",
        "endpoint < time_zero ∨ 2 × endpoint ≤ vehicle",
        "The endpoint count is lower than at time zero and/or no more than half the vehicle control.",
        "Either cells were lost relative to time zero, or the count is at most 50% of the matched vehicle, or both.",
        "One or both of these is true: net loss versus time zero; endpoint ≤ 0.5 × vehicle.",
        "The treated count fell below its time-zero value, reached half or less of the vehicle endpoint, or did both.",
        "At least one of endpoint < time_zero and 2 × endpoint ≤ vehicle is true.",
        "The count either fell below the time-zero count or was cut to half or less of the vehicle control; both may hold.",
        "Net loss from time zero or a reduction of at least 50% versus vehicle: either one suffices.",
        "The endpoint is smaller than the time-zero count, or no larger than half the vehicle endpoint, or both.",
        "Not both of these fail: endpoint < time_zero, 2 × endpoint ≤ vehicle.",
    ],
}
assert all(len(v) <= 12 for v in FRAMES.values())
assert not any("{" in t or "}" in t for v in FRAMES.values() for t in v)
CLAUSE_LOSS = {"lhs": "endpoint", "cmp": "<", "rhs": "time_zero"}
CLAUSE_HALF = {"lhs": "2*endpoint", "cmp": "<=", "rhs": "vehicle"}
SEMANTICS = {
    "loss": {"op": "CLAUSE", "clauses": [CLAUSE_LOSS], "row": "condition row"},
    "half": {"op": "CLAUSE", "clauses": [CLAUSE_HALF], "row": "condition row"},
    "both": {"op": "AND", "clauses": [CLAUSE_LOSS, CLAUSE_HALF], "row": "condition row"},
    "either": {"op": "OR_INCLUSIVE", "clauses": [CLAUSE_LOSS, CLAUSE_HALF], "row": "condition row"},
}
SEM_TEXT = {
    "loss": "endpoint < time_zero (strict), on the condition row",
    "half": "2*endpoint <= vehicle (inclusive), vehicle = the condition row's matched vehicle endpoint",
    "both": "(endpoint < time_zero) AND (2*endpoint <= vehicle), on the condition row",
    "either": "(endpoint < time_zero) OR (2*endpoint <= vehicle), inclusive OR, on the condition row",
}


def frame_id(intent, i):
    return f"growth:{intent}:t{i + 1:02d}"


def registry_entries():
    out = []
    for intent in INTENTS:
        for i, text in enumerate(FRAMES[intent]):
            out.append({"id": frame_id(intent, i), "text": text, "author": "agent-code:claude", "kind": "claim_frame",
                        "pool": "train", "family": "growth", "claim_type": intent, "source_file": GEN_NAME,
                        "note": "W1 train-pool frame (D2: short agent-code frame); semantics: " + SEM_TEXT[intent]})
    return out


# ---------------------------------------------------------------- deterministic hashing
def H(*parts) -> int:
    return int.from_bytes(hashlib.sha256("\x1f".join(map(str, parts)).encode()).digest(), "big")


def U(*parts) -> float:
    return H(*parts) / float(1 << 256)


def digest(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def file_sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def triple(row, fields):  # growth_stage0/build.py triple()
    try:
        vals = tuple(float(Decimal(str(row[k])).quantize(Decimal("0.01"))) for k in fields)
        return vals if all(math.isfinite(x) for x in vals) else None
    except (InvalidOperation, ValueError, TypeError, KeyError):
        return None


def valid(line, compound, dose, counts):  # growth_stage0/build.py source_row() validity
    e, b, v = counts
    return bool(line and compound and dose > 0 and 0 <= e < v and b > 0)


def truth(e, b, v):
    loss = G.decide("loss", e, {"time_zero": b}) == "supported"
    half = G.decide("half", e, {"vehicle": v}) == "supported"
    return ("T" if loss else "F") + ("T" if half else "F")


def mkrow(rid, lab, line, compound, dose, rep, counts, cluster, group, source):
    e, b, v = counts
    return {"id": rid, "lab": lab, "cell_line": line, "compound": compound, "dose_uM": dose, "density": None,
            "replicate": rep, "endpoint": e, "time_zero": b, "vehicle": v, "cluster": cluster, "group": group,
            "source": source, "truth": truth(e, b, v)}


# ---------------------------------------------------------------- sources
def load_brca():
    """-> ({split: [rows]}, all_triples, audit). Dev lines are never loaded as rows; all triples (any line) feed
    only the HMS prior-overlap exclusion filter, as cross_study/prepare_study.py did."""
    lines = json.loads((OA / "protocol.json").read_text())["lines"]
    units = LED.load()
    for ln, sp in lines.items():
        if sp == "train":
            assert units["brca_lines"].get(ln) == "train"
    by_cond = defaultdict(list)
    all_trip, skipped = set(), Counter()
    with (OA / "grvalues.csv").open() as f:
        for n, r in enumerate(csv.DictReader(f), 2):
            counts = triple(r, K_OLD)
            if counts is None:
                skipped["bad_counts"] += 1
                continue
            all_trip.add(counts)
            line = r["cell_line"]
            hist = lines.get(line)
            if hist == "train":
                split = "train"
            elif hist == "test":
                split = units["brca_lines"].get(line)
            else:
                skipped["dev_or_unknown_line"] += 1
                continue
            if split not in ("train", "ho_open", "ho_sealed"):
                skipped["banned_line"] += 1
                continue
            try:
                dose = float(r["concentration"])
            except ValueError:
                skipped["bad_dose"] += 1
                continue
            if not valid(line, r["agent"], dose, counts):
                skipped["invalid"] += 1
                continue
            by_cond[(split, line, r["agent"], dose)].append((n, counts))
    out = {"train": [], "ho_open": [], "ho_sealed": []}
    for (split, line, agent, dose), recs in by_cond.items():
        for rep, (n, counts) in enumerate(recs, 1):
            out[split].append(mkrow(f"brca/{n}", "brca_lsp", line, agent, dose, rep, counts, line,
                                    ("brca_lsp", line, agent), "brca"))
    for sp in out:
        out[sp].sort(key=lambda r: int(r["id"].split("/")[1]))
    ho = units["growth_ho_lines"]
    assert {r["cell_line"] for r in out["ho_open"]} <= set(ho["ho_open"])
    assert {r["cell_line"] for r in out["ho_sealed"]} <= set(ho["ho_sealed"])
    return out, all_trip, dict(skipped)


MC_LABS = {"Center 2": "mc_center2", "Center 3": "mc_center3", "Center 4": "mc_center4", "Center 5": "mc_center5"}


def load_mc():
    by_cond = defaultdict(list)
    all_trip, skipped = set(), Counter()
    with (OA / "source_rl/grvalues_merged.csv").open() as f:
        for n, r in enumerate(csv.DictReader(f), 2):
            counts = triple(r, K_OLD)
            if counts is not None:
                all_trip.add(counts)
            lab = MC_LABS.get(r["center"])
            if lab is None:  # Center 1A and blank-center rows are banned
                skipped["banned_center"] += 1
                continue
            if counts is None:
                skipped["bad_counts"] += 1
                continue
            try:
                dose = float(r["concentration"])
            except ValueError:
                skipped["bad_dose"] += 1
                continue
            if not valid(r["cell_line"], r["agent"], dose, counts):
                skipped["invalid"] += 1
                continue
            by_cond[(lab, r["cell_line"], r["agent"], dose)].append((n, counts))
    rows = []
    for (lab, line, agent, dose), recs in by_cond.items():
        for rep, (n, counts) in enumerate(recs, 1):
            rows.append(mkrow(f"mc/{n}", lab, line, agent, dose, rep, counts, line, (lab, line, agent), "mc"))
    rows.sort(key=lambda r: int(r["id"].split("/")[1]))
    return rows, all_trip, dict(skipped)


HMS = {"A": ("20358", "hms_center1_sciA"), "B": ("20359", "hms_center1_sciB"), "C": ("20360", "hms_center1_sciC")}
HMS_SHA = {"20358": "00a91a627e3e1774146e2c989af67e12f66e0271bba851b21b2417b0081b3769",
           "20359": "7895af5f1885fe32ab82a805991ec1c1243d2dae9833b7cbe1bd50a4b3f98d39",
           "20360": "1e578619e9c7153cb5a82530ae5b0d893c4a27cc453bb6a1b8d442051b7833be"}


def read_workbook(acc):
    try:
        from openpyxl import load_workbook
    except ImportError:
        sys.exit("held-out splits need openpyxl: uv run --with openpyxl==3.1.5 python -I -B gen.py ...")
    path, = (OA / "cross_study").glob(f"Screen{acc}_*.xlsx")
    if file_sha(path) != HMS_SHA[acc]:
        raise ValueError("HMS workbook hash changed")
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        data = iter(book["Data"].values)
        header = next(data)
        rows = [(i, dict(zip(header, v))) for i, v in enumerate(data, 2)]
    finally:
        book.close()
    return path.name, rows


def load_hms(scientists, prior, cross):
    """HMS center-1 wells (cross_study/prepare_study.py candidate rules + build.py validity), MCF10A, cluster = plate.
    prior: triples to exclude (all BRCA + merged-CSV triples); cross: triples of the other held-out split's HMS wells."""
    names, rows, audit, triples = {}, [], {}, {}
    for sci in ("A", "B", "C"):  # names (Small Molecule -> agent) are learned from A then B, as prepare_study did
        acc, lab = HMS[sci]
        if sci not in scientists and not (sci in ("A", "B") and "C" in scientists):
            continue
        fname, raw = read_workbook(acc)
        for _, r in raw:
            if r.get("agent") and r.get("Small Molecule"):
                assert names.setdefault(r["Small Molecule"], r["agent"]) == r["agent"]
        if sci not in scientists:
            continue
        well_counts = Counter((r["barcode"], r["well"]) for _, r in raw if r.get("Small Molecule"))
        by_cond, sk, valid_trip = defaultdict(list), Counter(), set()
        for i, r in raw:
            if not r.get("Small Molecule") or r.get("role", "treatment") != "treatment":
                sk["not_treatment"] += 1
                continue
            if well_counts[(r["barcode"], r["well"])] != 1:
                sk["ambiguous_plate_well"] += 1
                continue
            agent = names.get(r["Small Molecule"])
            counts = triple(r, K_OLD)
            try:
                dose = float(r["concentration"])
            except (TypeError, ValueError):
                dose = float("nan")
            if agent is None or counts is None or not math.isfinite(dose) or min(counts) < 0 \
                    or not valid("MCF10A", agent, dose, counts):
                sk["invalid"] += 1
                continue
            valid_trip.add(counts)
            if counts in prior:
                sk["prior_overlap_brca_or_merged"] += 1
                continue
            if counts in cross:
                sk["cross_split_overlap"] += 1
                continue
            by_cond[(r["barcode"], agent, dose)].append((i, r["well"], counts))
        kept = 0
        for (plate, agent, dose), recs in by_cond.items():
            for rep, (i, well, counts) in enumerate(recs, 1):
                rows.append(mkrow(f"hms{acc}/{plate}/{well}", lab, "MCF10A", agent, dose, rep, counts, plate,
                                  (lab, plate, agent), "hms"))
                kept += 1
        audit[sci] = {"workbook": fname, "data_rows": len(raw), "kept_wells": kept, "skipped": dict(sk),
                      "plates": len({p for p, _, _ in by_cond})}
        triples[sci] = valid_trip
    rows.sort(key=lambda r: r["id"])
    return rows, audit, triples


# ---------------------------------------------------------------- slot (sub-cell) table
ANY = ("TT", "TF", "FT", "FF")
# (name, weight within its intent x verdict cell, allowed truth classes, target mask, forced shapes, priority, fallback)
SUBSPECS = {
    ("loss", "supported"): [("loss_sup", 1.0, ("TT", "TF"), None, None, 1, None)],
    ("loss", "refuted"): [("loss_ref", 1.0, ("FT", "FF"), None, None, 3, None)],
    ("loss", "unresolved"): [("loss_unres", 1.0, ANY, "time_zero", None, 3, None)],
    ("half", "supported"): [("half_sup", 1.0, ("TT", "FT"), None, None, 3, None)],
    ("half", "refuted"): [("half_ref", 1.0, ("TF", "FF"), None, None, 3, None)],
    ("half", "unresolved"): [("half_unres", 1.0, ANY, "vehicle", None, 3, None)],
    ("both", "supported"): [("both_sup", 1.0, ("TT",), None, None, 0, None)],
    ("both", "refuted"): [("B1_both_lossF_vehNull", 0.3, ("FT", "FF"), "vehicle", ("complete",), 3, None),
                          ("B4_both_t0Null_halfF", 0.3, ("TF", "FF"), "time_zero", ("minimal", "complete"), 3, None),
                          ("both_ref", 0.4, ("TF", "FT", "FF"), None, None, 3, None)],
    ("both", "unresolved"): [("B3_both_t0Null_halfT", 0.575, ("TT", "FT"), "time_zero", None, 3, None),
                             ("both_unres_vehNull", 0.425, ("TT", "TF"), "vehicle", None, 2, "B3_both_t0Null_halfT")],
    ("either", "supported"): [("B2_either_lossT_vehNull", 0.3, ("TT", "TF"), "vehicle", ("complete",), 2, "either_sup"),
                              ("B5_either_bothT", 0.3, ("TT",), None, ("complete",), 2, "either_sup"),
                              ("either_sup", 0.4, ("TT", "TF", "FT"), None, None, 3, None)],
    ("either", "refuted"): [("either_ref", 1.0, ("FF",), None, None, 3, None)],
    ("either", "unresolved"): [("either_unres_t0Null", 0.575, ("TF", "FF"), "time_zero", None, 3, None),
                               ("either_unres_vehNull", 0.425, ("FT", "FF"), "vehicle", None, 3, None)],
}
SUB_BY_NAME = {s[0]: s for subs in SUBSPECS.values() for s in subs}

# ---- train table (v2, coordinator follow-up 14:45/15:00): conditional-stop supervision for either/supported and
# both/refuted, mostly discordant two-control evidence, 50/50 first control. Held-out splits keep SUBSPECS above.
T0, VEH = "time_zero", "vehicle"
TRAIN_PLAN = {}  # sub-spec name -> (plan_shape, first control, n_controls, bucket)


def _ss(name, n, classes, mask, prio=3):
    return (name, n / 200, classes, mask, None, prio, None)


def _p(name, n, classes, mask, first, policy, nctrl, bucket, prio=3):
    shape = "complete" if policy == "complete" else ("minimal" if first == T0 else "reversed")
    TRAIN_PLAN[name] = (shape, first, nctrl, bucket)
    return _ss(name, n, classes, mask, prio)


S1, S2, S3 = "S1_first_passes_stop", "S2_first_not_deciding_second_passes", "S3_complete_first_already_passes"
R1, R2, R3 = "R1_first_fails_stop", "R2_first_not_deciding_second_fails", "R3_complete_first_already_fails"
TRAIN_SUBSPECS = {
    ("loss", "supported"): [_ss("loss_sup", 193, ("TT", "TF"), None, 1), _ss("loss_sup_vNullUnopened", 7, ("TT", "TF"), VEH, 1)],
    ("loss", "refuted"): [_ss("loss_ref", 193, ("FT", "FF"), None), _ss("loss_ref_vNullUnopened", 7, ("FT", "FF"), VEH)],
    ("loss", "unresolved"): [_ss("loss_unres", 200, ANY, T0)],
    ("half", "supported"): [_ss("half_sup", 193, ("TT", "FT"), None), _ss("half_sup_tNullUnopened", 7, ("TT", "FT"), T0)],
    ("half", "refuted"): [_ss("half_ref", 193, ("TF", "FF"), None), _ss("half_ref_tNullUnopened", 7, ("TF", "FF"), T0)],
    ("half", "unresolved"): [_ss("half_unres", 200, ANY, VEH)],
    ("both", "supported"): [_ss("both_sup", 200, ("TT",), None, 0)],
    ("both", "refuted"): [
        _p("b_r1_t_vpass", 13, ("FT",), None, T0, "stop", 1, R1, 2),
        _p("b_r1_t_vnull", 7, ("FT", "FF"), VEH, T0, "stop", 1, R1),
        _p("b_r1_t_vfail", 20, ("FF",), None, T0, "stop", 1, R1),
        _p("b_r1_v_tpass", 13, ("TF",), None, VEH, "stop", 1, R1, 2),
        _p("b_r1_v_tnull", 7, ("TF", "FF"), T0, VEH, "stop", 1, R1),
        _p("b_r1_v_tfail", 20, ("FF",), None, VEH, "stop", 1, R1),
        _p("b_r2_t_pass", 19, ("TF",), None, T0, "stop", 2, R2, 2),
        _p("b_r2_t_null", 16, ("TF", "FF"), T0, T0, "stop", 2, R2),
        _p("b_r2_v_pass", 19, ("FT",), None, VEH, "stop", 2, R2, 2),
        _p("b_r2_v_null", 16, ("FT", "FF"), VEH, VEH, "stop", 2, R2),
        _p("b_r3_t_vpass", 10, ("FT",), None, T0, "complete", 2, R3, 2),
        _p("b_r3_t_vnull", 10, ("FT", "FF"), VEH, T0, "complete", 2, R3),
        _p("b_r3_t_vfail", 5, ("FF",), None, T0, "complete", 2, R3),
        _p("b_r3_v_tpass", 10, ("TF",), None, VEH, "complete", 2, R3, 2),
        _p("b_r3_v_tnull", 10, ("TF", "FF"), T0, VEH, "complete", 2, R3),
        _p("b_r3_v_tfail", 5, ("FF",), None, VEH, "complete", 2, R3)],
    ("both", "unresolved"): [_ss("B3_both_t0Null_halfT", 100, ("TT", "FT"), T0),
                             _ss("both_unres_vehNull", 100, ("TT", "TF"), VEH, 2)],
    ("either", "supported"): [
        _p("e_s1_t_vfail", 13, ("TF",), None, T0, "stop", 1, S1, 2),
        _p("e_s1_t_vnull", 7, ("TT", "TF"), VEH, T0, "stop", 1, S1),
        _p("e_s1_t_vpass", 20, ("TT",), None, T0, "stop", 1, S1),
        _p("e_s1_v_tfail", 13, ("FT",), None, VEH, "stop", 1, S1, 2),
        _p("e_s1_v_tnull", 7, ("TT", "FT"), T0, VEH, "stop", 1, S1),
        _p("e_s1_v_tpass", 20, ("TT",), None, VEH, "stop", 1, S1),
        _p("e_s2_t_fail", 19, ("FT",), None, T0, "stop", 2, S2, 2),
        _p("e_s2_t_null", 16, ("TT", "FT"), T0, T0, "stop", 2, S2),
        _p("e_s2_v_fail", 19, ("TF",), None, VEH, "stop", 2, S2, 2),
        _p("e_s2_v_null", 16, ("TT", "TF"), VEH, VEH, "stop", 2, S2),
        _p("e_s3_t_vfail", 10, ("TF",), None, T0, "complete", 2, S3, 2),
        _p("e_s3_t_vnull", 10, ("TT", "TF"), VEH, T0, "complete", 2, S3),
        _p("e_s3_t_vpass", 5, ("TT",), None, T0, "complete", 2, S3),
        _p("e_s3_v_tfail", 10, ("FT",), None, VEH, "complete", 2, S3, 2),
        _p("e_s3_v_tnull", 10, ("TT", "FT"), T0, VEH, "complete", 2, S3),
        _p("e_s3_v_tpass", 5, ("TT",), None, VEH, "complete", 2, S3)],
    ("either", "refuted"): [_ss("either_ref", 200, ("FF",), None)],
    ("either", "unresolved"): [_ss("either_unres_t0Null", 100, ("TF", "FF"), T0),
                               _ss("either_unres_vehNull", 100, ("FT", "FF"), VEH)],
}
for _subs in TRAIN_SUBSPECS.values():
    for _s in _subs:
        SUB_BY_NAME.setdefault(_s[0], _s)
assert all(sum(round(x[1] * 200) for x in v) == 200 for v in TRAIN_SUBSPECS.values())
JMR_PREFIX = "jmr_pool:"
N_ROWS_P = ((2, 0.34), (3, 0.17), (4, 0.17), (5, 0.16), (6, 0.16))
SHAPE_P = (("minimal", 0.40), ("complete", 0.30), ("reversed", 0.30))
KEEP7_SHARE = 0.65
FROZEN_SHARE = 0.15
DIST_MASK = (("time_zero", 0.20), ("vehicle", 0.20))  # distractor rows: independent of the target mask
MC_PER_CELL = 22  # 12 x 22 = 264 <= 300; MC has 44 loss-true rows = 22 loss/supported + 22 both/supported


def apportion(total, weights):
    """Largest-remainder integer split of total by weights (deterministic, ties by position)."""
    raw = [total * w / sum(weights) for w in weights]
    base = [int(math.floor(x)) for x in raw]
    order = sorted(range(len(raw)), key=lambda i: (-(raw[i] - base[i]), i))
    for i in order[:total - sum(base)]:
        base[i] += 1
    return base


def stratified(slots, seed, tag, values_p):
    """Assign values with exact shares over slots (sorted by hash)."""
    order = sorted(slots, key=lambda s: H(seed, tag, s["key"]))
    counts = apportion(len(order), [p for _, p in values_p])
    out, i = {}, 0
    for (val, _), c in zip(values_p, counts):
        for s in order[i:i + c]:
            out[s["key"]] = val
        i += c
    return out


def make_slots(seed, split, set_name, per_cell_counts, mc_per_cell=0, train_v2=None):
    """train_v2: None for held-out (v1 table, unchanged); for train a dict {jmr_share, jmr_ids}."""
    table = TRAIN_SUBSPECS if train_v2 is not None else SUBSPECS
    slots = []
    for intent in INTENTS:
        for verdict in VERDICTS:
            c = per_cell_counts[(intent, verdict)]
            subs = table[(intent, verdict)]
            for sub, k in zip(subs, apportion(c, [s[1] for s in subs])):
                for j in range(k):
                    slots.append({"key": f"{split}/{set_name}/{intent}/{verdict}/{sub[0]}/{j}", "intent": intent,
                                  "verdict": verdict, "sub": sub[0], "set": set_name, "pool": None})
    by_cell = defaultdict(list)
    for s in slots:
        by_cell[(s["intent"], s["verdict"])].append(s)
    for cell, ss in by_cell.items():
        nr = stratified(ss, seed, "n_rows", N_ROWS_P)
        k7 = stratified(ss, seed, "keep7", ((True, KEEP7_SHARE), (False, 1 - KEEP7_SHARE)))
        fz = stratified(ss, seed, "frozen", ((True, FROZEN_SHARE), (False, 1 - FROZEN_SHARE)))
        for s in ss:
            s["n_rows"], s["keep7"], s["frozen_wording"] = nr[s["key"]], k7[s["key"]], fz[s["key"]]
        # train frames round-robin within the cell, so no frame predicts a verdict
        nf = [s for s in sorted(ss, key=lambda s: H(seed, "frame", s["key"])) if not s["frozen_wording"]]
        off = H(seed, "frame_offset", *cell) % len(FRAMES[cell[0]])
        for i, s in enumerate(nf):
            s["frame"] = (off + i) % len(FRAMES[cell[0]])
        if mc_per_cell:
            ok = [s for s in ss if mc_allowed(SUB_BY_NAME[s["sub"]])]
            for s in sorted(ok, key=lambda s: H(seed, "mc", s["key"]))[:mc_per_cell]:
                s["pool"] = "mc"
        if train_v2 is not None:
            _train_v2_cell(ss, cell, seed, train_v2)
    if train_v2 is not None:
        for intent in ("loss", "half"):  # one relevant control: shape labels are nominal (identical trajectories)
            ss = [s for s in slots if s["intent"] == intent]
            for k2, v in stratified(ss, seed, "shape", SHAPE_P).items():
                nxt = next(s for s in ss if s["key"] == k2)
                nxt["shape"], nxt["first"] = v, G.KEYS[intent][0]
        assert all("shape" in s and "first" in s for s in slots)
        return slots
    # plan shapes: exact 40/30/30 within each intent; class-B states 1, 2, 5 forced complete; state 4 never reversed
    for intent in INTENTS:
        ss = [s for s in slots if s["intent"] == intent]
        want = dict(zip([v for v, _ in SHAPE_P], apportion(len(ss), [p for _, p in SHAPE_P])))
        forced = [s for s in ss if SUB_BY_NAME[s["sub"]][4]]
        for s in sorted(forced, key=lambda s: (len(SUB_BY_NAME[s["sub"]][4]), H(seed, "shape", s["key"]))):
            allowed = SUB_BY_NAME[s["sub"]][4]
            if len(allowed) == 1:
                s["shape"] = allowed[0]
        two = sorted([s for s in forced if len(SUB_BY_NAME[s["sub"]][4]) == 2], key=lambda s: H(seed, "shape", s["key"]))
        for i, s in enumerate(two):
            s["shape"] = SUB_BY_NAME[s["sub"]][4][i % 2]
        left = dict(want)
        for s in forced:
            left[s["shape"]] -= 1
        assert min(left.values()) >= 0, "forced plan shapes exceed the shape quota"
        rest = sorted([s for s in ss if not SUB_BY_NAME[s["sub"]][4]], key=lambda s: H(seed, "shape", s["key"]))
        i = 0
        for shape, _ in SHAPE_P:
            for s in rest[i:i + left[shape]]:
                s["shape"] = shape
            i += left[shape]
        assert all("shape" in s for s in ss)
    return slots


def _spread(items, share):
    """Mark floor(share * n) items, spread evenly along the given order."""
    return {x["key"]: math.floor((i + 1) * share + 1e-9) > math.floor(i * share + 1e-9) for i, x in enumerate(items)}


def _train_v2_cell(ss, cell, seed, cfg):
    """Train v2, one intent x verdict cell: plan (first control, stop bucket), then wording source (frozen / W1 /
    JM-R) and frame, both spread evenly over plan groups so no claim wording predicts the plan."""
    intent = cell[0]
    if intent in ("both", "either"):
        for s in ss:
            if s["sub"] in TRAIN_PLAN:
                s["shape"], s["first"] = TRAIN_PLAN[s["sub"]][:2]
        free = [s for s in ss if s["sub"] not in TRAIN_PLAN]  # cells where both controls are always needed
        for k2, v in stratified(free, seed, "first", ((T0, 0.5), (VEH, 0.5))).items():
            s = next(x for x in free if x["key"] == k2)
            s["first"], s["shape"] = v, ("minimal" if v == T0 else "reversed")

    def group(s):
        return (s.get("first", ""), TRAIN_PLAN[s["sub"]][3] if s["sub"] in TRAIN_PLAN else "", H(seed, "wgroup", s["key"]))
    order = sorted(ss, key=group)
    fz = _spread(order, FROZEN_SHARE)
    nf = [s for s in order if not fz[s["key"]]]
    jm = _spread(nf, cfg["jmr_share"])
    for s in ss:
        s["frozen_wording"] = fz[s["key"]]
        s["wsrc"] = "frozen" if fz[s["key"]] else ("jmr" if jm[s["key"]] else "w1")
        if fz[s["key"]]:
            s["frame_id"] = FROZEN_IDS[intent]
    for name, ids in (("w1", [frame_id(intent, i) for i in range(len(FRAMES[intent]))]),
                      ("jmr", cfg["jmr_ids"][intent])):
        mine = [s for s in order if s["wsrc"] == name]
        off = H(seed, "frame2_offset", name, *cell) % max(1, len(ids))
        for i, s in enumerate(mine):
            s["frame_id"] = ids[(off + i) % len(ids)]


def mc_allowed(sub):
    """Classes an MC slot may draw: loss-true rows (44 in MC) only for loss/supported and both/supported."""
    allowed = sub[2]
    if sub[0] in ("loss_sup", "both_sup"):
        return allowed
    return tuple(c for c in allowed if c[0] == "F")


# ---------------------------------------------------------------- allocation (fill in hash order)
class Balance:
    """Shared verdict counts per dose value and per compound within one set. Row choice prefers rows whose dose and
    compound and line currently lack the slot's verdict, so no such public field predicts the label (rigor-kit hidden-field)."""
    KEYS = ("dose_uM", "compound", "cell_line")

    def __init__(self):
        self.n = {k: defaultdict(Counter) for k in self.KEYS}

    def score(self, r, verdict):
        out = 0.0
        for k in self.KEYS:
            c = self.n[k][r[k]]
            out += c[verdict] - sum(c.values()) / len(VERDICTS)
        return out

    def add(self, r, verdict):
        for k in self.KEYS:
            self.n[k][r[k]][verdict] += 1


WINDOW = 48  # rows considered per slot, from the front of the hash order


class NBalance:
    """Train v2: per (intent x verdict cell, dose / compound / line / lab) counts of n_controls (1 or 2) and of the
    first control, so no public field predicts whether the oracle stops after one control or which it opens first."""
    KEYS = ("dose_uM", "compound", "cell_line", "lab")

    def __init__(self):
        self.n = defaultdict(Counter)

    @staticmethod
    def _parts(label):  # label = (intent, verdict, n_controls, first control): two binary labels per cell
        cell = label[:2]
        return ((cell, "n", label[2]), (cell, "first", label[3]))

    def score(self, r, label):
        out = 0.0
        for cell, tag, val in self._parts(label):
            for k in self.KEYS:
                c = self.n[(cell, tag, k, r[k])]
                out += c[val] - sum(c.values()) / 2
        return out

    def add(self, r, label):
        for cell, tag, val in self._parts(label):
            for k in self.KEYS:
                self.n[(cell, tag, k, r[k])][val] += 1


def cond_key(r):
    return (r["lab"], r["cell_line"], r["compound"], r["dose_uM"])


class Pool:
    def __init__(self, rows, groups, seed, split, tag, bal=None, cond_cap=None, nbal=None):
        self.seed, self.split, self.tag, self.bal = seed, split, tag, bal
        self.cond_cap, self.nbal, self.cond_n = cond_cap, nbal, Counter()
        self.by_class = defaultdict(list)
        for r in rows:
            if len(groups[r["group"]]) >= 2:  # needs at least one same line+compound(+lab/plate) distractor
                self.by_class[r["truth"]].append(r)
        for c in self.by_class:
            self.by_class[c].sort(key=lambda r: H(seed, "order", split, tag, r["id"]))
        self.ptr, self.nused, self.used = Counter(), Counter(), set()

    def _blocked(self, r):
        return self.cond_cap is not None and self.cond_n[cond_key(r)] >= self.cond_cap

    def available(self, classes):
        if self.cond_cap is None:
            return sum(len(self.by_class[c]) - self.nused[c] for c in classes)
        return sum(1 for c in classes for r in self.by_class[c] if r["id"] not in self.used and not self._blocked(r))

    def take(self, classes, verdict=None, nlabel=None):
        cands = []
        for c in classes:
            lst = self.by_class[c]
            while self.ptr[c] < len(lst) and lst[self.ptr[c]]["id"] in self.used:
                self.ptr[c] += 1
            i, got = self.ptr[c], 0
            while i < len(lst) and got < WINDOW:
                if lst[i]["id"] not in self.used and not self._blocked(lst[i]):
                    cands.append((H(self.seed, "order", self.split, self.tag, lst[i]["id"]), c, lst[i]))
                    got += 1
                i += 1
        if not cands:
            return None
        cands = sorted(cands, key=lambda x: x[0])[:WINDOW]
        if self.bal is not None and verdict is not None:
            def sc(x):
                v = self.bal.score(x[2], verdict)
                if self.nbal is not None and nlabel is not None:
                    v += self.nbal.score(x[2], nlabel)
                return (v, x[0])
            _, c, r = min(cands, key=sc)
            self.bal.add(r, verdict)
            if self.nbal is not None and nlabel is not None:
                self.nbal.add(r, nlabel)
        else:
            _, c, r = cands[0]
        self.used.add(r["id"])
        self.nused[c] += 1
        self.cond_n[cond_key(r)] += 1
        return r


class BalancedPool:
    """MC pool: one hash-ordered Pool per center; each slot goes to the center whose verdict mix lacks that verdict
    most, so no center's line name becomes a verdict cue (center 5 holds 30 of MC's 44 loss-true rows)."""

    def __init__(self, rows, groups, seed, split, tag, bal=None, cond_cap=None, nbal=None):
        labs = sorted({r["lab"] for r in rows})
        self.pools = {lab: Pool([r for r in rows if r["lab"] == lab], groups, seed, split, f"{tag}/{lab}", bal,
                                cond_cap, nbal) for lab in labs}
        self.n = {lab: Counter() for lab in labs}
        self.seed, self.split, self.tag = seed, split, tag

    def available(self, classes):
        return sum(p.available(classes) for p in self.pools.values())

    def take(self, classes, verdict=None, nlabel=None):
        cands = [lab for lab, p in self.pools.items() if p.available(classes)]
        if not cands:
            return None
        lab = min(cands, key=lambda c: (self.n[c][verdict] - max(self.n[c][v] for v in VERDICTS),
                                         sum(self.n[c].values()), H(self.seed, "center", self.tag, c, verdict)))
        r = self.pools[lab].take(classes, verdict, nlabel)
        self.n[lab][verdict] += 1
        return r


def allocate(slots, pools, seed, split):
    """pools: {pool_name: Pool}. Slot['pool'] names its pool (None -> 'main'); MC slots fall back to main."""
    shortfall = Counter()
    fallbacks = Counter()

    def classes_for(slot, sub):
        return mc_allowed(sub) if slot["pool"] == "mc" else sub[2]

    def order_key(s):
        sub = SUB_BY_NAME[s["sub"]]
        pool = pools[s["pool"] or "main"]
        return (0 if s["pool"] == "mc" else 1, sub[5], pool.available(classes_for(s, sub)), H(seed, "fill", s["key"]))

    for s in sorted(slots, key=order_key):
        sub = SUB_BY_NAME[s["sub"]]
        tried = [(s["pool"] or "main", sub)]
        if s["pool"] == "mc":
            tried.append(("main", sub))
        if sub[6]:
            tried.append(("main", SUB_BY_NAME[sub[6]]))
        for pname, sb in tried:
            cls = mc_allowed(sb) if pname == "mc" else sb[2]
            nl = (s["intent"], s["verdict"], TRAIN_PLAN[sb[0]][2], TRAIN_PLAN[sb[0]][1]) if sb[0] in TRAIN_PLAN else None
            r = pools[pname].take(cls, s["verdict"], nl)
            if r is not None:
                if sb[0] != s["sub"]:
                    fallbacks[f"{s['sub']}->{sb[0]}"] += 1
                    s["sub"] = sb[0]
                if pname != (s["pool"] or "main"):
                    fallbacks[f"{s['pool']}->{pname}"] += 1
                s["row"], s["pool_used"] = r, pname
                break
        else:
            shortfall[(s["intent"], s["verdict"], s["sub"])] += 1
            s["row"] = None
    return shortfall, fallbacks


# ---------------------------------------------------------------- episode construction
ALL_ORDERS = sorted(permutations(AX.GROWTH_COLS))
ORDERS = {"train": [o for o in ALL_ORDERS if AX.growth_order_class(o) == "train"],
          "heldout": [o for o in ALL_ORDERS if AX.growth_order_class(o) == "heldout"]}


def mask_fields(row, mask):
    f = {"time_zero": row["time_zero"], "vehicle": row["vehicle"]}
    if mask:
        f[mask] = None
    return f


def locate(public):  # growth_stage0/baselines.py locate(), re-implemented (baselines reads train/dev files)
    target = public["description"]["condition"]
    rows = G.records(public)
    hit = [r for r in rows if all(k in r and r[k] == v for k, v in target.items())]
    return hit


def plan(intent, endpoint, controls_t, tref, shape, first=None):
    keys = list(G.KEYS[intent])
    if first is None:  # held-out (v1): order follows the shape
        first = "vehicle" if shape == "reversed" else "time_zero"
    if len(keys) == 2 and first == "vehicle":
        keys = keys[::-1]
    opened, traj = {}, []
    for key in keys:
        if shape != "complete" and G.decide(intent, endpoint, opened) is not None:
            break
        traj.append({"action": "control", "name": key, "args": {"ref": tref}})
        opened[key] = controls_t[key]
    verdict = G.decide(intent, endpoint, opened)
    ev = [{"ref": tref, "field": "endpoint", "value": endpoint}] + \
         [{"ref": tref, "field": k, "value": v} for k, v in opened.items()]
    traj.append({"action": "verdict", "verdict": verdict, "evidence": ev})
    return traj, verdict, opened


def class_b(intent, tr, mask, shape):
    loss, half = tr[0] == "T", tr[1] == "T"
    if intent == "both" and not loss and mask == "vehicle" and shape == "complete":
        return "1_both_lossF_vehNull_complete"
    if intent == "either" and loss and mask == "vehicle" and shape == "complete":
        return "2_either_lossT_vehNull_complete"
    if intent == "both" and mask == "time_zero" and half:
        return "3_both_t0Null_halfT"
    if intent == "both" and mask == "time_zero" and not half:
        return "4_both_t0Null_halfF"
    if intent == "either" and loss and half and mask is None and shape == "complete":
        return "5_either_bothT_complete"
    return None


def class_b_seen(intent, tr, mask, opened):
    """Train v2 class-B states, defined by what the oracle trajectory actually opens (null seen and cited)."""
    loss, half = tr[0] == "T", tr[1] == "T"
    both_open = len(opened) == 2
    if intent == "both" and not loss and mask == "vehicle" and both_open:
        return "1_both_lossF_vehNull_seen"
    if intent == "either" and loss and mask == "vehicle" and both_open:
        return "2_either_lossT_vehNull_seen"
    if intent == "both" and mask == "time_zero" and half:
        return "3_both_t0Null_halfT"
    if intent == "both" and mask == "time_zero" and not half and both_open:
        return "4_both_t0Null_halfF_seen"
    if intent == "either" and loss and half and mask is None and both_open:
        return "5_either_bothT_complete"
    return None


def clause_state(endpoint, key, value):
    if value is None:
        return "null"
    probe = "loss" if key == "time_zero" else "half"
    return "pass" if G.decide(probe, endpoint, {key: value}) == "supported" else "fail"


def build_episode(slot, groups, seed, split, frozen_text, reg_text=None):
    t, intent = slot["row"], slot["intent"]
    key = slot["key"]
    mask = SUB_BY_NAME[slot["sub"]][3]
    facts = mask_fields(t, mask)
    label = G.decide(intent, t["endpoint"], facts)
    assert label == slot["verdict"], "sub-spec produced the wrong label"
    # distractors: same lab + line + compound (+ plate for HMS), other doses and/or other replicates
    others = [r for r in groups[t["group"]] if r["id"] != t["id"]]
    k = min(slot["n_rows"] - 1, len(others))
    chosen = []
    same_dose = [r for r in others if r["dose_uM"] == t["dose_uM"]]
    if same_dose and U(seed, "sibling", key) < 1 / 3:
        chosen.append(min(same_dose, key=lambda r: H(seed, "dist", key, r["id"])))
    picked = {r["id"] for r in chosen}
    rest = sorted((r for r in others if r["id"] not in picked), key=lambda r: H(seed, "dist", key, r["id"]))
    chosen += rest[:k - len(chosen)]
    panel = sorted([t] + chosen, key=lambda r: H(seed, "pos", key, r["id"]))
    rows = [dict(r, ref=REFS[i]) for i, r in enumerate(panel)]
    tref = next(r["ref"] for r in rows if r["id"] == t["id"])
    order_class = "train" if split == "train" else "heldout"
    full = ORDERS[order_class][H(seed, "cols", key) % len(ORDERS[order_class])]
    assert AX.growth_order_class(full) == order_class
    all_null = [c for c in AX.GROWTH_COLS if all(r[c] is None for r in rows)]
    shown = list(full) if slot["keep7"] else [c for c in full if c not in all_null]
    condition = {k2: t[k2] for k2 in COND_KEYS if t[k2] is not None}
    case_id = digest(f"v3/growth/episode/{split}/{t['id']}")[:20]
    if "wsrc" in slot:  # train v2: frozen / W1 frame / JM-R pool frame, all registry ids
        sid = slot["frame_id"]
        claim, pool_w = reg_text[sid], ("frozen" if slot["wsrc"] == "frozen" else "train")
    elif split == "train" and not slot["frozen_wording"]:
        sid, claim, pool_w = frame_id(intent, slot["frame"]), FRAMES[intent][slot["frame"]], "train"
    else:
        sid, claim, pool_w = FROZEN_IDS[intent], frozen_text[intent], "frozen"
    public = {"case_id": case_id, "family": "growth", "claim": claim,
              "description": {"condition": condition, "measurement_rule": G.RULE_TEXT,
                              "table": [shown] + [[r[c] for c in shown] for r in rows]},
              "menu": G.MENU, "budget": 2}
    controls = {}
    dist_nulls = 0
    for r in rows:
        if r["id"] == t["id"]:
            controls[r["ref"]] = mask_fields(r, mask)
        else:
            u = U(seed, "dmask", key, r["id"])
            m = "time_zero" if u < DIST_MASK[0][1] else "vehicle" if u < DIST_MASK[0][1] + DIST_MASK[1][1] else None
            dist_nulls += m is not None
            controls[r["ref"]] = mask_fields(r, m)
    keys = G.KEYS[intent]
    single = [k2 for k2 in keys if G.decide(intent, t["endpoint"], {k2: facts[k2]}) == label]
    proofs = [["endpoint", k2] for k2 in single] or [["endpoint", *keys]]
    pair_key = f"growth/{split}/{case_id}"
    hidden = {"case_id": case_id, "rule": intent, "verdict": label, "decisive": proofs, "target": tref,
              "controls": controls, "source_refs": {r["ref"]: r["id"] for r in rows}, "cluster": t["cluster"],
              "split": split, "pair_id": None if split == "train" else pair_key}
    traj, verdict, opened = plan(intent, t["endpoint"], controls[tref], tref, slot["shape"], slot.get("first"))
    assert verdict == label, "plan verdict differs from label"
    ep_obj = G.Episode(public, hidden)
    for a in traj:
        ep_obj.step(a)
    score = ep_obj.score()
    doses = sorted({r["dose_uM"] for r in rows})
    units = [{"type": "lab", "value": t["lab"]}, {"type": "cell_line", "value": t["cell_line"], "lab": t["lab"]},
             {"type": "compound", "value": t["compound"]}] + [{"type": "dose", "value": d} for d in doses]
    eid = AX.episode_id("growth", "gen", seed, f"{split}/{t['id']}")
    kind = "same_dose_replicate" if any(r["dose_uM"] == t["dose_uM"] for r in chosen) else "other_doses_only"
    axes = {"claim_type": intent, "operator": None, "verdict": label,
            "schema_id": "growth_stage0_7col" if len(shown) == 7 else "growth_stage0_6col_no_density",
            "column_order": list(full), "column_order_class": order_class, "n_rows": len(rows),
            "plan_shape": slot["shape"], "n_actions": len(traj), "nulls": sum(v is None for v in controls[tref].values()),
            "wording_pool": pool_w,
            # extras (not consumed by the env)
            "columns_shown": shown, "target_mask": mask, "truth": t["truth"], "subspec": slot["sub"],
            "class_b_state": class_b(intent, t["truth"], mask, slot["shape"]), "source": t["source"], "lab": t["lab"],
            "heldout_set": None if split == "train" else slot["set"], "distractor_kind": kind,
            "distractor_nulls": dist_nulls, "frame_id": sid,
            "action_seq": ">".join(a["name"] if a["action"] == "control" else "verdict" for a in traj)}
    if "wsrc" in slot:
        obs = {k2: clause_state(t["endpoint"], k2, controls[tref][k2]) for k2 in ("time_zero", "vehicle")}
        seen = [obs[k2] for k2 in opened]
        ev_kind = "single" if len(seen) == 1 else "with_null" if "null" in seen else \
            "discordant" if sorted(seen) == ["fail", "pass"] else "concordant"
        bucket = TRAIN_PLAN[slot["sub"]][3] if slot["sub"] in TRAIN_PLAN else \
            ("one_relevant_control" if intent in ("loss", "half") else "both_controls_needed")
        axes.update({"class_b_state": class_b_seen(intent, t["truth"], mask, opened),
                     "first_control": next(iter(opened)), "n_controls": len(opened), "stop_bucket": bucket,
                     "observed_pattern": f"t0:{obs['time_zero']},veh:{obs['vehicle']}",
                     "two_control_evidence": ev_kind, "wording_source": slot["wsrc"],
                     # OR/AND-discriminative: the OR and AND readings of the cited facts give different verdicts
                     "or_and_discriminative": G.decide("either", t["endpoint"], opened) != G.decide("both", t["endpoint"], opened)})
        assert axes["first_control"] == slot["first"] and axes["plan_shape"] == slot["shape"]
        if slot["sub"] in TRAIN_PLAN:
            assert len(opened) == TRAIN_PLAN[slot["sub"]][2], "bucket plan opened the wrong number of controls"
    return {"episode_id": eid, "family": "growth", "env": ENV, "split": split, "units": units, "public": public,
            "hidden": hidden, "claim_spec": {"claim_type": intent, "semantics": SEMANTICS[intent], "slots": {}},
            "claim_render": {"string_id": sid, "slots": {}}, "axes": axes, "trajectory": traj,
            "oracle": {"strict": bool(score["strict"]), "verdict_accuracy": bool(score["verdict_accuracy"]),
                       "cost": score["cost"], "actions": score["actions"], "invalid_actions": score["invalid_actions"]},
            "generator": {"name": GEN_NAME, "seed": seed, "code_sha256": CODE_SHA}, "render": "placeholder",
            "pair_key": eid if split == "train" else pair_key}


# ---------------------------------------------------------------- checks on the JSON round trip
def check(eps, registry, split):
    stats = Counter()
    toks = []
    ids, cases = set(), set()
    for ep in eps:
        errs = VAL.validate_episode(ep)
        stats["validator_invalid"] += bool(errs)
        stats["ledger_violations"] += len(LED.check_episode(ep))
        pub, hid = ep["public"], ep["hidden"]
        E = G.Episode(pub, hid)
        history, opened = [], {}
        for a in ep["trajectory"]:
            msgs = G.prompt(pub, history)
            toks.append((sum(len(m["content"]) for m in msgs) + len(G.compact(a))) / 3.5)
            obs = E.step(a)
            if isinstance(obs, dict):
                opened[obs["field"]] = obs["value"]
            if E.done:
                break
            history.append({"action": a, "observation": obs})
        sc = E.score()
        stats["strict"] += bool(sc["strict"] and E.done)
        stats["invalid_actions"] += sc["invalid_actions"]
        hit = locate(pub)
        stats["condition_ok"] += len(hit) == 1 and hit[0]["ref"] == hid["target"] and \
            all(k in pub["description"]["table"][0] for k in pub["description"]["condition"])
        cited = {c["field"]: c["value"] for c in ep["trajectory"][-1]["evidence"]}
        stats["cites_all_opened"] += set(cited) == {"endpoint", *opened}
        stats["cited_decide_ok"] += G.decide(hid["rule"], cited["endpoint"], cited) == hid["verdict"]
        cr = ep["claim_render"]
        stats["claim_render_ok"] += cr["string_id"] in registry and \
            REG.render(registry[cr["string_id"]], cr["slots"]) == pub["claim"]
        stats["order_class_ok"] += AX.growth_order_class(ep["axes"]["column_order"]) == ep["axes"]["column_order_class"] \
            and ep["axes"]["column_order_class"] == ("train" if split == "train" else "heldout")
        stats["dup_episode_id"] += ep["episode_id"] in ids
        stats["dup_case_id"] += pub["case_id"] in cases
        ids.add(ep["episode_id"])
        cases.add(pub["case_id"])
    stats["episodes"] = len(eps)
    return stats, toks


def hist(vals, edges):
    out = Counter()
    for v in vals:
        for lo, hi in zip(edges, edges[1:]):
            if lo <= v < hi:
                out[f"{lo}-{hi}"] += 1
                break
    return dict(out)


def summarize(eps, toks, stats, extra):
    A = [e["axes"] for e in eps]
    n = len(eps)
    iv = Counter((a["claim_type"], a["verdict"]) for a in A)
    vm = Counter(a["verdict"] for a in A)
    orders = Counter(tuple(a["column_order"]) for a in A)
    rep = {
        "episodes": n,
        "verdict_mix": {v: vm[v] for v in VERDICTS},
        "verdict_share": {v: round(vm[v] / n, 4) for v in VERDICTS},
        "intent_x_verdict": {i: {v: iv[(i, v)] for v in VERDICTS} for i in INTENTS},
        "plan_shape": dict(Counter(a["plan_shape"] for a in A)),
        "plan_shape_by_intent": {i: dict(Counter(a["plan_shape"] for a in A if a["claim_type"] == i)) for i in INTENTS},
        "action_sequences": dict(sorted(Counter(f"{a['claim_type']}:{a['action_seq']}" for a in A).items())),
        "n_actions": dict(sorted(Counter(a["n_actions"] for a in A).items())),
        "n_rows": dict(sorted(Counter(a["n_rows"] for a in A).items())),
        "two_row_share": round(sum(a["n_rows"] == 2 for a in A) / n, 4),
        "target_mask": dict(Counter(str(a["target_mask"]) for a in A)),
        "target_mask_share": {m: round(sum(a["target_mask"] == m for a in A) / n, 4) for m in ("time_zero", "vehicle")},
        "distractor_nulls": dict(sorted(Counter(a["distractor_nulls"] for a in A).items())),
        "distractor_kind": dict(Counter(a["distractor_kind"] for a in A)),
        "class_b_states": dict(sorted(Counter(a["class_b_state"] for a in A if a["class_b_state"]).items())),
        "subspec": dict(sorted(Counter(a["subspec"] for a in A).items())),
        "truth_class": dict(sorted(Counter(a["truth"] for a in A).items())),
        "column_orders_distinct": len(orders),
        "column_order_class": dict(Counter(a["column_order_class"] for a in A)),
        "full_7_columns_share": round(sum(len(a["columns_shown"]) == 7 for a in A) / n, 4),
        "wording_pool": dict(Counter(a["wording_pool"] for a in A)),
        "frame_usage": dict(sorted(Counter(a["frame_id"] for a in A).items())),
        "source": dict(Counter(a["source"] for a in A)),
        "lab": dict(sorted(Counter(a["lab"] for a in A).items())),
        "lab_x_verdict": {lab: dict(Counter(a["verdict"] for a in A if a["lab"] == lab))
                          for lab in sorted({a["lab"] for a in A})},
        "heldout_set": dict(Counter(str(a["heldout_set"]) for a in A)),
        "clusters": len({e["hidden"]["cluster"] for e in eps}),
        "cluster_counts": dict(sorted(Counter(e["hidden"]["cluster"] for e in eps).items())),
        "decision_rows": len(toks),
        "est_tokens_per_row": {"max": round(max(toks), 1), "p50": round(sorted(toks)[len(toks) // 2], 1),
                               "hist": hist(toks, [0, 400, 500, 600, 700, 800, 1000, 1500, 2800, 10 ** 9])},
        "rows_over_2800_est_tokens": sum(t > 2800 for t in toks),
        "checks": dict(stats),
    }
    rep.update(extra)
    return rep


def train_extras(eps):
    """Train v2 report: stop table, bucket x first control, evidence kinds, observed patterns, wording sources."""
    A = [e["axes"] for e in eps]
    stop = Counter((a["claim_type"], a["verdict"], a["n_controls"], a["first_control"], a["plan_shape"]) for a in A)
    out = {"stop_table": [{"claim_type": k[0], "verdict": k[1], "n_controls": k[2], "first_control": k[3],
                           "shape": k[4], "n": n} for k, n in sorted(stop.items())]}
    cells = {}
    for cell in (("either", "supported"), ("both", "refuted")):
        sub = [a for a in A if (a["claim_type"], a["verdict"]) == cell]
        bks = sorted({a["stop_bucket"] for a in sub})
        two = [a for a in sub if a["n_controls"] == 2]
        cells["/".join(cell)] = {
            "bucket_x_first_control": {b: dict(sorted(Counter(a["first_control"] for a in sub if a["stop_bucket"] == b).items()))
                                       for b in bks},
            "evidence_kind_by_bucket": {b: dict(sorted(Counter(a["two_control_evidence"] for a in sub if a["stop_bucket"] == b).items()))
                                        for b in bks},
            "two_control_discordant_share": round(sum(a["two_control_evidence"] == "discordant" for a in two) / max(1, len(two)), 4),
            "two_control_or_and_discriminative_share": round(sum(a["or_and_discriminative"] for a in two) / max(1, len(two)), 4),
            "two_control_n": len(two),
            "observed_pattern": dict(sorted(Counter(a["observed_pattern"] for a in sub).items())),
            "underlying_truth": dict(sorted(Counter(a["truth"] for a in sub).items()))}
    out["stop_cells"] = cells
    out["first_control_by_cell"] = {f"{i}/{v}": dict(sorted(Counter(a["first_control"] for a in A
                                                                     if (a["claim_type"], a["verdict"]) == (i, v)).items()))
                                    for i in ("both", "either") for v in VERDICTS}
    out["wording_source"] = dict(sorted(Counter(a["wording_source"] for a in A).items()))
    conds = Counter((a["lab"], e["public"]["description"]["condition"]["cell_line"], e["public"]["description"]["condition"]["compound"],
                     e["public"]["description"]["condition"]["dose_uM"]) for a, e in zip(A, eps))
    out["target_conditions"] = {"distinct": len(conds), "max_targets_per_condition": max(conds.values()),
                                "conditions_with_2_targets": sum(v == 2 for v in conds.values())}
    return out


def counts_only(eps, stats):
    vm = Counter(e["axes"]["verdict"] for e in eps)
    return {"episodes": len(eps), "strict": stats["strict"], "ledger_violations": stats["ledger_violations"],
            "validator_invalid": stats["validator_invalid"], "condition_ok": stats["condition_ok"],
            "verdict_mix": {v: vm[v] for v in VERDICTS},
            "by_set": {s: sum(e["axes"]["heldout_set"] == s for e in eps) for s in ("GH-L", "GH-X")}}


# ---------------------------------------------------------------- main
def per_cell(total):
    cells = [(i, v) for i in INTENTS for v in VERDICTS]
    return dict(zip(cells, apportion(total, [1] * len(cells))))


HO_QUOTA = {"ho_open": {"GH-L": 300, "GH-X": 300}, "ho_sealed": {"GH-L": 250, "GH-X": 400}}


def build(split, seed, jmr_share=0.0):
    t0 = time.time()
    reg = REG.load()
    frozen_text = {i: reg[FROZEN_IDS[i]]["text"] for i in INTENTS}
    reg_text = {k: v["text"] for k, v in reg.items()}
    jmr_ids = {i: sorted(k for k, v in reg.items() if k.startswith(JMR_PREFIX) and v["family"] == "growth"
                         and v["claim_type"] == i and v["pool"] == "train" and v["kind"] == "claim_frame")
               for i in INTENTS}
    if jmr_share > 0 and not all(jmr_ids.values()):
        raise ValueError("--jmr-pool-share > 0 but strings/registry.d/jmr_pool.jsonl has no growth frames")
    assert all(not REG.slots_of(reg_text[k]) for ids in jmr_ids.values() for k in ids), "JM-R frames must be slot-free"
    brca, brca_trip, brca_skip = load_brca()
    mc, mc_trip, mc_skip = load_mc()
    audit = {"brca_skipped": brca_skip, "mc_skipped": mc_skip,
             "source_sha256": {"grvalues.csv": file_sha(OA / "grvalues.csv"),
                               "grvalues_merged.csv": file_sha(OA / "source_rl/grvalues_merged.csv")}}
    train_trip = {(r["endpoint"], r["time_zero"], r["vehicle"]) for r in brca["train"] + mc}
    sets = {}  # set_name -> (rows, extra pools)
    if split == "train":
        groups = defaultdict(list)
        for r in brca["train"] + mc:
            groups[r["group"]].append(r)
        slots = make_slots(seed, split, "train", per_cell(2400), MC_PER_CELL,
                           train_v2={"jmr_share": jmr_share, "jmr_ids": jmr_ids})
        bal, nbal = Balance(), NBalance()
        # one target per BRCA condition (line x compound x dose); MC conditions have 2 replicates and 44 loss-true rows
        pools = {"main": Pool(brca["train"], groups, seed, split, "main", bal, cond_cap=1, nbal=nbal),
                 "mc": BalancedPool(mc, groups, seed, split, "mc", bal, cond_cap=2, nbal=nbal)}
        audit["jmr_pool_share"] = jmr_share
        audit["jmr_frames_available"] = {i: len(v) for i, v in jmr_ids.items()}
        audit["pool_rows"] = {"brca_train": len(brca["train"]), "mc_centers2to5": len(mc)}
        sets["train"] = (slots, pools, groups)
    else:
        other = "ho_sealed" if split == "ho_open" else "ho_open"
        bro = [r for r in brca[split] if (r["endpoint"], r["time_zero"], r["vehicle"]) not in train_trip]
        if split == "ho_sealed":
            open_trip = {(r["endpoint"], r["time_zero"], r["vehicle"]) for r in brca[other]}
            bro = [r for r in bro if (r["endpoint"], r["time_zero"], r["vehicle"]) not in open_trip]
        audit["brca_ho_overlap_removed"] = len(brca[split]) - len(bro)
        prior = brca_trip | mc_trip
        if split == "ho_open":
            hms, haudit, _ = load_hms(("A",), prior, set())
        else:
            _, _, atrip = load_hms(("A",), prior, set())
            hms, haudit, _ = load_hms(("B", "C"), prior, atrip["A"])
        audit["hms"] = haudit
        for set_name, rows in (("GH-L", bro), ("GH-X", hms)):
            groups = defaultdict(list)
            for r in rows:
                groups[r["group"]].append(r)
            slots = make_slots(seed, split, set_name, per_cell(HO_QUOTA[split][set_name]))
            sets[set_name] = (slots, {"main": Pool(rows, groups, seed, split, set_name, Balance())}, groups)
        audit["pool_rows"] = {"GH-L": len(bro), "GH-X": len(hms)}
    eps, shortfalls, fallbacks = [], {}, {}
    for set_name, (slots, pools, groups) in sets.items():
        sf, fb = allocate(slots, pools, seed, split)
        shortfalls[set_name] = {"/".join(k): v for k, v in sorted(sf.items())}
        fallbacks[set_name] = dict(sorted(fb.items()))
        for s in slots:
            if s["row"] is not None:
                eps.append(build_episode(s, groups, seed, split, frozen_text, reg_text))
    eps.sort(key=lambda e: e["public"]["case_id"])
    audit["shortfalls"] = shortfalls
    audit["fallbacks"] = fallbacks
    audit["build_seconds"] = round(time.time() - t0, 2)
    return eps, audit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=("train", "ho_open", "ho_sealed"))
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=SEED_DEFAULT)
    ap.add_argument("--report", default=str(HERE / "BUILD_REPORT.json"))
    ap.add_argument("--jmr-pool-share", type=float, default=0.5,
                    help="train only: share of train-pool wording draws taken from strings/registry.d/jmr_pool.jsonl "
                         "(0 turns the JM-R pool off; the rest use this file's W1 frames; frozen sentences stay 15%%)")
    a = ap.parse_args()
    if not 0.0 <= a.jmr_pool_share <= 1.0:
        ap.error("--jmr-pool-share must be in [0, 1]")
    sealed = a.split == "ho_sealed"
    if sealed:
        try:
            return sealed_main(a)
        except Exception as exc:  # never let a traceback print sealed rows
            print(json.dumps({"split": "ho_sealed", "error": type(exc).__name__}))
            return 1
    if not a.out:
        ap.error("--out is required")
    if a.split == "train" and not a.dry_run:
        REG.write_entries("growth", registry_entries())
        (HERE / "slot_spec.json").write_text(json.dumps(
            {i: {"slots": [], "semantics": SEM_TEXT[i], "example": FRAMES[i][0]} for i in INTENTS},
            ensure_ascii=False, indent=1) + "\n")
    t0 = time.time()
    eps, audit = build(a.split, a.seed, a.jmr_pool_share if a.split == "train" else 0.0)
    data = "".join(json.dumps(e, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n" for e in eps)
    if a.dry_run:
        back = [json.loads(s) for s in data.splitlines()]
    else:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(data)
        back = [json.loads(s) for s in out.read_text().splitlines()]
    stats, toks = check(back, REG.load(), a.split)
    outp = None if a.dry_run else Path(a.out).resolve()
    extra = {"file": None if outp is None else str(outp.relative_to(ROOT)) if outp.is_relative_to(ROOT) else str(outp),
             "file_sha256": hashlib.sha256(data.encode()).hexdigest(), "audit": audit,
             "runtime_seconds": round(time.time() - t0, 2)}
    rep = summarize(back, toks, stats, extra)
    if a.split == "train":
        rep.update(train_extras(back))
    if not a.dry_run:
        rp = Path(a.report)
        full = json.loads(rp.read_text()) if rp.exists() else {}
        full.setdefault("generator", {})
        full["generator"] = {"name": GEN_NAME, "seed": a.seed, "code_sha256": CODE_SHA, "env": ENV,
                             "frames_per_intent": {i: len(FRAMES[i]) for i in INTENTS},
                             "written": subprocess.run(["date"], capture_output=True, text=True).stdout.strip()}
        full.setdefault("splits", {})[a.split] = rep
        rp.write_text(json.dumps(full, ensure_ascii=False, indent=1) + "\n")
    keys = ("episodes", "verdict_mix", "intent_x_verdict", "plan_shape", "two_row_share", "target_mask_share",
            "class_b_states", "column_orders_distinct", "full_7_columns_share", "source", "rows_over_2800_est_tokens",
            "checks", "file_sha256")
    print(json.dumps({k: rep[k] for k in keys}, ensure_ascii=False))
    print(json.dumps({"shortfalls": audit["shortfalls"], "fallbacks": audit["fallbacks"],
                      "est_tokens_max": rep["est_tokens_per_row"]["max"], "runtime_seconds": extra["runtime_seconds"]}))
    return 0


def sealed_main(a):
    """ho_sealed: --dry-run builds in memory and prints counts only. Without --dry-run (W7's seal step only) the
    file must go under v3/sealed/ and is written inside guard.sealed_access; still prints counts only."""
    if not a.dry_run:
        out = Path(a.out or "").resolve()
        if not str(out).startswith(V3 + "/sealed/"):
            print(json.dumps({"split": "ho_sealed", "error": "real sealed writes go under assay_lab/v3/sealed/ only"}))
            return 2
    eps, audit = build("ho_sealed", a.seed)
    data = "".join(json.dumps(e, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n" for e in eps)
    if a.dry_run:
        back = [json.loads(s) for s in data.splitlines()]
    else:
        with guard.sealed_access([str(out)], "W7 seal step: growth ho_sealed write (counts only)"):
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(data)
            back = [json.loads(s) for s in out.read_text().splitlines()]
    stats, _ = check(back, REG.load(), "ho_sealed")
    res = counts_only(back, stats)
    res["dry_run"] = bool(a.dry_run)
    res["shortfall_total"] = {k: sum(v.values()) for k, v in audit["shortfalls"].items()}
    res["fallback_total"] = {k: sum(v.values()) for k, v in audit["fallbacks"].items()}
    res["pool_rows"] = audit["pool_rows"]
    res["hms_kept_wells"] = {k: v["kept_wells"] for k, v in audit["hms"].items()}
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
