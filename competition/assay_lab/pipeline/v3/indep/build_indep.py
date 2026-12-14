"""GH-I: an independent held-out growth test set (NCI-ALMANAC screener 1A, open half; independently generated wording).

Written for GH-I by a Claude agent; it does NOT import or copy V3's growth generators (growth/gen.py, gen_ho_v1.py). Shared
with V3 only: the FROZEN growth env (overnight_assay/growth_stage0/growth.py: decide, Episode, RULE_TEXT, MENU; loaded
read-only by path), the episode schema the V3 adapters/eval runner read, and contract/axes.py growth_order_class (to draw
column orders from the held-out order class).

Inputs
  work/almanac_1a_open_single.jsonl.gz    (extract_1a.py)
  wording_pool_indep.jsonl                (select_pool.py: 24 checked, deduplicated sentences per intent)
Output
  growth_indep.jsonl (288 episodes = 4 intents x 3 verdicts x 24) + work/build_report.json

Design (all choices from sha256 of SALT + keys; no `random`):
  rows      complete 5-dose single-agent series on one plate (plate, cell line, NSC); endpoint/time_zero/vehicle = ALMANAC
            TESTVALUE/TZVALUE/CONTROLVALUE x 1000 (exact); truth class from the displayed values via the frozen decide().
  cells     12 intent x verdict cells x 24, each split into sub-specs (truth class x target mask) below. Unresolved
            verdicts (and 8 refuted/supported sub-specs) need a null control: ALMANAC has no missing controls, so the target's
            control is masked (synthetic; flagged axes.synthetic_null). AND/OR cells are mostly one-clause-true/false.
  balance   every cell uses the same target dose-index histogram {3:3,4:8,5:13}, the same table-size mix (2-5 rows,
            6 each) and the same density-column mix, so none of them predicts the verdict within an intent; row choice
            spreads verdicts over cell lines and compounds (caps: 8 episodes per line, 6 per compound, 1 per series).
  tables    target + (n_rows-1) other doses of the same series (same plate, so the same time-zero and vehicle readings);
            distractor controls masked independently (15% time_zero, 15% vehicle); full 7-column order from the
            held-out order class; density (all null) kept in half of each cell.
  wording   each intent's 24 sentences are used exactly once per verdict (3 uses each), so no sentence predicts a verdict.
  clusters  hidden.cluster = cell line (53 lines available); axes.panel for a panel-level view.
"""
import gzip
import hashlib
import importlib.util
import json
import subprocess
import sys
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path

sys.dont_write_bytecode = True
V3 = Path("/workspace/participant/halo-assay-investigator/assay_lab/v3")
sys.path.insert(0, str(V3))
import guard  # noqa: E402

guard.install()


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ROOT = Path("/workspace/participant/halo-assay-investigator")
G = _load("frozen_growth_ghi", ROOT / "overnight_assay/growth_stage0/growth.py")
AX = _load("v3_axes_ghi", V3 / "contract/axes.py")
HERE = Path(__file__).resolve().parent
ROWS = HERE / "work/almanac_1a_open_single.jsonl.gz"
POOL = HERE / "wording_pool_indep.jsonl"
OUT = HERE / "growth_indep.jsonl"
REPORT = HERE / "work/build_report.json"
GEN_NAME = "assay_lab/v3/indep/build_indep.py"
SEED = 20261205
SALT = "ghi-v1"
ENV_SHA = hashlib.sha256((ROOT / "overnight_assay/growth_stage0/growth.py").read_bytes()).hexdigest()
ENV = "growth_stage0@" + ENV_SHA[:12]
assert ENV_SHA == "1ab33e1ea8bb504f1bdf8c916fea2924f05e7526d6d425b648318980fc8b2235", "frozen growth.py changed"
CODE_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
LAB = "nci_almanac:1A:open"
INTENTS = ("loss", "half", "both", "either")
VERDICTS = ("supported", "refuted", "unresolved")
REFS = "ABCDE"
PER_CELL = 24
DOSE_HIST = {3: 3, 4: 8, 5: 13}  # loss-true + half-true rows of complete series sit at doses 4-5 (TT@1-3: 31 rows)
NROWS_HIST = {2: 6, 3: 6, 4: 6, 5: 6}
CAP_LINE, CAP_NSC, WINDOW = 8, 6, 64
DIST_MASK_T0, DIST_MASK_VEH = 0.15, 0.15
COMPLETE_SHARE = 0.30  # share of oracle plans that open every relevant control (the rest stop once decided)

# (sub-spec, truth class, target mask, n, fallback class if the class runs out)
SUBSPECS = {
    ("loss", "supported"): [("L_sup_TT", "TT", None, 20, None), ("L_sup_TF", "TF", None, 4, "TT")],
    ("loss", "refuted"): [("L_ref_FT", "FT", None, 12, None), ("L_ref_FF", "FF", None, 12, None)],
    ("loss", "unresolved"): [("L_unr_TT_t0null", "TT", "time_zero", 8, None), ("L_unr_FT_t0null", "FT", "time_zero", 8, None),
                             ("L_unr_FF_t0null", "FF", "time_zero", 8, None)],
    ("half", "supported"): [("H_sup_TT", "TT", None, 12, None), ("H_sup_FT", "FT", None, 12, None)],
    ("half", "refuted"): [("H_ref_TF", "TF", None, 4, "FF"), ("H_ref_FF", "FF", None, 20, None)],
    ("half", "unresolved"): [("H_unr_TT_vehnull", "TT", "vehicle", 8, None), ("H_unr_FT_vehnull", "FT", "vehicle", 8, None),
                             ("H_unr_FF_vehnull", "FF", "vehicle", 8, None)],
    ("both", "supported"): [("B_sup_TT", "TT", None, 24, None)],
    ("both", "refuted"): [("B_ref_FT", "FT", None, 12, None), ("B_ref_TF", "TF", None, 4, "FT"), ("B_ref_FF", "FF", None, 4, None),
                          ("B_ref_FT_vehnull", "FT", "vehicle", 2, None), ("B_ref_FF_t0null", "FF", "time_zero", 2, None)],
    ("both", "unresolved"): [("B_unr_TT_t0null", "TT", "time_zero", 6, None), ("B_unr_FT_t0null", "FT", "time_zero", 6, None),
                             ("B_unr_TT_vehnull", "TT", "vehicle", 10, None), ("B_unr_TF_vehnull", "TF", "vehicle", 2, "TT")],
    ("either", "supported"): [("E_sup_FT", "FT", None, 12, None), ("E_sup_TF", "TF", None, 4, "FT"), ("E_sup_TT", "TT", None, 4, None),
                              ("E_sup_TT_vehnull", "TT", "vehicle", 2, None), ("E_sup_FT_t0null", "FT", "time_zero", 2, None)],
    ("either", "refuted"): [("E_ref_FF", "FF", None, 24, None)],
    ("either", "unresolved"): [("E_unr_FF_t0null", "FF", "time_zero", 8, None), ("E_unr_TF_t0null", "TF", "time_zero", 4, "FF"),
                               ("E_unr_FT_vehnull", "FT", "vehicle", 6, None), ("E_unr_FF_vehnull", "FF", "vehicle", 6, None)],
}
CLAUSE_LOSS = {"lhs": "endpoint", "cmp": "<", "rhs": "time_zero"}
CLAUSE_HALF = {"lhs": "2*endpoint", "cmp": "<=", "rhs": "vehicle"}
SEMANTICS = {"loss": {"op": "CLAUSE", "clauses": [CLAUSE_LOSS], "row": "condition row"},
             "half": {"op": "CLAUSE", "clauses": [CLAUSE_HALF], "row": "condition row"},
             "both": {"op": "AND", "clauses": [CLAUSE_LOSS, CLAUSE_HALF], "row": "condition row"},
             "either": {"op": "OR_INCLUSIVE", "clauses": [CLAUSE_LOSS, CLAUSE_HALF], "row": "condition row"}}
HO_ORDERS = [o for o in sorted(permutations(AX.GROWTH_COLS)) if AX.growth_order_class(o) == "heldout"]
COND_KEYS = ("cell_line", "compound", "dose_uM", "density", "replicate")


def H(*parts) -> int:
    return int.from_bytes(hashlib.sha256("|".join((SALT, str(SEED)) + tuple(map(str, parts))).encode()).digest(), "big")


def U(*parts) -> float:
    return H(*parts) / float(1 << 256)


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def truth(e, b, v):
    loss = G.decide("loss", e, {"time_zero": b}) == "supported"
    half = G.decide("half", e, {"vehicle": v}) == "supported"
    return ("T" if loss else "F") + ("T" if half else "F")


def load_rows():
    rows = [json.loads(x) for x in gzip.open(ROWS, "rt")]
    rep_key = defaultdict(list)
    for r in rows:
        rep_key[(r["line"], r["nsc"], r["dose_uM"])].append(r)
    for lst in rep_key.values():
        lst.sort(key=lambda r: (r["test_date"][6:] + r["test_date"][:5], r["study"], r["plate_raw"]))
        for i, r in enumerate(lst, 1):
            r["replicate"] = i
    groups = defaultdict(list)
    for r in rows:
        r["id"] = f"almanac:1A:{r['src_seq']}"
        r["compound"] = f"NSC {r['nsc']}"
        r["cell_line"] = r["line"]
        r["truth"] = truth(r["endpoint"], r["time_zero"], r["vehicle"])
        groups[(r["plate"], r["line"], r["nsc"])].append(r)
    complete = {}
    for k, g in groups.items():
        g.sort(key=lambda r: r["dose_uM"])
        if len(g) == 5 and len({r["dose_uM"] for r in g}) == 5:
            for i, r in enumerate(g, 1):
                r["dose_index"] = i
            complete[k] = g
    return rows, complete


def stratify(keys, tag, hist):
    order = sorted(keys, key=lambda k: H(tag, k))
    out, i = {}, 0
    for val, n in hist.items():
        for k in order[i:i + n]:
            out[k] = val
        i += n
    assert i == len(order), (tag, i, len(order))
    return out


def make_slots():
    slots = []
    for (intent, verdict), subs in SUBSPECS.items():
        cell = []
        for name, cls, mask, n, fb in subs:
            for j in range(n):
                cell.append({"key": f"{intent}/{verdict}/{name}/{j}", "intent": intent, "verdict": verdict, "sub": name,
                             "cls": cls, "mask": mask, "fallback": fb})
        assert len(cell) == PER_CELL, (intent, verdict, len(cell))
        keys = [s["key"] for s in cell]
        di = stratify(keys, "dose_index", DOSE_HIST)
        nr = stratify(keys, "n_rows", NROWS_HIST)
        kd = stratify(keys, "keep_density", {True: PER_CELL // 2, False: PER_CELL - PER_CELL // 2})
        for s in cell:
            s["dose_index"], s["n_rows"], s["keep_density"] = di[s["key"]], nr[s["key"]], kd[s["key"]]
        slots += cell
    return slots


class Picker:
    def __init__(self, complete):
        self.by = defaultdict(list)  # (class, dose_index) -> rows
        for g in complete.values():
            for r in g:
                self.by[(r["truth"], r["dose_index"])].append(r)
        for k in self.by:
            self.by[k].sort(key=lambda r: H("row", r["id"]))
        self.used_series = set()
        self.n_line, self.n_nsc = Counter(), Counter()
        self.n_line_verdict, self.n_nsc_verdict = Counter(), Counter()

    def ok(self, r):
        return ((r["plate"], r["line"], r["nsc"]) not in self.used_series and self.n_line[r["line"]] < CAP_LINE
                and self.n_nsc[r["nsc"]] < CAP_NSC)

    def score(self, r, verdict, intent):
        lv = self.n_line_verdict[(r["line"], intent, verdict)]
        nv = self.n_nsc_verdict[(r["nsc"], intent, verdict)]
        return (2 * lv + nv + 0.5 * self.n_line[r["line"]] + 0.25 * self.n_nsc[r["nsc"]], H("tie", r["id"]))

    def take(self, cls, idx, verdict, intent):
        cands = []
        for r in self.by[(cls, idx)]:
            if self.ok(r):
                cands.append(r)
                if len(cands) >= WINDOW:
                    break
        if not cands:
            return None
        r = min(cands, key=lambda x: self.score(x, verdict, intent))
        self.used_series.add((r["plate"], r["line"], r["nsc"]))
        self.n_line[r["line"]] += 1
        self.n_nsc[r["nsc"]] += 1
        self.n_line_verdict[(r["line"], intent, verdict)] += 1
        self.n_nsc_verdict[(r["nsc"], intent, verdict)] += 1
        return r

    def available(self, cls, idx):
        return sum(1 for r in self.by[(cls, idx)] if self.ok(r))


def allocate(slots, picker):
    notes = Counter()
    # scarcest first: TF, then by availability of (class, dose index)
    order = sorted(slots, key=lambda s: (s["cls"] != "TF", picker.available(s["cls"], s["dose_index"]), H("fill", s["key"])))
    for s in order:
        tries = [(s["cls"], s["dose_index"])]
        for d in (1, -1, 2, -2, 3, -3, 4, -4):
            if 1 <= s["dose_index"] + d <= 5:
                tries.append((s["cls"], s["dose_index"] + d))
        if s["fallback"]:
            tries.append((s["fallback"], s["dose_index"]))
            for d in (1, -1, 2, -2):
                if 1 <= s["dose_index"] + d <= 5:
                    tries.append((s["fallback"], s["dose_index"] + d))
        for cls, idx in tries:
            r = picker.take(cls, idx, s["verdict"], s["intent"])
            if r is not None:
                if cls != s["cls"]:
                    notes[f"class_fallback:{s['sub']}:{s['cls']}->{cls}"] += 1
                if idx != s["dose_index"]:
                    notes[f"dose_index_shift:{s['sub']}:{s['dose_index']}->{idx}"] += 1
                s["row"], s["cls_used"] = r, cls
                break
        else:
            raise SystemExit(f"cannot fill slot {s['key']}")
    return notes


def mask_fields(r, mask):
    f = {"time_zero": r["time_zero"], "vehicle": r["vehicle"]}
    if mask:
        f[mask] = None
    return f


def oracle(intent, endpoint, ctl, tref, key):
    keys = list(G.KEYS[intent])
    if len(keys) == 2 and U("first", key) < 0.5:
        keys = keys[::-1]
    complete = U("complete", key) < COMPLETE_SHARE
    opened, traj = {}, []
    for k in keys:
        if not complete and G.decide(intent, endpoint, opened) is not None:
            break
        traj.append({"action": "control", "name": k, "args": {"ref": tref}})
        opened[k] = ctl[k]
    verdict = G.decide(intent, endpoint, opened)
    ev = [{"ref": tref, "field": "endpoint", "value": endpoint}] + [{"ref": tref, "field": k, "value": v} for k, v in opened.items()]
    traj.append({"action": "verdict", "verdict": verdict, "evidence": ev})
    return traj, verdict, ("complete" if complete else "minimal"), keys[0]


def load_pool():
    pool = defaultdict(list)
    for x in POOL.read_text().splitlines():
        if x.strip():
            e = json.loads(x)
            pool[e["intent"]].append(e)
    for i in INTENTS:
        assert len(pool[i]) == PER_CELL, (i, len(pool[i]))
        pool[i].sort(key=lambda e: e["string_id"])
    return pool


def assign_wording(slots, pool):
    """Each intent's 24 sentences: exactly once per verdict cell."""
    for intent in INTENTS:
        for verdict in VERDICTS:
            cell = sorted([s for s in slots if s["intent"] == intent and s["verdict"] == verdict], key=lambda s: H("w_slot", s["key"]))
            sents = sorted(pool[intent], key=lambda e: H("w_sent", verdict, e["string_id"]))
            for s, e in zip(cell, sents, strict=True):
                s["sentence"] = e


def build_episode(s, complete):
    t, intent, key = s["row"], s["intent"], s["key"]
    series = complete[(t["plate"], t["line"], t["nsc"])]
    others = sorted([r for r in series if r["id"] != t["id"]], key=lambda r: H("dist", key, r["id"]))
    chosen = others[:s["n_rows"] - 1]
    panel = sorted([t] + chosen, key=lambda r: H("pos", key, r["id"]))
    rows = [dict(r, ref=REFS[i], density=None) for i, r in enumerate(panel)]
    tref = next(r["ref"] for r in rows if r["id"] == t["id"])
    full = HO_ORDERS[H("cols", key) % len(HO_ORDERS)]
    assert AX.growth_order_class(full) == "heldout"
    shown = list(full) if s["keep_density"] else [c for c in full if c != "density"]
    tt = dict(t, density=None)
    condition = {k: tt[k] for k in COND_KEYS if tt[k] is not None}
    case_id = digest(f"v3/indep/growth/episode/{t['id']}")[:20]
    sent = s["sentence"]
    public = {"case_id": case_id, "family": "growth", "claim": sent["text"],
              "description": {"condition": condition, "measurement_rule": G.RULE_TEXT,
                              "table": [shown] + [[r[c] for c in shown] for r in rows]},
              "menu": G.MENU, "budget": 2}
    controls, dist_nulls = {}, 0
    for r in rows:
        if r["id"] == t["id"]:
            controls[r["ref"]] = mask_fields(r, s["mask"])
        else:
            u = U("dmask", key, r["id"])
            m = "time_zero" if u < DIST_MASK_T0 else "vehicle" if u < DIST_MASK_T0 + DIST_MASK_VEH else None
            dist_nulls += m is not None
            controls[r["ref"]] = mask_fields(r, m)
    facts = controls[tref]
    label = G.decide(intent, t["endpoint"], facts)
    assert label == s["verdict"], (key, label, s["verdict"], t["truth"])
    single = [k for k in G.KEYS[intent] if G.decide(intent, t["endpoint"], {k: facts[k]}) == label]
    proofs = [["endpoint", k] for k in single] or [["endpoint", *G.KEYS[intent]]]
    hidden = {"case_id": case_id, "rule": intent, "verdict": label, "decisive": proofs, "target": tref, "controls": controls,
              "source_refs": {r["ref"]: r["id"] for r in rows}, "cluster": f"almanac1A/{t['line']}", "split": "indep",
              "pair_id": None}
    traj, verdict, shape, first = oracle(intent, t["endpoint"], facts, tref, key)
    assert verdict == label
    ep = G.Episode(public, hidden)
    for a in traj:
        ep.step(a)
    sc = ep.score()
    assert sc["strict"] and ep.done, key
    doses = sorted({r["dose_uM"] for r in rows})
    units = [{"type": "lab", "value": LAB}, {"type": "cell_line", "value": t["line"], "lab": LAB},
             {"type": "compound", "value": t["compound"]}, {"type": "plate", "value": t["plate"]}] + \
            [{"type": "dose", "value": d} for d in doses]
    eid = digest(f"ghi|episode|{SEED}|{t['id']}")[:24]
    axes = {"claim_type": intent, "operator": None, "verdict": label,
            "schema_id": "growth_stage0_7col" if len(shown) == 7 else "growth_stage0_6col_no_density",
            "column_order": list(full), "column_order_class": "heldout", "n_rows": len(rows), "plan_shape": shape,
            "n_actions": len(traj), "nulls": sum(v is None for v in facts.values()), "wording_pool": "indep",
            "columns_shown": shown, "target_mask": s["mask"], "synthetic_null": s["mask"] is not None, "truth": t["truth"],
            "subspec": s["sub"], "class_used": s["cls_used"], "dose_index": t["dose_index"], "source": "nci_almanac",
            "lab": LAB, "panel": t["panel"], "heldout_set": "GH-I", "distractor_nulls": dist_nulls,
            "frame_id": sent["string_id"], "wording_source": sent["generator"], "wording_style": sent["style"],
            "action_seq": ">".join(a["name"] if a["action"] == "control" else "verdict" for a in traj), "first_control": first,
            "readout": "SRB-scale absorbance (ALMANAC 1A TESTVALUE/TZVALUE/CONTROLVALUE) x 1000"}
    return {"episode_id": eid, "family": "growth", "env": ENV, "split": "indep", "units": units, "public": public,
            "hidden": hidden, "claim_spec": {"claim_type": intent, "semantics": SEMANTICS[intent], "slots": {}},
            "claim_render": {"string_id": sent["string_id"], "slots": {}}, "axes": axes, "trajectory": traj,
            "oracle": {"strict": bool(sc["strict"]), "verdict_accuracy": bool(sc["verdict_accuracy"]), "cost": sc["cost"],
                       "actions": sc["actions"], "invalid_actions": sc["invalid_actions"]},
            "generator": {"name": GEN_NAME, "seed": SEED, "code_sha256": CODE_SHA}, "render": "indep_wording",
            "pair_key": f"growth/indep/{case_id}"}


def main():
    rows, complete = load_rows()
    pool = load_pool()
    slots = make_slots()
    picker = Picker(complete)
    avail = {f"{c}@{i}": len(picker.by[(c, i)]) for c in ("TT", "TF", "FT", "FF") for i in range(1, 6)}
    notes = allocate(slots, picker)
    assign_wording(slots, pool)
    eps = [build_episode(s, complete) for s in slots]
    eps.sort(key=lambda e: e["public"]["case_id"])
    assert len({e["public"]["case_id"] for e in eps}) == len(eps) and len({e["episode_id"] for e in eps}) == len(eps)
    OUT.write_text("".join(G.compact(e) + "\n" for e in eps))
    date = subprocess.run(["date"], capture_output=True, text=True).stdout.strip()
    rep = {"written": date, "generator": GEN_NAME, "code_sha256": CODE_SHA, "seed": SEED, "salt": SALT, "env": ENV,
           "rows_file_sha256": hashlib.sha256(ROWS.read_bytes()).hexdigest(),
           "pool_file_sha256": hashlib.sha256(POOL.read_bytes()).hexdigest(),
           "out": str(OUT), "out_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(), "episodes": len(eps),
           "complete_series": len(complete), "rows_in_complete_series_by_class_and_dose_index": avail,
           "allocation_notes": dict(sorted(notes.items()))}
    REPORT.write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
