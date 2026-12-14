"""V3T ship rule (PREREG_V3T_DRAFT.md §5), modelled on assay_lab/v3/eval/ship_rule_v3.py. V3T ships INSTEAD OF V3 iff (a), (b), (c)
and (d) all hold; otherwise V3 ships with the tool-use drop disclosed and V3T is reported. Every missing, unreadable or malformed input
fails its gate closed.

(a) Tool use. On BOTH the A5 600 and the 380 holdout, each set separately, both of: the 95% upper bound of V3T - base is >= 0 on overall
    AST accuracy, and the 95% upper bound of V3T - base is >= 0 on irrelevance (no-call) accuracy. Statistic =
    eval/analyze_tooluse_v3t.analyze_set (paired item bootstrap, B = 10,000, fresh numpy default_rng(20261204) per set; the irrelevance
    bound uses the irrelevance row of the same index matrices, draw order unchanged, so for the 600 it is analyze_tooluse.py's statistic,
    checked on its synthetic dry run). Base and V3T come from the same container (gen_tooluse_v3t.py). The four AST categories, V3 - base
    and V3T - V3 are reported, not gated.
(b) G4. ship_rule_v3.rule3 (V3 rule 3, unchanged) on the G4 file g4_regress_v3.py score writes for label V3T_s20261202: on MMLU, ARC,
    GSM8K and IFEval prompt-strict, no distinguishable drop vs base (95% paired item bootstrap upper bound not < 0). That file names
    the difference "V3_minus_base" whatever the label; here it is V3T - base.
(c) Task sets. The 95% upper bound of V3T - V3 is >= 0 (fails iff hi < 0; hi == 0 passes) on each of:
      growth dev challenge (56 cases, clusters from dev hidden), CP dev (160 pairs, a pair strict iff both members strict),
      GH-L and GH-X (open growth, eval wording, 300 each, hidden clusters):  ship_rule_v3's statistic, imported unchanged
        (paired cluster bootstrap, B = 10,000, fresh numpy default_rng(20261204) per comparison, rng.integers(0, K, size=(B, K)),
        numpy percentile 2.5/97.5);
      GH-I (288 episodes, cell-line clusters): analyze_indep.analyse, imported unchanged (paired cluster bootstrap, B = 10,000,
        random.Random(20261204), order-statistic interval [v[250], v[9749]] of the sorted draws, rounded to 4 decimals), with the roles
        base := V3 and V3 := V3T, so its "V3-base" row is V3T - V3.
    The V3 comparators are V3 seed 1's pre-registered outputs, sha256-pinned in COMPARATOR_PINS (set by the coordinator from
    ship_rule_v3's own formulas); a mismatch forces ship false.
(d) Checkpoint. The frozen mix (data sha 437ab428..., 13,984 rows) has its last checkpoint at step 2622 = 3.0 passes; that checkpoint,
    with no selection, is the one evaluated: train_summary.json (max_steps = global_step = 2622, passes 3.0), the in-container check
    CHECKPOINT_V3T.json (ok, norms equal to the training record), the eval spec (every V3T step names checkpoint-2622; no LATEST:/SELECTED:)
    and every fetched artifact's own record of the adapter (tool-use and G4 validity.json, the open and GH-I summaries, the growth meta argv,
    the CP invocation argv) all name /vol/runs/V3T_s20261202/checkpoint-2622.
Reported, never gated: V3T - base on the five task sets, with the same statistics (criterion "descriptive"), when the optional base
comparator arguments are given (base_A growth dev challenge, base_A CP dev, base open growth, base GH-I); a missing or unreadable base
input is recorded as unavailable and changes no gate.
Labels have pre-registered defaults; any override of a gating label forces ship false (validation runs).

Usage: <numpy python> -I -B ship_rule_v3t.py --out FILE --manifest V3T_SFT_MANIFEST.json --train-summary F --checkpoint-json F
         --eval-spec eval/spec_eval_v3t.json --tooluse-raw DIR --g4-json F --g4-validity F
         --v3t-growth-dev DIR --v3-growth-dev DIR --v3t-cp-dev DIR --v3-cp-dev DIR --v3t-open DIR --v3-open DIR --v3t-indep DIR --v3-indep DIR
         [--base-growth-dev DIR --base-cp-dev DIR --base-open DIR --base-indep DIR]   (reported only)
       (the gating inputs are required; no default points at real outputs). Exit 0 iff ship is true and the JSON was written; 1 if ship
       is false; 2 if --out could not be written (the JSON is then printed after SHIP_RULE_V3T_JSON_NOT_WRITTEN)."""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402

ROOT = "/workspace/participant/halo-assay-investigator"
PINNED_CODE = {ROOT + "/assay_lab/v3/eval/ship_rule_v3.py": "13f1a16d42f2fff2bbbd52eb7e046eeb6bedf1bac32da7dbbc2346d7f3803789",
               ROOT + "/assay_lab/v3/indep/analyze_indep.py": "5f2628a6cc62fbe46876b10101db10301e1f6fd62fc55ee9700b67b8993214cc",
               ROOT + "/assay_lab/regress/tooluse/bfcl_ast.py": "5f4f6a7c24ca6d3bdc5bafc26e70b5a871e698ac9712aa9ceaa44bf4b168251d"}
for _p, _h in PINNED_CODE.items():
    with open(_p, "rb") as _f:
        assert hashlib.sha256(_f.read()).hexdigest() == _h, f"pinned code changed: {_p}"
sys.path.insert(0, ROOT + "/assay_lab/v3")
sys.path.insert(0, ROOT + "/assay_lab/v3/eval")
sys.path.insert(0, ROOT + "/assay_lab/v3/indep")
sys.path.insert(0, ROOT + "/assay_lab/v3/tooluse_fix/eval")
import guard  # noqa: E402  (V3 path guard)
guard.install()
import ship_rule_v3 as SR  # noqa: E402  (statistic, loaders, rule3; imported unchanged)
import analyze_indep as AI  # noqa: E402  (GH-I statistic; imported unchanged)
import analyze_tooluse_v3t as AT  # noqa: E402  (tool-use statistic)

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import traceback  # noqa: E402
import types  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

Closed = SR.Closed
LANE = Path(ROOT) / "assay_lab/v3/tooluse_fix"
B, SEED = SR.B, SR.SEED
V3T_DATA_SHA = "437ab428770ba47ad76acb7e04fdb94b211acd6d4b4889a2ffe9ea4a32529b9c"
V3T_ROWS = 13984
LAST_STEP = 2622
RUN_DIR = "/vol/runs/V3T_s20261202"
CKPT = f"{RUN_DIR}/checkpoint-{LAST_STEP}"
INDEP_EPISODES = (Path(ROOT) / "assay_lab/v3/indep/growth_indep.jsonl", "aaf3194828bb9ec0690b2b10b2ce8ee952bd85229505f4ad4eec75256ed6b6d0")
PREREG_LABELS = {"v3t_label": "V3T_s20261202", "v3t_dev_label": "V3T_s20261202_A", "v3_dev_label": "V3_s20261202_A",
                 "v3_open_label": "V3_s20261202_sel", "v3_indep_label": "V3_s20261202"}
BASE_LABELS = {"base_dev_label": "base_A", "base_label": "base"}   # reported-only comparators; overriding them changes no gate
TASK_PARTS = ("growth_dev_challenge", "cp_dev", "GH-L", "GH-X", "GH-I")
# V3 seed 1 comparator pins (coordinator, Dec 5, computed with ship_rule_v3's own formulas: file sha256 for the growth, open and GH-I
# files; load_cp_dev's manifest sha256 for the 320 CP dev member files). The first three equal the inputs_sha256 recorded in
# SHIP_RULE_V3_s20261202.json; the GH-I file had no earlier record and is pinned in its state of Dec 5 (mtime 11:47).
COMPARATOR_PINS = {"growth_dev_challenge": "0008bb8e65df15d0576061341554cab05af8e77b2935f6253204db2706eff701",
                   "cp_dev_manifest": "c1db42dcc300c3fdf4eda3e30d34f061f0b3eda1600d1dc003a82e751577debb",
                   "open_growth": "82d0c47f13e8aff93a50e77e488cc91ad30a7ffa87793cc4cde8a449ed8e4daa",
                   "indep": "0d8e9a0520f2a7afc3de5f129bf2d01edc7f4ad60d98fd7cf0e44eb905cc7919"}
AMBIGUITIES = {
    "A_bound_at_zero": "every gate passes at hi == 0 (fails iff hi < 0)",
    "B_numpy_sets": "growth dev, CP dev, GH-L, GH-X: ship_rule_v3.compare / paired_cluster_bootstrap, fresh rng per comparison, rate scale",
    "C_GH-I": "analyze_indep.analyse with roles base:=V3, V3:=V3T (and JM:=V3, unused); its interval is rounded to 4 decimals, which "
              "cannot flip the sign of a difference of 288 0/1 episodes (smallest non-zero |difference| >= 1/288)",
    "D_strict_source": "the saved per-record strict field, as ship_rule_v3 and analyze_indep; no env replay",
    "E_cp_unit": "CP unit = hidden pair_id, strict iff both members strict; all 320 members required; the --out basename is the phase",
    "F_open_render": "GH-L / GH-X use eval_wording records only, as ship_rule_v3",
    "G_tooluse_sets": "(a) must hold on both sets separately, on overall AST and on irrelevance; a missing set fails (a)",
    "H_g4_key": "g4_regress_v3.py score names the difference V3_minus_base for any label: here V3T - base",
    "I_base_reported": "V3T - base on the task sets uses the same statistics with criterion 'descriptive'; never gates",
}


def why(e):
    return str(e) if isinstance(e, Closed) else f"unexpected error {e!r}"


def relabel(r, a_name="V3T", b_name="V3"):
    """ship_rule_v3.compare names its two arms V3 and ref; here they are V3T and the comparator."""
    r = dict(r)
    x, y = r.pop("V3"), r.pop("ref")
    r[a_name], r[b_name] = x, y
    m = r.get("mean_rate_over_draws")
    if m:
        r["mean_rate_over_draws"] = {a_name: m["V3"], b_name: m["ref"]}
    return r


def read_json(p, seen):
    try:
        return json.loads(SR.read_file(p, seen).decode())
    except Closed:
        raise
    except ValueError as e:
        raise Closed(f"{p}: not JSON ({e})")


# ---------------------------------------------------------------- (a) tool use
def gate_a(a, seen):
    res = {"gate": "(a) tool use: V3T - base, 95% upper bound >= 0 on overall AST and on irrelevance, on the A5 600 and on the 380 holdout",
           "sets": {}}
    reasons = []
    for s in ("main", "holdout"):
        try:
            raw = SR.check_path(a.tooluse_raw)
            SR.read_file(raw / "validity.json", seen)
            for m in AT.MODELS:
                f = raw / s / m / "bfcl.jsonl"
                if f.is_file():
                    SR.read_file(f, seen)
            o = AT.analyze_set(raw, s, "v3t", v3t_adapter=CKPT)
            ov, irr = o["rows"]["overall_ast"], o["rows"]["irrelevance"]
            st = {m: v for m, v in o["model_status"].items() if v != "ok" and m in ("base", AT.V3T)}
            ok = bool(o["gate_a_pass"] and not st)
            res["sets"][s] = {"n_items": o["n_items"], "n_ast": ov["n"], "n_irrelevance": irr["n"], "model_status": o["model_status"],
                              "overall_ast_accuracy": ov["accuracy"], "V3T_minus_base": ov["V3T_minus_base"],
                              "irrelevance_accuracy": irr["accuracy"], "irrelevance_V3T_minus_base": irr["V3T_minus_base"],
                              "overall_ast_pass": o["gate_a_overall_ast_pass"], "irrelevance_pass": o["gate_a_irrelevance_pass"],
                              "V3_minus_base_descriptive": {"overall_ast": ov["V3_minus_base"], "irrelevance": irr["V3_minus_base"]},
                              "V3T_minus_V3_descriptive": {"overall_ast": ov["V3T_minus_V3"], "irrelevance": irr["V3T_minus_V3"]},
                              "categories_descriptive": {c: o["rows"][c] for c in AT.AST_CATS}, "B": o["B"], "boot_seed": o["boot_seed"],
                              "pass": ok}
            if st:
                reasons.append(f"(a) {s}: missing {st}")
            else:
                if not o["gate_a_overall_ast_pass"]:
                    reasons.append(f"(a) {s}: V3T - base 95% upper bound < 0 on overall AST")
                if not o["gate_a_irrelevance_pass"]:
                    reasons.append(f"(a) {s}: V3T - base 95% upper bound < 0 on irrelevance (no-call)")
        except Exception as e:  # noqa: BLE001  (fail closed)
            res["sets"][s] = {"pass": False, "reason": why(e)}
            reasons.append(f"(a) {s}: {why(e)}")
    res["pass"], res["reasons"] = not reasons, reasons
    return res


# ---------------------------------------------------------------- (b) G4
def gate_b(a, seen):
    r = SR.rule3(types.SimpleNamespace(g4_json=a.g4_json, g4_label=a.v3t_label), seen)
    r["rule"] = "(b) G4: ship_rule_v3.rule3 (V3 rule 3) on the V3T G4 file; 'V3_minus_base' there is V3T - base"
    r["reasons"] = ["(b) " + x for x in r.get("reasons", [])]
    return r


# ---------------------------------------------------------------- (c) task sets
def load_indep(d, label, eps, seen):
    d = SR.check_path(d)
    f = d / f"{label}__growth__growth_indep.jsonl"
    recs = SR.read_jsonl(f, seen)
    got, cl = {}, {}
    for r in recs:
        e = r.get("episode_id")
        if e in got:
            raise Closed(f"{f}: duplicate episode_id {e}")
        got[e] = SR.strict01(r.get("strict"), f"{f}:{e}")
        cl[e] = r.get("cluster")
    ids = {e["episode_id"] for e in eps}
    if set(got) != ids:
        raise Closed(f"{f}: {len(set(got) & ids)} of {len(ids)} GH-I episodes present, {len(set(got) - ids)} unexpected")
    if any(cl[e["episode_id"]] != "growth:" + e["hidden"]["cluster"] for e in eps):
        raise Closed(f"{f}: clusters disagree with the GH-I episode file")
    summ = d / f"{label}__growth__growth_indep.summary.json"
    if summ.is_file():
        s = read_json(summ, seen)
        if s.get("episodes_sha256") != INDEP_EPISODES[1] or s.get("label") != label or s.get("family") != "growth":
            raise Closed(f"{summ}: episodes_sha256 / label / family disagree with the GH-I episode file and {label!r}")
    return {k: bool(v) for k, v in got.items()}, f


def indep_episodes(seen):
    data = SR.read_file(INDEP_EPISODES[0], seen)
    if hashlib.sha256(data).hexdigest() != INDEP_EPISODES[1]:
        raise Closed("GH-I episode file sha256 differs from the pin")
    return [json.loads(x) for x in data.decode().split("\n") if x.strip()]


def ghi_compare(name, eps, v3t, ref, ref_name, criterion_gates):
    o = AI.analyse(eps, {"base": ref, "V3": v3t, "JM": ref}, lambda e: True)
    d = o["V3-base"]
    lo, hi = d["ci95_paired_cluster"]
    return {"comparison": name, "n_cases": o["n"], "n_clusters": o["clusters"], "V3T": {"strict": o["strict_count"]["V3"], "rate": o["strict_rate"]["V3"]},
            ref_name: {"strict": o["strict_count"]["base"], "rate": o["strict_rate"]["base"]}, "point_diff_rate": d["diff"], "ci95_rate": [lo, hi],
            "discordant": {"V3T_only": d["discordant"]["V3_only"], f"{ref_name}_only": d["discordant"]["base_only"]},
            "bootstrap": {"B": AI.B, "rng": f"random.Random({AI.SEED})", "statistic": "analyze_indep.analyse (imported)"},
            "criterion": "fails iff the 95% upper bound < 0" if criterion_gates else "descriptive only",
            "pass": (not (hi < 0)) if criterion_gates else None}


def gate_c(a, seen, ctx):
    """ctx keeps the V3T vectors and case sets for the reported-only V3T - base rows."""
    res = {"gate": "(c) task sets: V3T - V3, 95% upper bound >= 0 on each of " + ", ".join(TASK_PARTS), "parts": {}, "comparator_sha256": {}}
    # growth dev challenge
    try:
        hid = SR.pinned("growth_dev_hidden", seen)
        ch = SR.pinned("growth_dev_challenge", seen)
        case_set = {r["case_id"] for r in ch}
        cluster_of = {h["case_id"]: h["cluster"] for h in hid}
        if len(case_set) != 56 or not case_set <= set(cluster_of):
            raise Closed("growth dev challenge cases do not match dev hidden")
        ft = SR.check_path(a.v3t_growth_dev) / f"{a.v3t_dev_label}_challenge.jsonl"
        v3t = SR.load_growth_dev(ft, case_set, seen)
        ctx["growth"] = (case_set, cluster_of, v3t)
        f3 = SR.check_path(a.v3_growth_dev) / f"{a.v3_dev_label}_challenge.jsonl"
        v3 = SR.load_growth_dev(f3, case_set, seen)
        res["comparator_sha256"]["growth_dev_challenge"] = {"file": str(f3), "sha256": seen[str(f3)]}
        res["parts"]["growth_dev_challenge"] = relabel(SR.compare(f"{a.v3t_dev_label} - {a.v3_dev_label} (growth dev challenge)",
                                                                  sorted(case_set), cluster_of, v3t, v3, "fail_if_hi_lt_0"))
    except Exception as e:  # noqa: BLE001
        res["parts"]["growth_dev_challenge"] = {"pass": False, "reason": why(e)}
    # CP dev pairs
    try:
        hid = {h["case_id"]: h for h in SR.pinned("cp_dev_hidden", seen)}
        for d, lab in ((a.v3_cp_dev, a.v3_dev_label), (a.v3t_cp_dev, a.v3t_dev_label)):
            if Path(SR.check_path(d)).name != f"{lab}_dev":
                raise Closed(f"{d}: directory name is not {lab}_dev (the CP phase)")
        v3t, _ = SR.load_cp_dev(a.v3t_cp_dev, f"{a.v3t_dev_label}_dev", hid, seen)
        ctx["cp"] = (hid, v3t)
        v3, man3 = SR.load_cp_dev(a.v3_cp_dev, f"{a.v3_dev_label}_dev", hid, seen)
        pairs = sorted(v3)
        res["comparator_sha256"]["cp_dev_manifest"] = {"dir": str(SR.check_path(a.v3_cp_dev)), "sha256": man3}
        res["parts"]["cp_dev"] = relabel(SR.compare(f"{a.v3t_dev_label} - {a.v3_dev_label} (CP dev pairs)", pairs, {p: p for p in pairs},
                                                    v3t, v3, "fail_if_hi_lt_0"))
    except Exception as e:  # noqa: BLE001
        res["parts"]["cp_dev"] = {"pass": False, "reason": why(e)}
    # GH-L, GH-X
    try:
        expect = SR.open_expect(seen)
        cluster_of = {c: v[1] for c, v in expect.items()}
        v3t, rt = SR.load_open(a.v3t_open, a.v3t_label, expect, seen)
        ctx["open"] = (expect, cluster_of, v3t)
        v3, r3 = SR.load_open(a.v3_open, a.v3_open_label, expect, seen)
        f3 = SR.check_path(a.v3_open) / f"{a.v3_open_label}__growth__growth.jsonl"
        res["comparator_sha256"]["open_growth"] = {"file": str(f3), "sha256": seen[str(f3)]}
        res["records_per_render"] = {"V3T": rt, "V3": r3}
        for hs in SR.OPEN_SETS:
            res["parts"][hs] = relabel(SR.compare(f"{a.v3t_label} - {a.v3_open_label} ({hs}, eval wording)", sorted(v3t[hs]), cluster_of,
                                                  v3t[hs], v3[hs], "fail_if_hi_lt_0"))
    except Exception as e:  # noqa: BLE001
        for hs in SR.OPEN_SETS:
            res["parts"][hs] = {"pass": False, "reason": why(e)}
    # GH-I
    try:
        eps = indep_episodes(seen)
        v3t, _ = load_indep(a.v3t_indep, a.v3t_label, eps, seen)
        ctx["indep"] = (eps, v3t)
        v3, f3 = load_indep(a.v3_indep, a.v3_indep_label, eps, seen)
        res["comparator_sha256"]["indep"] = {"file": str(f3), "sha256": seen[str(f3)]}
        res["parts"]["GH-I"] = ghi_compare(f"{a.v3t_label} - {a.v3_indep_label} (GH-I, all 288 episodes)", eps, v3t, v3, "V3", True)
    except Exception as e:  # noqa: BLE001
        res["parts"]["GH-I"] = {"pass": False, "reason": why(e)}
    reasons = [f"(c) {k}: " + res["parts"][k].get("reason", "95% upper bound of V3T - V3 < 0") for k in TASK_PARTS
               if res["parts"][k].get("pass") is not True]
    res["pass"], res["reasons"] = not reasons, reasons
    return res


# ---------------------------------------------------------------- reported only: V3T - base on the task sets
def reported_base(a, seen, ctx):
    out = {"note": "reported, never gated: V3T - base with the gate (c) statistics, criterion 'descriptive'", "parts": {}}
    given = {"growth_dev_challenge": a.base_growth_dev, "cp_dev": a.base_cp_dev, "GH-L": a.base_open, "GH-X": a.base_open, "GH-I": a.base_indep}
    for part, arg in given.items():
        if arg is None:
            out["parts"][part] = "unavailable: base comparator not given"
            continue
        try:
            if part == "growth_dev_challenge":
                case_set, cluster_of, v3t = ctx["growth"]
                f = SR.check_path(arg) / f"{a.base_dev_label}_challenge.jsonl"
                base = SR.load_growth_dev(f, case_set, seen)
                out["parts"][part] = relabel(SR.compare(f"{a.v3t_dev_label} - {a.base_dev_label} (growth dev challenge)", sorted(case_set),
                                                        cluster_of, v3t, base, "descriptive"), "V3T", "base")
            elif part == "cp_dev":
                hid, v3t = ctx["cp"]
                if Path(SR.check_path(arg)).name != f"{a.base_dev_label}_dev":
                    raise Closed(f"{arg}: directory name is not {a.base_dev_label}_dev (the CP phase)")
                base, _ = SR.load_cp_dev(arg, f"{a.base_dev_label}_dev", hid, seen)
                pairs = sorted(base)
                out["parts"][part] = relabel(SR.compare(f"{a.v3t_dev_label} - {a.base_dev_label} (CP dev pairs)", pairs, {p: p for p in pairs},
                                                        v3t, base, "descriptive"), "V3T", "base")
            elif part in SR.OPEN_SETS:
                expect, cluster_of, v3t = ctx["open"]
                base, _ = SR.load_open(arg, a.base_label, expect, seen)
                out["parts"][part] = relabel(SR.compare(f"{a.v3t_label} - {a.base_label} ({part}, eval wording)", sorted(v3t[part]), cluster_of,
                                                        v3t[part], base[part], "descriptive"), "V3T", "base")
            else:
                eps, v3t = ctx["indep"]
                base, _ = load_indep(arg, a.base_label, eps, seen)
                out["parts"][part] = ghi_compare(f"{a.v3t_label} - {a.base_label} (GH-I, all 288 episodes)", eps, v3t, base, "base", False)
        except KeyError:
            out["parts"][part] = "unavailable: the V3T side did not load (see gate (c))"
        except Exception as e:  # noqa: BLE001  (reported only: never gates)
            out["parts"][part] = f"unavailable: {why(e)}"
    return out


# ---------------------------------------------------------------- (d) checkpoint
def argv_adapter(argv):
    return argv[argv.index("--adapter") + 1] if isinstance(argv, list) and "--adapter" in argv[:-1] else None


def gate_d(a, seen):
    res = {"gate": f"(d) the last checkpoint ({LAST_STEP} = 3.0 passes), no selection: {CKPT}", "checks": {}}
    c = res["checks"]

    def check(name, fn):
        try:
            c[name] = bool(fn())
        except Exception as e:  # noqa: BLE001  (fail closed)
            c[name] = False
            res.setdefault("errors", {})[name] = why(e)
    man = {}
    ts = {}

    def _man():
        man.update(read_json(a.manifest, seen))
        sch = man["schedule"]
        return (man.get("sha256") == V3T_DATA_SHA and man.get("rows") == V3T_ROWS and sch["max_steps"] == LAST_STEP
                and sch["checkpoints"][-1] == LAST_STEP and sch["total_passes"] == 3.0 and sch["required_passes_actual"][-1] == 3.0)
    check("mix_manifest_last_step_3_passes", _man)

    def _ts():
        ts.update(read_json(a.train_summary, seen))
        r = ts["checkpoints"][str(LAST_STEP)]
        return (ts["max_steps"] == ts["global_step"] == LAST_STEP and r["passes"] == 3.0 and ts.get("rows") == V3T_ROWS
                and ts.get("seed") == 20261202 and max(int(k) for k in ts["checkpoints"]) == LAST_STEP)
    check("train_summary_last_step", _ts)

    def _ck():
        ck = read_json(a.checkpoint_json, seen)
        r = ts["checkpoints"][str(LAST_STEP)]
        return (ck.get("ok") is True and ck.get("path") == CKPT and ck.get("step") == LAST_STEP and ck.get("highest_on_disk") == LAST_STEP
                and ck.get("file_n_tensors") == r["n_tensors"] and abs(ck["file_lora_B_norm_sum"] - r["lora_B_norm_sum"]) <= 1e-9 * r["lora_B_norm_sum"])
    check("checkpoint_json_ok", _ck)

    def _spec():
        spec = read_json(a.eval_spec, seen)
        lab = a.v3t_label
        v3t_steps = [s["cmd"] for s in spec if any(lab in x for x in s["cmd"]) or "eval_v3t_check.py" in " ".join(s["cmd"])]
        if len(v3t_steps) != 7 or any(x.startswith(("LATEST:", "SELECTED:")) for cmd in v3t_steps for x in cmd):
            return False
        for cmd in v3t_steps:
            j = " ".join(cmd)
            if "eval_v3t_check.py" in j:
                ok = cmd[cmd.index("--run-dir") + 1] == RUN_DIR and cmd[cmd.index("--step") + 1] == str(LAST_STEP)
            elif "gen_tooluse_v3t.py" in j:
                ok = cmd[cmd.index("--v3t-run-dir") + 1] == RUN_DIR and cmd[cmd.index("--v3t-step") + 1] == str(LAST_STEP)
            else:
                ok = argv_adapter(cmd) == CKPT
            if not ok:
                return False
        return True
    check("eval_spec_names_checkpoint", _spec)

    def _tool():
        v = read_json(SR.check_path(a.tooluse_raw) / "validity.json", seen)
        ad = v["adapters"][a.v3t_label]
        return ad.get("path") == CKPT and ad.get("valid") is True and (v.get("v3t_last_checkpoint_check") or {}).get("is_last") is True
    check("tooluse_validity_adapter", _tool)

    def _g4():
        ad = read_json(a.g4_validity, seen)["adapters"][a.v3t_label]
        return ad.get("path") == CKPT and ad.get("valid") is True
    check("g4_validity_adapter", _g4)
    check("open_summary_adapter", lambda: read_json(SR.check_path(a.v3t_open) / f"{a.v3t_label}__growth__growth.summary.json", seen)
          .get("adapter") == CKPT)
    check("indep_summary_adapter", lambda: read_json(SR.check_path(a.v3t_indep) / f"{a.v3t_label}__growth__growth_indep.summary.json", seen)
          .get("adapter") == CKPT)
    check("growth_dev_meta_adapter", lambda: argv_adapter(read_json(SR.check_path(a.v3t_growth_dev) / f"meta_{a.v3t_dev_label}_challenge.json",
                                                                    seen).get("argv")) == CKPT)
    check("cp_dev_invocation_adapter", lambda: argv_adapter(read_json(SR.check_path(a.v3t_cp_dev) / "_invocation_shard0of1.json", seen)
                                                            .get("argv")) == CKPT)
    reasons = [f"(d) {k} failed" + (f": {res['errors'][k]}" if k in res.get("errors", {}) else "") for k, v in c.items() if not v]
    res["pass"], res["reasons"] = not reasons, reasons
    return res


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    for k in ("manifest", "train-summary", "checkpoint-json", "eval-spec", "tooluse-raw", "g4-json", "g4-validity", "v3t-growth-dev",
              "v3-growth-dev", "v3t-cp-dev", "v3-cp-dev", "v3t-open", "v3-open", "v3t-indep", "v3-indep"):
        ap.add_argument("--" + k, required=True)
    for k in ("base-growth-dev", "base-cp-dev", "base-open", "base-indep"):
        ap.add_argument("--" + k, help="reported only (V3T - base); never gates")
    for k, v in PREREG_LABELS.items():
        ap.add_argument("--" + k.replace("_", "-"), default=v, help=f"default {v}; any other value forces ship false")
    for k, v in BASE_LABELS.items():
        ap.add_argument("--" + k.replace("_", "-"), default=v, help=f"default {v}; reported-only comparator label")
    a = ap.parse_args()
    seen, ctx = {}, {}
    out = {"script": str(Path(__file__).resolve()), "script_sha256": sha(__file__), "argv": sys.argv,
           "date": subprocess.run(["date"], capture_output=True, text=True).stdout.strip(), "python": sys.version.split()[0],
           "numpy": np.__version__, "code_sha256": {**PINNED_CODE, ROOT + "/assay_lab/v3/guard.py": sha(ROOT + "/assay_lab/v3/guard.py"),
                                                    AT.__file__: sha(AT.__file__)},
           "spec": "PREREG_V3T_DRAFT.md §5 (a)-(d)", "ambiguities": AMBIGUITIES, "B": B, "seed": SEED}
    overrides = {k: getattr(a, k) for k, v in PREREG_LABELS.items() if getattr(a, k) != v}
    out["label_overrides"] = overrides
    gates = {}
    for name, fn in (("a", gate_a), ("b", gate_b), ("c", lambda a, seen: gate_c(a, seen, ctx)), ("d", gate_d)):
        try:
            gates[name] = fn(a, seen)
        except Exception as e:  # noqa: BLE001  (fail closed on anything unexpected)
            gates[name] = {"pass": False, "reasons": [f"({name}) unexpected error {e!r}"], "traceback": traceback.format_exc()}
    out["gates"] = gates
    try:
        out["reported_V3T_minus_base_task_sets"] = reported_base(a, seen, ctx)
    except Exception as e:  # noqa: BLE001  (reported only: never gates)
        out["reported_V3T_minus_base_task_sets"] = {"error": why(e)}
    reasons = [r for g in gates.values() for r in g.get("reasons", [])]
    if overrides:
        reasons.append(f"non-pre-registered labels {sorted(overrides)} (validation run): ship forced false")
    comp = gates["c"].get("comparator_sha256", {})
    out["comparator_pins"] = {}
    for k, pin in COMPARATOR_PINS.items():
        got = comp.get(k, {}).get("sha256")
        out["comparator_pins"][k] = {"pinned": pin, "got": got, "status": "unpinned (recorded only)" if pin is None else
                                     ("match" if got == pin else "MISMATCH")}
        if pin is not None and got != pin:
            reasons.append(f"V3 comparator {k} sha256 {got} != pinned {pin}: ship forced false")
    out["inputs_sha256"] = seen
    out["guard_refusals"] = guard.refusals()
    if guard.refusals():
        reasons.append(f"V3 guard refused {guard.refusals()} open(s)")
    out["gates_pass"] = {k: g.get("pass") is True for k, g in gates.items()}
    out["ship_v3t"] = bool(all(out["gates_pass"].values()) and not reasons)
    out["ship_reasons"] = reasons if not out["ship_v3t"] else []
    out["decision"] = ("V3T ships instead of V3" if out["ship_v3t"] else
                       "V3 ships, with the tool-use drop disclosed; V3T is reported (this result included)")
    text = json.dumps(out, indent=1, default=str)
    try:
        o = Path(a.out)
        o.parent.mkdir(parents=True, exist_ok=True)
        o.write_text(text)
    except Exception as e:  # noqa: BLE001
        print("SHIP_RULE_V3T_JSON_NOT_WRITTEN", repr(e))
        print(text)
        return 2
    summary = {"ship_v3t": out["ship_v3t"], "gates_pass": out["gates_pass"], "ship_reasons": out["ship_reasons"]}
    for s, x in gates["a"].get("sets", {}).items():
        for key, row in (("overall_ast", "V3T_minus_base"), ("irrelevance", "irrelevance_V3T_minus_base")):
            d = x.get(row) or {}
            if "hi" in d:
                summary[f"a.{s}.{key}"] = {"diff_pts": round(d["diff"], 2), "ci95_pts": [round(d["lo"], 2), round(d["hi"], 2)]}
        if "pass" in x:
            summary[f"a.{s}.pass"] = x["pass"]
    for p in TASK_PARTS:
        x = gates["c"].get("parts", {}).get(p, {})
        if "ci95_rate" in x:
            summary[f"c.{p}"] = {"V3T": x["V3T"]["strict"], "V3": x["V3"]["strict"], "n": x["n_cases"], "diff_rate": round(x["point_diff_rate"], 4),
                                 "ci95_rate": [round(v, 4) for v in x["ci95_rate"]], "pass": x["pass"]}
    print("SHIP_RULE_V3T", json.dumps(summary, indent=1))
    return 0 if out["ship_v3t"] else 1


if __name__ == "__main__":
    sys.exit(main())
