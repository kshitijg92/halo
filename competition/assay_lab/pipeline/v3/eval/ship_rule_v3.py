"""V3 ship rule (PREREG_V3.md §4 "Ship-rule statistic, pinned before any result" and §5, as amended by AMENDMENT_V3_A1.md A1.1 and
AMENDMENT_V3_A2.md). Written, and its sha256 recorded, before any V3 or reference result file was opened. Local CPU only, numpy.

DECISION (ship = rule 1 AND rule 2 AND rule 3 AND the pre-registered labels AND the published JM s20261202 dev reference (pinned
  sha256, see REF_PINNED); anything missing or malformed fails closed. A label override or a different JM dev reference still computes
  every rule but forces ship false: that is the validation mode used to replay published arms.)
  Rule 1 (A1.1, replaces §5 rule 1): no distinguishable regression on the existing dev sets, vs JM s20261202.
    1a growth dev challenge (56 cases): V3 - JM s20261202 strict rate, paired by case_id, 95% cluster bootstrap over the growth dev
       hidden.cluster units (overnight_assay/growth_stage0/dev/hidden.jsonl, 8 clusters). FAILS iff the upper bound is < 0.
    1b CP dev (160 matched pairs): V3 - JM s20261202 strict units (a pair is strict iff both its members are strict; pair = hidden
       pair_id of cellpainting/cases/dev_hidden.jsonl), paired by pair, 95% bootstrap over the 160 pairs. FAILS iff the upper bound < 0.
    Descriptive only: raw counts, V3 - JM 3-seed mean, and whether the old floors (>= 37 of 56, >= 147 of 160) would have held.
  Rule 2 (§5 rule 2 with §4's statistic): open held-out growth set, eval-wording render (record render == "eval_wording"),
    GH-L and GH-X separately (record heldout_set == "GH-L" / "GH-X"), V3 - JM s20261202 strict rate paired by case_id, 95% cluster
    bootstrap over hidden.cluster (GH-L: 6 cell lines; GH-X: 9 plates).
    GH-L PASSES iff the lower bound is > 0 ("excludes 0 on the positive side"). GH-X PASSES iff the upper bound is > 0.
    Descriptive only (A2; never part of the decision): V3 - JM s20261203/s20261204 and V3 - base, if their dirs are given.
  Rule 3 (§5 rule 3): G4, read from the JSON that g4_regress_v3.py score writes (<g4-dir>/g4_<label>.json). Passes iff mmlu, arc, gsm8k
    and ifeval are all present without "error", each V3_minus_base.hi is finite and not < 0, no G4_block is true, G4_pass is true,
    label == the V3 label, B == 10000 and boot_seed == 20261204. Any disagreement between these checks and G4_pass fails closed.
  Outside rules 1-3 and NOT evaluated here: A1.4 (V3 cannot ship until the user answers the M1 protocol-template question). The output
    lists it under external_blockers_not_evaluated; "ship": true means rules 1-3 hold, not that A1.4 is cleared.

STATISTIC (one function for every interval). Per cluster k: integer sums S_v3[k], S_ref[k] of per-case strict (0/1) and the case count
  N[k]. Clusters are sorted by label. rng = numpy.random.default_rng(20261204), a FRESH generator for every comparison;
  draws = rng.integers(0, K, size=(10000, K)) (K cluster indices with replacement per replicate); c[b, k] = times cluster k was drawn.
  Per replicate: rate_v3 = c.S_v3 / c.N, rate_ref = c.S_ref / c.N (both rates on the same draw, every case of the drawn clusters),
  diff = (c.S_v3 - c.S_ref) / c.N (integer subtraction first, algebraically equal to rate_v3 - rate_ref; identical arms give exactly 0.0).
  Interval = numpy.percentile(diff, [2.5, 97.5]) (numpy's default linear interpolation), unrounded for the threshold tests.
  Point estimate = full-sample rate difference. For CP each pair is its own cluster of size 1, so c.N == 160 on every draw.

INPUTS (local copies; every file read is listed with its sha256 in the output)
  --v3-growth-dev DIR   copy of /vol/out/v3/growth (spec_v3_s20261202 step 8): <DIR>/<--v3-growth-label>_challenge.jsonl
  --v3-cp-dev DIR       copy of /vol/out/cp/V3_s20261202_A_dev (step 11): <DIR>/<case_id>.json, records' phase == <--v3-cp-label>_dev
  --v3-open DIR         copy of /vol/out/v3/open/V3_s20261202 (step 13): <DIR>/<--v3-open-label>__growth__growth.jsonl
  --jm-open DIR         copy of /vol/out/v3/open/JM_s20261202 (spec_v3_open_refs_min step 4): <DIR>/<--jm-open-label>__growth__growth.jsonl
  --g4-json FILE        g4_<--g4-label>.json written by g4_regress_v3.py score
  --jm-growth-dev DIR   default assay_lab/modal/results_jm/growth: <DIR>/<--jm-label>_challenge.jsonl (+ s03/s04 for the 3-seed mean)
  --jm-cp-root DIR      default assay_lab/modal/results/cp: <DIR>/<--jm-label>_dev/<case_id>.json (+ s03/s04)
  Episode / cluster files are pinned by sha256 (PINNED below); the open set is the W7 output fd8a020a... named in PREREG_V3 §4.
  The JM s20261202 dev outputs (growth challenge file; CP dev member-file manifest) are pinned to the published files (REF_PINNED).
  The JM open-set reference cannot be pinned (it did not exist when this was written): it is trusted by path and label, its records are
  checked case by case against the pinned episode file, and its sha256 is recorded.
  Input paths (given or resolved) must not contain "final" or "/sealed/"; the V3 guard is installed and any refusal fails closed.
  Files are split on "\n" only (records may hold U+2028 / U+0085 inside model text, written with ensure_ascii=False).

AMBIGUITIES (resolved by the most literal reading; listed here and in the output JSON)
  A. Rate vs count. §4 pins "strict rate"; A1.1 says "strict" and points to §4's bootstrap. Both growth comparisons use the per-draw
     ratio (cases in drawn clusters vary in number). Each replicate's sign is the same on either scale, so a bound's sign can differ only
     when the percentile interpolates across 0 between two neighbouring order statistics. For CP the scales are proportional.
  B. RNG. "numpy default_rng(20261204)" is read as a fresh default_rng(20261204) for each comparison (rule 1a, 1b, 2 GH-L, 2 GH-X and
     each descriptive row), not one stream shared in sequence, so optional rows cannot move the ship numbers.
  C. The numpy call is not pinned by the prereg: integers(0, K, size=(B, K)) with clusters in sorted label order is used (the
     analyze_jm / analyze_regress / g4 convention). Percentile method: numpy default (linear).
  D. Bound exactly at 0. Rule 1 fails only if hi < 0 (hi == 0 passes); GH-L needs lo > 0 (lo == 0 fails); GH-X needs hi > 0
     (hi == 0 fails). Identical arms therefore pass rule 1 and fail rule 2.
  E. Per-case strict is the saved record field (growth: "strict"; CP: score.strict; open: "strict"), as analyze_jm.py used for the
     published JM tables (verify_jm_coordinator.py found 0 mismatches against a replay for JM). No replay through the env here.
  F. "Paired by pair" for CP: the unit is the hidden pair_id, strict iff both members are strict, as analyze_jm.py (and the "160 matched
     pairs" of A1.1). All 320 members must be present.
  G. Rule 2's comparison uses only eval_wording records; train_wording records are counted descriptively and never gate.
  H. A1.4 is a ship blocker outside rules 1-3 and is not evaluated (see above).

Usage: <numpy python> -I -B ship_rule_v3.py --out FILE --v3-growth-dev DIR --v3-cp-dev DIR --v3-open DIR --jm-open DIR --g4-json FILE
       [--jm-growth-dev DIR] [--jm-cp-root DIR] [--base-open DIR] [--jm-open-extra DIR=LABEL ...] [label overrides; any override
       forces ship false]. Exit 0 iff ship is true and the JSON was written to --out; 1 if ship is false; 2 if --out could not be
       written (the full JSON is then printed to stdout after the line SHIP_RULE_V3_JSON_NOT_WRITTEN)."""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3")
import guard  # noqa: E402  (V3 path guard: refuses Python-level opens of final / sealed / deny-listed paths)
guard.install()

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path("/workspace/participant/halo-assay-investigator")
LAB = ROOT / "assay_lab"
B = 10_000
SEED = 20261204
BENCHES = ("mmlu", "arc", "gsm8k", "ifeval")
OPEN_SETS = ("GH-L", "GH-X")
EVAL_RENDER = "eval_wording"
PINNED = {  # sha256 of the episode / cluster files the statistic depends on (read only; dev and open, never final or sealed)
    "growth_dev_hidden": (ROOT / "overnight_assay/growth_stage0/dev/hidden.jsonl",
                          "0dd26b448bcd161aeaf7062eb3a49102ca03356907738ea1f648a57437c090ea"),
    "growth_dev_challenge": (ROOT / "overnight_assay/growth_stage0/dev/challenge.jsonl",
                             "c8daa7caa3188c1201d92b1d7d38fa67790372b564451a209607611b602a35fb"),
    "cp_dev_hidden": (LAB / "cellpainting/cases/dev_hidden.jsonl",
                      "1b8ce7177bd594a1692a631d895b82774143411b323e83f8970d1e47ddf56b81"),
    "open_growth_episodes": (LAB / "v3/eval/open/growth.jsonl",
                             "fd8a020a0f2f749648b8df86209350fa90f4c0f950d93dce1fb2da0b7ba36da8"),
}
REF_PINNED = {  # the published JM s20261202 dev outputs (JM_RESULTS.md: challenge 38 of 56, CP dev 155 of 160)
    "growth_dev_challenge": "669ad41ec15106ab4e86f3115dfdf05daf88f1e60994d1aaf0cbdad4d1a7322f",  # results_jm/growth/JM_s20261202_A_challenge.jsonl
    "cp_dev_manifest": "d2680ae567f9bb9f47d30c95a61d42a5f949a96fdaea3dd0fc0dbb380cce75a6",  # results/cp/JM_s20261202_A_dev, 320 member files
}
PREREG_LABELS = {"v3_growth_label": "V3_s20261202_A", "v3_cp_label": "V3_s20261202_A", "jm_label": "JM_s20261202_A",
                 "v3_open_label": "V3_s20261202_sel", "jm_open_label": "JM_s20261202", "g4_label": "V3_s20261202"}
JM_SEED_LABELS = ("JM_s20261202_A", "JM_s20261203_A", "JM_s20261204_A")
OLD_FLOORS = {"growth_dev_challenge": 37, "cp_dev": 147}
PUBLISHED_JM_3SEED_MEAN = {"growth_dev_challenge": 38.33, "cp_dev": 153.00}  # PREREG_V3 §5 rule 1 (old text), JM_RESULTS.md
AMBIGUITIES = {
    "A_rate_vs_count": "growth intervals use the per-draw strict-rate difference (§4 'strict rate'); CP pairs: rate x 160 = units",
    "B_rng": "fresh numpy default_rng(20261204) per comparison, not one shared stream",
    "C_draw_call": "rng.integers(0, K, size=(10000, K)), clusters in sorted label order; numpy.percentile default (linear) at 2.5/97.5",
    "D_bound_at_zero": "rule 1 fails iff hi < 0 (hi == 0 passes); GH-L passes iff lo > 0; GH-X passes iff hi > 0",
    "E_strict_source": "saved per-record strict field, as analyze_jm.py; no env replay",
    "F_cp_unit": "CP unit = hidden pair_id, strict iff both members strict; all 320 members required",
    "G_render": "rule 2 uses eval_wording records only; train_wording counted descriptively",
    "H_A1.4": "A1.4 (M1 template question) blocks shipping outside rules 1-3 and is not evaluated here",
}


class Closed(Exception):
    """A fail-closed condition: the rule (or comparison) fails with this reason."""


# ---------------------------------------------------------------- file helpers
def check_path(p) -> Path:
    if p is None:
        raise Closed("input not given")
    s = str(p)
    r = os.path.realpath(s)
    for x in (s, r):
        if "final" in x or "/sealed/" in x:
            raise Closed(f"refused path (final or sealed): {s}")
    return Path(os.path.abspath(s))


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_file(p, seen):
    p = check_path(p)
    if not p.is_file():
        raise Closed(f"missing file: {p}")
    data = p.read_bytes()
    seen[str(p)] = hashlib.sha256(data).hexdigest()
    return data


def read_jsonl(p, seen):
    out = []
    for i, line in enumerate(read_file(p, seen).decode().split("\n")):
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError as e:
                raise Closed(f"{p}: line {i + 1} is not JSON ({e})")
    return out


def pinned(key, seen):
    p, want = PINNED[key]
    data = read_file(p, seen)
    got = hashlib.sha256(data).hexdigest()
    if got != want:
        raise Closed(f"{key} sha256 {got} != pinned {want}")
    return [json.loads(x) for x in data.decode().split("\n") if x.strip()]


def strict01(v, where):
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, int) and v in (0, 1):
        return v
    raise Closed(f"{where}: strict is {v!r}, not a bool or 0/1")


# ---------------------------------------------------------------- the statistic
def paired_cluster_bootstrap(case_ids, cluster_of, v3, ref, seed=SEED, b=B):
    """case_ids: the paired cases; cluster_of[c]: bootstrap cluster; v3[c], ref[c]: 0/1 strict. Returns point, interval, counts."""
    labels = sorted({cluster_of[c] for c in case_ids})
    k_of = {lab: i for i, lab in enumerate(labels)}
    K = len(labels)
    s_v3, s_ref, n = (np.zeros(K, dtype=np.int64) for _ in range(3))
    for c in case_ids:
        k = k_of[cluster_of[c]]
        s_v3[k] += v3[c]
        s_ref[k] += ref[c]
        n[k] += 1
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, K, size=(b, K))
    cnt = np.zeros((b, K), dtype=np.int64)
    for j in range(K):
        cnt[:, j] = (draws == j).sum(axis=1)
    num_v3, num_ref, den = cnt @ s_v3, cnt @ s_ref, cnt @ n
    if (den <= 0).any():
        raise Closed("a bootstrap draw has no cases")
    diff = (num_v3 - num_ref) / den
    if not np.isfinite(diff).all():
        raise Closed("non-finite bootstrap difference")
    lo, hi = (float(x) for x in np.percentile(diff, [2.5, 97.5]))
    N = int(n.sum())
    sv, sr = int(s_v3.sum()), int(s_ref.sum())
    per = ({lab: int(n[k_of[lab]]) for lab in labels} if K <= 50 else
           {"clusters_by_size": {str(s): int((n == s).sum()) for s in sorted(set(n.tolist()))}})
    return {"n_cases": N, "n_clusters": K, "cases_per_cluster": per,
            "V3": {"strict": sv, "n": N, "rate": sv / N}, "ref": {"strict": sr, "n": N, "rate": sr / N},
            "point_diff_rate": (sv - sr) / N, "point_diff_cases": sv - sr, "ci95_rate": [lo, hi],
            "ci95_cases_equiv_descriptive": [lo * N, hi * N],
            "mean_rate_over_draws": {"V3": float((num_v3 / den).mean()), "ref": float((num_ref / den).mean())},
            "bootstrap": {"B": b, "rng": f"numpy.random.default_rng({seed}) (fresh)", "draw": "integers(0, K, size=(B, K))",
                          "percentile": "numpy default linear, [2.5, 97.5]"}}


# ---------------------------------------------------------------- loaders
def load_growth_dev(path, case_set, seen):
    rows = read_jsonl(path, seen)
    out = {}
    for r in rows:
        c = r.get("case_id")
        if c in out:
            raise Closed(f"{path}: duplicate case_id {c}")
        out[c] = strict01(r.get("strict"), f"{path}:{c}")
    if set(out) != case_set:
        raise Closed(f"{path}: case set != the 56 growth dev challenge cases (got {len(out)}, "
                     f"{len(set(out) - case_set)} unexpected, {len(case_set - set(out))} missing)")
    return out


def load_cp_dev(d, phase, hid, seen):
    d = check_path(d)
    if not d.is_dir():
        raise Closed(f"missing directory: {d}")
    recs, files = {}, {}
    for p in sorted(d.glob("*.json")):
        if p.name.startswith("_"):
            continue
        r = json.loads(read_file(p, files).decode())
        if "score" not in r or r.get("case_id") not in hid:
            continue
        c = r["case_id"]
        if p.name != f"{c}.json":
            raise Closed(f"{p}: file name does not match case_id {c}")
        if r.get("phase") != phase:
            raise Closed(f"{p}: phase {r.get('phase')!r} != expected {phase!r}")
        if r.get("split") != "dev":
            raise Closed(f"{p}: split {r.get('split')!r} != 'dev'")
        recs[c] = strict01(r["score"].get("strict"), str(p))
    if set(recs) != set(hid):
        raise Closed(f"{d}: {len(recs)} of {len(hid)} CP dev members present")
    units = {}
    for c, h in hid.items():
        units.setdefault(h["pair_id"], []).append(recs[c])
    if len(units) != 160 or any(len(v) != 2 for v in units.values()):
        raise Closed(f"{d}: expected 160 pairs of 2 members")
    manifest = hashlib.sha256("".join(f"{files[k]}  {Path(k).name}\n" for k in sorted(files)).encode()).hexdigest()
    seen[str(d) + "/"] = {"files": len(files), "manifest_sha256": manifest, "per_file": {Path(k).name: v for k, v in sorted(files.items())}}
    return {u: int(all(v)) for u, v in units.items()}, manifest


def load_open(d, label, expect, seen):
    """expect: {case_id: (heldout_set, hidden.cluster, episode_id)} for the eval_wording render of the pinned open growth file."""
    d = check_path(d)
    f = d / f"{label}__growth__growth.jsonl"
    rows = read_jsonl(f, seen)
    summ = d / f"{label}__growth__growth.summary.json"
    if summ.is_file():
        s = json.loads(read_file(summ, seen).decode())
        if s.get("episodes_sha256") != PINNED["open_growth_episodes"][1]:
            raise Closed(f"{summ}: episodes_sha256 {s.get('episodes_sha256')} != the pinned open growth file")
        if s.get("label") != label or s.get("family") != "growth":
            raise Closed(f"{summ}: label/family {s.get('label')!r}/{s.get('family')!r} != {label!r}/'growth'")
    out = {hs: {} for hs in OPEN_SETS}
    renders = {}
    for r in rows:
        renders[r.get("render")] = renders.get(r.get("render"), 0) + 1
        if r.get("render") != EVAL_RENDER:
            continue
        c = r.get("case_id")
        if c not in expect:
            raise Closed(f"{f}: eval_wording case {c} is not in the open growth episode file")
        hs, cl, eid = expect[c]
        if r.get("heldout_set") != hs or r.get("cluster") != f"growth:{cl}" or r.get("episode_id") != eid or r.get("family") != "growth":
            raise Closed(f"{f}: case {c} heldout_set/cluster/episode_id/family disagree with the episode file")
        if c in out[hs]:
            raise Closed(f"{f}: duplicate eval_wording case {c}")
        out[hs][c] = strict01(r.get("strict"), f"{f}:{c}")
    for hs in OPEN_SETS:
        want = {c for c, v in expect.items() if v[0] == hs}
        if set(out[hs]) != want:
            raise Closed(f"{f}: {hs} eval_wording has {len(out[hs])} of {len(want)} expected cases")
    return out, renders


# ---------------------------------------------------------------- rules
def compare(name, case_ids, cluster_of, v3, ref, criterion):
    r = paired_cluster_bootstrap(case_ids, cluster_of, v3, ref)
    lo, hi = r["ci95_rate"]
    if criterion == "fail_if_hi_lt_0":
        ok, text = not (hi < 0), "fails iff the 95% upper bound < 0"
    elif criterion == "pass_if_lo_gt_0":
        ok, text = lo > 0, "passes iff the 95% lower bound > 0"
    elif criterion == "pass_if_hi_gt_0":
        ok, text = hi > 0, "passes iff the 95% upper bound > 0"
    else:
        ok, text = None, "descriptive only"
    return {"comparison": name, **r, "criterion": text, "pass": ok}


def why(e):
    return str(e) if isinstance(e, Closed) else f"unexpected error {e!r}"


def rule1(a, seen):
    res = {"rule": "A1.1 (replaces PREREG_V3 §5 rule 1)", "parts": {}, "descriptive": {}, "jm_reference_pinned": {}}
    reasons = []
    # 1a growth dev challenge
    try:
        hid = pinned("growth_dev_hidden", seen)
        ch = pinned("growth_dev_challenge", seen)
        case_set = {r["case_id"] for r in ch}
        cluster_of = {h["case_id"]: h["cluster"] for h in hid}
        if len(case_set) != 56 or not case_set <= set(cluster_of):
            raise Closed("growth dev challenge cases do not match dev hidden")
        jm_f = check_path(a.jm_growth_dev) / f"{a.jm_label}_challenge.jsonl"
        jm = load_growth_dev(jm_f, case_set, seen)
        got = seen[str(jm_f)]
        res["jm_reference_pinned"]["growth_dev_challenge"] = {"file": str(jm_f), "sha256": got, "pinned": REF_PINNED["growth_dev_challenge"],
                                                              "match": got == REF_PINNED["growth_dev_challenge"]}
        v3 = load_growth_dev(check_path(a.v3_growth_dev) / f"{a.v3_growth_label}_challenge.jsonl", case_set, seen)
        res["parts"]["growth_dev_challenge"] = compare(f"{a.v3_growth_label} - {a.jm_label} (growth dev challenge)", sorted(case_set),
                                                       cluster_of, v3, jm, "fail_if_hi_lt_0")
        seeds = {}
        for lab in JM_SEED_LABELS:
            try:
                seeds[lab] = sum(load_growth_dev(check_path(a.jm_growth_dev) / f"{lab}_challenge.jsonl", case_set, seen).values())
            except Exception as e:  # noqa: BLE001  (descriptive only: never gates)
                seeds[lab] = f"unavailable: {why(e)}"
        res["descriptive"]["growth_dev_challenge"] = desc_block(sum(v3.values()), 56, seeds, "growth_dev_challenge")
    except Exception as e:  # noqa: BLE001  (fail closed)
        res["parts"]["growth_dev_challenge"] = {"pass": False, "reason": why(e)}
    # 1b CP dev
    try:
        hid = {h["case_id"]: h for h in pinned("cp_dev_hidden", seen)}
        jm_d = check_path(a.jm_cp_root) / f"{a.jm_label}_dev"
        jm, man = load_cp_dev(jm_d, f"{a.jm_label}_dev", hid, seen)
        res["jm_reference_pinned"]["cp_dev_manifest"] = {"dir": str(jm_d), "sha256": man, "pinned": REF_PINNED["cp_dev_manifest"],
                                                         "match": man == REF_PINNED["cp_dev_manifest"]}
        v3, _ = load_cp_dev(a.v3_cp_dev, f"{a.v3_cp_label}_dev", hid, seen)
        pairs = sorted(jm)
        res["parts"]["cp_dev"] = compare(f"{a.v3_cp_label} - {a.jm_label} (CP dev pairs)", pairs, {p: p for p in pairs}, v3, jm,
                                         "fail_if_hi_lt_0")
        seeds = {}
        for lab in JM_SEED_LABELS:
            try:
                seeds[lab] = sum(load_cp_dev(check_path(a.jm_cp_root) / f"{lab}_dev", f"{lab}_dev", hid, seen)[0].values())
            except Exception as e:  # noqa: BLE001  (descriptive only: never gates)
                seeds[lab] = f"unavailable: {why(e)}"
        res["descriptive"]["cp_dev"] = desc_block(sum(v3.values()), 160, seeds, "cp_dev")
    except Exception as e:  # noqa: BLE001  (fail closed)
        res["parts"]["cp_dev"] = {"pass": False, "reason": why(e)}
    for k in ("growth_dev_challenge", "cp_dev"):
        if res["parts"][k].get("pass") is not True:
            reasons.append(f"rule 1 {k}: " + res["parts"][k].get("reason", "95% upper bound < 0"))
    res["pass"] = not reasons
    res["reasons"] = reasons
    return res


def desc_block(v3_count, n, seeds, key):
    ok = [v for v in seeds.values() if isinstance(v, int)]
    mean = sum(ok) / len(ok) if len(ok) == len(JM_SEED_LABELS) else None
    return {"V3_strict": v3_count, "of": n, "JM_per_seed": seeds, "JM_3seed_mean": mean,
            "V3_minus_JM_3seed_mean": (v3_count - mean) if mean is not None else None,
            "published_JM_3seed_mean": PUBLISHED_JM_3SEED_MEAN[key], "old_floor": OLD_FLOORS[key],
            "old_floor_would_hold": v3_count >= OLD_FLOORS[key], "note": "descriptive only (A1.1)"}


def open_expect(seen):
    eps = pinned("open_growth_episodes", seen)
    expect = {}
    for e in eps:
        if e.get("render") != EVAL_RENDER:
            continue
        c = e["public"]["case_id"]
        if c in expect:
            raise Closed(f"open episode file: duplicate eval_wording case {c}")
        expect[c] = ((e.get("axes") or {}).get("heldout_set"), e["hidden"]["cluster"], e["episode_id"])
    for hs, n in (("GH-L", 300), ("GH-X", 300)):
        if sum(v[0] == hs for v in expect.values()) != n:
            raise Closed(f"open episode file: {hs} eval_wording count != {n}")
    return expect


def rule2(a, seen):
    res = {"rule": "PREREG_V3 §5 rule 2 (§4 statistic; reference JM s20261202 per A2)", "parts": {}, "descriptive": {}}
    reasons = []
    try:
        expect = open_expect(seen)
        cluster_of = {c: v[1] for c, v in expect.items()}
        jm, jm_r = load_open(a.jm_open, a.jm_open_label, expect, seen)
        v3, v3_r = load_open(a.v3_open, a.v3_open_label, expect, seen)
        res["records_per_render"] = {"V3": v3_r, "JM_s20261202": jm_r}
        for hs, crit in (("GH-L", "pass_if_lo_gt_0"), ("GH-X", "pass_if_hi_gt_0")):
            ids = sorted(v3[hs])
            res["parts"][hs] = compare(f"{a.v3_open_label} - {a.jm_open_label} ({hs}, eval wording)", ids, cluster_of, v3[hs], jm[hs], crit)
        extras = [x for x in (a.jm_open_extra or [])] + ([f"{a.base_open}={a.base_open_label}"] if a.base_open else [])
        for x in extras:  # descriptive only: never gates
            d, _, lab = x.rpartition("=")
            try:
                if not d or not lab:
                    raise Closed(f"descriptive argument {x!r} is not DIR=LABEL")
                ref, _ = load_open(d, lab, expect, seen)
                res["descriptive"][lab] = {hs: compare(f"{a.v3_open_label} - {lab} ({hs}, eval wording)", sorted(v3[hs]), cluster_of,
                                                       v3[hs], ref[hs], "descriptive") for hs in OPEN_SETS}
            except Exception as e:  # noqa: BLE001
                res["descriptive"][lab or x] = f"unavailable: {why(e)}"
    except Exception as e:  # noqa: BLE001  (fail closed)
        for hs in OPEN_SETS:
            res["parts"].setdefault(hs, {"pass": False, "reason": why(e)})
    for hs in OPEN_SETS:
        if res["parts"][hs].get("pass") is not True:
            reasons.append(f"rule 2 {hs}: " + res["parts"][hs].get("reason", res["parts"][hs].get("criterion", "") + " not met"))
    res["pass"] = not reasons
    res["reasons"] = reasons
    return res


def rule3(a, seen):
    res = {"rule": "PREREG_V3 §5 rule 3 (G4, REGRESS pre-stated reading)", "benchmarks": {}}
    reasons = []
    try:
        g = json.loads(read_file(a.g4_json, seen).decode())
        if g.get("label") != a.g4_label:
            reasons.append(f"G4 label {g.get('label')!r} != {a.g4_label!r}")
        if g.get("B") != B or g.get("boot_seed") != SEED:
            reasons.append(f"G4 B/boot_seed {g.get('B')}/{g.get('boot_seed')} != {B}/{SEED}")
        bm = g.get("benchmarks") or {}
        bench_reasons = []
        for bench in BENCHES:
            v = bm.get(bench)
            if not isinstance(v, dict):
                bench_reasons.append(f"G4 {bench}: missing")
                res["benchmarks"][bench] = {"pass": False, "reason": "missing"}
                continue
            if "error" in v:
                bench_reasons.append(f"G4 {bench}: {v['error']}")
                res["benchmarks"][bench] = {"pass": False, "reason": v["error"]}
                continue
            d = v.get("V3_minus_base") or {}
            hi, lo = d.get("hi"), d.get("lo")
            fin = all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in (lo, hi))
            ok = fin and not (hi < 0) and v.get("G4_block") is False
            res["benchmarks"][bench] = {"V3_minus_base": d, "point": v.get("point"), "n": v.get("n"), "G4_block": v.get("G4_block"),
                                        "pass": ok}
            if not ok:
                bench_reasons.append(f"G4 {bench}: " + ("non-finite or missing interval" if not fin else
                                                        "95% upper bound < 0 (distinguishable drop)" if hi < 0 else "G4_block is not false"))
        reasons += bench_reasons
        mine = not bench_reasons
        res["G4_pass_in_file"] = g.get("G4_pass")
        if g.get("G4_pass") is not mine:
            reasons.append(f"G4_pass in file ({g.get('G4_pass')!r}) disagrees with the per-benchmark reading ({mine})")
    except Closed as e:
        reasons.append(f"G4: {e}")
    except Exception as e:  # noqa: BLE001  (unreadable / malformed JSON: fail closed)
        reasons.append(f"G4: unreadable or malformed JSON ({e!r})")
    res["pass"] = not reasons
    res["reasons"] = reasons
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--v3-growth-dev")
    ap.add_argument("--v3-cp-dev")
    ap.add_argument("--v3-open")
    ap.add_argument("--jm-open")
    ap.add_argument("--g4-json")
    ap.add_argument("--jm-growth-dev", default=str(LAB / "modal/results_jm/growth"))
    ap.add_argument("--jm-cp-root", default=str(LAB / "modal/results/cp"))
    ap.add_argument("--base-open", help="descriptive only")
    ap.add_argument("--base-open-label", default="base")
    ap.add_argument("--jm-open-extra", action="append", metavar="DIR=LABEL", help="descriptive only (JM s20261203/s20261204)")
    for k, v in PREREG_LABELS.items():
        ap.add_argument("--" + k.replace("_", "-"), default=v, help=f"default {v}; any other value forces ship false")
    a = ap.parse_args()
    seen = {}
    out = {"script": str(Path(__file__).resolve()), "script_sha256": sha(__file__), "guard_sha256": sha(ROOT / "assay_lab/v3/guard.py"),
           "argv": sys.argv, "date": subprocess.run(["date"], capture_output=True, text=True).stdout.strip(),
           "python": sys.version.split()[0], "numpy": np.__version__,
           "spec": "PREREG_V3.md §4 pinned statistic + §5 rules 2-3; AMENDMENT_V3_A1.md A1.1 rule 1; AMENDMENT_V3_A2.md (JM s20261202 only)",
           "ambiguities": AMBIGUITIES}
    overrides = {k: getattr(a, k) for k, v in PREREG_LABELS.items() if getattr(a, k) != v}
    out["label_overrides"] = overrides
    rules = {}
    for name, fn in (("rule1", rule1), ("rule2", rule2), ("rule3", rule3)):
        try:
            rules[name] = fn(a, seen)
        except Exception as e:  # noqa: BLE001  (fail closed on anything unexpected)
            rules[name] = {"pass": False, "reasons": [f"{name}: unexpected error {e!r}"], "traceback": traceback.format_exc()}
    out["rules"] = rules
    reasons = [r for v in rules.values() for r in v.get("reasons", [])]
    if overrides:
        reasons.append(f"non-pre-registered labels {sorted(overrides)} (validation run): ship forced false")
    refp = rules["rule1"].get("jm_reference_pinned") or {}
    off = sorted(k for k, v in refp.items() if not v.get("match"))
    if off:
        reasons.append(f"JM s20261202 dev reference {off} differs from the published files (validation run): ship forced false")
    out["inputs_sha256"] = seen
    out["guard_refusals"] = guard.refusals()
    if guard.refusals():
        reasons.append(f"V3 guard refused {guard.refusals()} open(s)")
    out["rules_pass"] = {k: v.get("pass") is True for k, v in rules.items()}
    out["ship"] = bool(all(out["rules_pass"].values()) and not reasons)
    out["ship_reasons"] = reasons if not out["ship"] else []
    out["ship_meaning"] = ("true iff PREREG_V3 §5 rules 1 (A1.1), 2 and 3 all hold, with the pre-registered labels and the published "
                           "JM s20261202 dev reference")
    out["external_blockers_not_evaluated"] = ["AMENDMENT_V3_A1 A1.4: V3 cannot ship until the user answers the M1 protocol-template "
                                              "(D2 templates vs bulk documents) question"]
    text = json.dumps(out, indent=1, default=str)
    try:
        o = Path(a.out)
        o.parent.mkdir(parents=True, exist_ok=True)
        o.write_text(text)
    except Exception as e:  # noqa: BLE001  (e.g. a guard-denied --out): print the decision instead of losing it
        print("SHIP_RULE_V3_JSON_NOT_WRITTEN", repr(e))
        print(text)
        return 2
    summary = {"ship": out["ship"], "rules_pass": out["rules_pass"], "ship_reasons": out["ship_reasons"]}
    for rk, parts in (("rule1", ("growth_dev_challenge", "cp_dev")), ("rule2", OPEN_SETS)):
        for p in parts:
            x = rules[rk].get("parts", {}).get(p, {})
            if "ci95_rate" in x:
                summary[f"{rk}.{p}"] = {"V3": x["V3"]["strict"], "ref": x["ref"]["strict"], "n": x["n_cases"],
                                        "diff_rate": round(x["point_diff_rate"], 4), "ci95_rate": [round(v, 4) for v in x["ci95_rate"]],
                                        "pass": x["pass"]}
    print("SHIP_RULE_V3", json.dumps(summary, indent=1))
    return 0 if out["ship"] else 1


if __name__ == "__main__":
    sys.exit(main())
