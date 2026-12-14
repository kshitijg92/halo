"""Known-answer and fail-closed tests for assay_lab/v3/eval/ship_rule_v3.py.

V3 records are synthetic, built on the real dev / open case ids, cluster ids and episode ids, in the exact record schemas the runners write.
The JM reference is either synthetic (jm_dev="synthetic": every rule is computed, but the script must force ship false because the JM
s20261202 dev reference is pinned to the published files) or the published JM s20261202 dev outputs (jm_dev="real", the script's default
dirs; their per-case strict is read here only to build the identical-arms case). No V3 or open-set reference result is read.
Fixtures and per-test outputs go to ship_rule_test/work/ (regenerable; delete freely). Usage: <numpy python> -I -B test_ship_rule.py"""
import sys
sys.dont_write_bytecode = True
import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path("/workspace/participant/halo-assay-investigator")
LAB = ROOT / "assay_lab"
SCRIPT = LAB / "v3/eval/ship_rule_v3.py"
HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
FIX = WORK / "fixtures"
PY = sys.executable
OPEN_EPS = LAB / "v3/eval/open/growth.jsonl"
OPEN_SHA = "fd8a020a0f2f749648b8df86209350fa90f4c0f950d93dce1fb2da0b7ba36da8"
JM_GROWTH = LAB / "modal/results_jm/growth/JM_s20261202_A_challenge.jsonl"
JM_CP = LAB / "modal/results/cp/JM_s20261202_A_dev"

GD = [json.loads(x)["case_id"] for x in (ROOT / "overnight_assay/growth_stage0/dev/challenge.jsonl").read_text().split("\n") if x.strip()]
GHID = {h["case_id"]: h for h in (json.loads(x) for x in (ROOT / "overnight_assay/growth_stage0/dev/hidden.jsonl").read_text().split("\n") if x.strip())}
CPH = [json.loads(x) for x in (LAB / "cellpainting/cases/dev_hidden.jsonl").read_text().split("\n") if x.strip()]
EPS = [json.loads(x) for x in OPEN_EPS.read_text().split("\n") if x.strip()]
assert hashlib.sha256(OPEN_EPS.read_bytes()).hexdigest() == OPEN_SHA
# published JM s20261202 dev per-case strict (for the identical-arms case only)
JM_G = {r["case_id"]: int(r["strict"]) for r in (json.loads(x) for x in JM_GROWTH.read_text().split("\n") if x.strip())}
JM_C = {h["case_id"]: int(json.loads((JM_CP / f"{h['case_id']}.json").read_text())["score"]["strict"]) for h in CPH}
WEIRD = "line sep\u0085nel para"


def h01(*parts, p=0.5):
    """Deterministic pseudo-random 0/1 with P(1) ~ p."""
    x = int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16) / 2**32
    return int(x < p)


# ------------------------------------------------------------ fixture writers (runner schemas)
def w_growth_dev(d, label, f, weird=False):
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{label}_challenge.jsonl", "w") as fh:
        for i, c in enumerate(GD):
            s = bool(f(c))
            turns = [{"raw": WEIRD, "observation": "finished"}] if weird and i < 5 else []
            fh.write(json.dumps({"case_id": c, "turns": turns, "strict": s, "verdict_accuracy": s, "cost": 1, "actions": 1, "invalid_actions": 0},
                                separators=(",", ":"), ensure_ascii=False) + "\n")


def w_cp_dev(d, phase, f, drop=()):
    """f(pair_id, case_id) -> 0/1 member strict."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "_invocation_shard0of1.json").write_text("{}")
    for h in CPH:
        c = h["case_id"]
        if c in drop:
            continue
        s = int(f(h["pair_id"], c))
        (d / f"{c}.json").write_text(json.dumps({"case_id": c, "phase": phase, "split": "dev", "eval_set": "dev", "turns": [], "trajectory": [],
                                                 "score": {"strict": s, "verdict_accuracy": s}}))


def w_open(d, label, f, drop=(), mutate=None, dup=None, weird=False):
    """f(heldout_set, render, case_id) -> 0/1. Written as run_v3_eval.py does (ensure_ascii=False)."""
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, ep in enumerate(EPS):
        c = ep["public"]["case_id"]
        if (c, ep["render"]) in drop:
            continue
        s = bool(f(ep["axes"]["heldout_set"], ep["render"], c))
        r = {"episode_id": ep["episode_id"], "case_id": c, "pair_key": ep.get("pair_key"), "family": "growth", "split": ep.get("split"),
             "render": ep.get("render"), "heldout_set": ep["axes"]["heldout_set"], "cluster": "growth:" + ep["hidden"]["cluster"],
             "claim_type": ep["axes"].get("claim_type"), "gold_verdict": ep["hidden"]["verdict"], "pred_verdict": None, "strict": s,
             "verdict_accuracy": s, "invalid_actions": 0, "n_turns": 1 if weird else 0, "score": {"strict": s},
             "turns": [{"raw": WEIRD}] if weird else []}
        if mutate and (c, ep["render"]) == mutate[0]:
            r.update(mutate[1])
        rows.append(r)
        if dup and (c, ep["render"]) == dup:
            rows.append(dict(r))
    with open(d / f"{label}__growth__growth.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    (d / f"{label}__growth__growth.summary.json").write_text(json.dumps({"label": label, "family": "growth", "episodes_sha256": OPEN_SHA}))


def g4_doc(label="V3_s20261202", his=None, drop=(), err=None, g4_pass=None, B=10000, seed=20261204):
    """A g4_<label>.json as g4_regress_v3.py score writes it; his[bench] = V3_minus_base.hi (default 0.03, lo -0.03)."""
    his = his or {}
    bm = {}
    for b in ("mmlu", "arc", "gsm8k", "ifeval"):
        if b in drop:
            continue
        if b == err:
            bm[b] = {"error": "missing V3_s20261202 (IFEval needs ifeval_scores.json)"}
            continue
        hi = his.get(b, 0.03)
        nan = isinstance(hi, float) and math.isnan(hi)
        lo = float("nan") if nan else min(-0.03, hi)
        bm[b] = {"n": 400, "point": {"base": 0.7, "V3": 0.7}, "V3_minus_base": {"diff": 0.0, "lo": lo, "hi": hi, "reading": "x"},
                 "G4_block": bool((not nan) and hi < 0)}
    ok = all("error" not in v and not v["G4_block"] for v in bm.values()) and len(bm) == 4
    return {"run": "main_v3", "label": label, "B": B, "boot_seed": seed, "benchmarks": bm, "G4_pass": ok if g4_pass is None else g4_pass}


def scenario(name, v3f, jmf, jm_dev="real", cp_v3=None, cp_jm=None, **kw):
    """Writes V3 growth dev / CP dev / open / G4 and JM open (+ JM growth / CP dev when jm_dev == 'synthetic'). Returns the CLI args.
    v3f / jmf: f(set, render, id) -> 0/1, with set 'dev' (id = case_id), 'cp' (id = pair_id), or GH-L / GH-X (id = case_id)."""
    d = FIX / name
    shutil.rmtree(d, ignore_errors=True)
    w_growth_dev(d / "v3_growth", "V3_s20261202_A", lambda c: v3f("dev", "", c), weird=kw.get("weird", False))
    w_cp_dev(d / "v3_cp", "V3_s20261202_A_dev", cp_v3 or (lambda p, c: v3f("cp", "", p)), drop=kw.get("cp_drop", ()))
    w_open(d / "v3_open", "V3_s20261202_sel", v3f, drop=kw.get("open_drop", ()), mutate=kw.get("open_mutate"), dup=kw.get("open_dup"),
           weird=kw.get("weird", False))
    w_open(d / "jm_open", "JM_s20261202", jmf)
    (d / "g4").mkdir(parents=True, exist_ok=True)
    (d / "g4/g4_V3_s20261202.json").write_text(json.dumps(kw.get("g4", g4_doc())))
    args = {"--v3-growth-dev": d / "v3_growth", "--v3-cp-dev": d / "v3_cp", "--v3-open": d / "v3_open", "--jm-open": d / "jm_open",
            "--g4-json": d / "g4/g4_V3_s20261202.json"}
    if jm_dev == "synthetic":
        w_growth_dev(d / "jm_growth", "JM_s20261202_A", lambda c: jmf("dev", "", c))
        w_cp_dev(d / "jm_cp_root/JM_s20261202_A_dev", "JM_s20261202_A_dev", cp_jm or (lambda p, c: jmf("cp", "", p)))
        args.update({"--jm-growth-dev": d / "jm_growth", "--jm-cp-root": d / "jm_cp_root"})
    return args


def run(name, args, extra=()):
    out = WORK / "out" / f"{name}.json"
    cmd = [PY, "-I", "-B", str(SCRIPT), "--out", str(out)]
    for k, v in args.items():
        if v is not None:
            cmd += [k, str(v)]
    cmd += list(extra)
    p = subprocess.run(cmd, capture_output=True, text=True)
    if not out.is_file():
        raise AssertionError(f"{name}: no output JSON; rc={p.returncode}\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
    return p.returncode, json.loads(out.read_text())


def parts(o):
    r1, r2 = o["rules"]["rule1"].get("parts", {}), o["rules"]["rule2"].get("parts", {})
    return {"1a": r1.get("growth_dev_challenge", {}), "1b": r1.get("cp_dev", {}), "GH-L": r2.get("GH-L", {}), "GH-X": r2.get("GH-X", {})}


def ref_forced(o):
    return any("differs from the published files" in r for r in o["ship_reasons"])


# ------------------------------------------------------------ independent reference (loop over replicates, two separate rates)
def brute(case_ids, cluster_of, v3, ref, B=10_000, seed=20261204):
    labels = sorted({cluster_of[c] for c in case_ids})
    members = {lab: [c for c in case_ids if cluster_of[c] == lab] for lab in labels}
    draws = np.random.default_rng(seed).integers(0, len(labels), size=(B, len(labels)))
    d = np.empty(B)
    for b in range(B):
        sv = sr = n = 0
        for k in draws[b]:
            for c in members[labels[k]]:
                sv += v3[c]
                sr += ref[c]
                n += 1
        d[b] = sv / n - sr / n
    return [float(x) for x in np.percentile(d, [2.5, 97.5])]


RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append({"test": name, "pass": bool(cond), "detail": detail})
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)


def main():
    shutil.rmtree(WORK / "out", ignore_errors=True)
    shutil.rmtree(FIX, ignore_errors=True)
    one, zero = (lambda s, r, c: 1), (lambda s, r, c: 0)
    rand = lambda s, r, c: h01("base", s, c, p=0.5)  # noqa: E731
    pair_of = {h["case_id"]: h["pair_id"] for h in CPH}

    # T1 identical arms (V3 dev = the published JM s20261202 dev outcomes, case by case; open: same random pattern on both arms)
    #    -> every interval exactly [0, 0]; rule 1 passes (hi == 0 is not < 0); GH-L and GH-X fail; ship false
    v31 = lambda s, r, c: JM_G[c] if s == "dev" else rand(s, r, c)  # noqa: E731
    rc, o = run("T1_identical", scenario("T1", v31, rand, cp_v3=lambda p, c: JM_C[c]))
    P = parts(o)
    check("T1 identical: all four intervals exactly [0.0, 0.0]", all(P[k].get("ci95_rate") == [0.0, 0.0] for k in P),
          json.dumps({k: P[k].get("ci95_rate") for k in P}))
    check("T1 identical: point diffs exactly 0; raw counts = JM's published 38 / 155", all(P[k].get("point_diff_rate") == 0.0 for k in P)
          and P["1a"]["ref"]["strict"] == 38 and P["1a"]["V3"]["strict"] == 38 and P["1b"]["ref"]["strict"] == 155 and P["1b"]["V3"]["strict"] == 155)
    check("T1 identical: rule1 pass, GH-L fail, GH-X fail, rule3 pass, ship false, exit 1",
          o["rules_pass"] == {"rule1": True, "rule2": False, "rule3": True} and P["GH-L"]["pass"] is False and P["GH-X"]["pass"] is False
          and o["ship"] is False and rc == 1, json.dumps(o["rules_pass"]))
    check("T1 identical: 300/300 eval-wording cases in 6/9 clusters, dev 56 in 8 clusters, CP 160 pairs",
          P["GH-L"]["n_cases"] == 300 and P["GH-X"]["n_cases"] == 300 and P["GH-L"]["n_clusters"] == 6 and P["GH-X"]["n_clusters"] == 9
          and P["1a"]["n_cases"] == 56 and P["1a"]["n_clusters"] == 8 and P["1b"]["n_cases"] == 160 and P["1b"]["n_clusters"] == 160)
    check("T1: the published JM s20261202 dev reference matches its pins",
          all(v["match"] for v in o["rules"]["rule1"]["jm_reference_pinned"].values()) and len(o["rules"]["rule1"]["jm_reference_pinned"]) == 2)

    # T2a large positive shift, exact (synthetic JM: V3 all strict, JM none) -> every replicate diff = 1 -> interval [1, 1] on all four;
    #     all rules pass, but the synthetic JM dev reference is not the published one -> ship forced false
    rc, o = run("T2a_pos_exact_synth", scenario("T2a", one, zero, jm_dev="synthetic"))
    P = parts(o)
    check("T2a +shift exact: all four intervals [1.0, 1.0]", all(P[k].get("ci95_rate") == [1.0, 1.0] for k in P),
          json.dumps({k: P[k].get("ci95_rate") for k in P}))
    check("T2a +shift exact: all rules pass; ship forced false by the JM reference pin, exit 1",
          all(o["rules_pass"].values()) and o["ship"] is False and ref_forced(o) and rc == 1, "; ".join(o["ship_reasons"]))

    # T2 large positive shift with the published JM dev reference: V3 all strict -> ship true (the base for T5-T10)
    base2 = scenario("T2", one, zero)
    rc, o = run("T2_pos_real_ref", base2)
    P = parts(o)
    check("T2 +shift: all rules pass, ship true, exit 0", o["ship"] is True and rc == 0 and all(o["rules_pass"].values()),
          json.dumps(o["ship_reasons"]))
    check("T2 +shift: raw counts (V3 56 vs JM 38; 160 vs 155; open 300 vs 0) and open intervals [1, 1]",
          P["1a"]["V3"]["strict"] == 56 and P["1a"]["ref"]["strict"] == 38 and P["1b"]["V3"]["strict"] == 160 and P["1b"]["ref"]["strict"] == 155
          and P["GH-L"]["ci95_rate"] == [1.0, 1.0] and P["GH-X"]["ci95_rate"] == [1.0, 1.0] and P["1a"]["ci95_rate"][0] > 0,
          json.dumps({k: [round(x, 4) for x in P[k]["ci95_rate"]] for k in P}))
    check("T2: A1.4 listed as an external blocker; numpy/python versions recorded",
          any("A1.4" in x for x in o["external_blockers_not_evaluated"]) and o.get("numpy") and o.get("python"))

    # T3 realistic positive shift (synthetic JM ~45% strict; V3 = JM plus ~half its failures); intervals vs the brute-force reference
    jm3 = lambda s, r, c: h01("jm", s, c, p=0.45)  # noqa: E731
    v33 = lambda s, r, c: max(jm3(s, r, c), h01("up", s, c, p=0.5))  # noqa: E731
    rc, o = run("T3_pos_real", scenario("T3", v33, jm3, jm_dev="synthetic"))
    P = parts(o)
    check("T3 +shift: GH-L lo > 0, GH-X lo > 0, all rules pass", P["GH-L"]["ci95_rate"][0] > 0 and P["GH-X"]["ci95_rate"][0] > 0
          and all(o["rules_pass"].values()), json.dumps({k: [round(x, 4) for x in P[k]["ci95_rate"]] for k in P}))
    ev = {ep["public"]["case_id"]: (ep["axes"]["heldout_set"], ep["hidden"]["cluster"]) for ep in EPS if ep["render"] == "eval_wording"}
    for hs in ("GH-L", "GH-X"):
        ids = sorted(c for c, v in ev.items() if v[0] == hs)
        ref = brute(ids, {c: ev[c][1] for c in ids}, {c: v33(hs, "", c) for c in ids}, {c: jm3(hs, "", c) for c in ids})
        got = P[hs]["ci95_rate"]
        check(f"T3 {hs}: interval equals the independent loop reference (|err| < 1e-12)", max(abs(a - b) for a, b in zip(got, ref)) < 1e-12,
              f"script {got} ref {ref}")
        pt = (sum(v33(hs, "", c) for c in ids) - sum(jm3(hs, "", c) for c in ids)) / len(ids)
        check(f"T3 {hs}: point estimate equals the full-sample rate difference", abs(P[hs]["point_diff_rate"] - pt) < 1e-15, f"{pt:.4f}")
    ref = brute(GD, {c: GHID[c]["cluster"] for c in GD}, {c: v33("dev", "", c) for c in GD}, {c: jm3("dev", "", c) for c in GD})
    check("T3 1a growth dev: interval equals the loop reference", max(abs(a - b) for a, b in zip(P["1a"]["ci95_rate"], ref)) < 1e-12,
          f"script {P['1a']['ci95_rate']} ref {ref}")
    pairs = sorted({h["pair_id"] for h in CPH})
    ref = brute(pairs, {p: p for p in pairs}, {p: v33("cp", "", p) for p in pairs}, {p: jm3("cp", "", p) for p in pairs})
    check("T3 1b CP dev: interval equals the loop reference", max(abs(a - b) for a, b in zip(P["1b"]["ci95_rate"], ref)) < 1e-12,
          f"script {P['1b']['ci95_rate']} ref {ref}")

    # T3b CP unit rule: a pair is strict only if both members are; one failing member per pair on V3 -> 0 units
    rc, o = run("T3b_cp_unit", scenario("T3b", one, one, jm_dev="synthetic", cp_v3=lambda p, c: int(not c.endswith("_x")), cp_jm=lambda p, c: 1))
    P = parts(o)
    check("T3b CP: pair strict iff both members strict (V3 0 of 160 units) -> [-1, -1], 1b fails", P["1b"]["V3"]["strict"] == 0
          and P["1b"]["ref"]["strict"] == 160 and P["1b"]["ci95_rate"] == [-1.0, -1.0] and P["1b"]["pass"] is False)

    # T4 large negative shift: V3 none, JM all -> [-1, -1]; rule 1 fails on both parts; rule 2 fails; ship false
    rc, o = run("T4_neg_exact", scenario("T4", zero, one, jm_dev="synthetic"))
    P = parts(o)
    check("T4 -shift: intervals [-1, -1], both rule-1 parts fail, rule2 fails, ship false, exit 1",
          all(P[k]["ci95_rate"] == [-1.0, -1.0] for k in P) and P["1a"]["pass"] is False and P["1b"]["pass"] is False
          and o["rules_pass"]["rule1"] is False and o["rules_pass"]["rule2"] is False and o["ship"] is False and rc == 1)
    # T4c negative shift against the published JM reference: V3 dev = JM minus 10 growth cases / 10 CP pairs -> rule 1 fails
    gfail = [c for c in GD if JM_G[c]][:10]
    jm_unit = {}
    for c, s in JM_C.items():
        jm_unit[pair_of[c]] = jm_unit.get(pair_of[c], 1) & s
    cfail = sorted(p for p, s in jm_unit.items() if s)[:10]
    v34c = lambda s, r, c: (0 if c in gfail else JM_G[c]) if s == "dev" else 1  # noqa: E731
    rc, o = run("T4c_neg_real_ref", scenario("T4c", v34c, zero, cp_v3=lambda p, c: 0 if p in cfail else JM_C[c]))
    P = parts(o)
    check("T4c -10 cases vs the published JM: both rule-1 parts fail (hi < 0), ship false",
          P["1a"]["ci95_rate"][1] < 0 and P["1b"]["ci95_rate"][1] < 0 and P["1a"]["pass"] is False and P["1b"]["pass"] is False
          and P["1a"]["V3"]["strict"] == 28 and P["1b"]["V3"]["strict"] == 145 and o["ship"] is False,
          json.dumps({k: [round(x, 4) for x in P[k]["ci95_rate"]] for k in ("1a", "1b")}))

    # T4b noise on GH-X only (V3 = JM with ~15% of outcomes flipped both ways): GH-X lo < 0 < hi passes; GH-L identical fails
    jm4 = lambda s, r, c: h01("jm", s, c, p=0.5)  # noqa: E731
    v34 = lambda s, r, c: (jm4(s, r, c) ^ h01("flip", s, c, p=0.15)) if s == "GH-X" else jm4(s, r, c)  # noqa: E731
    rc, o = run("T4b_straddle", scenario("T4b", v34, jm4, jm_dev="synthetic"))
    P = parts(o)
    lo, hi = P["GH-X"]["ci95_rate"]
    check("T4b straddle: GH-X lo < 0 < hi passes; GH-L [0, 0] fails; ship false",
          lo < 0 < hi and P["GH-X"]["pass"] is True and P["GH-L"]["ci95_rate"] == [0.0, 0.0] and P["GH-L"]["pass"] is False and o["ship"] is False,
          json.dumps({k: [round(x, 4) for x in P[k]["ci95_rate"]] for k in ("GH-L", "GH-X")}))

    # T5 missing inputs (each alone, on the all-pass T2 inputs): omitted, and given but absent -> that rule fails, ship false
    rule_of = {"--v3-growth-dev": "rule1", "--jm-growth-dev": "rule1", "--v3-cp-dev": "rule1", "--jm-cp-root": "rule1", "--v3-open": "rule2",
               "--jm-open": "rule2", "--g4-json": "rule3"}
    for k, rule in rule_of.items():
        for mode in ("omitted", "nonexistent"):
            if mode == "omitted" and k in ("--jm-growth-dev", "--jm-cp-root"):
                continue  # these default to the published JM dirs
            a = dict(base2)
            a[k] = None if mode == "omitted" else FIX / "does_not_exist" / "x"
            rc, o = run(f"T5_{k.strip('-')}_{mode}", a)
            others = [r for r in ("rule1", "rule2", "rule3") if r != rule]
            check(f"T5 missing {k} ({mode}): {rule} fails closed, other rules pass, ship false, exit 1",
                  o["rules_pass"][rule] is False and all(o["rules_pass"][r] for r in others) and o["ship"] is False and rc == 1,
                  "; ".join(o["ship_reasons"])[:160])

    # T6 G4 variants
    for nm, doc in (("benchmark_missing", g4_doc(drop=("ifeval",))), ("benchmark_error", g4_doc(err="ifeval")),
                    ("drop_hi_lt_0", g4_doc(his={"gsm8k": -0.001})), ("hi_nan", g4_doc(his={"arc": float("nan")})),
                    ("G4_pass_false_in_file", g4_doc(g4_pass=False)), ("G4_pass_true_but_drop", g4_doc(his={"mmlu": -0.01}, g4_pass=True)),
                    ("wrong_label", g4_doc(label="V3_s20261203")), ("wrong_B", g4_doc(B=2000)), ("not_json", None)):
        a = dict(base2)
        p = FIX / "T6" / f"g4_{nm}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc, allow_nan=True) if doc is not None else "{not json")
        a["--g4-json"] = p
        rc, o = run(f"T6_g4_{nm}", a)
        check(f"T6 G4 {nm}: rule3 fails closed, ship false", o["rules_pass"]["rule3"] is False and o["ship"] is False
              and o["rules_pass"]["rule1"] and o["rules_pass"]["rule2"], "; ".join(o["rules"]["rule3"]["reasons"])[:160])
    a = dict(base2)
    p = FIX / "T6" / "g4_hi_exactly_0.json"
    p.write_text(json.dumps(g4_doc(his={"mmlu": 0.0})))
    a["--g4-json"] = p
    rc, o = run("T6_g4_hi_exactly_0", a)
    check("T6 G4 hi exactly 0: not < 0, rule3 passes, ship true", o["rules_pass"]["rule3"] is True and o["ship"] is True)

    # T7 open-set integrity (V3 all strict, JM none, published JM dev reference)
    gx = next(ep["public"]["case_id"] for ep in EPS if ep["render"] == "eval_wording" and ep["axes"]["heldout_set"] == "GH-X")
    for nm, kw in (("drop_one_eval_case", {"open_drop": {(gx, "eval_wording")}}),
                   ("cluster_tampered", {"open_mutate": ((gx, "eval_wording"), {"cluster": "growth:XXX"})}),
                   ("heldout_set_tampered", {"open_mutate": ((gx, "eval_wording"), {"heldout_set": "GH-L"})}),
                   ("episode_id_tampered", {"open_mutate": ((gx, "eval_wording"), {"episode_id": "x"})}),
                   ("strict_not_bool", {"open_mutate": ((gx, "eval_wording"), {"strict": "yes"})}),
                   ("duplicate_record", {"open_dup": (gx, "eval_wording")})):
        rc, o = run(f"T7_open_{nm}", scenario(f"T7_{nm}", one, zero, **kw))
        check(f"T7 open {nm}: rule2 fails closed, ship false", o["rules_pass"]["rule2"] is False and o["ship"] is False
              and o["rules_pass"]["rule1"] and o["rules_pass"]["rule3"], "; ".join(o["rules"]["rule2"]["reasons"])[-140:])
    rc, o = run("T7_open_train_wording_missing", scenario("T7_tw", one, zero, open_drop={(gx, "train_wording")}))
    check("T7 open: a missing train_wording record does not gate (rule 2 reads eval_wording only)", o["ship"] is True)
    d = FIX / "T7_summary"
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(FIX / "T2", d)
    (d / "v3_open/V3_s20261202_sel__growth__growth.summary.json").write_text(json.dumps({"label": "V3_s20261202_sel", "family": "growth",
                                                                                         "episodes_sha256": "0" * 64}))
    rc, o = run("T7_open_summary_wrong_episodes", {k: Path(str(v).replace("/T2/", "/T7_summary/")) for k, v in base2.items()})
    check("T7 open: summary.json naming another episode file fails closed", o["rules_pass"]["rule2"] is False and o["ship"] is False)

    # T8 CP dev integrity
    rc, o = run("T8_cp_member_missing", scenario("T8", one, zero, cp_drop={CPH[0]["case_id"]}))
    check("T8 CP member missing: 1b fails closed, 1a passes, ship false", o["rules_pass"]["rule1"] is False and o["ship"] is False
          and parts(o)["1b"].get("pass") is False and parts(o)["1a"].get("pass") is True, "; ".join(o["ship_reasons"])[-140:])
    a = dict(base2)
    a["--v3-cp-dev"] = JM_CP  # right schema, wrong phase label
    rc, o = run("T8_cp_wrong_phase", a)
    check("T8 CP wrong phase (the JM dir passed as V3): rule1 fails closed", o["rules_pass"]["rule1"] is False and o["ship"] is False,
          "; ".join(o["ship_reasons"])[-140:])

    # T9 label override on all-pass data -> ship forced false (validation mode)
    d = FIX / "T9"
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(FIX / "T2", d)
    (d / "v3_growth/V3_s20261202_A_challenge.jsonl").rename(d / "v3_growth/G198_s20261202_A_challenge.jsonl")
    rc, o = run("T9_label_override", {k: Path(str(v).replace("/T2/", "/T9/")) for k, v in base2.items()}, ["--v3-growth-label", "G198_s20261202_A"])
    check("T9 label override: all rules pass but ship forced false", all(o["rules_pass"].values()) and o["ship"] is False and rc == 1
          and o["label_overrides"] == {"v3_growth_label": "G198_s20261202_A"})

    # T10 a path containing 'final' is refused before any open
    a = dict(base2)
    a["--v3-open"] = FIX / "final_x"
    rc, o = run("T10_refused_path", a)
    check("T10 'final' path refused: rule2 fails closed, no guard refusal needed", o["rules_pass"]["rule2"] is False and o["ship"] is False
          and "refused path" in " ".join(o["rules"]["rule2"]["reasons"]) and o["guard_refusals"] == 0)

    # T11 determinism: the same inputs twice give identical rule blocks
    rc1, o1 = run("T11_a", scenario("T11", v33, jm3, jm_dev="synthetic"))
    rc2, o2 = run("T11_b", scenario("T11", v33, jm3, jm_dev="synthetic"))
    check("T11 deterministic rules output", json.dumps(o1["rules"], sort_keys=True) == json.dumps(o2["rules"], sort_keys=True))

    # T12 U+2028 / U+0085 / U+2029 inside model text (ensure_ascii=False, as the runners write) parse as one record each
    rc, o = run("T12_unicode_separators", scenario("T12", one, zero, weird=True))
    check("T12 unicode line separators inside records: parsed, ship true", o["ship"] is True and rc == 0, "; ".join(o["ship_reasons"])[:200])

    # T13 descriptive rows never gate: a valid extra JM seed + base, a malformed DIR=LABEL, a missing dir
    d = FIX / "T13"
    shutil.rmtree(d, ignore_errors=True)
    w_open(d / "jm03", "JM_s20261203", rand)
    w_open(d / "base", "base", zero)
    rc, o = run("T13_descriptive", base2, ["--jm-open-extra", f"{d / 'jm03'}=JM_s20261203", "--jm-open-extra", "no_equals_sign",
                                           "--jm-open-extra", f"{d / 'nope'}=JM_s20261204", "--base-open", str(d / "base")])
    ds = o["rules"]["rule2"]["descriptive"]
    check("T13 descriptive: JM s03 and base computed (pass None), bad/missing extras 'unavailable', ship still true",
          o["ship"] is True and ds["JM_s20261203"]["GH-L"]["pass"] is None and ds["base"]["GH-X"]["ci95_rate"] == [1.0, 1.0]
          and str(ds.get("no_equals_sign", "")).startswith("unavailable") and str(ds.get("JM_s20261204", "")).startswith("unavailable"),
          json.dumps({k: (v if isinstance(v, str) else "computed") for k, v in ds.items()}))

    # T14 the published JM 3-seed means are reproduced in the rule-1 descriptive block
    desc = o["rules"]["rule1"]["descriptive"]
    check("T14 descriptive JM 3-seed means 38.33 / 153.00 and old floors", abs(desc["growth_dev_challenge"]["JM_3seed_mean"] - 38.333333) < 1e-4
          and desc["cp_dev"]["JM_3seed_mean"] == 153.0 and desc["growth_dev_challenge"]["old_floor_would_hold"] is True
          and desc["cp_dev"]["old_floor_would_hold"] is True)

    n_fail = sum(not r["pass"] for r in RESULTS)
    (WORK / "test_results.json").write_text(json.dumps({"script_sha256": hashlib.sha256(SCRIPT.read_bytes()).hexdigest(), "n": len(RESULTS),
                                                        "failed": n_fail, "results": RESULTS}, indent=1))
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
