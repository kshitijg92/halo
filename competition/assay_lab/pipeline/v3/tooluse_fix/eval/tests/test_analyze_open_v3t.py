"""Synthetic test of eval/analyze_open_v3t.py. Every model output here is SYNTHETIC (seeded random strict flags written against the real
open kill / v2 / cp episode files, which are inputs, not outputs). No real V3 or base output is read: --v3-dir and --base-dir point into
work/open_test/<case>/, and the test asserts that every file the analyzer read is under that directory or is one of the three pinned
episode files. The analyzer runs in a subprocess through a wrapper that replaces COMPARATOR_PINS with the synthetic files' sha256; one
case keeps the real A1.4 pins.
Cases: identical (eval_wording arms equal, train_wording rows random per arm: every difference and interval exactly 0, so the render filter
holds), better (the analyzer's numbers equal a direct ship_rule_v3.paired_cluster_bootstrap call on the eval_wording arms; per-cell
blocks; 1-cluster cells give a point estimate), real_pins (all six MISMATCH, no comparison computed, exit 1), partial_v2 (V3T v2 short
by 10 episodes: v2 fails closed, kill and cp complete), wrong_adapter (V3T kill summary names checkpoint-2185: kill fails closed),
cluster_tampered (one V3 kill record's cluster changed, pin matching the tampered file: V3 arm unavailable on kill, base still compared).
Run: /workspace/participant/agentenv-posttraining-lab/.venv/bin/python -I -B eval/tests/test_analyze_open_v3t.py"""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

EVAL = Path(__file__).resolve().parents[1]
LANE = EVAL.parent
ROOT = Path("/workspace/participant/halo-assay-investigator")
V3 = ROOT / "assay_lab/v3"
PY = "/workspace/participant/agentenv-posttraining-lab/.venv/bin/python"
WORK = LANE / "work/open_test"
sys.path.insert(0, str(V3 / "eval"))
import ship_rule_v3 as SR  # noqa: E402
sys.path.insert(0, str(V3 / "envs"))
import _common as C  # noqa: E402

FAMS = ("kill", "v2", "cp")
EPF = {f: V3 / f"eval/open/{f}.jsonl" for f in FAMS}
EPS = {f: [json.loads(x) for x in EPF[f].read_text().splitlines() if x.strip()] for f in FAMS}
LABELS = {"V3T": "V3T_s20261202", "V3": "V3_s20261202_sel", "base": "base"}
CKPT = "/vol/runs/V3T_s20261202/checkpoint-2622"
EP_SHA = {f: hashlib.sha256(EPF[f].read_bytes()).hexdigest() for f in FAMS}
WRAP = f"""import sys, json
sys.path.insert(0, {str(EVAL)!r})
pins = json.loads(sys.argv[1]); del sys.argv[1]
import analyze_open_v3t as A
if pins is not None:
    A.COMPARATOR_PINS = {{tuple(k.split(':')): v for k, v in pins.items()}}
sys.argv[0] = A.__file__
sys.exit(A.main())"""


def p_strict(arm, e):
    p = {"V3T": 0.55, "V3": 0.5, "base": 0.2}[arm]
    return random.Random(f"{arm}:{e['episode_id']}").random() < p


def write_arm(d, arm, fam, fn, drop=0, mutate=None, adapter=CKPT):
    lab = LABELS[arm]
    rows = []
    ev_seen = 0
    for e in EPS[fam]:
        ev = e.get("render") == "eval_wording"
        if ev:
            ev_seen += 1
            if ev_seen <= drop:
                continue
        s = fn(arm, e)
        r = {"episode_id": e["episode_id"], "case_id": e["public"]["case_id"], "family": fam, "render": e.get("render"),
             "heldout_set": (e.get("axes") or {}).get("heldout_set"), "cluster": C.cluster_id(e),
             "strict": bool(s) if ev else random.Random(f"train:{arm}:{e['episode_id']}").random() < 0.5}
        rows.append(r)
    if mutate:
        mutate(rows)
    sub = d / arm
    sub.mkdir(parents=True, exist_ok=True)
    (sub / f"{lab}__{fam}__{fam}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (sub / f"{lab}__{fam}__{fam}.summary.json").write_text(json.dumps({"label": lab, "family": fam, "episodes_sha256": EP_SHA[fam],
                                                                       "adapter": adapter if arm == "V3T" else None}))


def build(case, fn, per=None):
    d = WORK / case
    shutil.rmtree(d, ignore_errors=True)
    for fam in FAMS:
        for arm in ("V3T", "V3", "base"):
            write_arm(d, arm, fam, fn, **(per or {}).get((arm, fam), {}))
    return d


def pins_of(d):
    return {f"{arm}:{fam}": hashlib.sha256((d / arm / f"{LABELS[arm]}__{fam}__{fam}.jsonl").read_bytes()).hexdigest()
            for arm in ("V3", "base") for fam in FAMS}


def run(d, pins="synthetic"):
    out = d / "OPEN.json"
    p_ = pins_of(d) if pins == "synthetic" else None
    p = subprocess.run([PY, "-I", "-B", "-c", WRAP, json.dumps(p_), "--v3t-dir", str(d / "V3T"), "--out", str(out),
                        "--v3-dir", str(d / "V3"), "--base-dir", str(d / "base")], capture_output=True, text=True)
    assert out.is_file(), p.stdout + p.stderr
    o = json.loads(out.read_text())
    allowed = {str(EPF[f]) for f in FAMS}
    for k in o["inputs_sha256"]:
        assert k.startswith(str(d) + "/") or k in allowed, f"read an unexpected file: {k}"
    assert o["guard_refusals"] == 0
    return p.returncode, o


def direct(fam, a_arm, b_arm, fn):
    ev = [e for e in EPS[fam] if e.get("render") == "eval_wording"]
    ids = sorted(e["public"]["case_id"] for e in ev)
    cl = {e["public"]["case_id"]: C.cluster_id(e) for e in ev}
    x = {e["public"]["case_id"]: int(fn(a_arm, e)) for e in ev}
    y = {e["public"]["case_id"]: int(fn(b_arm, e)) for e in ev}
    return SR.paired_cluster_bootstrap(ids, cl, x, y)


def main():
    res = {}
    same = lambda arm, e: p_strict("V3", e)  # noqa: E731
    rc, o = run(build("identical", same))
    assert rc == 0 and o["complete"] and o["comparator_pins_summary"] == "6 of 6 match", (rc, o.get("families"))
    for fam in FAMS:
        r = o["families"][fam]
        assert r["records_per_render"]["V3T"] == {"train_wording": r["n"], "eval_wording": r["n"]}, r["records_per_render"]
        for k in ("V3T_minus_V3", "V3T_minus_base"):
            assert r[k]["point_diff_rate"] == 0 and r[k]["ci95_rate"] == [0.0, 0.0], (fam, k, r[k]["ci95_rate"])
    assert (o["families"]["kill"]["n"], o["families"]["kill"]["clusters"]) == (100, 21)
    assert (o["families"]["v2"]["n"], o["families"]["v2"]["clusters"]) == (525, 61)
    assert (o["families"]["cp"]["n"], o["families"]["cp"]["clusters"]) == (300, 3)
    res["identical"] = "train_wording rows random per arm, eval_wording equal: every V3T - V3 / V3T - base difference and interval exactly 0"

    rc, o = run(build("better", p_strict))
    assert rc == 0 and o["complete"]
    for fam in FAMS:
        r = o["families"][fam]
        for ref in ("V3", "base"):
            dd = direct(fam, "V3T", ref, p_strict)
            got = r[f"V3T_minus_{ref}"]
            assert got["ci95_rate"] == dd["ci95_rate"] and got["point_diff_rate"] == dd["point_diff_rate"], (fam, ref)
            assert got["V3T"]["strict"] == dd["V3"]["strict"] and got[ref]["strict"] == dd["ref"]["strict"]
        assert r["rates"]["V3T"]["strict"] == sum(p_strict("V3T", e) for e in EPS[fam] if e.get("render") == "eval_wording")
    cells = o["families"]["v2"]["per_heldout_cell"]
    assert cells["VH:trainops:center1"]["V3T_minus_V3"]["ci95_rate"] == "point estimate (1 cluster)"
    assert isinstance(cells["VH:trainops:brca"]["V3T_minus_V3"]["ci95_rate"], list) and set(o["families"]["kill"]["per_heldout_cell"]) == {
        "MH:M1", "MH:M2", "MH:M3", "MH:M4"}
    res["better"] = "numbers equal a direct ship_rule_v3.paired_cluster_bootstrap on the eval_wording arms (6 comparisons); per-cell blocks; 1-cluster cells point-only"

    rc, o = run(WORK / "better", pins="real")
    assert rc == 1 and not o["complete"] and set(o["comparator_pin_status"].values()) == {"MISMATCH"}, o["comparator_pin_status"]
    for fam in FAMS:
        r = o["families"][fam]
        assert isinstance(r["V3T_minus_V3"], str) and isinstance(r["V3T_minus_base"], str) and set(r["rates"]) == {"V3T"}
    res["real_pins"] = "real A1.4 pins on synthetic comparators: 6 MISMATCH, no comparison computed, exit 1"

    rc, o = run(build("partial_v2", p_strict, {("V3T", "v2"): {"drop": 10}}))
    assert rc == 1 and not o["families"]["v2"]["complete"] and "515 of 525" in o["families"]["v2"]["reason"], o["families"]["v2"]
    assert o["families"]["kill"]["complete"] and o["families"]["cp"]["complete"]
    res["partial_v2"] = "V3T v2 short by 10: v2 fails closed (515 of 525); kill and cp complete"

    rc, o = run(build("wrong_adapter", p_strict, {("V3T", "kill"): {"adapter": "/vol/runs/V3T_s20261202/checkpoint-2185"}}))
    assert rc == 1 and "adapter" in o["families"]["kill"]["reason"] and o["families"]["v2"]["complete"] and o["families"]["cp"]["complete"]
    res["wrong_adapter"] = "V3T kill summary names checkpoint-2185: kill fails closed; v2 and cp complete"

    def tamper(rows):
        r = next(r for r in rows if r["render"] == "eval_wording")
        r["cluster"] = "kill:XXX"
    rc, o = run(build("cluster_tampered", p_strict, {("V3", "kill"): {"mutate": tamper}}))
    k = o["families"]["kill"]
    assert rc == 1 and "disagree with the episode file" in k["arm_status"]["V3"] and isinstance(k["V3T_minus_V3"], str)
    assert isinstance(k["V3T_minus_base"], dict) and o["comparator_pin_status"]["V3:kill"] != "match"
    res["cluster_tampered"] = "a V3 kill record's cluster changed (pin matching): V3 arm unavailable on kill; V3T - base still computed"
    print("ANALYZE OPEN TESTS OK:", json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
