"""Synthetic test of ship_rule_v3t_s2.py (the seed-2 validation run of the hashed ship_rule_v3t.py). Every model output here is SYNTHETIC:
the fixtures are tests/test_ship_rule_v3t.py's builders (imported unchanged, seed-2 constants set) and the tool-use files come from
eval/tests/mock_gen_tooluse_v3t_s2.py. No real V3, JM or base output is read (checked: every file the rule read is under the case
directory or is a pinned episode/cluster file, the frozen mix manifest or the seed-2 eval spec).
COMPARATOR_PINS are replaced with the synthetic comparators' sha256, as in the seed-1 test.
Cases: good (gates a, b, c pass on seed 2; (d) fails only on the seed literal; the wrapper's seed-2 recheck passes; ship forced false),
tool_drop_holdout ((a) fails on the holdout: the seed-2 arm is what (a) reads), seed1_summary (a seed-1 train summary fails the seed-2
recheck), seed1_spec (seed 1's eval spec fails (d) eval_spec_names_checkpoint: RUN_DIR is seed 2's), missing_label (refused).
Needs work/mockgen_s2/_synthetic_ok (run eval/tests/mock_gen_tooluse_v3t_s2.py first).
Run: /workspace/participant/agentenv-posttraining-lab/.venv/bin/python -I -B tests/test_ship_rule_v3t_s2.py"""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
import random  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_ship_rule_v3t as TS  # noqa: E402

LANE, ROOT, PY = TS.LANE, TS.ROOT, TS.PY
L2, L2A = "V3T_s20261203", "V3T_s20261203_A"
CK2 = f"/vol/runs/{L2}/checkpoint-2622"
SPEC2 = LANE / "eval/spec_eval_v3t_s2.json"
TS.V3T, TS.V3T_A, TS.CKPT = L2, L2A, CK2
TS.MOCK = LANE / "work/mockgen_s2/_synthetic_ok"
TS.WORK = LANE / "work/ship_rule_test_s2"
ALLOWED = (TS.PINNED_FILES - {str(LANE / "eval/spec_eval_v3t.json")}) | {str(SPEC2), str(LANE / "eval/spec_eval_v3t.json")}
WRAP = f"""import sys, json
sys.path.insert(0, {str(LANE)!r})
pins = json.loads(sys.argv[1]); del sys.argv[1]
import ship_rule_v3t_s2 as W
S = W.load()
S.COMPARATOR_PINS = pins
sys.argv[0] = W.__file__
sys.exit(W.run(S))"""


def build(case, fn, seed=20261203, **k):
    d = TS.build(case, fn, open_adapter=CK2, **k)
    ts = json.loads((d / "V3T_meta/train_summary.json").read_text())
    TS.wj(d / "V3T_meta/train_summary.json", dict(ts, seed=seed))
    return d


def run(d, spec=SPEC2, labels=True):
    out = d / "SHIP.json"
    args = ["--out", str(out), "--manifest", str(LANE / "V3T_SFT_MANIFEST.json"),
            "--train-summary", str(d / "V3T_meta/train_summary.json"), "--checkpoint-json", str(d / "CHECKPOINT_V3T.json"),
            "--eval-spec", str(spec), "--tooluse-raw", str(d / "tooluse"), "--g4-json", str(d / "g4/g4.json"),
            "--g4-validity", str(d / "regress/validity.json"), "--v3t-growth-dev", str(d / "growth_v3t"), "--v3-growth-dev", str(d / "growth_v3"),
            "--v3t-cp-dev", str(d / f"cp_v3t/{L2A}_dev"), "--v3-cp-dev", str(d / f"cp_v3/{TS.V3_A}_dev"), "--v3t-open", str(d / "open_v3t"),
            "--v3-open", str(d / "open_v3"), "--v3t-indep", str(d / "indep_v3t"), "--v3-indep", str(d / "indep_v3"),
            "--base-growth-dev", str(d / "growth_base"), "--base-cp-dev", str(d / "cp_base/base_A_dev"), "--base-open", str(d / "open_base"),
            "--base-indep", str(d / "indep_base")]
    if labels:
        args += ["--v3t-label", L2, "--v3t-dev-label", L2A]
    p = subprocess.run([PY, "-I", "-B", "-c", WRAP, json.dumps(TS.synthetic_pins(d)), *args], capture_output=True, text=True)
    if not labels:
        return p.returncode, p.stdout + p.stderr
    assert out.is_file(), p.stdout + p.stderr
    o = json.loads(out.read_text())
    for f in o["inputs_sha256"]:
        ff = f.rstrip("/")
        assert ff.startswith(str(d) + "/") or ff in ALLOWED, f"read an unexpected file: {f}"
    assert o["guard_refusals"] == 0 and all(v["status"] == "match" for v in o["comparator_pins"].values()), o["comparator_pins"]
    assert o["ship_v3t"] is False and sorted(o["label_overrides"]) == ["v3t_dev_label", "v3t_label"], o["label_overrides"]
    return p.returncode, o


def failing_d(o):
    return [k for k, v in o["gates"]["d"]["checks"].items() if not v]


def main():
    assert (TS.MOCK / "validity.json").is_file(), "run eval/tests/mock_gen_tooluse_v3t_s2.py first"
    better = lambda part, k: max(TS.s3(k), int(random.Random(f"b:{k}").random() < 0.3))  # noqa: E731
    res = {}

    rc, o = run(build("good", better))
    v = o["seed2_validation"]
    assert rc == 1 and o["gates_pass"] == {"a": True, "b": True, "c": True, "d": False}, o["gates_pass"]
    assert failing_d(o) == ["train_summary_last_step"], failing_d(o)
    assert v["train_summary_last_step_seed2"] and v["gate_d_seed2"] and v["gates_pass_seed2"] == {"a": True, "b": True, "c": True, "d": True}, v
    assert v["constants_set"]["CKPT"] == CK2 and v["constants_set"]["analyze_tooluse_v3t.V3T"] == L2
    for s in ("main", "holdout"):
        g = o["gates"]["a"]["sets"][s]
        assert g["model_status"][L2] == "ok" and g["model_status"]["base"] == "ok" and "missing" in g["V3_minus_base_descriptive"]["overall_ast"]
    assert all("ci95_rate" in o["gates"]["c"]["parts"][p] for p in TS_PARTS), o["gates"]["c"]["parts"].keys()
    assert all("ci95_rate" in o["reported_V3T_minus_base_task_sets"]["parts"][p] for p in TS_PARTS)
    res["good"] = "(a), (b), (c) pass on the seed-2 arm; (d) fails only train_summary_last_step (seed literal); seed-2 recheck passes; ship forced false"

    rc, o = run(build("tool_drop_holdout", better, tool="drop_holdout"))
    assert o["gates_pass"]["a"] is False and o["gates"]["a"]["sets"]["main"]["pass"] and not o["gates"]["a"]["sets"]["holdout"]["pass"]
    assert o["seed2_validation"]["gate_d_seed2"] is True
    res["tool_drop_holdout"] = "(a) fails on the holdout only (the seed-2 arm is the one (a) reads)"

    rc, o = run(build("seed1_summary", better, seed=20261202))
    assert failing_d(o) == [] and o["seed2_validation"]["train_summary_last_step_seed2"] is False and o["seed2_validation"]["gate_d_seed2"] is False
    res["seed1_summary"] = "a seed-1 train summary passes the literal check but fails the seed-2 recheck"

    rc, o = run(TS.WORK / "good", spec=LANE / "eval/spec_eval_v3t.json")
    assert "eval_spec_names_checkpoint" in failing_d(o) and o["seed2_validation"]["gate_d_seed2"] is False, failing_d(o)
    res["seed1_spec"] = "seed 1's eval spec fails (d) eval_spec_names_checkpoint (RUN_DIR / CKPT are seed 2's)"

    rc, txt = run(TS.WORK / "good", labels=False)
    assert rc != 0 and "is required (validation run)" in txt, txt[-500:]
    res["missing_label"] = "refused without --v3t-label V3T_s20261203 --v3t-dev-label V3T_s20261203_A"
    print("SHIP RULE S2 TESTS OK:", json.dumps(res, indent=1))


TS_PARTS = ("growth_dev_challenge", "cp_dev", "GH-L", "GH-X", "GH-I")

if __name__ == "__main__":
    main()
