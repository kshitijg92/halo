"""ship_rule_v3t.py as a VALIDATION run on V3T seed 2 (AMENDMENT_V3T_A1 §A1.3). Local, CPU, numpy (the agentenv venv).
ship_rule_v3t.py (sha 9c55c419..., in PREREG_V3T.sha256) is imported UNCHANGED and run with its own main(). Its ship flag is forced
false by the label override (--v3t-label V3T_s20261203 --v3t-dev-label V3T_s20261203_A are required here) and carries no meaning:
seed 1 ships whatever seed 2 shows (A1.2, A1.3).
Three module constants name seed 1 and would make gates (a) and (d) test the wrong arm; this wrapper sets them for seed 2 before main():
  RUN_DIR /vol/runs/V3T_s20261202 -> /vol/runs/V3T_s20261203; CKPT -> /vol/runs/V3T_s20261203/checkpoint-2622;
  the tool-use analyzer's V3T label (analyze_tooluse_v3t.V3T, MODELS, COMPARISONS) -> V3T_s20261203 (eval/relabel_v3t.relabel_analyze).
One literal cannot be set from outside: gate (d)'s train_summary_last_step check requires seed == 20261202, so on seed 2 that one check
fails by construction. The wrapper records it and adds seed2_validation.train_summary_last_step_seed2: the same predicate with seed
20261203, and gate_d_seed2 = every other (d) check AND that one. The rule's own fields are left exactly as main() wrote them.
Usage (the full command is the "5 ship rule" entry of after_the_run in eval/spec_eval_v3t_s2.meta.json):
  python -I -B ship_rule_v3t_s2.py <every ship_rule_v3t.py argument> --v3t-label V3T_s20261203 --v3t-dev-label V3T_s20261203_A"""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
RULE, RULE_SHA = HERE / "ship_rule_v3t.py", "9c55c419883f1680e37b50ecaf87f558a4031c5ba9caf43132836113b75b0830"
LABEL, DEV_LABEL, SEED2 = "V3T_s20261203", "V3T_s20261203_A", 20261203
RUN_DIR2 = f"/vol/runs/{LABEL}"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load():
    """ship_rule_v3t imported unchanged, with the three seed-1 constants set for seed 2."""
    assert sha(RULE) == RULE_SHA, "ship_rule_v3t.py sha256 changed"
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE / "eval"))
    spec = importlib.util.spec_from_file_location("ship_rule_v3t", str(RULE))
    S = importlib.util.module_from_spec(spec)
    sys.modules["ship_rule_v3t"] = S
    spec.loader.exec_module(S)
    import relabel_v3t
    assert S.RUN_DIR == "/vol/runs/V3T_s20261202" and S.CKPT == "/vol/runs/V3T_s20261202/checkpoint-2622" and S.LAST_STEP == 2622
    S.RUN_DIR = RUN_DIR2
    S.CKPT = f"{RUN_DIR2}/checkpoint-{S.LAST_STEP}"
    relabel_v3t.relabel_analyze(S.AT, LABEL)
    return S


def run(S):
    argv = sys.argv[1:]
    for k, v in (("--v3t-label", LABEL), ("--v3t-dev-label", DEV_LABEL)):
        assert k in argv and argv[argv.index(k) + 1] == v, f"{k} {v} is required (validation run)"
    assert "final" not in " ".join(argv) and "/sealed/" not in " ".join(argv)
    out = Path(argv[argv.index("--out") + 1])
    ts_path = Path(argv[argv.index("--train-summary") + 1])
    rc = S.main()
    if not out.is_file():
        return rc
    o = json.loads(out.read_text())
    assert o["ship_v3t"] is False and o["label_overrides"].get("v3t_label") == LABEL, "validation run must be forced to ship false"
    d = o["gates"].get("d", {})
    checks = d.get("checks", {})
    try:
        ts = json.loads(ts_path.read_text())
        r = ts["checkpoints"][str(S.LAST_STEP)]
        ts2 = bool(ts["max_steps"] == ts["global_step"] == S.LAST_STEP and r["passes"] == 3.0 and ts.get("rows") == S.V3T_ROWS
                   and ts.get("seed") == SEED2 and max(int(k) for k in ts["checkpoints"]) == S.LAST_STEP)
        ts2_err = None
    except Exception as e:  # noqa: BLE001  (fail closed)
        ts2, ts2_err = False, repr(e)
    others = {k: v for k, v in checks.items() if k != "train_summary_last_step"}
    o["seed2_validation"] = {
        "wrapper": str(Path(__file__).resolve()), "wrapper_sha256": sha(__file__), "rule_sha256": RULE_SHA,
        "amendment": "AMENDMENT_V3T_A1.md §A1.3 (sha256 ac634da9...)",
        "meaning": "validation run on seed 2: ship_v3t is forced false by the label override and carries no meaning; seed 1 ships (A1.2)",
        "constants_set": {"RUN_DIR": S.RUN_DIR, "CKPT": S.CKPT, "analyze_tooluse_v3t.V3T": S.AT.V3T, "analyze_tooluse_v3t.MODELS": S.AT.MODELS},
        "literal_not_settable": "gate (d) train_summary_last_step requires seed == 20261202 (ship_rule_v3t.py line 355): fails on seed 2 by construction",
        "train_summary_last_step_seed2": ts2, **({"train_summary_last_step_seed2_error": ts2_err} if ts2_err else {}),
        "gate_d_other_checks_pass": bool(others) and all(others.values()),
        "gate_d_seed2": bool(others) and all(others.values()) and ts2,
        "gates_pass_seed2": {**o.get("gates_pass", {}), "d": bool(others) and all(others.values()) and ts2},
        "tooluse_V3_arm": "not run (A1.3: against base); the V3T - V3 tool-use rows read 'missing' by design"}
    out.write_text(json.dumps(o, indent=1, default=str))
    print("SEED2_VALIDATION", json.dumps({k: o["seed2_validation"][k] for k in ("train_summary_last_step_seed2", "gate_d_seed2", "gates_pass_seed2")}))
    return rc


def main():
    return run(load())


if __name__ == "__main__":
    sys.exit(main())
