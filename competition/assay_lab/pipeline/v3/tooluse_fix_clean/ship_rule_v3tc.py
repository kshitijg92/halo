"""ship_rule_v3t.py run on V3Tc (clean V3T) as a DESCRIPTIVE VALIDATION run. Local, CPU, numpy (the agentenv venv).
tooluse_fix/ship_rule_v3t.py (sha 9c55c419..., in PREREG_V3T.sha256) is imported UNCHANGED and run with its own main(). Its ship flag is
forced false by the label override (--v3t-label V3Tc_s20261202 --v3t-dev-label V3Tc_s20261202_A are required) and carries no meaning:
which model ships (V3T or V3Tc) is the user's decision (AMENDMENT_V3T_A3_DRAFT.md).
Module constants that name V3T's data and checkpoint, set here for V3Tc before main() (otherwise gates (a) and (d) test the wrong arm):
  V3T_DATA_SHA 437ab428... -> V3Tc's mix sha; V3T_ROWS 13984 -> 13791; LAST_STEP 2622 -> 2586; RUN_DIR -> /vol/runs/V3Tc_s20261202;
  CKPT -> /vol/runs/V3Tc_s20261202/checkpoint-2586; the tool-use analyzer's V3T label -> V3Tc_s20261202 (relabel_v3t.relabel_analyze,
  sha-pinned, unchanged). The seed literal in gate (d) (20261202) is V3Tc's seed too, so no check fails by construction.
--comparator v3  (default): gates (a)-(d) as written; gate (c) is V3Tc - V3 against V3 seed 1's pinned outputs.
--comparator v3t           : the same run with the V3 comparator arguments pointed at V3T seed 1's fetched outputs and the V3 labels set to
                             V3T's; gate (c)'s "V3T - V3" rows then read V3Tc - V3T (descriptive). The comparator pins (V3's files)
                             mismatch by design; recorded, not a finding.
Usage: python -I -B ship_rule_v3tc.py [--comparator v3|v3t] <every ship_rule_v3t.py argument> --v3t-label V3Tc_s20261202 --v3t-dev-label V3Tc_s20261202_A
(full commands: spec_eval_v3tc.meta.json "after_the_run")."""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path("/workspace/participant/halo-assay-investigator")
TF = ROOT / "assay_lab/v3/tooluse_fix"
HERE = Path(__file__).resolve().parent
RULE, RULE_SHA = TF / "ship_rule_v3t.py", "9c55c419883f1680e37b50ecaf87f558a4031c5ba9caf43132836113b75b0830"
RELABEL, RELABEL_SHA = TF / "eval/relabel_v3t.py", "e90b49db89aeae4de86f84239171099fa2de7bc15f85aa46c3ce9c8aeb5b6979"
LABEL, DEV_LABEL = "V3Tc_s20261202", "V3Tc_s20261202_A"
MAN = HERE / "V3TC_SFT_MANIFEST.json"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load():
    assert sha(RULE) == RULE_SHA, "ship_rule_v3t.py sha256 changed"
    assert sha(RELABEL) == RELABEL_SHA, "relabel_v3t.py sha256 changed"
    man = json.loads(MAN.read_text())
    sys.path.insert(0, str(TF))
    sys.path.insert(0, str(TF / "eval"))
    spec = importlib.util.spec_from_file_location("ship_rule_v3t", str(RULE))
    S = importlib.util.module_from_spec(spec)
    sys.modules["ship_rule_v3t"] = S
    spec.loader.exec_module(S)
    import relabel_v3t
    assert relabel_v3t.__file__ == str(RELABEL)
    assert (S.V3T_DATA_SHA, S.V3T_ROWS, S.LAST_STEP, S.RUN_DIR) == (
        "437ab428770ba47ad76acb7e04fdb94b211acd6d4b4889a2ffe9ea4a32529b9c", 13984, 2622, "/vol/runs/V3T_s20261202")
    S.V3T_DATA_SHA, S.V3T_ROWS, S.LAST_STEP = man["sha256"], man["rows"], man["schedule"]["max_steps"]
    S.RUN_DIR = f"/vol/runs/{LABEL}"
    S.CKPT = f"{S.RUN_DIR}/checkpoint-{S.LAST_STEP}"
    relabel_v3t.relabel_analyze(S.AT, LABEL)
    return S


def run(S):
    argv = sys.argv[1:]
    comparator = "v3"
    if "--comparator" in argv:
        i = argv.index("--comparator")
        comparator = argv[i + 1]
        del argv[i:i + 2]
    assert comparator in ("v3", "v3t"), comparator
    for k, v in (("--v3t-label", LABEL), ("--v3t-dev-label", DEV_LABEL)):
        assert k in argv and argv[argv.index(k) + 1] == v, f"{k} {v} is required (validation run)"
    if comparator == "v3t":
        for k, v in (("--v3-dev-label", "V3T_s20261202_A"), ("--v3-open-label", "V3T_s20261202"), ("--v3-indep-label", "V3T_s20261202")):
            assert k in argv and argv[argv.index(k) + 1] == v, f"--comparator v3t needs {k} {v}"
    assert "final" not in " ".join(argv) and "/sealed/" not in " ".join(argv)
    sys.argv = [sys.argv[0]] + argv
    out = Path(argv[argv.index("--out") + 1])
    rc = S.main()
    if not out.is_file():
        return rc
    o = json.loads(out.read_text())
    assert o["ship_v3t"] is False and o["label_overrides"].get("v3t_label") == LABEL, "validation run must be forced to ship false"
    o["v3tc_validation"] = {
        "wrapper": str(Path(__file__).resolve()), "wrapper_sha256": sha(__file__), "rule_sha256": RULE_SHA, "relabel_v3t_sha256": RELABEL_SHA,
        "amendment": "tooluse_fix_clean/AMENDMENT_V3T_A3_DRAFT.md (hashed by the coordinator before launch)",
        "meaning": "descriptive validation run on V3Tc: ship_v3t is forced false by the label override and carries no meaning; "
                   "which model ships (V3T or V3Tc) is the user's decision",
        "comparator": comparator,
        "gate_c_reads": "V3Tc - V3 (V3 seed 1's pinned outputs)" if comparator == "v3" else
                        "V3Tc - V3T (V3T seed 1's fetched outputs; comparator pins are V3's and mismatch by design)",
        "constants_set": {"V3T_DATA_SHA": S.V3T_DATA_SHA, "V3T_ROWS": S.V3T_ROWS, "LAST_STEP": S.LAST_STEP, "RUN_DIR": S.RUN_DIR,
                          "CKPT": S.CKPT, "analyze_tooluse_v3t.V3T": S.AT.V3T, "analyze_tooluse_v3t.MODELS": S.AT.MODELS},
        "gates_pass": o.get("gates_pass"),
        "tooluse_V3_arm": "not run in the V3Tc eval (base and V3Tc only); the V3T - V3 tool-use rows read 'missing' by design"}
    out.write_text(json.dumps(o, indent=1, default=str))
    print("V3TC_VALIDATION", json.dumps({k: o["v3tc_validation"][k] for k in ("comparator", "gates_pass")}))
    return rc


def main():
    return run(load())


if __name__ == "__main__":
    sys.exit(main())
