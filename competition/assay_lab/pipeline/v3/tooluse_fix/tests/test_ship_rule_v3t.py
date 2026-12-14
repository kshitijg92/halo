"""Synthetic test of ship_rule_v3t.py. Every model output here is SYNTHETIC (seeded random strict flags; the tool-use files come from
eval/tests/mock_gen_tooluse_v3t.py's fake model). No real V3, JM or base output is read: every comparator path points into
work/ship_rule_test/<case>/, and the test asserts that every file the ship rule read is under that directory or is one of the pinned
episode / cluster files, the frozen mix manifest or the eval spec.
The ship rule runs in a subprocess through a small wrapper that replaces COMPARATOR_PINS with the synthetic comparators' own sha256
(computed with ship_rule_v3's formulas), so the gates are exercised with the pins matching; one case runs with the real pins unpatched
and must be forced to ship false by the mismatch.
Cases: identical (V3T == V3 on every task set, V3T == base on tool use: every upper bound is exactly 0 and must PASS), better (with the
reported V3T - base rows), growth_worse ((c) fails), tool_drop_holdout ((a) fails on the holdout only), irr_drop_main ((a) fails on the
600's irrelevance row only), g4_ifeval_missing ((b) fails), ckpt_not_last ((d) fails), indep_missing ((c) GH-I fails closed),
base_missing (reported rows unavailable, ship still true), label_override (gates pass, ship forced false), pin_mismatch (real pins:
gates pass, ship forced false).
Needs work/mockgen/_synthetic_ok (run eval/tests/mock_gen_tooluse_v3t.py first).
Run: /workspace/participant/agentenv-posttraining-lab/.venv/bin/python -I -B tests/test_ship_rule_v3t.py"""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

LANE = Path(__file__).resolve().parents[1]
ROOT = Path("/workspace/participant/halo-assay-investigator")
PY = "/workspace/participant/agentenv-posttraining-lab/.venv/bin/python"
WORK = LANE / "work/ship_rule_test"
MOCK = LANE / "work/mockgen/_synthetic_ok"
CKPT = "/vol/runs/V3T_s20261202/checkpoint-2622"
V3T, V3T_A, V3_A, V3_SEL, V3_I = "V3T_s20261202", "V3T_s20261202_A", "V3_s20261202_A", "V3_s20261202_sel", "V3_s20261202"
PINNED_FILES = {str(ROOT / "overnight_assay/growth_stage0/dev/hidden.jsonl"), str(ROOT / "overnight_assay/growth_stage0/dev/challenge.jsonl"),
                str(ROOT / "assay_lab/cellpainting/cases/dev_hidden.jsonl"), str(ROOT / "assay_lab/v3/eval/open/growth.jsonl"),
                str(ROOT / "assay_lab/v3/indep/growth_indep.jsonl"), str(LANE / "V3T_SFT_MANIFEST.json"), str(LANE / "eval/spec_eval_v3t.json")}
WRAP = f"""import sys, json
sys.path.insert(0, {str(LANE)!r})
pins = json.loads(sys.argv[1]); del sys.argv[1]
import ship_rule_v3t as S
if pins is not None:
    S.COMPARATOR_PINS = pins
sys.argv[0] = S.__file__
sys.exit(S.main())"""


def jl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def wj(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj))


def wl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def fsha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


CH = [r["case_id"] for r in jl(ROOT / "overnight_assay/growth_stage0/dev/challenge.jsonl")]
CP = jl(ROOT / "assay_lab/cellpainting/cases/dev_hidden.jsonl")
OPEN = [e for e in jl(ROOT / "assay_lab/v3/eval/open/growth.jsonl") if e.get("render") == "eval_wording"]
INDEP = jl(ROOT / "assay_lab/v3/indep/growth_indep.jsonl")
MAIN_ITEMS = {it["id"]: it for it in jl(ROOT / "assay_lab/regress/tooluse/items/bfcl_tooluse.jsonl")}
OPEN_SHA = "fd8a020a0f2f749648b8df86209350fa90f4c0f950d93dce1fb2da0b7ba36da8"
INDEP_SHA = "aaf3194828bb9ec0690b2b10b2ce8ee952bd85229505f4ad4eec75256ed6b6d0"


def s3(key):
    return int(random.Random(f"v3:{key}").random() < 0.7)


def sb(key):
    return int(random.Random(f"base:{key}").random() < 0.6)


def write_sets(d, dev_label, label, indep_label, fn, adapter, cp_root, growth_dir, open_dir, indep_dir):
    wl(d / growth_dir / f"{dev_label}_challenge.jsonl", [{"case_id": c, "strict": bool(fn("growth", "g" + c))} for c in CH])
    for h in CP:
        wj(d / cp_root / f"{dev_label}_dev" / f"{h['case_id']}.json", {"case_id": h["case_id"], "phase": f"{dev_label}_dev", "split": "dev",
                                                                         "score": {"strict": bool(fn("cp", "c" + h["case_id"]))}})
    rows = [{"case_id": e["public"]["case_id"], "render": "eval_wording", "heldout_set": e["axes"]["heldout_set"],
             "cluster": "growth:" + e["hidden"]["cluster"], "episode_id": e["episode_id"], "family": "growth",
             "strict": bool(fn("open", "o" + e["episode_id"]))} for e in OPEN]
    wl(d / open_dir / f"{label}__growth__growth.jsonl", rows)
    wj(d / open_dir / f"{label}__growth__growth.summary.json", {"label": label, "family": "growth", "episodes_sha256": OPEN_SHA, "adapter": adapter})
    wl(d / indep_dir / f"{indep_label}__growth__growth_indep.jsonl", [{"episode_id": e["episode_id"], "cluster": "growth:" + e["hidden"]["cluster"],
                                                                 "strict": bool(fn("indep", "i" + e["episode_id"]))} for e in INDEP])
    wj(d / indep_dir / f"{indep_label}__growth__growth_indep.summary.json", {"label": indep_label, "family": "growth", "episodes_sha256": INDEP_SHA,
                                                                      "adapter": adapter})


def build(case, v3t_fn, tool=None, g4_missing_ifeval=False, open_adapter=CKPT, drop_indep=False, v3_open_label=V3_SEL):
    d = WORK / case
    shutil.rmtree(d, ignore_errors=True)
    # tool use (mock-gen files; validity's V3T path set to the pre-registered checkpoint)
    shutil.copytree(MOCK, d / "tooluse")
    val = json.loads((d / "tooluse/validity.json").read_text())
    val["adapters"][V3T]["path"] = CKPT
    wj(d / "tooluse/validity.json", val)
    if tool == "identical":
        for s in ("main", "holdout"):
            shutil.copyfile(d / f"tooluse/{s}/base/bfcl.jsonl", d / f"tooluse/{s}/{V3T}/bfcl.jsonl")
    if tool == "drop_holdout":
        rows = jl(d / f"tooluse/holdout/{V3T}/bfcl.jsonl")
        wl(d / f"tooluse/holdout/{V3T}/bfcl.jsonl", [dict(r, raw="I cannot do that.") for r in rows])
    if tool == "irr_drop_main":   # V3T calls a tool on every no-call item of the 600; its AST outputs are unchanged
        rows = jl(d / f"tooluse/main/{V3T}/bfcl.jsonl")
        call = lambda r: '<tool_call>\n' + json.dumps({"name": MAIN_ITEMS[r["id"]]["functions"][0]["name"], "arguments": {}}) + '\n</tool_call>'  # noqa: E731
        wl(d / f"tooluse/main/{V3T}/bfcl.jsonl", [dict(r, raw=call(r)) if r["category"] == "irrelevance" else r for r in rows])
    # G4
    bm = {b: {"n": 400, "point": {"base": 0.7, "V3": 0.7}, "V3_minus_base": {"diff": 0.0, "lo": -0.03, "hi": 0.03, "reading": "no distinguishable change"},
              "G4_block": False} for b in ("mmlu", "arc", "gsm8k", "ifeval")}
    if g4_missing_ifeval:
        bm["ifeval"] = {"error": "missing V3T_s20261202 (IFEval needs ifeval_scores.json)"}
    wj(d / "g4/g4.json", {"run": "main_v3t", "label": V3T, "B": 10000, "boot_seed": 20261204, "benchmarks": bm, "G4_pass": not g4_missing_ifeval})
    wj(d / "regress/validity.json", {"adapters": {V3T: {"path": CKPT, "valid": True}}})
    # task sets: V3 comparator, V3T, base (reported only)
    write_sets(d, V3_A, v3_open_label, V3_I, lambda part, k: s3(k), "x", "cp_v3", "growth_v3", "open_v3", "indep_v3")
    write_sets(d, V3T_A, V3T, V3T, v3t_fn, CKPT, "cp_v3t", "growth_v3t", "open_v3t", "indep_v3t")
    wj(d / "open_v3t" / f"{V3T}__growth__growth.summary.json", {"label": V3T, "family": "growth", "episodes_sha256": OPEN_SHA, "adapter": open_adapter})
    write_sets(d, "base_A", "base", "base", lambda part, k: sb(k), None, "cp_base", "growth_base", "open_base", "indep_base")
    wj(d / f"growth_v3t/meta_{V3T_A}_challenge.json", {"argv": ["/x/run_growth_eval.py", "--label", V3T_A, "--adapter", CKPT]})
    wj(d / f"cp_v3t/{V3T_A}_dev/_invocation_shard0of1.json", {"argv": ["/x/run_cp_eval.py", "--adapter", CKPT], "label": V3T_A})
    if drop_indep:
        (d / f"indep_v3t/{V3T}__growth__growth_indep.jsonl").unlink()
    # checkpoint records
    ck = {str(s): {"n_tensors": 504, "lora_B_norm_sum": 40.0 * s / 2622, "passes": round(s / 874, 4)} for s in (437, 874, 1311, 1748, 2185, 2622)}
    wj(d / "V3T_meta/train_summary.json", {"max_steps": 2622, "global_step": 2622, "rows": 13984, "seed": 20261202, "checkpoints": ck})
    wj(d / "CHECKPOINT_V3T.json", {"ok": True, "path": CKPT, "step": 2622, "highest_on_disk": 2622, "file_n_tensors": 504, "file_lora_B_norm_sum": 40.0})
    return d


def synthetic_pins(d, v3_open_label=V3_SEL):
    """The synthetic V3 comparators' sha256 with ship_rule_v3's formulas (file sha256; load_cp_dev's manifest)."""
    cpd = d / f"cp_v3/{V3_A}_dev"
    files = {str(p): fsha(p) for p in sorted(cpd.glob("*.json")) if not p.name.startswith("_")}
    man = hashlib.sha256("".join(f"{files[k]}  {Path(k).name}\n" for k in sorted(files)).encode()).hexdigest()
    return {"growth_dev_challenge": fsha(d / f"growth_v3/{V3_A}_challenge.jsonl"), "cp_dev_manifest": man,
            "open_growth": fsha(d / f"open_v3/{v3_open_label}__growth__growth.jsonl"),
            "indep": fsha(d / f"indep_v3/{V3_I}__growth__growth_indep.jsonl")}


def run(d, extra=(), base=True, pins="synthetic", v3_open_label=V3_SEL):
    out = d / "SHIP.json"
    args = ["--out", str(out), "--manifest", str(LANE / "V3T_SFT_MANIFEST.json"),
            "--train-summary", str(d / "V3T_meta/train_summary.json"), "--checkpoint-json", str(d / "CHECKPOINT_V3T.json"),
            "--eval-spec", str(LANE / "eval/spec_eval_v3t.json"), "--tooluse-raw", str(d / "tooluse"), "--g4-json", str(d / "g4/g4.json"),
            "--g4-validity", str(d / "regress/validity.json"), "--v3t-growth-dev", str(d / "growth_v3t"), "--v3-growth-dev", str(d / "growth_v3"),
            "--v3t-cp-dev", str(d / f"cp_v3t/{V3T_A}_dev"), "--v3-cp-dev", str(d / f"cp_v3/{V3_A}_dev"), "--v3t-open", str(d / "open_v3t"),
            "--v3-open", str(d / "open_v3"), "--v3t-indep", str(d / "indep_v3t"), "--v3-indep", str(d / "indep_v3"), *extra]
    if base == "empty":
        (d / "empty").mkdir(exist_ok=True)
        args += ["--base-growth-dev", str(d / "empty"), "--base-cp-dev", str(d / "empty/base_A_dev"), "--base-open", str(d / "empty"),
                 "--base-indep", str(d / "empty")]
    elif base:
        args += ["--base-growth-dev", str(d / "growth_base"), "--base-cp-dev", str(d / "cp_base/base_A_dev"), "--base-open", str(d / "open_base"),
                 "--base-indep", str(d / "indep_base")]
    p_ = synthetic_pins(d, v3_open_label) if pins == "synthetic" else None
    p = subprocess.run([PY, "-I", "-B", "-c", WRAP, json.dumps(p_), *args], capture_output=True, text=True)
    assert out.is_file(), p.stdout + p.stderr
    o = json.loads(out.read_text())
    for k in o["inputs_sha256"]:
        kk = k.rstrip("/")
        assert kk.startswith(str(d) + "/") or kk in PINNED_FILES, f"ship rule read an unexpected file: {k}"
    assert o["guard_refusals"] == 0
    if pins == "synthetic":
        assert all(v["status"] == "match" for v in o["comparator_pins"].values()) or not o["gates_pass"]["c"], o["comparator_pins"]
    return p.returncode, o


def main():
    assert (MOCK / "validity.json").is_file(), "run eval/tests/mock_gen_tooluse_v3t.py first"
    same = lambda part, k: s3(k)  # noqa: E731
    better = lambda part, k: max(s3(k), int(random.Random(f"b:{k}").random() < 0.3))  # noqa: E731
    results = {}

    rc, o = run(build("identical", same, tool="identical"))
    assert rc == 0 and o["ship_v3t"], o["ship_reasons"]
    for p in ("growth_dev_challenge", "cp_dev", "GH-L", "GH-X", "GH-I"):
        x = o["gates"]["c"]["parts"][p]
        assert x["ci95_rate"][1] == 0 and x["ci95_rate"][0] == 0 and x["pass"] is True, (p, x["ci95_rate"])
    for s in ("main", "holdout"):
        g = o["gates"]["a"]["sets"][s]
        for row in ("V3T_minus_base", "irrelevance_V3T_minus_base"):
            assert g[row]["hi"] == 0 and g[row]["lo"] == 0, (s, row, g[row])
        assert g["pass"] and g["overall_ast_pass"] and g["irrelevance_pass"]
    results["identical (all upper bounds exactly 0, incl. irrelevance)"] = "ship true"

    rc, o = run(build("better", better))
    assert rc == 0 and o["ship_v3t"] and all(o["gates_pass"].values()), o["ship_reasons"]
    rep = o["reported_V3T_minus_base_task_sets"]["parts"]
    assert all(isinstance(rep[p], dict) and rep[p]["pass"] is None and "ci95_rate" in rep[p] and "base" in rep[p] for p in rep), rep
    results["better"] = "ship true; reported V3T - base rows present on all 5 sets (pass = None)"

    worse = lambda part, k: 0 if part == "growth" else better(part, k)  # noqa: E731
    rc, o = run(build("growth_worse", worse))
    assert rc == 1 and not o["ship_v3t"] and o["gates_pass"] == {"a": True, "b": True, "c": False, "d": True}, o["gates_pass"]
    assert [p for p, x in o["gates"]["c"]["parts"].items() if not x["pass"]] == ["growth_dev_challenge"]
    results["growth_worse"] = "(c) growth dev challenge fails"

    rc, o = run(build("tool_drop_holdout", better, tool="drop_holdout"))
    assert rc == 1 and o["gates_pass"] == {"a": False, "b": True, "c": True, "d": True}, o["gates_pass"]
    assert o["gates"]["a"]["sets"]["main"]["pass"] and not o["gates"]["a"]["sets"]["holdout"]["pass"]
    results["tool_drop_holdout"] = "(a) fails on the holdout only"

    rc, o = run(build("irr_drop_main", better, tool="irr_drop_main"))
    ga = o["gates"]["a"]["sets"]
    assert rc == 1 and o["gates_pass"] == {"a": False, "b": True, "c": True, "d": True}, o["gates_pass"]
    assert ga["main"]["overall_ast_pass"] and not ga["main"]["irrelevance_pass"] and not ga["main"]["pass"] and ga["holdout"]["pass"], ga
    assert o["gates"]["a"]["reasons"] == ["(a) main: V3T - base 95% upper bound < 0 on irrelevance (no-call)"], o["gates"]["a"]["reasons"]
    results["irr_drop_main"] = "(a) fails on the 600's irrelevance row only (overall AST and the holdout pass)"

    rc, o = run(build("g4_ifeval_missing", better, g4_missing_ifeval=True))
    assert rc == 1 and o["gates_pass"] == {"a": True, "b": False, "c": True, "d": True}, o["gates_pass"]
    results["g4_ifeval_missing"] = "(b) fails closed"

    rc, o = run(build("ckpt_not_last", better, open_adapter="/vol/runs/V3T_s20261202/checkpoint-2185"))
    assert rc == 1 and o["gates_pass"] == {"a": True, "b": True, "c": True, "d": False}, o["gates_pass"]
    assert [k for k, v in o["gates"]["d"]["checks"].items() if not v] == ["open_summary_adapter"]
    results["ckpt_not_last"] = "(d) fails on the open summary's adapter"

    rc, o = run(build("indep_missing", better, drop_indep=True))
    assert rc == 1 and o["gates_pass"]["c"] is False and "missing file" in o["gates"]["c"]["parts"]["GH-I"]["reason"]
    results["indep_missing"] = "(c) GH-I fails closed (missing file)"

    rc, o = run(build("base_missing", better), base="empty")
    rep = o["reported_V3T_minus_base_task_sets"]["parts"]
    assert rc == 0 and o["ship_v3t"] and all(isinstance(v, str) and v.startswith("unavailable") for v in rep.values()), rep
    rc2, o2 = run(WORK / "base_missing", base=False)
    assert rc2 == 0 and o2["ship_v3t"]
    results["base_missing"] = "reported rows unavailable (missing files, or not given); every gate passes; ship true"

    rc, o = run(build("label_override", better, v3_open_label="V3_s20261202_alt"), ["--v3-open-label", "V3_s20261202_alt"],
                v3_open_label="V3_s20261202_alt")
    assert rc == 1 and all(o["gates_pass"].values()) and not o["ship_v3t"] and any("non-pre-registered" in r for r in o["ship_reasons"])
    results["label_override"] = "gates pass, ship forced false"

    rc, o = run(build("pin_mismatch", better), pins="real")
    assert rc == 1 and all(o["gates_pass"].values()) and not o["ship_v3t"], o["gates_pass"]
    assert all(v["status"] == "MISMATCH" for v in o["comparator_pins"].values()), o["comparator_pins"]
    assert sum("!= pinned" in r for r in o["ship_reasons"]) == 4, o["ship_reasons"]
    results["pin_mismatch (real COMPARATOR_PINS, synthetic comparators)"] = "gates pass, 4 pin mismatches, ship forced false"
    print("SHIP RULE TESTS OK:", json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
