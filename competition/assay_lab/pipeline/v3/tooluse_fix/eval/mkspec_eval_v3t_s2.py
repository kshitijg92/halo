"""V3T seed 2 eval job (AMENDMENT_V3T_A1 §A1.3; local, PREPARED; nothing is launched). New files only: eval/spec_eval_v3t_s2.json,
eval/spec_eval_v3t_s2.meta.json, eval/extra_files_eval_v3t_s2.txt.
Derived mechanically from seed 1's hashed spec (eval/spec_eval_v3t.json, sha 755bc424...):
  - every "V3T_s20261202" -> "V3T_s20261203" (labels V3T_s20261203 / V3T_s20261203_A, run dir /vol/runs/V3T_s20261203, adapter
    /vol/runs/V3T_s20261203/checkpoint-2622, CP out basename V3T_s20261203_A_dev);
  - every output under /vol/out/v3/tooluse_fix/eval/ -> /vol/out/v3/tooluse_fix/eval_s2/;
  - the tool-use step: models base,V3T_s20261203 (the V3 arm is dropped), run through eval/relabel_v3t.py, which imports the hashed
    gen_tooluse_v3t.py unchanged and sets its V3T label;
  - everything else (step order, step-0 last-checkpoint check, scripts, limits, stalls, continue_on_error) is seed 1's; asserted.
Extra files = seed 1's list (eval/extra_files_eval_v3t.txt, unchanged) + eval/relabel_v3t.py.
Cost basis: V3T seed 1's measured STEP times (logs/v3_tooluse_fix_eval.log): check 4.3 s, tool use 532.9 s for 3 models (base 156.7,
V3T 191.3, V3 161.4 model-seconds), growth 44.0, CP dev 192.7, open growth 198.4, GH-I 66.0, G4 385.0.
Run: python3 -I -B eval/mkspec_eval_v3t_s2.py"""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path("/workspace/participant/halo-assay-investigator")
LANE = ROOT / "assay_lab/v3/tooluse_fix"
R, T = str(ROOT), str(LANE)
S1_SPEC, S1_SPEC_SHA = LANE / "eval/spec_eval_v3t.json", "755bc424c470fc10960d3aafb1ba190e8b6826926118a52c85ff0b670c98837e"
S1_EXTRA, S1_EXTRA_SHA = LANE / "eval/extra_files_eval_v3t.txt", "ba1fa63fcfd8b1796fe1da537e44ebcb05d957fdbf334dac39775d082c74d2f8"
L1, L2 = "V3T_s20261202", "V3T_s20261203"
OUT1, OUT2 = "/vol/out/v3/tooluse_fix/eval/", "/vol/out/v3/tooluse_fix/eval_s2/"
RUN2 = "/vol/runs/V3T_s20261203"
CK2 = f"{RUN2}/checkpoint-2622"
WRAP = "assay_lab/v3/tooluse_fix/eval/relabel_v3t.py"
RATE, OVERHEAD_S = 4.395, 90
EXPECTED = [("check", 5, "seed 1: 4.3 s"), ("tooluse base + V3T_s2", 375, "seed 1: base 156.7 + V3T 191.3 model-s + ~25 s load/render (V3 arm dropped)"),
            ("growth_dev_challenge", 44, "seed 1: 44.0 s"), ("cp_dev", 193, "seed 1: 192.7 s"), ("open_growth (GH-L, GH-X)", 198, "seed 1: 198.4 s"),
            ("GH-I", 66, "seed 1: 66.0 s"), ("G4 gen", 385, "seed 1: 385.0 s")]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    assert sha(S1_SPEC) == S1_SPEC_SHA and sha(S1_EXTRA) == S1_EXTRA_SHA, "seed-1 eval spec changed"
    s1 = json.loads(S1_SPEC.read_text())
    spec = json.loads(json.dumps(s1).replace(L1, L2).replace(OUT1, OUT2))
    tu = spec[1]["cmd"]
    assert tu[4].endswith("/eval/gen_tooluse_v3t.py") and tu[tu.index("--models") + 1] == f"base,{L2},V3_s20261202", tu
    tu[tu.index("--models") + 1] = f"base,{L2}"
    spec[1]["cmd"] = tu[:4] + [str(ROOT / WRAP), "--v3t-label", L2] + tu[4:]
    # checks: only the intended substitutions happened
    j = json.dumps(spec)
    assert L1 not in j and OUT1 not in j and "V3_s20261202" not in j and "LATEST:" not in j and "SELECTED:" not in j
    assert len(spec) == len(s1) == 7
    for i, (a, b) in enumerate(zip(s1, spec)):
        assert {k: v for k, v in a.items() if k != "cmd"} == {k: v for k, v in b.items() if k != "cmd"}, i
        if i != 1:
            assert json.loads(json.dumps(a["cmd"]).replace(L1, L2).replace(OUT1, OUT2)) == b["cmd"], i
    for st in spec[2:]:
        c = st["cmd"]
        assert c[c.index("--adapter") + 1] == CK2, c
    c0 = spec[0]["cmd"]
    assert c0[c0.index("--run-dir") + 1] == RUN2 and c0[c0.index("--step") + 1] == "2622"
    assert spec[1]["cmd"][spec[1]["cmd"].index("--v3t-run-dir") + 1] == RUN2
    for st in spec:
        assert "final" not in " ".join(st["cmd"]) and "/sealed/" not in " ".join(st["cmd"])
    sp = LANE / "eval/spec_eval_v3t_s2.json"
    sp.write_text(json.dumps(spec, indent=1))
    extra = S1_EXTRA.read_text().strip().split(",") + [WRAP]
    for f in extra:
        assert "final" not in f and "/sealed/" not in f and (ROOT / f).is_file(), f
    ep = LANE / "eval/extra_files_eval_v3t_s2.txt"
    ep.write_text(",".join(extra))
    pins_in = json.loads((LANE / "eval/spec_eval_v3t.meta.json").read_text())["pinned_inputs_sha256"]   # seed 1's episode / item pins
    bad = [f for f, v in pins_in.items() if sha(ROOT / f) != v]
    assert not bad, f"seed 1's pinned inputs changed: {bad}"
    exp_s = sum(e for _, e, _ in EXPECTED)
    lim_s = sum(s["limit"] for s in spec)
    F = f"{T}/eval_s2/fetched"
    PY = "/workspace/participant/agentenv-posttraining-lab/.venv/bin/python -I -B"
    pinned = ["assay_lab/v3/tooluse_fix/eval/gen_tooluse_v3t.py", "assay_lab/v3/tooluse_fix/eval/analyze_tooluse_v3t.py",
              "assay_lab/v3/tooluse_fix/eval/eval_v3t_check.py", "assay_lab/v3/tooluse_fix/ship_rule_v3t.py",
              "assay_lab/v3/tooluse_fix/ship_rule_v3t_s2.py", WRAP, "assay_lab/v3/tooluse_fix/eval/mkspec_eval_v3t_s2.py"]
    meta = {"tool": "assay_lab/v3/tooluse_fix/eval/mkspec_eval_v3t_s2.py", "tool_sha256": sha(__file__),
            "date": subprocess.run(["date"], capture_output=True, text=True).stdout.strip(), "status": "PREPARED, NOT LAUNCHED",
            "amendment": "AMENDMENT_V3T_A1.md §A1.3 (sha256 ac634da9...)", "derived_from": {"spec": str(S1_SPEC), "sha256": S1_SPEC_SHA},
            "substitutions": [f"{L1} -> {L2}", f"{OUT1} -> {OUT2}", "tool-use models base,V3T_s20261202,V3_s20261202 -> base,V3T_s20261203 "
                              "(V3 arm dropped), run through eval/relabel_v3t.py (hashed gen_tooluse_v3t.py imported unchanged)"],
            "label": L2, "dev_label": L2 + "_A", "checkpoint": CK2,
            "spec": str(sp), "spec_sha256": sha(sp), "extra_files": str(ep), "extra_files_sha256": sha(ep),
            "extra_files_note": f"seed 1's list ({len(extra) - 1} files, unchanged) + eval/relabel_v3t.py",
            "files_sha256": {f: sha(ROOT / f) for f in pinned}, "pinned_inputs_sha256": pins_in,
            "app": "assay-lab-v3-tooluse-fix-eval-s2", "label_spend": "v3_tooluse_fix_eval_s2",
            "steps": [{"name": nm, "expected_s": e, "basis": b, "limit": s["limit"], "stall": s["stall"],
                       "continue_on_error": bool(s.get("continue_on_error"))} for (nm, e, b), s in zip(EXPECTED, spec)],
            "cost": {"rate_usd_per_h": RATE, "container_overhead_s": OVERHEAD_S, "expected_s": exp_s,
                     "expected_usd": round((exp_s + OVERHEAD_S) / 3600 * RATE, 2), "worst_case_all_limits_s": lim_s,
                     "worst_case_usd": round((lim_s + OVERHEAD_S) / 3600 * RATE, 2), "ifeval_cpu_job": "< $0.05"},
            "launch": f"systemd-run --user --unit=v3-tooluse-fix-eval-s2 bash {T}/eval/launch_eval_v3t_s2.sh   (after seed-2 training, "
                      f"once runs/V3T_s20261203_meta is on the volume)",
            "after_the_run": [
                f"1 fetch: modal volume get assay-lab-dec04 out/v3/tooluse_fix/eval_s2 {F}/ --force   (expected layout fetched/{{CHECKPOINT_V3T.json, "
                "tooluse/, growth/, cp/, open/, indep/, regress/}; if the CLI nests it, use the nested dir)",
                f"  and:   modal volume get assay-lab-dec04 runs/V3T_s20261203_meta {F}/V3T_meta/ --force",
                f"2 IFEval (Modal CPU, unchanged lab_regress.py): cd {R}/assay_lab/modal && APP=assay-lab-regress-v3t-s2-ifeval "
                f"/workspace/participant/.local/bin/modal run lab_regress.py::score_ifeval --run {F}/regress",
                f"2-fallback (as seed 1's pre-registered fallback): modal volume get assay-lab-dec04 out/v3/tooluse_fix/eval_s2/regress "
                f"{R}/assay_lab/regress/raw/main_v3t_s2/ --force; then cd {R}/assay_lab/modal && APP=assay-lab-regress-v3t-s2-ifeval "
                "/workspace/participant/.local/bin/modal run lab_regress.py::score_ifeval --run main_v3t_s2",
                f"3 G4 score: {PY} {R}/assay_lab/v3/eval/g4_regress_v3.py score --label {L2} --raw {F}/regress --run main_v3t_s2 "
                f"--g4-dir {T}/eval_s2/g4   (after 2-fallback: --raw {R}/assay_lab/regress/raw/main_v3t_s2)",
                f"4 tool-use tables: {PY} {T}/eval/relabel_v3t.py --v3t-label {L2} {T}/eval/analyze_tooluse_v3t.py --raw {F}/tooluse "
                f"--run v3t_s2 --set both --v3t-adapter {CK2} --out-dir {T}/eval_s2/analysis",
                f"5 ship rule, VALIDATION run (seed-2 labels; ship forced false by the label override, A1.3): cd {T} && {PY} ship_rule_v3t_s2.py "
                f"--out eval_s2/SHIP_RULE_V3T_s2_validation.json --manifest V3T_SFT_MANIFEST.json --train-summary eval_s2/fetched/V3T_meta/train_summary.json "
                f"--checkpoint-json eval_s2/fetched/CHECKPOINT_V3T.json --eval-spec eval/spec_eval_v3t_s2.json --tooluse-raw eval_s2/fetched/tooluse "
                f"--g4-json eval_s2/g4/g4_{L2}.json --g4-validity eval_s2/fetched/regress/validity.json "
                f"--v3t-growth-dev eval_s2/fetched/growth --v3-growth-dev ../results/dev/growth "
                f"--v3t-cp-dev eval_s2/fetched/cp/{L2}_A_dev --v3-cp-dev ../results/dev/V3_s20261202_A_dev "
                f"--v3t-open eval_s2/fetched/open/{L2} --v3-open ../results/open/V3_s20261202 "
                f"--v3t-indep eval_s2/fetched/indep/{L2} --v3-indep ../results/indep/V3_s20261202 "
                "--base-growth-dev ../../modal/results/growth --base-cp-dev ../../modal/results/cp/base_A_dev "
                f"--base-open ../results/open/base --base-indep ../results/indep/base --v3t-label {L2} --v3t-dev-label {L2}_A"]}
    mp = LANE / "eval/spec_eval_v3t_s2.meta.json"
    mp.write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("spec_sha256", "extra_files_note", "cost")}, indent=1))


if __name__ == "__main__":
    main()
