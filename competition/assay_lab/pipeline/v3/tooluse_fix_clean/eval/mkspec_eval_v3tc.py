"""V3Tc eval job (local, PREPARED; nothing is launched). New files only, under tooluse_fix_clean/eval/: spec_eval_v3tc.json,
spec_eval_v3tc.meta.json, extra_files_eval_v3tc.txt.
Derived mechanically from V3T seed 1's hashed eval spec (tooluse_fix/eval/spec_eval_v3t.json, sha 755bc424...), as the seed-2 prep
(tooluse_fix/eval/mkspec_eval_v3t_s2.py) did:
  - every "V3T_s20261202" -> "V3Tc_s20261202" (labels V3Tc_s20261202 / V3Tc_s20261202_A, run dir /vol/runs/V3Tc_s20261202, CP out basename
    V3Tc_s20261202_A_dev);
  - the step: checkpoint-2622 -> checkpoint-<max_steps> in every --adapter, and --step / --v3t-step 2622 -> <max_steps> (V3Tc's last
    checkpoint, from V3TC_SFT_MANIFEST.json's schedule; seed 2 had the same step count and never changed it, V3Tc does not);
  - every output under /vol/out/v3/tooluse_fix/eval/ -> /vol/out/v3/tooluse_fix_clean/eval/ (fresh: the generators refuse to overwrite);
  - the tool-use step: models base,V3Tc_s20261202 (V3 arm dropped, as seed 2), run through tooluse_fix_clean/eval/relabel_v3tc.py, which
    goes through the pinned relabel_v3t.py and imports the hashed gen_tooluse_v3t.py unchanged (its path stays literal in the command);
  - everything else (7 steps, order, step-0 last-checkpoint check, scripts, limits, stalls, continue_on_error) is seed 1's; asserted.
Extra files = seed 1's list (tooluse_fix/eval/extra_files_eval_v3t.txt, unchanged) + tooluse_fix/eval/relabel_v3t.py +
tooluse_fix_clean/eval/relabel_v3tc.py.
Cost basis: V3T seed 1's measured STEP times (tooluse_fix/logs/v3_tooluse_fix_eval.log), as mkspec_eval_v3t_s2.py.
Run: python3 -I -B eval/mkspec_eval_v3tc.py"""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path("/workspace/participant/halo-assay-investigator")
TF = ROOT / "assay_lab/v3/tooluse_fix"
LANE = ROOT / "assay_lab/v3/tooluse_fix_clean"
R, T, C = str(ROOT), str(TF), str(LANE)
S1_SPEC, S1_SPEC_SHA = TF / "eval/spec_eval_v3t.json", "755bc424c470fc10960d3aafb1ba190e8b6826926118a52c85ff0b670c98837e"
S1_EXTRA, S1_EXTRA_SHA = TF / "eval/extra_files_eval_v3t.txt", "ba1fa63fcfd8b1796fe1da537e44ebcb05d957fdbf334dac39775d082c74d2f8"
S1_META = TF / "eval/spec_eval_v3t.meta.json"
L1, L2 = "V3T_s20261202", "V3Tc_s20261202"
OUT1, OUT2 = "/vol/out/v3/tooluse_fix/eval/", "/vol/out/v3/tooluse_fix_clean/eval/"
RUN2 = "/vol/runs/V3Tc_s20261202"
MAN = LANE / "V3TC_SFT_MANIFEST.json"
WRAP = "assay_lab/v3/tooluse_fix_clean/eval/relabel_v3tc.py"
RELABEL = "assay_lab/v3/tooluse_fix/eval/relabel_v3t.py"
APP, LABEL_SPEND = "assay-lab-v3-tooluse-clean-eval", "v3_tooluse_clean_eval"
RATE, OVERHEAD_S = 4.395, 90
EXPECTED = [("check", 5, "V3T s1: 4.3 s"),
            ("tooluse base + V3Tc", 375, "V3T s1: base 156.7 + V3T 191.3 model-s + ~25 s load/render (V3 arm dropped)"),
            ("growth_dev_challenge", 44, "V3T s1: 44.0 s"), ("cp_dev", 193, "V3T s1: 192.7 s"),
            ("open_growth (GH-L, GH-X)", 198, "V3T s1: 198.4 s"), ("GH-I", 66, "V3T s1: 66.0 s"), ("G4 gen", 385, "V3T s1: 385.0 s")]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    assert sha(S1_SPEC) == S1_SPEC_SHA and sha(S1_EXTRA) == S1_EXTRA_SHA, "V3T seed-1 eval spec changed"
    man = json.loads(MAN.read_text())
    step = man["schedule"]["max_steps"]
    assert step == man["schedule"]["checkpoints"][-1] and man["schedule"]["total_passes"] == 3.0 and step != 2622
    CK2 = f"{RUN2}/checkpoint-{step}"
    s1 = json.loads(S1_SPEC.read_text())
    spec = json.loads(json.dumps(s1).replace(L1, L2).replace(OUT1, OUT2).replace(f"{RUN2}/checkpoint-2622", CK2))
    c0 = spec[0]["cmd"]
    assert c0[c0.index("--step") + 1] == "2622"
    c0[c0.index("--step") + 1] = str(step)
    tu = spec[1]["cmd"]
    assert tu[4].endswith("/tooluse_fix/eval/gen_tooluse_v3t.py") and tu[tu.index("--models") + 1] == f"base,{L2},V3_s20261202", tu
    assert tu[tu.index("--v3t-step") + 1] == "2622"
    tu[tu.index("--v3t-step") + 1] = str(step)
    tu[tu.index("--models") + 1] = f"base,{L2}"
    spec[1]["cmd"] = tu[:4] + [str(ROOT / WRAP), "--v3t-label", L2] + tu[4:]
    # checks: only the intended substitutions happened
    j = json.dumps(spec)
    assert L1 not in j and OUT1 not in j and "V3_s20261202" not in j and "2622" not in j and "LATEST:" not in j and "SELECTED:" not in j
    assert len(spec) == len(s1) == 7
    for i, (a, b) in enumerate(zip(s1, spec)):
        assert {k: v for k, v in a.items() if k != "cmd"} == {k: v for k, v in b.items() if k != "cmd"}, i
        if i not in (0, 1):
            assert json.loads(json.dumps(a["cmd"]).replace(L1, L2).replace(OUT1, OUT2).replace(f"{RUN2}/checkpoint-2622", CK2)) == b["cmd"], i
    for st in spec[2:]:
        c = st["cmd"]
        assert c[c.index("--adapter") + 1] == CK2, c
    assert c0[c0.index("--run-dir") + 1] == RUN2
    t2 = spec[1]["cmd"]
    assert t2[t2.index("--v3t-run-dir") + 1] == RUN2 and t2[t2.index("--v3t-step") + 1] == str(step) and t2[7].endswith("gen_tooluse_v3t.py")
    for st in spec:
        assert "final" not in " ".join(st["cmd"]) and "/sealed/" not in " ".join(st["cmd"])
    sp = LANE / "eval/spec_eval_v3tc.json"
    sp.write_text(json.dumps(spec, indent=1))
    extra = S1_EXTRA.read_text().strip().split(",") + [RELABEL, WRAP]
    for f in extra:
        assert "final" not in f and "/sealed/" not in f and (ROOT / f).is_file(), f
    assert len(set(extra)) == len(extra)
    ep = LANE / "eval/extra_files_eval_v3tc.txt"
    ep.write_text(",".join(extra))
    pins_in = json.loads(S1_META.read_text())["pinned_inputs_sha256"]
    bad = [f for f, v in pins_in.items() if sha(ROOT / f) != v]
    assert not bad, f"V3T seed 1's pinned inputs changed: {bad}"
    exp_s = sum(e for _, e, _ in EXPECTED)
    lim_s = sum(s["limit"] for s in spec)
    F = f"{C}/eval/fetched"
    PY = "/workspace/participant/agentenv-posttraining-lab/.venv/bin/python -I -B"
    MODAL = "/workspace/participant/.local/bin/modal"
    pinned = ["assay_lab/v3/tooluse_fix/eval/gen_tooluse_v3t.py", "assay_lab/v3/tooluse_fix/eval/analyze_tooluse_v3t.py",
              "assay_lab/v3/tooluse_fix/eval/eval_v3t_check.py", "assay_lab/v3/tooluse_fix/ship_rule_v3t.py", RELABEL, WRAP,
              "assay_lab/v3/tooluse_fix_clean/ship_rule_v3tc.py", "assay_lab/v3/tooluse_fix_clean/eval/mkspec_eval_v3tc.py",
              "assay_lab/v3/tooluse_fix_clean/eval/overlap_v3tc.py",
              "assay_lab/v3/tooluse_fix_clean/V3TC_SFT_MANIFEST.json"]
    rule_common = (f"--manifest V3TC_SFT_MANIFEST.json --train-summary eval/fetched/V3Tc_meta/train_summary.json "
                   f"--checkpoint-json eval/fetched/CHECKPOINT_V3T.json --eval-spec eval/spec_eval_v3tc.json --tooluse-raw eval/fetched/tooluse "
                   f"--g4-json eval/g4/g4_{L2}.json --g4-validity eval/fetched/regress/validity.json "
                   f"--v3t-growth-dev eval/fetched/growth --v3t-cp-dev eval/fetched/cp/{L2}_A_dev --v3t-open eval/fetched/open/{L2} "
                   f"--v3t-indep eval/fetched/indep/{L2} --v3t-label {L2} --v3t-dev-label {L2}_A")
    base_args = (f"--base-growth-dev {R}/assay_lab/modal/results/growth --base-cp-dev {R}/assay_lab/modal/results/cp/base_A_dev "
                 f"--base-open {R}/assay_lab/v3/results/open/base --base-indep {R}/assay_lab/v3/results/indep/base")
    v3_args = (f"--v3-growth-dev {R}/assay_lab/v3/results/dev/growth --v3-cp-dev {R}/assay_lab/v3/results/dev/V3_s20261202_A_dev "
               f"--v3-open {R}/assay_lab/v3/results/open/V3_s20261202 --v3-indep {R}/assay_lab/v3/results/indep/V3_s20261202")
    TFF = f"{T}/eval/fetched"
    v3t_args = (f"--v3-growth-dev {TFF}/growth --v3-cp-dev {TFF}/cp/V3T_s20261202_A_dev --v3-open {TFF}/open/V3T_s20261202 "
                f"--v3-indep {TFF}/indep/V3T_s20261202 --v3-dev-label V3T_s20261202_A --v3-open-label V3T_s20261202 --v3-indep-label V3T_s20261202")
    meta = {"tool": "assay_lab/v3/tooluse_fix_clean/eval/mkspec_eval_v3tc.py", "tool_sha256": sha(__file__),
            "date": subprocess.run(["date"], capture_output=True, text=True).stdout.strip(), "status": "PREPARED, NOT LAUNCHED",
            "amendment": "tooluse_fix_clean/AMENDMENT_V3T_A3_DRAFT.md (hashed by the coordinator before launch)",
            "derived_from": {"spec": str(S1_SPEC), "sha256": S1_SPEC_SHA},
            "substitutions": [f"{L1} -> {L2}", f"checkpoint-2622 / --step 2622 / --v3t-step 2622 -> {step}", f"{OUT1} -> {OUT2}",
                              f"tool-use models base,{L1},V3_s20261202 -> base,{L2} (V3 arm dropped), run through {WRAP} -> {RELABEL} "
                              "(hashed gen_tooluse_v3t.py imported unchanged)"],
            "label": L2, "dev_label": L2 + "_A", "checkpoint": CK2, "last_step": step,
            "data_sha256": man["sha256"], "rows": man["rows"],
            "spec": str(sp), "spec_sha256": sha(sp), "extra_files": str(ep), "extra_files_sha256": sha(ep),
            "extra_files_note": f"V3T seed 1's list ({len(extra) - 2} files, unchanged) + relabel_v3t.py + relabel_v3tc.py",
            "files_sha256": {f: sha(ROOT / f) for f in pinned}, "pinned_inputs_sha256": pins_in,
            "post_run_pins_not_checked_by_launcher": {f: sha(ROOT / f) for f in ("assay_lab/v3/tooluse_fix/overlap/analyze_overlap.py",
                                                                                  "assay_lab/v3/tooluse_fix/overlap/OVERLAP_SETS.json")},
            "app": APP, "label_spend": LABEL_SPEND,
            "steps": [{"name": nm, "expected_s": e, "basis": b, "limit": s["limit"], "stall": s["stall"],
                       "continue_on_error": bool(s.get("continue_on_error"))} for (nm, e, b), s in zip(EXPECTED, spec)],
            "cost": {"rate_usd_per_h": RATE, "container_overhead_s": OVERHEAD_S, "expected_s": exp_s,
                     "expected_usd": round((exp_s + OVERHEAD_S) / 3600 * RATE, 2), "worst_case_all_limits_s": lim_s,
                     "worst_case_usd": round((lim_s + OVERHEAD_S) / 3600 * RATE, 2), "ifeval_cpu_job": "< $0.05"},
            "launch": f"systemd-run --user --unit=v3-tooluse-clean-eval bash {C}/eval/launch_eval_v3tc.sh   (after V3Tc training, "
                      f"once runs/{L2}_meta is on the volume)",
            "after_the_run": [
                f"1 fetch: {MODAL} volume get assay-lab-dec04 out/v3/tooluse_fix_clean/eval {F}/ --force   (expected layout fetched/{{CHECKPOINT_V3T.json, "
                "tooluse/, growth/, cp/, open/, indep/, regress/}; if the CLI nests it as fetched/eval/, use the nested dir)",
                f"  and:   {MODAL} volume get assay-lab-dec04 runs/{L2}_meta {F}/V3Tc_meta/ --force",
                f"2 IFEval (Modal CPU, unchanged lab_regress.py): cd {R}/assay_lab/modal && APP=assay-lab-regress-v3tc-ifeval "
                f"{MODAL} run lab_regress.py::score_ifeval --run {F}/regress",
                f"2-fallback (as V3T's pre-registered fallback): {MODAL} volume get assay-lab-dec04 out/v3/tooluse_fix_clean/eval/regress "
                f"{R}/assay_lab/regress/raw/main_v3tc/ --force; then cd {R}/assay_lab/modal && APP=assay-lab-regress-v3tc-ifeval "
                f"{MODAL} run lab_regress.py::score_ifeval --run main_v3tc",
                f"3 G4 score: {PY} {R}/assay_lab/v3/eval/g4_regress_v3.py score --label {L2} --raw {F}/regress --run main_v3tc "
                f"--g4-dir {C}/eval/g4   (after 2-fallback: --raw {R}/assay_lab/regress/raw/main_v3tc)",
                f"4 tool-use tables (V3Tc - base, all items): {PY} {C}/eval/relabel_v3tc.py --v3t-label {L2} {T}/eval/analyze_tooluse_v3t.py "
                f"--raw {F}/tooluse --run v3tc --set both --v3t-adapter {CK2} --out-dir {C}/eval/analysis",
                f"5 ship rule gates (a)-(d), DESCRIPTIVE VALIDATION run (ship forced false by the label override): cd {C} && {PY} ship_rule_v3tc.py "
                f"--comparator v3 --out eval/SHIP_RULE_V3Tc_validation.json {rule_common} {v3_args} {base_args}",
                f"6 V3Tc - V3T on the task sets (descriptive; gate (c) statistics with V3T seed 1's outputs as the comparator): cd {C} && {PY} "
                f"ship_rule_v3tc.py --comparator v3t --out eval/SHIP_RULE_V3Tc_vs_V3T_descriptive.json {rule_common} {v3t_args}",
                f"7 A2.3 overlap analysis on V3Tc's tool-use results (V3Tc - base on C, O_name, O_desc; descriptive): {PY} {C}/eval/overlap_v3tc.py "
                f"--label {L2} --raw {F}/tooluse --ref-dir {C}/eval/analysis --run v3tc --out-dir {C}/eval/overlap   (after step 4; reuses "
                "tooluse_fix/overlap/analyze_overlap.py's functions and OVERLAP_SETS.json unchanged, sha-pinned; compare with A2's V3T - base "
                "on C in tooluse_fix/overlap/OVERLAP_A2.json)"]}
    mp = LANE / "eval/spec_eval_v3tc.meta.json"
    mp.write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("spec_sha256", "checkpoint", "extra_files_note", "cost")}, indent=1))


if __name__ == "__main__":
    main()
