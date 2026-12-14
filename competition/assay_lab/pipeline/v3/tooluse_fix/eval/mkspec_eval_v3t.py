"""V3T post-training eval job (local, PREPARED; nothing is launched): writes eval/spec_eval_v3t.json, eval/extra_files_eval_v3t.txt and
eval/spec_eval_v3t.meta.json from the FROZEN mix manifest (V3T_SFT_MANIFEST.json: the last checkpoint N = schedule.max_steps, 3.0 passes).
Every V3T step names /vol/runs/V3T_s20261202/checkpoint-<N> explicitly (never LATEST: or SELECTED:). One H100 container
(assay_lab/v3/train/lab_v3.py::job, unchanged), steps in this order:
  0 eval_v3t_check.py            checkpoint-<N> is the verified last checkpoint (no continue_on_error: a failure stops the job)
  1 gen_tooluse_v3t.py           tool use: base, V3T, V3 on the A5 600 and the 380 holdout (base and V3 on the 600 are reruns)
  2 run_growth_eval.py challenge growth dev challenge, as V3's spec step (modal/unmerged.py, budget A, bf16), label V3T_s20261202_A
  3 run_cp_eval.py dev           CP dev (320 members = 160 pairs), as V3's spec step; --out basename V3T_s20261202_A_dev (= the phase)
  4 run_v3_eval.py open growth   GH-L / GH-X (v3/eval/open/growth.jsonl), as V3's open step (stall 1200 per AMENDMENT_V3_A3)
  5 run_v3_eval.py GH-I          v3/indep/growth_indep.jsonl, as indep/spec_indep_eval.json
  6 g4_regress_v3.py gen         G4 (MMLU, ARC, GSM8K, IFEval; 400 each), as V3's spec step; base is not regenerated (REGRESS main run)
All outputs under /vol/out/v3/tooluse_fix/eval/. Extra files = train/extra_files_v3.txt (unchanged list, 34 files) + the GH-I episodes
+ the two tool-use item files + this lane's gen_tooluse_v3t.py and eval_v3t_check.py.
Cost basis: the measured step times of V3's jobs (logs, STEP lines only): growth challenge 37.5-39.5 s, CP dev 185-204 s, open growth
190-200 s, GH-I 61-73 s, G4 gen 340-447 s, A5 tool use 109-124 s per model on the 600 (the 380 holdout is 61.5% of the 600's prompt
tokens); $4.395/h + 90 s per container, as the lane guard.
Run: python3 -I -B mkspec_eval_v3t.py [--manifest V3T_SFT_MANIFEST.json] [--out-dir eval/]"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path("/workspace/participant/halo-assay-investigator")
LANE = ROOT / "assay_lab/v3/tooluse_fix"
R = str(ROOT)
RUNNER = R + "/assay_lab/eval/runner"
V3T_DATA_SHA = "437ab428770ba47ad76acb7e04fdb94b211acd6d4b4889a2ffe9ea4a32529b9c"
RUN_DIR = "/vol/runs/V3T_s20261202"
OUT = "/vol/out/v3/tooluse_fix/eval"
LABEL, DEV_LABEL = "V3T_s20261202", "V3T_s20261202_A"
RATE, OVERHEAD_S = 4.395, 90
GPU = ["--model", "/vol/qwen3-8b", "--mem-budget-gib", "40", "--reserved-cap-gib", "70"]
ADDED = ["assay_lab/v3/indep/growth_indep.jsonl", "assay_lab/regress/tooluse/items/bfcl_tooluse.jsonl",
         "assay_lab/regress/tooluse/holdout/bfcl_tooluse_holdout.jsonl", "assay_lab/v3/tooluse_fix/eval/gen_tooluse_v3t.py",
         "assay_lab/v3/tooluse_fix/eval/eval_v3t_check.py"]
PINNED_INPUTS = {"assay_lab/v3/indep/growth_indep.jsonl": "aaf3194828bb9ec0690b2b10b2ce8ee952bd85229505f4ad4eec75256ed6b6d0",
                 "assay_lab/v3/eval/open/growth.jsonl": "fd8a020a0f2f749648b8df86209350fa90f4c0f950d93dce1fb2da0b7ba36da8",
                 "assay_lab/regress/tooluse/items/bfcl_tooluse.jsonl": "2f2abf27abd52b9465375c7f52c03ed1647d8785ad22176d71300277d1389f68",
                 "assay_lab/regress/tooluse/holdout/bfcl_tooluse_holdout.jsonl": "a8c2f11eb7e42e5a9807511c8d75bc3d3e9e8087927a6f505a7b40013e9f1ae5",
                 "assay_lab/v3/eval/g4_regress_v3.py": "f321ab7529cdcf2a5e1a64d7851e6be163560db0d16a5f9a4ff6439093de486b",
                 "assay_lab/v3/eval/run_v3_eval.py": "ee57c07a2c3614b66d6bb1d95790b6483474d3b8a2325bf139d75f6d11fd6b43",
                 "assay_lab/modal/unmerged.py": "8324ce4f0d09ef44d24b2a3a6e48164d67bacd1eab448c463637778c21475c79",
                 "assay_lab/modal/gen_regress.py": "30e3f485bf553a6ecb23a107031f22214285183c1478b761c3fac9986642fcb3"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def steps(n):
    ck = f"{RUN_DIR}/checkpoint-{n}"
    py = ["PY", "-u", "-I", "-B"]
    return [
        ({"cmd": py + [str(LANE / "eval/eval_v3t_check.py"), "--run-dir", RUN_DIR, "--step", str(n), "--out", f"{OUT}/CHECKPOINT_V3T.json"],
          "cwd": "/workspace", "limit": 300, "stall": 240}, "check", 20, "local check: reads one adapter (~100 MB)"),
        ({"cmd": py + [str(LANE / "eval/gen_tooluse_v3t.py"), "--out", f"{OUT}/tooluse", "--sets", "main,holdout",
                       "--models", f"base,{LABEL},V3_s20261202", "--v3t-run-dir", RUN_DIR, "--v3t-step", str(n), "--deadline-s", "1500"],
          "cwd": "/workspace", "limit": 1800, "stall": 600, "continue_on_error": True}, "tooluse", 620,
         "load ~30 s + 3 models x (A5 600: 109-124 s measured + holdout 380: ~0.615 x that)"),
        ({"cmd": ["PY", "-I", "-B", R + "/assay_lab/modal/unmerged.py", "run_growth_eval.py", "--budget", "A", "--layout", "challenge",
                  "--precision", "bf16", "--model", "/vol/qwen3-8b", "--out", f"{OUT}/growth", "--label", DEV_LABEL, "--mem-budget-gib", "40",
                  "--reserved-cap-gib", "70", "--adapter", ck], "cwd": RUNNER, "limit": 300, "stall": 240, "continue_on_error": True},
         "growth_dev_challenge", 40, "measured 37.5-39.5 s (V3 seeds 1-3)"),
        ({"cmd": ["PY", "-I", "-B", R + "/assay_lab/modal/unmerged.py", "run_cp_eval.py", "--budget", "A", "--set", "dev", "--precision", "bf16",
                  "--model", "/vol/qwen3-8b", "--out", f"{OUT}/cp/{DEV_LABEL}_dev", "--label", DEV_LABEL, "--mem-budget-gib", "40",
                  "--reserved-cap-gib", "70", "--adapter", ck], "cwd": RUNNER, "limit": 400, "stall": 240, "continue_on_error": True},
         "cp_dev", 205, "measured 185-204 s"),
        ({"cmd": py + [R + "/assay_lab/v3/eval/run_v3_eval.py", "--episodes", R + "/assay_lab/v3/eval/open/growth.jsonl", "--family", "growth",
                       "--out", f"{OUT}/open/{LABEL}", "--label", LABEL] + GPU + ["--adapter", ck],
          "cwd": RUNNER, "limit": 1170, "stall": 1200, "continue_on_error": True}, "open_growth (GH-L, GH-X)", 200, "measured 190-200 s"),
        ({"cmd": py + [R + "/assay_lab/v3/eval/run_v3_eval.py", "--episodes", R + "/assay_lab/v3/indep/growth_indep.jsonl", "--family", "growth",
                       "--out", f"{OUT}/indep/{LABEL}", "--label", LABEL] + GPU + ["--adapter", ck],
          "cwd": RUNNER, "limit": 1200, "stall": 600, "continue_on_error": True}, "GH-I", 75, "measured 61-73 s"),
        ({"cmd": py + [R + "/assay_lab/v3/eval/g4_regress_v3.py", "gen", "--label", LABEL, "--adapter", ck, "--run-dir", RUN_DIR,
                       "--out", f"{OUT}/regress", "--deadline-s", "2400"],
          "cwd": "/workspace", "limit": 2700, "stall": 600, "continue_on_error": True}, "G4 gen", 450, "measured 340-447 s"),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(LANE / "V3T_SFT_MANIFEST.json"))
    ap.add_argument("--out-dir", default=str(LANE / "eval"))
    a = ap.parse_args()
    assert "final" not in " ".join(sys.argv)
    man = json.loads(Path(a.manifest).read_text())
    sch = man["schedule"]
    n = sch["max_steps"]
    assert sch["total_passes"] == 3.0 and sch["required_passes_actual"][-1] == 3.0 and sch["checkpoints"][-1] == n, sch
    real = Path(a.manifest).resolve() == (LANE / "V3T_SFT_MANIFEST.json").resolve()
    if real:
        assert man["sha256"] == V3T_DATA_SHA and sha(LANE / "v3t_sft.jsonl") == V3T_DATA_SHA, "mix is not the frozen V3T file"
    for f, h in PINNED_INPUTS.items():
        assert sha(ROOT / f) == h, f
    base_extra = (ROOT / "assay_lab/v3/train/extra_files_v3.txt").read_text().strip().split(",")
    extra = base_extra + [f for f in ADDED if f not in base_extra]
    for f in extra:
        assert "final" not in f and "/sealed/" not in f and (ROOT / f).is_file(), f
    st = steps(n)
    spec = [s for s, *_ in st]
    for s in spec:
        assert "final" not in " ".join(s["cmd"]) and not any(x.startswith(("LATEST:", "SELECTED:")) for x in s["cmd"]), s["cmd"]
    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    (od / "spec_eval_v3t.json").write_text(json.dumps(spec, indent=1))
    (od / "extra_files_eval_v3t.txt").write_text(",".join(extra))
    exp_s = sum(e for _, _, e, _ in st)
    lim_s = sum(s["limit"] for s in spec)
    T = str(LANE)
    meta = {"tool": "assay_lab/v3/tooluse_fix/eval/mkspec_eval_v3t.py", "tool_sha256": sha(__file__),
            "date": subprocess.run(["date"], capture_output=True, text=True).stdout.strip(),
            "status": "PREPARED, NOT LAUNCHED", "manifest": str(a.manifest), "manifest_sha256": sha(a.manifest), "frozen_mix": real,
            "v3t_data_sha256": man["sha256"], "last_step": n, "checkpoint": f"{RUN_DIR}/checkpoint-{n}", "passes": sch["total_passes"],
            "spec": str(od / "spec_eval_v3t.json"), "spec_sha256": sha(od / "spec_eval_v3t.json"),
            "extra_files": str(od / "extra_files_eval_v3t.txt"), "extra_files_sha256": sha(od / "extra_files_eval_v3t.txt"),
            "extra_files_note": f"train/extra_files_v3.txt ({len(base_extra)} files, unchanged) + {len(extra) - len(base_extra)} added",
            "files_sha256": {f: sha(ROOT / f) for f in ADDED + ["assay_lab/v3/tooluse_fix/eval/mkspec_eval_v3t.py"]},
            "pinned_inputs_sha256": PINNED_INPUTS,
            "app": "assay-lab-v3-tooluse-fix-eval", "label": "v3_tooluse_fix_eval",
            "steps": [{"name": nm, "expected_s": e, "basis": b, "limit": s["limit"], "stall": s["stall"],
                       "continue_on_error": bool(s.get("continue_on_error"))} for s, nm, e, b in st],
            "cost": {"rate_usd_per_h": RATE, "container_overhead_s": OVERHEAD_S, "expected_s": exp_s,
                     "expected_usd": round((exp_s + OVERHEAD_S) / 3600 * RATE, 2), "worst_case_all_limits_s": lim_s,
                     "worst_case_usd": round((lim_s + OVERHEAD_S) / 3600 * RATE, 2),
                     "ifeval_cpu_job": "lab_regress.py::score_ifeval: CPU (2 cores, debian_slim + lm_eval 0.4.13), one model, about 1-3 min: < $0.05"},
            "launch": f"systemd-run --user --unit=v3-tooluse-fix-eval bash {T}/eval/launch_eval_v3t.sh",
            "after_the_run": [
                f"1 fetch: modal volume get assay-lab-dec04 out/v3/tooluse_fix/eval {T}/eval/fetched/ --force   (expected layout: "
                "fetched/{CHECKPOINT_V3T.json, tooluse/, growth/, cp/, open/, indep/, regress/}; if the CLI nests it as fetched/eval/, use that)",
                f"  and:   modal volume get assay-lab-dec04 runs/V3T_s20261202_meta {T}/eval/fetched/V3T_meta/ --force   (train_summary.json)",
                f"2 IFEval checker (Modal CPU, unchanged lab_regress.py; --run is an absolute path, so lab_regress's REG/'raw'/run resolves to it "
                f"and ifeval_scores.json is written into this lane): cd {R}/assay_lab/modal && APP=assay-lab-regress-v3t-ifeval "
                f"/workspace/participant/.local/bin/modal run lab_regress.py::score_ifeval --run {T}/eval/fetched/regress",
                f"2-fallback (pre-registered; only if the absolute --run path fails on Modal): modal volume get assay-lab-dec04 "
                f"out/v3/tooluse_fix/eval/regress {R}/assay_lab/regress/raw/main_v3t/ --force; then cd {R}/assay_lab/modal && "
                f"APP=assay-lab-regress-v3t-ifeval /workspace/participant/.local/bin/modal run lab_regress.py::score_ifeval --run main_v3t",
                f"3 G4 score (local, agentenv venv): /workspace/participant/agentenv-posttraining-lab/.venv/bin/python -I -B {R}/assay_lab/v3/eval/g4_regress_v3.py "
                f"score --label {LABEL} --raw {T}/eval/fetched/regress --run main_v3t --g4-dir {T}/eval/g4   (writes eval/g4/g4_{LABEL}.json; "
                "copies the REGRESS base/JM raw into eval/g4/raw/main_v3t/)",
                f"3-fallback (after 2-fallback): the same command with --raw {R}/assay_lab/regress/raw/main_v3t",
                f"4 tool-use tables (local): /workspace/participant/agentenv-posttraining-lab/.venv/bin/python -I -B {T}/eval/analyze_tooluse_v3t.py "
                f"--raw {T}/eval/fetched/tooluse --run v3t --set both --v3t-adapter {RUN_DIR}/checkpoint-{n}",
                f"5 ship rule (local): see PREREG_V3T_DRAFT.md §6 for the full command (ship_rule_v3t.py, comparator paths explicit)"]}
    (od / "spec_eval_v3t.meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("last_step", "checkpoint", "spec_sha256", "extra_files_note", "cost")}, indent=1))


if __name__ == "__main__":
    main()
