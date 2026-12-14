"""Open kill, open v2 and CP-open on V3T seed 1 (AMENDMENT_V3T_A1 §A1.4; local, PREPARED; nothing is launched). New files only:
eval/spec_open_v3t.json and eval/spec_open_v3t.meta.json.
Steps = V3's own open steps, copied mechanically from assay_lab/v3/train/spec_v3_s20261202.json (sha 23fdaba9...; cp, v2, kill in its
order) with only these substitutions, asserted:
  --label V3_s20261202_sel -> V3T_s20261202; --adapter SELECTED:/vol/out/v3/selected_s20261202.json -> /vol/runs/V3T_s20261202/checkpoint-2622;
  --out /vol/out/v3/open/V3_s20261202 -> /vol/out/v3/tooluse_fix/eval_open/V3T_s20261202 (a new directory: run_v3_eval.py names its log
  <label>__progress.jsonl, so seed 1's eval/open/V3T_s20261202 (open growth) is left alone);
  v2: stall 300 -> 1,200 from the start (AMENDMENT_V3_A3; = spec_v3_v2rerun_V3.json, sha 6dab2b4e..., whose limit 8,145 is unchanged).
Added in front: step 0, eval_v3t_check.py on /vol/runs/V3T_s20261202 step 2622 (as in seed 1's eval; no continue_on_error), so a changed
or missing checkpoint stops the job before any episode runs.
Extra files: seed 1's eval list eval/extra_files_eval_v3t.txt (hashed in PREREG_V3T.sha256), used as is: it is V3's
train/extra_files_v3.txt (which carries the kill/v2/cp episode files, engines and adapters V3's own open steps ran with) plus
eval_v3t_check.py and the tool-use files.
Cost: the coordinator's measured V3 step times (kill 520 s, v2 rerun 1,692 s, CP-open 359 s) + step 0 (seed 1: 4.3 s).
Run: python3 -I -B eval/mkspec_open_v3t.py"""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path("/workspace/participant/halo-assay-investigator")
LANE = ROOT / "assay_lab/v3/tooluse_fix"
V3_SPEC, V3_SPEC_SHA = ROOT / "assay_lab/v3/train/spec_v3_s20261202.json", "23fdaba99107e6b78a3449c876f97af10c82a1dea8fdd9b0b1a52672e40f071d"
V2_RERUN, V2_RERUN_SHA = ROOT / "assay_lab/v3/train/spec_v3_v2rerun_V3.json", "6dab2b4e46c2010e90d2c48129ffec95b80788ea799379e323d0f15e79a38c8a"
S1_EVAL, S1_EVAL_SHA = LANE / "eval/spec_eval_v3t.json", "755bc424c470fc10960d3aafb1ba190e8b6826926118a52c85ff0b670c98837e"
EXTRA, EXTRA_SHA = LANE / "eval/extra_files_eval_v3t.txt", "ba1fa63fcfd8b1796fe1da537e44ebcb05d957fdbf334dac39775d082c74d2f8"
EPISODES = {"kill": "825533e7ae0f6f2ec7ada3e4a70577ec386b24497bedff344e10f1cce8f4044c",
            "v2": "13a5a2f3f4b5a3cd63f36a26039d0fb145b8bc0f51f6ae72dedab3dc666fcbe3",
            "cp": "3aa00e7f47a532788ac9d70323c2f1fa577f596f469f9862e36de0f076e97b95"}
LABEL, CKPT = "V3T_s20261202", "/vol/runs/V3T_s20261202/checkpoint-2622"
OUT_V3, OUT = "/vol/out/v3/open/V3_s20261202", "/vol/out/v3/tooluse_fix/eval_open/V3T_s20261202"
SUBS = {"V3_s20261202_sel": LABEL, "SELECTED:/vol/out/v3/selected_s20261202.json": CKPT, OUT_V3: OUT}
MEASURED = {"check": 4.3, "cp": 359, "v2": 1692, "kill": 520}
RATE, OVERHEAD_S = 4.395, 90


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fam_of(st):
    c = st["cmd"]
    return c[c.index("--family") + 1] if "--family" in c else None


def main():
    for p, h in ((V3_SPEC, V3_SPEC_SHA), (V2_RERUN, V2_RERUN_SHA), (S1_EVAL, S1_EVAL_SHA), (EXTRA, EXTRA_SHA)):
        assert sha(p) == h, f"{p} changed"
    for f, h in EPISODES.items():
        assert sha(ROOT / f"assay_lab/v3/eval/open/{f}.jsonl") == h, f
    v3 = [st for st in json.loads(V3_SPEC.read_text()) if "/v3/eval/open/" in " ".join(st["cmd"]) and fam_of(st) in EPISODES]
    assert [fam_of(st) for st in v3] == ["cp", "v2", "kill"], [fam_of(st) for st in v3]
    rerun = json.loads(V2_RERUN.read_text())
    assert len(rerun) == 1 and rerun[0]["cmd"] == v3[1]["cmd"] and rerun[0]["stall"] == 1200 and rerun[0]["limit"] == v3[1]["limit"]
    steps = []
    for st in v3:
        c = list(st["cmd"])
        for i, x in enumerate(c):
            c[i] = SUBS.get(x, x)
        assert c[c.index("--episodes") + 1] == str(ROOT / f"assay_lab/v3/eval/open/{fam_of(st)}.jsonl")
        assert c[c.index("--label") + 1] == LABEL and c[c.index("--adapter") + 1] == CKPT and c[c.index("--out") + 1] == OUT
        assert [x for x in c if x not in SUBS.values()] == [x for x in st["cmd"] if x not in SUBS], "only the three substitutions"
        new = dict(st, cmd=c)
        if fam_of(st) == "v2":
            new["stall"] = 1200
        steps.append(new)
    chk = json.loads(S1_EVAL.read_text())[0]
    assert chk["cmd"][4].endswith("/eval/eval_v3t_check.py") and "continue_on_error" not in chk
    chk = json.loads(json.dumps(chk).replace("/vol/out/v3/tooluse_fix/eval/CHECKPOINT_V3T.json",
                                             "/vol/out/v3/tooluse_fix/eval_open/CHECKPOINT_V3T.json"))
    assert chk["cmd"][chk["cmd"].index("--run-dir") + 1] == "/vol/runs/V3T_s20261202" and chk["cmd"][chk["cmd"].index("--step") + 1] == "2622"
    spec = [chk] + steps
    j = json.dumps(spec)
    assert "SELECTED:" not in j and "LATEST:" not in j and "V3_s20261202" not in j and "final" not in j and "/sealed/" not in j
    sp = LANE / "eval/spec_open_v3t.json"
    sp.write_text(json.dumps(spec, indent=1))
    extra = EXTRA.read_text().strip().split(",")
    for f in ["assay_lab/v3/eval/run_v3_eval.py", "assay_lab/v3/tooluse_fix/eval/eval_v3t_check.py",
              *[f"assay_lab/v3/eval/open/{f}.jsonl" for f in EPISODES]]:
        assert f in extra, f
    exp_s = sum(MEASURED.values())
    lim_s = sum(s["limit"] for s in spec)
    T = str(LANE)
    PY = "/workspace/participant/agentenv-posttraining-lab/.venv/bin/python -I -B"
    pinned = ["assay_lab/v3/tooluse_fix/eval/eval_v3t_check.py", "assay_lab/v3/eval/run_v3_eval.py", "assay_lab/v3/envs/_common.py",
              "assay_lab/v3/tooluse_fix/eval/mkspec_open_v3t.py", "assay_lab/v3/tooluse_fix/eval/analyze_open_v3t.py",
              *[f"assay_lab/v3/eval/open/{f}.jsonl" for f in EPISODES]]
    meta = {"tool": "assay_lab/v3/tooluse_fix/eval/mkspec_open_v3t.py", "tool_sha256": sha(__file__),
            "date": subprocess.run(["date"], capture_output=True, text=True).stdout.strip(), "status": "PREPARED, NOT LAUNCHED",
            "amendment": "AMENDMENT_V3T_A1.md §A1.4 (sha256 ac634da9...)",
            "derived_from": {"v3_spec": str(V3_SPEC), "sha256": V3_SPEC_SHA, "v2_rerun_spec": str(V2_RERUN), "v2_rerun_sha256": V2_RERUN_SHA},
            "substitutions": [f"{k} -> {v}" for k, v in SUBS.items()] + ["v2 stall 300 -> 1200 (AMENDMENT_V3_A3)",
                                                                         "step 0 eval_v3t_check.py added (seed 1's eval step 0, out eval_open/)"],
            "order": "V3's spec order: cp, v2, kill (every episode step continue_on_error, as V3's)",
            "label": LABEL, "checkpoint": CKPT, "out": OUT,
            "spec": str(sp), "spec_sha256": sha(sp), "extra_files": str(EXTRA), "extra_files_sha256": EXTRA_SHA,
            "files_sha256": {f: sha(ROOT / f) for f in pinned},
            "app": "assay-lab-v3-tooluse-fix-open", "label_spend": "v3_tooluse_fix_open_v3t",
            "steps": [{"name": n, "expected_s": MEASURED[n], "limit": s["limit"], "stall": s["stall"], "continue_on_error": bool(s.get("continue_on_error"))}
                      for n, s in zip(["check", "cp", "v2", "kill"], spec)],
            "cost": {"basis": "coordinator's V3 measured steps: kill 520 s, v2 rerun 1,692 s, CP-open 359 s; step 0 4.3 s (seed 1)",
                     "rate_usd_per_h": RATE, "container_overhead_s": OVERHEAD_S, "expected_s": round(exp_s, 1),
                     "expected_usd": round((exp_s + OVERHEAD_S) / 3600 * RATE, 2), "worst_case_all_limits_s": lim_s,
                     "worst_case_usd": round((lim_s + OVERHEAD_S) / 3600 * RATE, 2)},
            "launch": f"systemd-run --user --unit=v3-tooluse-fix-open bash {T}/eval/launch_open_v3t.sh   (independent of seed 2; can run now)",
            "after_the_run": [
                f"1 fetch: modal volume get assay-lab-dec04 out/v3/tooluse_fix/eval_open {T}/eval_open/fetched/ --force   (a new local dir: "
                "seed 1's eval/fetched/ is not touched; if the CLI nests it, use the nested dir)",
                f"2 analysis: cd {T} && {PY} eval/analyze_open_v3t.py --v3t-dir eval_open/fetched/V3T_s20261202 --out eval_open/OPEN_V3T.json"]}
    (LANE / "eval/spec_open_v3t.meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("spec_sha256", "steps", "cost")}, indent=1))


if __name__ == "__main__":
    main()
