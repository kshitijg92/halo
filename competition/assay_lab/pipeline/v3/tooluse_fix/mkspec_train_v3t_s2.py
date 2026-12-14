"""V3T seed 2 training (AMENDMENT_V3T_A1 §A1.3; local, PREPARED; nothing is launched). New files only:
  train/qwen3-8b-assay-v3t-s2-lora.modal.yaml   = seed 1's hashed Modal YAML (train/qwen3-8b-assay-v3t-lora.modal.yaml, sha e396b4a4...)
                                                  with exactly two keys changed: seed 20261203, output_dir /vol/runs/V3T_s20261203
  spec_train_v3t_s2.json                        = seed 1's three steps (train_v3t_check.py pre -> the literal
                                                  `python scripts/training/sft.py <yaml>` in /workspace -> train_v3t_check.py post) on that YAML
  spec_train_v3t_s2.meta.json, extra_files_train_v3t_s2.txt
Same data (v3t_sft.jsonl, sha 437ab428...), same recipe and schedule (2,622 steps = 3.0 passes, checkpoints every 437; the last, 2622,
is used with no selection). The meta file records, mechanically, which keys differ from seed 1's YAML and from the competition YAML
(submission/halo/competition/assay_lab/train/qwen3-8b-assay-v3-lora.yaml, what run.command trains).
Cost basis: V3T seed 1's measured steps (logs/v3_tooluse_fix_train_v3t.log STEP lines: pre 0.5 s, sft.py 8,982.9 s, post 3.3 s).
Run: python3 -I -B mkspec_train_v3t_s2.py   (needs PyYAML: /workspace/participant/agentenv-posttraining-lab/.venv/bin/python)"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

import yaml  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = Path("/workspace/participant/halo-assay-investigator")
S1_YAML = HERE / "train/qwen3-8b-assay-v3t-lora.modal.yaml"
S1_YAML_SHA = "e396b4a4d0ea91241aa79e9ac8b796bf1c0c24180502b7f3e85e0f4a8e8dc09a"
S1_SPEC = HERE / "spec_train_v3t.json"
S1_SPEC_SHA = "35b49259d6a7850a28b8465359183f73992482444a6a3468c3522ef6634c7aae"
COMP = ROOT / "submission/halo/competition/assay_lab/train/qwen3-8b-assay-v3-lora.yaml"
DATA = HERE / "v3t_sft.jsonl"
DATA_SHA = "437ab428770ba47ad76acb7e04fdb94b211acd6d4b4889a2ffe9ea4a32529b9c"
ROWS = 13984
SEED2, OUT2 = 20261203, "/vol/runs/V3T_s20261203"
S1_MEASURED = {"pre": 0.5, "sft.py": 8982.9, "post": 3.3}
USD_H, OVERHEAD_S = 4.395, 90
APP, LABEL = "assay-lab-v3-tooluse-fix-train-s2", "v3_tooluse_fix_train_v3t_s2"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def diff(a, b):
    return sorted(k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>"))


def prereg_verify():
    bad, n = [], 0
    for x in (HERE / "PREREG_V3T.sha256").read_text().splitlines():
        if x.strip() and not x.startswith("#"):
            h, f = x.split(None, 1)
            n += 1
            if sha(HERE / f.strip()) != h:
                bad.append(f)
    return n, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(HERE))
    a = ap.parse_args()
    assert sha(S1_YAML) == S1_YAML_SHA and sha(S1_SPEC) == S1_SPEC_SHA and sha(DATA) == DATA_SHA, "seed-1 inputs changed"
    n, bad = prereg_verify()
    assert n == 29 and not bad, f"PREREG_V3T.sha256: {n} files, failing {bad}"   # A1.3 says 30; the file lists 29 hash lines + 1 comment
    txt = S1_YAML.read_text()
    s1 = yaml.safe_load(txt)
    assert s1["seed"] == 20261202 and s1["output_dir"] == "/vol/runs/V3T_s20261202" and s1["dataset"] == [str(DATA)], s1
    s2 = dict(s1, seed=SEED2, output_dir=OUT2)
    assert diff(s1, s2) == ["output_dir", "seed"]
    comp = yaml.safe_load(COMP.read_text())
    od = Path(a.out_dir)
    yp = od / "train/qwen3-8b-assay-v3t-s2-lora.modal.yaml"
    yp.parent.mkdir(parents=True, exist_ok=True)
    head = ("# V3T s20261203 (seed 2, AMENDMENT_V3T_A1 §A1.3): seed 1's Modal YAML (train/qwen3-8b-assay-v3t-lora.modal.yaml, sha "
            f"{S1_YAML_SHA[:12]}...)\n# with only seed and output_dir changed. Written by assay_lab/v3/tooluse_fix/mkspec_train_v3t_s2.py.\n")
    yp.write_text(head + yaml.safe_dump(s2, sort_keys=False))
    assert yaml.safe_load(yp.read_text()) == s2
    s1spec = json.loads(S1_SPEC.read_text())
    spec = json.loads(json.dumps(s1spec).replace(str(S1_YAML), str(yp)))
    assert [st["cmd"][4:6] if i != 1 else st["cmd"][:2] for i, st in enumerate(spec)] == \
        [[str(HERE / "train_v3t_check.py"), "pre"], ["PY", "scripts/training/sft.py"], [str(HERE / "train_v3t_check.py"), "post"]], spec
    assert spec[1]["cmd"] == ["PY", "scripts/training/sft.py", str(yp)] and all(str(S1_YAML) not in json.dumps(st) for st in spec)
    assert [s["limit"] for s in spec] == [s["limit"] for s in s1spec] and all(s["cwd"] == "/workspace" for s in spec)
    for st in spec:
        for c in st["cmd"]:
            assert "final" not in c and "/sealed/" not in c, c
    sp = od / "spec_train_v3t_s2.json"
    sp.write_text(json.dumps(spec, indent=1) + "\n")
    extra = [str(p.resolve().relative_to(ROOT)) for p in (DATA, HERE / "train_v3t_check.py", yp, ROOT / "assay_lab/v3/train/schedule_v3.py")]
    (od / "extra_files_train_v3t_s2.txt").write_text(",".join(extra))
    exp_s = sum(S1_MEASURED.values())
    lim_s = sum(s["limit"] for s in spec)
    meta = {"tool": "assay_lab/v3/tooluse_fix/mkspec_train_v3t_s2.py", "tool_sha256": sha(__file__),
            "date": subprocess.run(["date"], capture_output=True, text=True).stdout.strip(),
            "status": "PREPARED, NOT LAUNCHED", "amendment": "AMENDMENT_V3T_A1.md §A1.3 (sha256 ac634da9...)",
            "prereg_v3t_sha256_files_verified": n, "prereg_v3t_sha256_note": "A1.3 says 30 files; PREREG_V3T.sha256 has 29 hash lines (+1 comment line); all 29 verify",
            "data": str(DATA.relative_to(ROOT)), "data_sha256": DATA_SHA, "rows": ROWS, "seed": SEED2, "output": OUT2, "meta_dir": OUT2 + "_meta",
            "last_checkpoint": f"{OUT2}/checkpoint-2622 (2622 steps = 3.0 passes; no selection)",
            "yaml": str(yp.relative_to(ROOT)), "yaml_sha256": sha(yp),
            "keys_differing_from_seed1_modal_yaml": {k: {"seed1": s1.get(k), "seed2": s2.get(k)} for k in diff(s1, s2)},
            "keys_differing_from_competition_yaml": {k: {"competition": comp.get(k, "<absent>"), "seed2": s2.get(k, "<absent>")} for k in diff(comp, s2)},
            "competition_yaml": str(COMP.relative_to(ROOT)), "competition_yaml_sha256": sha(COMP),
            "training_step": "the literal `python scripts/training/sft.py <yaml>` in /workspace (run.command form), as seed 1",
            "files_sha256": {e: sha(ROOT / e) for e in extra}, "seed1_inputs_sha256": {"yaml": S1_YAML_SHA, "spec": S1_SPEC_SHA},
            "spec": str(sp.relative_to(ROOT)), "spec_sha256": sha(sp), "extra_files_sha256": sha(od / "extra_files_train_v3t_s2.txt"),
            "app": APP, "label": LABEL,
            "estimate": {"basis": "V3T seed 1's measured STEP times (same data, recipe and schedule)", "steps_s": S1_MEASURED,
                         "expected_s": round(exp_s, 1), "expected_usd": round((exp_s + OVERHEAD_S) / 3600 * USD_H, 2),
                         "worst_case_all_limits_s": lim_s, "worst_case_usd": round((lim_s + OVERHEAD_S) / 3600 * USD_H, 2)},
            "launch": f"systemd-run --user --unit=v3-tooluse-fix-train-s2 bash {HERE}/launch_train_v3t_s2.sh"}
    (od / "spec_train_v3t_s2.meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({k: meta[k] for k in ("yaml_sha256", "spec_sha256", "keys_differing_from_seed1_modal_yaml",
                                           "keys_differing_from_competition_yaml", "estimate")}, indent=1, default=str))


if __name__ == "__main__":
    main()
