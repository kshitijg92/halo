"""V3Tc training (clean V3T retrain; local, PREPARED; nothing is launched). New files only, all under tooluse_fix_clean/:
  train/qwen3-8b-assay-v3tc-lora.modal.yaml  = V3T seed 1's hashed Modal YAML (tooluse_fix/train/qwen3-8b-assay-v3t-lora.modal.yaml,
                                               sha e396b4a4...) with exactly four keys changed: dataset (v3tc_sft.jsonl), max_steps,
                                               save_steps (both schedule_v3.plan(13,791 rows), as V3T), output_dir /vol/runs/V3Tc_s20261202.
                                               Seed stays 20261202 (like-for-like with shipped V3T). Asserted also equal to what
                                               train_halo_v3.py would build (tooluse_fix/mkspec_train_v3t.trainer_cfg, imported unchanged).
  train/qwen3-8b-assay-v3tc-lora.yaml        = V3T's manifest-form YAML with the same keys changed (dataset placeholder as V3T's).
  spec_train_v3tc.json                       = V3T seed 1's three steps (tooluse_fix/train_v3t_check.py pre, unchanged -> the literal
                                               `python scripts/training/sft.py <yaml>` in /workspace -> train_v3t_check.py post), with
                                               the new YAML, data sha and row count; the sft.py limit from the estimate x 1.25 (V3T's rule).
  spec_train_v3tc.meta.json, extra_files_train_v3tc.txt (data, check script, YAML, schedule_v3.py: the same closure as V3T's list).
Cost: V3T seed 1's measured sft.py step (8,982.9 s for 2,622 steps on 13,984 rows) scaled by padded tokens per pass (V3Tc / V3T, the
padded_tokens simulation of mkspec_train_v3t.py, imported unchanged), at $4.395/h + 90 s per container.
Run: /workspace/participant/agentenv-posttraining-lab/.venv/bin/python -I -B mkspec_train_v3tc.py"""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = Path("/workspace/participant/halo-assay-investigator")
TF = ROOT / "assay_lab/v3/tooluse_fix"
sys.path.insert(0, str(TF))
import mkspec_train_v3t as MK  # noqa: E402  (unchanged; importing runs guard.install(), not its main)
import yaml  # noqa: E402
from schedule_v3 import plan  # noqa: E402

PINS = {TF / "mkspec_train_v3t.py": "277873ec11ccd67fe9a4406cd9f666532cb0ce952a057cf4b5ffc1965d452915",
        TF / "train/qwen3-8b-assay-v3t-lora.modal.yaml": "e396b4a4d0ea91241aa79e9ac8b796bf1c0c24180502b7f3e85e0f4a8e8dc09a",
        TF / "train/qwen3-8b-assay-v3t-lora.yaml": "961138a51ed1a99fb9005d9d69ecd501970317c1fd5fc13ae9ba930f7459269e",
        TF / "spec_train_v3t.json": "35b49259d6a7850a28b8465359183f73992482444a6a3468c3522ef6634c7aae",
        TF / "train_v3t_check.py": "8a4fb64597598db2f976fa54c35a36f3909a8ddfa85b1765296d42ad213f7e2a",
        TF / "v3t_sft.jsonl": "437ab428770ba47ad76acb7e04fdb94b211acd6d4b4889a2ffe9ea4a32529b9c",
        ROOT / "assay_lab/v3/train/schedule_v3.py": "685397160aaede1d935fa243e5fb32549bc5b50f2aacc96403ab246ea61bfff5"}
S1_YAML, S1_MAN_YAML, S1_SPEC = TF / "train/qwen3-8b-assay-v3t-lora.modal.yaml", TF / "train/qwen3-8b-assay-v3t-lora.yaml", TF / "spec_train_v3t.json"
S1_DATA, S1_ROWS = TF / "v3t_sft.jsonl", 13984
DATA, MAN = HERE / "v3tc_sft.jsonl", HERE / "V3TC_SFT_MANIFEST.json"
OUT = "/vol/runs/V3Tc_s20261202"
CHANGED = ["dataset", "max_steps", "output_dir", "save_steps"]
S1_MEASURED = {"pre": 0.5, "sft.py": 8982.9, "post": 3.3}   # tooluse_fix/logs/v3_tooluse_fix_train_v3t.log STEP lines
S1_STEPS = 2622
USD_H, OVERHEAD_S = 4.395, 90
APP, LABEL = "assay-lab-v3-tooluse-clean-train", "v3_tooluse_clean_train"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def diff(a, b):
    return sorted(k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>"))


def main():
    bad = [str(p) for p, h in PINS.items() if sha(p) != h]
    assert not bad, f"V3T inputs changed: {bad}"
    man = json.loads(MAN.read_text())
    assert sha(DATA) == man["sha256"] and "tokens" in man and man["tokens"]["rows_over_3072"] == 0, "data / manifest"
    rows = man["rows"]
    s = plan(rows)
    assert s == man["schedule"] and s["updates_per_pass"] % 2 == 0 and s["total_passes"] == 3.0 and s["required_passes_actual"][-1] == 3.0, s
    s1 = yaml.safe_load(S1_YAML.read_text())
    assert s1["seed"] == 20261202 and s1["output_dir"] == "/vol/runs/V3T_s20261202" and s1["dataset"] == [str(S1_DATA)], s1
    yc = dict(s1, dataset=[str(DATA)], max_steps=s["max_steps"], save_steps=s["save_steps"], output_dir=OUT)
    d = diff(s1, yc)
    assert d == CHANGED, d
    assert yc == MK.trainer_cfg([str(DATA)], OUT, rows), "modal YAML differs from what train_halo_v3.py would build"
    assert yc["save_total_limit"] == len(s["checkpoints"]) + 1 and yc["seed"] == 20261202
    m1 = yaml.safe_load(S1_MAN_YAML.read_text())
    mc = dict(m1, dataset=["TODO-hf-user/assay-lab-train-v3tc@train"], max_steps=s["max_steps"], save_steps=s["save_steps"],
              output_dir="outputs/assay-lab-v3tc-s20261202")
    assert diff(m1, mc) == CHANGED
    od = HERE / "train"
    od.mkdir(parents=True, exist_ok=True)
    head = (f"# V3Tc s20261202 (clean V3T): V3's Halo SFT recipe on V3's 11,991 rows + {rows - 11991} cleaned tool-use rehearsal rows "
            f"({rows} rows, {s['max_steps']} updates = 3.0 passes).\n# V3T seed 1's YAML (sha {PINS[S1_YAML][:12]}...) with only "
            f"{', '.join(CHANGED)} changed. Written by assay_lab/v3/tooluse_fix_clean/mkspec_train_v3tc.py.\n")
    yp = od / "qwen3-8b-assay-v3tc-lora.modal.yaml"
    yp.write_text(head + "# Modal form (container locations).\n" + yaml.safe_dump(yc, sort_keys=False))
    assert yaml.safe_load(yp.read_text()) == yc
    mp = od / "qwen3-8b-assay-v3tc-lora.yaml"
    mp.write_text(head + "# Manifest form. Launch from the Halo repo root: python scripts/training/sft.py <this file>\n"
                  + yaml.safe_dump(mc, sort_keys=False))
    assert yaml.safe_load(mp.read_text()) == mc
    # cost: V3T's measured sft.py step x padded tokens per pass (V3Tc / V3T)
    H = MK.V.halo()
    lens = {k: [len(H.encode(json.loads(x)["messages"])[1]) for x in Path(p).read_text().splitlines()] for k, p in (("v3tc", DATA), ("v3t", S1_DATA))}
    assert len(lens["v3tc"]) == rows and len(lens["v3t"]) == S1_ROWS and sum(lens["v3tc"]) == man["tokens"]["row_tokens_total"]
    ratio = MK.padded_tokens(lens["v3tc"]) / MK.padded_tokens(lens["v3t"])
    est_sft = S1_MEASURED["sft.py"] * ratio
    per_step = S1_MEASURED["sft.py"] * s["max_steps"] / S1_STEPS
    limit = int(round(est_sft * 1.25 / 100.0) * 100)
    s1spec = json.loads(S1_SPEC.read_text())
    spec = json.loads(json.dumps(s1spec).replace(str(S1_YAML), str(yp)).replace(PINS[S1_DATA], man["sha256"]))
    for st in (spec[0], spec[2]):
        c = st["cmd"]
        assert c[c.index("--rows") + 1] == str(S1_ROWS)
        c[c.index("--rows") + 1] = str(rows)
    spec[1]["limit"] = limit
    assert spec[1]["cmd"] == ["PY", "scripts/training/sft.py", str(yp)]
    for a_, b_ in zip(s1spec, spec):
        assert {k: v for k, v in a_.items() if k not in ("cmd", "limit")} == {k: v for k, v in b_.items() if k not in ("cmd", "limit")}
    j = json.dumps(spec)
    assert str(S1_YAML) not in j and PINS[S1_DATA] not in j and str(S1_ROWS) not in j and "final" not in j and "/sealed/" not in j
    sp = HERE / "spec_train_v3tc.json"
    sp.write_text(json.dumps(spec, indent=1) + "\n")
    chk = TF / "train_v3t_check.py"
    extra = [str(p.resolve().relative_to(ROOT)) for p in (DATA, chk, yp, ROOT / "assay_lab/v3/train/schedule_v3.py")]
    s1extra = (TF / "extra_files_train_v3t.txt").read_text().strip().split(",")
    assert len(s1extra) == len(extra) == 4 and s1extra[1] == extra[1] and s1extra[3] == extra[3], (s1extra, extra)   # same closure
    ep = HERE / "extra_files_train_v3tc.txt"
    ep.write_text(",".join(extra))
    exp_s = S1_MEASURED["pre"] + est_sft + S1_MEASURED["post"]
    lim_s = sum(x["limit"] for x in spec)
    meta = {"tool": "assay_lab/v3/tooluse_fix_clean/mkspec_train_v3tc.py", "tool_sha256": sha(__file__),
            "date": subprocess.run(["date"], capture_output=True, text=True).stdout.strip(), "status": "PREPARED, NOT LAUNCHED",
            "data": str(DATA.relative_to(ROOT)), "data_sha256": man["sha256"], "rows": rows, "seed": yc["seed"], "schedule": s,
            "output": OUT, "meta_dir": OUT + "_meta", "last_checkpoint": f"{OUT}/checkpoint-{s['max_steps']} ({s['max_steps']} steps = 3.0 passes; no selection)",
            "yaml": str(yp.relative_to(ROOT)), "yaml_sha256": sha(yp), "manifest_form_yaml": str(mp.relative_to(ROOT)), "manifest_form_yaml_sha256": sha(mp),
            "keys_differing_from_v3t_s1_modal_yaml": {k: {"v3t": s1.get(k), "v3tc": yc.get(k)} for k in d},
            "modal_yaml_equals_train_halo_v3_config": True,
            "training_step": "the literal `python scripts/training/sft.py <yaml>` in /workspace, as V3T seed 1",
            "files_sha256": {e: sha(ROOT / e) for e in extra}, "v3t_inputs_sha256": {str(p.relative_to(ROOT)): h for p, h in PINS.items()},
            "spec": str(sp.relative_to(ROOT)), "spec_sha256": sha(sp), "extra_files": str(ep.relative_to(ROOT)), "extra_files_sha256": sha(ep),
            "app": APP, "label": LABEL,
            "estimate": {"basis": "V3T seed 1's measured sft.py step 8,982.9 s (2,622 steps, 13,984 rows) x padded tokens per pass V3Tc/V3T",
                         "padded_token_ratio_vs_v3t": round(ratio, 4), "steps_ratio_vs_v3t": round(s["max_steps"] / S1_STEPS, 4),
                         "sft_s_by_padded_tokens": round(est_sft, 1), "sft_s_by_steps_only": round(per_step, 1),
                         "expected_s": round(exp_s, 1), "expected_usd": round((exp_s + OVERHEAD_S) / 3600 * USD_H, 2),
                         "sft_step_limit_s": limit, "worst_case_all_limits_s": lim_s,
                         "worst_case_usd": round((lim_s + OVERHEAD_S) / 3600 * USD_H, 2)},
            "launch": f"systemd-run --user --unit=v3-tooluse-clean-train bash {HERE}/launch_train_v3tc.sh"}
    (HERE / "spec_train_v3tc.meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({k: meta[k] for k in ("yaml_sha256", "spec_sha256", "keys_differing_from_v3t_s1_modal_yaml", "estimate")}, indent=1, default=str))


if __name__ == "__main__":
    main()
