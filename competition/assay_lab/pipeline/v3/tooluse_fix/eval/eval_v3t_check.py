"""V3T eval job, step 0 (inside the Modal container; stdlib + torch/safetensors): the checkpoint every V3T eval step names must be the
LAST checkpoint of the V3T run (3.0 passes; no selection, pre-registered check (d)). Fails the job (non-zero exit; this step has no
continue_on_error) before any eval runs if:
  - <run-dir>_meta/train_summary.json is missing, or its max_steps / global_step differ from --step, or checkpoints[<step>].passes != 3.0;
  - the highest checkpoint-* on disk that holds an adapter is not checkpoint-<step>;
  - the adapter's tensor count / LoRA-B norm sum differ from the training record (same reading as gen_regress.file_norm: exact count,
    relative 1e-9 on the norm).
Writes <out> (CHECKPOINT_V3T.json: path, step, adapter sha256, norms, the summary fields it checked). Never names a checkpoint by
LATEST: or SELECTED:.
Usage: python -u -I -B eval_v3t_check.py --run-dir /vol/runs/V3T_s20261202 --step N --out /vol/out/v3/tooluse_fix/eval/CHECKPOINT_V3T.json"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert "final" not in " ".join(sys.argv) and "/sealed/" not in " ".join(sys.argv)
    run = Path(a.run_dir)
    ck = run / f"checkpoint-{a.step}"
    summ = json.loads((Path(str(run) + "_meta") / "train_summary.json").read_text())
    rec = summ["checkpoints"][str(a.step)]
    on_disk = sorted(int(p.name.split("-")[-1]) for p in run.glob("checkpoint-*") if (p / "adapter_model.safetensors").is_file())
    from safetensors import safe_open
    with safe_open(str(ck / "adapter_model.safetensors"), framework="pt") as f:
        keys = list(f.keys())
        bn = sum(f.get_tensor(k).float().norm().item() for k in keys if "lora_B" in k)
    out = {"path": str(ck), "step": a.step, "adapter_sha256": hashlib.sha256((ck / "adapter_model.safetensors").read_bytes()).hexdigest(),
           "file_n_tensors": len(keys), "file_lora_B_norm_sum": bn, "summary_checkpoint": rec, "summary_max_steps": summ.get("max_steps"),
           "summary_global_step": summ.get("global_step"), "summary_rows": summ.get("rows"), "summary_seed": summ.get("seed"),
           "summary_data": summ.get("data"), "highest_on_disk": on_disk[-1] if on_disk else None, "checkpoints_on_disk": on_disk}
    checks = {"max_steps_eq_step": summ.get("max_steps") == a.step, "global_step_eq_step": summ.get("global_step") == a.step,
              "passes_3": rec.get("passes") == 3.0, "highest_on_disk_eq_step": out["highest_on_disk"] == a.step,
              "n_tensors_match": len(keys) == rec["n_tensors"], "norm_match": abs(bn - rec["lora_B_norm_sum"]) <= 1e-9 * rec["lora_B_norm_sum"]}
    out["checks"], out["ok"] = checks, all(checks.values())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("V3T_CHECKPOINT", json.dumps(out), flush=True)
    if not out["ok"]:
        raise SystemExit(f"checkpoint-{a.step} is not the verified last checkpoint: {[k for k, v in checks.items() if not v]}")


if __name__ == "__main__":
    main()
