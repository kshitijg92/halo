"""V3T training run, the checks around the literal training command (runs inside the Modal container; stdlib + yaml/torch/safetensors).

The training step itself is the manifest's command form, unchanged: `python scripts/training/sft.py <yaml>` in /workspace (Halo 1.3.0
image), with tooluse_fix/train/qwen3-8b-assay-v3t-lora.modal.yaml. This script does what assay_lab/v3/train/train_halo_v3.py did around
Halo's sft.py for V3, split into two steps because the literal command must run on its own:
  pre  : the dataset file's sha256 and row count equal the pins; max_steps / save_steps / save_total_limit equal schedule_v3.plan(rows);
         the output dir is absent or empty; a copy of the YAML goes to <out>_meta/halo_config.yaml.
  post : the same verification as train_halo_v3.py's tail: last checkpoint's adapter finite with nonzero LoRA B; global_step == max_steps
         == plan; every checkpoint of the plan exists with an adapter; finite positive losses; writes <out>_meta/train_summary.json with
         per-checkpoint n_tensors and lora_B_norm_sum (what the tool-use and G4 generators check an adapter against).
Usage: python -u -I -B train_v3t_check.py pre|post --yaml <modal yaml> --data-sha <sha> --rows <n>"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3/train")
from schedule_v3 import plan  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["pre", "post"])
    ap.add_argument("--yaml", required=True)
    ap.add_argument("--data-sha", required=True)
    ap.add_argument("--rows", type=int, required=True)
    a = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(Path(a.yaml).read_text())
    out = Path(cfg["output_dir"])
    assert "final" not in str(out) and "/sealed/" not in str(out), out
    meta = Path(str(out) + "_meta")
    sched = plan(a.rows)
    if a.stage == "pre":
        (data,) = cfg["dataset"]
        b = Path(data).read_bytes()
        assert hashlib.sha256(b).hexdigest() == a.data_sha, "dataset sha256"
        n = sum(1 for x in b.decode().splitlines() if x.strip())
        assert n == a.rows, (n, a.rows)
        assert cfg["max_steps"] == sched["max_steps"] and cfg["save_steps"] == sched["save_steps"], (cfg["max_steps"], cfg["save_steps"], sched)
        assert cfg["save_total_limit"] == len(sched["checkpoints"]) + 1 and cfg["save_strategy"] == "steps"
        assert not out.exists() or not any(out.iterdir()), f"{out} exists and is not empty"
        meta.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(a.yaml, meta / "halo_config.yaml")
        print("V3T_PRE", json.dumps({"rows": n, "schedule": sched, "config": cfg}), flush=True)
        return
    import torch
    from safetensors import safe_open
    steps = sched["max_steps"]
    ck = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    path = ck[-1] if ck else out
    if not (path / "adapter_model.safetensors").is_file():
        path = out
    state_p = path / "trainer_state.json"
    state = json.loads(state_p.read_text()) if state_p.exists() else None
    with safe_open(str(path / "adapter_model.safetensors"), framework="pt") as f:
        keys = list(f.keys())
        bn = 0.0
        for k in keys:
            t = f.get_tensor(k)
            assert torch.isfinite(t).all(), k
            if "lora_B" in k:
                bn += t.float().norm().item()
    assert len(keys) > 10 and bn > 0, "LoRA B zero"
    losses = [r["loss"] for r in (state or {}).get("log_history", []) if "loss" in r]
    assert state and state["global_step"] == state["max_steps"] == steps, (state and state["global_step"], steps)
    assert losses and all(math.isfinite(x) and x > 0 for x in losses)
    saved = {}
    for s in sched["checkpoints"]:
        cdir = out / f"checkpoint-{s}"
        assert (cdir / "adapter_model.safetensors").is_file(), f"missing checkpoint {cdir}"
        with safe_open(str(cdir / "adapter_model.safetensors"), framework="pt") as f:
            ks = list(f.keys())
            cb = sum(f.get_tensor(k).float().norm().item() for k in ks if "lora_B" in k)
        saved[s] = {"n_tensors": len(ks), "lora_B_norm_sum": cb, "passes": round(s / sched["updates_per_pass"], 4)}
    summary = {"adapter": str(path), "n_tensors": len(keys), "lora_B_norm_sum": bn, "global_step": state["global_step"],
               "max_steps": state["max_steps"], "loss_first": losses[:3], "loss_last": losses[-3:], "seed": cfg["seed"],
               "max_length": cfg["max_length"], "data": cfg["dataset"], "v3_schedule": sched, "rows": a.rows, "checkpoints": saved}
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "train_summary.json").write_text(json.dumps(summary, indent=1))
    print("TRAIN_SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
