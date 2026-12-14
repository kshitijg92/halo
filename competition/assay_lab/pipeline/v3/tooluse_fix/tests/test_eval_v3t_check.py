"""CPU test of eval/eval_v3t_check.py on a fake run directory (tiny random safetensors adapters; nothing real). Cases: the last
checkpoint passes; a non-last step fails; a norm mismatch fails; a checkpoint on disk beyond the summary's last step fails.
Run: /workspace/participant/agentenv-posttraining-lab/.venv/bin/python -I -B tests/test_eval_v3t_check.py"""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

LANE = Path(__file__).resolve().parents[1]
W = LANE / "work/ckcheck"
STEPS = [437, 874, 1311, 1748, 2185, 2622]


def build(extra_step=None, bad_norm=False):
    shutil.rmtree(W, ignore_errors=True)
    run = W / "runs/V3T_s20261202"
    ck = {}
    g = torch.Generator().manual_seed(0)
    for s in STEPS + ([extra_step] if extra_step else []):
        d = run / f"checkpoint-{s}"
        d.mkdir(parents=True)
        t = {f"m.{i}.lora_A.weight": torch.randn(4, 8, generator=g) for i in range(6)}
        t.update({f"m.{i}.lora_B.weight": torch.randn(8, 4, generator=g) for i in range(6)})
        save_file(t, str(d / "adapter_model.safetensors"))
        nb = sum(v.float().norm().item() for k, v in t.items() if "lora_B" in k)
        if s in STEPS:
            ck[str(s)] = {"n_tensors": len(t), "lora_B_norm_sum": nb * (1.01 if bad_norm and s == 2622 else 1), "passes": round(s / 874, 4)}
    (W / "runs/V3T_s20261202_meta").mkdir(parents=True)
    (W / "runs/V3T_s20261202_meta/train_summary.json").write_text(json.dumps({"max_steps": 2622, "global_step": 2622, "rows": 13984,
                                                                               "seed": 20261202, "checkpoints": ck}))
    return run


def check(run, step):
    out = W / f"CHECKPOINT_{step}.json"
    p = subprocess.run([sys.executable, "-I", "-B", str(LANE / "eval/eval_v3t_check.py"), "--run-dir", str(run), "--step", str(step),
                        "--out", str(out)], capture_output=True, text=True)
    return p.returncode, json.loads(out.read_text()) if out.is_file() else None, p.stderr[-300:]


rc, o, _ = check(build(), 2622)
assert rc == 0 and o["ok"] and o["highest_on_disk"] == 2622, o
rc, _, err = check(build(), 2185)
assert rc != 0, "non-last step accepted"
rc, o, _ = check(build(bad_norm=True), 2622)
assert rc != 0 and not o["checks"]["norm_match"], o
rc, o, _ = check(build(extra_step=3059), 2622)
assert rc != 0 and not o["checks"]["highest_on_disk_eq_step"], o
print("EVAL_V3T_CHECK OK: last checkpoint accepted; non-last step, norm mismatch and a later checkpoint on disk each refused")
