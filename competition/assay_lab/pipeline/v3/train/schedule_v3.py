"""V3 training schedule (W8): the ONE updates-per-pass function shared by train_halo_v3.py, mkspec_v3.py and tokens.py.

Updates per pass = ceil(ceil(rows / (per_device_batch x n_gpu)) / grad_accum) (HF Trainer, one H100: the last partial accumulation of an epoch
is a full update; JM: 2,664 rows -> 2 x ceil(666 / 4) = 334, matching its trainer_state global_step).
Saves at 1.0, 1.5, 2.0, 2.5, 3.0 passes: save_steps H = ceil(P / 2) (a half pass, rounded up so each save has seen at least its nominal
passes), max_steps = 6 H (a multiple of save_steps by construction; the cosine spans exactly max_steps), checkpoints at H, 2H, ..., 6H
(H = 0.5 pass is saved too; save_total_limit None keeps all six). For even P this is exactly 3 passes; for odd P it is 3 + 3/P passes.
Stdlib only."""
import math

PER_DEVICE, GRAD_ACCUM, N_GPU, PASSES = 4, 4, 1, 3
SAVE_PASSES = (1.0, 1.5, 2.0, 2.5, 3.0)


def updates_per_pass(n_rows: int, per_device: int = PER_DEVICE, grad_accum: int = GRAD_ACCUM, n_gpu: int = N_GPU) -> int:
    return math.ceil(math.ceil(n_rows / (per_device * n_gpu)) / grad_accum)


def plan(n_rows: int) -> dict:
    P = updates_per_pass(n_rows)
    H = math.ceil(P / 2)
    max_steps = 2 * PASSES * H
    ckpts = [H * k for k in range(1, 2 * PASSES + 1)]
    required = [H * round(2 * p) for p in SAVE_PASSES]
    return {"rows": n_rows, "updates_per_pass": P, "save_steps": H, "max_steps": max_steps, "checkpoints": ckpts,
            "required_checkpoints": required, "required_passes_nominal": list(SAVE_PASSES),
            "required_passes_actual": [round(s / P, 4) for s in required], "total_passes": round(max_steps / P, 4)}


assert updates_per_pass(2664) == 167 and 2 * updates_per_pass(2664) == 334
