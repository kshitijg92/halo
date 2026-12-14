# V3T seed 2: restart from scratch after an infrastructure abort, on the client-loss-proof launch path

Written by the coordinator on Sun Dec  6 03:43:32 PST 2026 (`date`), before the restart. No seed-2 eval output exists.

- **Attempt 1.** Launched at 01:28 with `launch_train_v3t_s2.sh`.
  - The local client died at about 03:06 (`ConnectionError: Deadline exceeded`). The app stopped at 03:08:17, at step 1,725 of 2,622 (66%).
  - Checkpoints 437, 874 and 1,311 existed. None was evaluated or opened.
  - The volume dirs were downloaded to `s2_attempt1_aborted/` (27 files, 284 MB; hashes in `S2_ATTEMPT1_ABORTED.sha256`) and then removed from the volume, because the pre-check requires an empty output dir.
  - The local log was kept as `logs/v3_tooluse_fix_train_v3t_s2.attempt1.log`.
- **Cause:** `lab_v3.py::job` blocks on `gpu_job.remote()`. When the client exits on an exception, Modal is sent a LOCAL_EXCEPTION disconnect and the app stops (lane `spawn-launch`, from modal 1.7.0 source).
- **The fix: launch path only; the recipe is identical.**
  - `launch_train_v3t_s2_spawn.sh` is `launch_train_v3t_s2.sh` with only its `modal run … lab_v3.py::job …` line replaced by `assay_lab/modal/spawn/spawn_launch.sh`.
  - That script spawns the same `lab_v3.gpu_job` with the same label and spec, and waits through a retrying `FunctionCall` waiter.
  - Survival tests passed on Dec 6 at 03:33 and 03:37: run K (client SIGKILLed; app alive 150 s later; re-attached result rc 0) and run A (production path; EXIT 0).
- **Unchanged:** the spec, yaml, data (437ab428…), seed 20261203, output dir, final checkpoint 2622, and the A1.3 reading. Seed 1 ships whatever seed 2 shows.
- **Cost:** attempt 1 cost about $7.9 (spend.py). The restart is about $11 for training and $1.7 for eval.
  - Total Modal is $121.38 before the restart, so about $134 after, under the $160 cap.
  - V4 stays off tonight (AMENDMENT_V4_A1). Relaunching it is the user's call.
