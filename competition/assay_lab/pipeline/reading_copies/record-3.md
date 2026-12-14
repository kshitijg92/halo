> Reading copy of AMENDMENT_V3T_S2_RESTART_ADDENDUM.md. A local path or job identifier was removed. The historical hash refers to the private original. See [the release notes](../../PUBLIC_COPY.md).

# Addendum to AMENDMENT_V3T_S2_RESTART (seed-2 eval launch path)

Written by the coordinator on Sun Dec  6 06:44:24 PST 2026 (`date`). The restart note itself is hashed, so it is left unchanged.

- **The seed-2 eval also ran on the spawn path.** `eval/launch_eval_v3t_s2_spawn.sh` is `eval/launch_eval_v3t_s2.sh` with only its `modal run … lab_v3.py::job …` line replaced by `assay_lab/modal/spawn/spawn_launch.sh`. The spec, label, app, extra files and pin checks are unchanged.
  - Written at 04:19, before training ended; launched at 06:13; call [job identifier removed].
  - Wall 1,247 s; all 7 steps rc 0; WAIT_EXIT 0.
- **Its hash** was appended to `AMENDMENT_V3T_S2_RESTART.sha256` at 04:19:08. The line was missing the `eval/` prefix; that was fixed at the time above, with the hash unchanged.
- **Decision record:** the restart itself was the coordinator's call overnight, under the user's Dec 6 ~01:00 "Second seed + V4" approval, and not a fresh user decision. Cost about $12.7: training about $11 and eval about $1.7.
