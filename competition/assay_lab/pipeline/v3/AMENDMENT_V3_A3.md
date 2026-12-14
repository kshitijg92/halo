# V3 pre-registration amendment A3 (operational; coordinator)

Amends the run specs only. No measurement, statistic or ship-rule input changes.

**Observed.** In `train/spec_v3_open_refs_min.json`, the v2 open-set steps for base and for JM s20261202 were both killed by the job runner's stall watchdog. The watchdog stops a step that prints nothing for 300 s (`stall: 300`). The v2 eval loop prints once per full turn across all active episodes, and with these models one turn took longer than 300 s. Base finished 31 of 525 episodes of the first wave before it was killed. JM's step was killed the same way. No v2 result file was written for either.

**Change.**
- The two v2 steps are rerun in `train/spec_v3_v2rerun_refs.json`. The commands are copied byte-for-byte from `spec_v3_open_refs_min.json`, and only `stall` changes, from 300 to 1200. The time limit (8145 s), output dirs and labels are unchanged.
- If the V3 job's own v2 or kill open-set step is stall-killed the same way, it is rerun on the **selected** V3 checkpoint, with the same command and stall = 1200 only.

**Effect on decisions.** None. v2 and kill are descriptive (§4), and the ship rule (A1.1, A1.2 script sha 13f1a16d…) reads only growth dev, CP dev, the growth open set and G4. Steps that already completed are not rerun.
