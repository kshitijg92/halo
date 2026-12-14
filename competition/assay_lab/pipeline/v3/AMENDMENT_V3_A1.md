# V3 pre-registration amendment A1 (coordinator; written before any V3 or reference job was launched)

Written by the coordinator (Claude), Fri Dec 4 2026; the hash time is recorded in AMENDMENT_V3_A1.sha256 (from `date`).
No V3 training or reference job has been launched, and no V3, open-set or reference result exists at the time of writing.
Amends `PREREG_V3.md` (sha256 18ffdc8ae0a15ebaaf30705fa0c425e6a618082f336fb4a4c4dce371209c8a42).

## A1.1 Ship rule 1 uses an interval reading, not fixed floors

**Replaces** §5 rule 1 ("Growth challenge ≥ 37 of 56"; "CP dev ≥ 147 of 160").

**Why.** The user has rejected fixed pass thresholds. The −2 band is also narrower than the seed spread we have observed: JM-R challenge seeds ran 39–43, and JM seeds 38–39. One V3 seed could fail rule 1 on noise alone.

**New rule 1: no distinguishable regression on the existing dev sets.**

- **Growth dev challenge (56 cases).** V3 − JM s20261202, strict, paired by `case_id`, with a 95% cluster bootstrap over the growth dev `hidden.cluster` units. It fails if the interval's **upper bound is < 0**.
- **CP dev (160 matched pairs).** V3 − JM s20261202, strict units, paired by pair, with a 95% bootstrap over pairs. It fails if the interval's **upper bound is < 0**.
- **Bootstrap settings:** B = 10,000 and numpy `default_rng(20261204)`, the same as §4.
- **Reported descriptively only:**
  - V3 − JM 3-seed mean;
  - raw counts;
  - whether the old floors (≥ 37, ≥ 147) would have held.

Rules 2 and 3 are unchanged.

## A1.2 Ship-rule analysis script

`eval/ship_rule_v3.py` implements rules 1–3 exactly as stated: §4's pinned statistic plus A1.1. Its sha256 is appended to `AMENDMENT_V3_A1.sha256` **before any V3 or reference result file is opened**. Until then, the coordinator reads no result file and no job log past the training-progress lines.

## A1.3 Launch details, recorded before any result

- **Reference job.** The full `train/spec_v3_open_refs.json` runs (base + JM s20261202/3/4), as §4 says, not the `_min` variant.
- **V3 path guard.** It is not installed in `train/lab_v3.py`, because it denies `~/.modal.toml`, which the Modal client needs (driver note). The spec itself refuses `final` and `/sealed/` paths, and `train_halo_v3.py` still installs the guard inside the container.
- **Smoke.** No separate trainer smoke runs. The preflight (step 0) covers the base eval path. The reference job exercises the adapter-loading path of `run_v3_eval.py` early, while V3 trains. Checkpoints persist on the volume (`/vol/runs/V3_s20261202`), so a failure in a later eval step can be re-run without retraining.
- **Spend guard.** It covers `assay-lab-v3-*` apps, with a lane cap of $50 for the V3 seed-1 and reference jobs together. The project Modal cap is $120.

## A1.4 Open user question that blocks shipping, not training

The M1 protocol documents are assembled in code from 36 short agent-written section templates. The V3 driver treated these as D2 templates. The user's D2 option, however, listed "documents" as bulk text. The coordinator has asked the user. **V3 cannot ship until the user answers.** If the answer is "bulk", the M1 rows must be regenerated with a cleared open-licence model, or dropped, before any shipped run.
