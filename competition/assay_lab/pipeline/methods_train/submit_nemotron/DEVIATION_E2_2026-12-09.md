# E2 deviation note (Dec 9 2026, ~02:40 PST, written after the E2 runs; DEVIATION_E2_2026-12-08.md is unchanged)

## What changed mid-experiment
- **Fix, after the first E1/E2 jobs (01:14) and before the two re-runs (01:18):** `eval_pkg/methods_eval/nc.py::fetch_xml` got back-off on Europe PMC fetch failures.
  - Retries of network errors, 429 and 5xx now wait 5, 15 and 45 s, instead of ~1 s apart.
  - Papers still failing get one more round after 60 s.
  - Logged in `eval_pkg/CHANGES.md`.
- **What it touches:** only behaviour when a fetch fails. Prompts, data, hashes, parsing and scoring are unchanged.
- **Pinned trees:** first launches ran eval_pkg tree `8f1a59712de4`; both re-runs ran `fc87ec6b1787` (from `logs/*.log`).
  - base_rerun1 used the new path: PMC7678642 returned HTTP 500 and was fetched on the second pass.
- **Checks:**
  - `evalrun/tests/test_fetch_retry.py`: offline, fake urlopen, PASS. It sits outside eval_pkg so the pinned tree hash stays as run.
  - `eval_pkg/tests/run_all.py`: all_pass true.

## Re-runs (the one re-run per failed/partial run that the Dec 8 note allows)
- **ours seed 2:** first run 0.7500 (n 161, NC 21/23, tp 24 fp 13 fn 3). Re-run 0.8254 (n 163, NC 23/23, tp 26 fp 9 fn 2).
- **base seed 3:** first run 0.7059 (n 160, NC 20/23, tp 24 fp 16 fn 4). Re-run 0.7246 (n 163, NC 23/23, tp 25 fp 16 fn 3).
- **By the Dec 8 rule, the complete re-runs are the ones used:**
  - mean ours 0.8148, base 0.7206, ours − base **+0.094**.

## Sensitivity (reported, not used)
- With the first partial runs in place of the re-runs: ours 0.7897, base 0.7144, ours − base **+0.075**.
- **Same-seed noise is larger than the seed sd suggests.**
  - Ours seed 2's fp fell from 13 to 9. Restoring two claims cannot remove false positives, so at least four predictions changed at the same seed.
  - vLLM sampling at a fixed request seed is not bit-stable across server runs (batching).
  - So the per-model sd over seeds (ours 0.010, base 0.025) understates run-to-run variation.
