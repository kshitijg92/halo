# eval_pkg changes after the lane hand-back

## Dec 9 2026 ~01:25 PST (coordinator): Europe PMC fetch back-off
- `methods_eval/nc.py::fetch_xml`: retries of network errors / 429 / 5xx now wait 5, 15 and 45 s, not ~1 s.
  Papers still failing get a second round after 60 s.
- Why: during E1/E2, Europe PMC 500/503 bursts outlasted three attempts ~1 s apart. Seeds ours/2 (2 papers), base/3
  (3 papers) and ours/20261214 (1 paper) lost NC claims (excluded and reported, as designed).
- What it changes: only behaviour on fetch failures. Prompts, data, hashes, parsing and scoring are untouched.
  Completed seeds would run identically.
- Checks: `tests/run_all.py` all_pass true. The first inline retry test (01:25) failed: its PMC2 expectation was wrong.
  Corrected and saved as `evalrun/tests/test_fetch_retry.py` (02:35, PASS); it sits outside eval_pkg so the pinned tree hash
  stays as run. See `DEVIATION_E2_2026-12-09.md`.
- 357683a3c392a9b5e1072bc9f23275aa4d50dfa0921f95a60c1f744def24682e  eval_pkg/methods_eval/nc.py
