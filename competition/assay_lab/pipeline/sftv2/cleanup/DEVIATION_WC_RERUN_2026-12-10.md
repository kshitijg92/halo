# DEVIATION (dated 2026-12-10): paced rerun of the White Circle calibration (sftv2 PREREG §9)

Lane sftv2-cleanup (claude2). Written Thu Dec 10 2026, about 11:40 PT, and hashed before any rerun check was sent. The sha256 of this
note and of the rerun script `wc_rerun.py` are in `DEVIATION_WC_RERUN_2026-12-10.sha256` and `HASHLOG.txt`. The rerun refuses to start
unless both still match.

## 1. Why this is a deviation
- **What PREREG §9 allows.** One rerun, and only if the scorer did not run at all (our failure).
- **What the original run did** (Wed Dec 9, 14:20–14:22 PT). The scorer ran, but White Circle answered 22 of the 80 checks with
  "Rate limit exceeded". C3 (≤ 4 unscored) failed, so the calibration failed: C1 27/29 = 0.931 pass, C2 17/29 = 0.586 fail.
- **The cause.** White Circle returned HTTP 200 with the event status `failed` and the note "Rate limit exceeded". Both the SDK's
  retry and the YAML's `max_retries: 8` retry only on HTTP 429/503 or unsent requests, so these checks were never retried. The SDK
  says the API rate-limits per wall-clock second. The original sent the 80 checks 4 at a time in about 1.5 minutes.
- **The rerun is not allowed by PREREG §9.** It runs on the owner's approval of Dec 10 ("yes do all 4 steps"), which covers this
  paced rerun (about $0.20 of White Circle credit).
- **The original run stays the pre-registered result: CALIBRATION FAIL.** This rerun is reported next to it as a deviation and does
  not replace it. No GRPO arm depends on either result. `PREREG.md` and `RESULTS.md` are not edited; the addendum is in this folder.

## 2. What stays the same (checked in the container before the first check; any mismatch refuses the run)
- **Items.** The same 80 checks from `sftv2/wc/wc_calib.jsonl` (sha256 `cea0d284…`): 40 rows, each a clean teacher answer and the
  same answer with one value edited against its quote (37 `exposure_hours`, 3 `readout`).
- **Policy.** The same White Circle policy sftv2 created on Dec 9: policy-id sha256-12 `27939b91aff5`. Its rules must still equal
  `sftv2/wc/wc_policies.json` (sha256 `712e9f99…`). The condition `halo-grpo` must hold exactly that policy and exactly our environment,
  and must be Active.
- **Scorer config.** The score YAML is rebuilt from `sftv2/wc/wc_score.template.yaml` (sha256 `a0e845a1…`) with the same environment
  and policy ids, and must hash to the original's `30855b78…`.
  - Settings: term `grounding`, weight 1.0, `view: final`, `max_retries: 8`, `on_error: invalid`.
  - The template's `max_concurrency: 4` is left in place. It has no effect here, because each call holds one completion.
- **Scoring code.** The same Halo 1.3.0 image (`hopper-1.3.0`) and the same Halo functions that `halo run score-offline-grpo` runs:
  `build_reward_functions`, then the scorer probe (`verify`), then `score_rows`. Rewards are computed by Halo exactly as before.
- **Gates.** C1 specificity ≥ 0.80 on clean, C2 sensitivity ≥ 0.60 on edited, C3 ≤ 4 unscored. They are computed by `wc_calib.py`,
  a byte-identical copy of sftv2's (sha256 `40423705…`), on a merged output file in the original's format.

## 3. What changes (pacing and retry only)
- **One completion per call.** The 80 checks are sent one at a time, in the original order (row 0 clean, row 0 edited, row 1 clean,
  …). Each goes through `score_rows` with a one-completion copy of its row. White Circle scores each completion in its own request
  anyway, so this changes no verdict input.
- **Pace.** At least 2.0 s between the starts of consecutive check requests. After every rate-limited answer the gap doubles, up
  to 16 s, and it never shrinks again.
- **Retry.** A check whose failure text contains "Rate limit exceeded" is retried after a back-off of 5, 10, 20, 40, then 80 s: at
  most 6 attempts per check. Any other failure is not retried and counts as unscored under C3.
- **Probe.** The scorer probe (`verify`, one White Circle check, also sent by the original) gets the same retry, at most 6
  attempts. If the probe never gets a verdict, no check is sent.
- **Global cap.** At most 160 White Circle check requests in total, probe included (80 checks plus up to 80 retries). That is at
  most about $0.40 even if failed checks are billed. Checks still unscored when the cap is reached count as unscored.
- **How failures are detected.** Halo hands back only `None` for a failed completion. To read the reason, the rerun wraps the
  scorer's `_failed` (it returns the same string, so scoring is unchanged) and reads the root logger's merged messages. A $0
  self-test checks this detector on a synthetic failure first.
- **Resumable.** Every attempt is booked on the Modal volume `assay-sftv2-cleanup-state` before it is sent. If Modal restarts
  the function, it resumes from the booked state, attempts are counted cumulatively, and nothing is sent twice beyond the caps.
- **Cost records.** White Circle usage for the UTC day (`/api/usage`, all environments on the key) is read before and after the
  rerun, and the difference is reported as an approximate cost. Other users of the key on the same day would be included.

## 4. What is reported
- Both runs side by side: n scored per kind, C1/C2/C3, CALIBRATION_PASS, unscored count, and attempts and rate-limit hits for the
  rerun.
- On the checks scored in both runs: how many verdicts agree, per kind. This is descriptive: the judge is not deterministic.
- The original is the pre-registered result. A rerun PASS does not turn the pre-registered FAIL into a pass. It shows whether the
  failure came from rate limiting or from the judge. A rerun FAIL is reported the same way.

## 5. Refusals and re-runs of the rerun itself
- **Before the first check is sent,** the rerun refuses on any of: a hash mismatch (this note, the script, or any input pin), White
  Circle state not as in §2, or the YAML hash not equal to `30855b78…`. A refusal before the first check, or a probe that never gets
  a verdict, sends no check and does not use up the rerun. The cause is fixed, the fix recorded in `HASHLOG.txt`, and the rerun
  started again.
- **Once the first check has been sent,** there is exactly one rerun. It may be resumed after a restart, but never started over.

## 6. After the rerun
- Task 1 of this lane removes the condition `halo-grpo` and this policy from the `whitecircle-assay` environment. The rerun is the
  last use of them.
