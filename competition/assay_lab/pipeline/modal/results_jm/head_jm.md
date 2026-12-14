## Headline (coordinator, Dec 4 2026)

**JM, one joint checkpoint, matches the best single-family arms on both families.**
- Growth: JM is within noise of G198 on challenge (+3.67 [−1.33, +11.00]) and regular (+0.00 [−5.67, +5.00]), and **better** on paraphrase (+7.33 [+1.67, +13.33]).
- Cell Painting: JM is within noise of C on dev (+0.33 [−7.33, +9.00]) and dev paraphrase (+0.67 [−16.33, +19.33]).
- Supported recall rises compared with G198 on every layout; for example challenge 0.80 vs 0.59.
- JM uses about 68–78 tokens per growth case.

This comparison was pre-registered to choose a checkpoint, not to make causal claims. Update counts differ: JM 334, G198 198, C 136.

**Validity:** all 3 runs are valid (2,664 rows, 334 steps, 0 filtered, collator dumps 32/32, every evaluation loads checkpoint-334).

**Verification:**
- The run agent's CPU re-score: 0 mismatches.
- An independent coordinator re-score (`assay_lab/eval/verify/verify_jm_coordinator.py` → `jm_coordinator_verify.json`): 0 mismatches on all 9 growth and 6 CP files, and every strict count matches.

**Spend:** $7.04 (FINAL), under the $10 sub-cap.

**Deviations:** none. The analysis script was dry-run on J stand-in files before launch; the prereg discloses this.
