# V3 training-fit diagnosis: why V3 fails some of its own training cases, and what V4 should change

Written `Sat Dec  5 11:28:35 PST 2026` (from `date`).

**Scope.** Training-side data only:

- `train/probe400.jsonl` (100 training episodes per family);
- the five probe checkpoints under `results/dev/V3_s20261202/ckpt-{750..2250}`;
- the `v2`, `kill` and growth training files, `v3_sft.jsonl` and `TOKENS.json`;
- the frozen env and scorer code.

I opened no held-out output, no `final` or `/sealed/` path and no training log. Scripts and outputs are in `assay_lab/v3/fitdiag/`; nothing else was written.

I read `gate/GATES.json` for G1d, the training-row conflict check. Its G7 entry also printed some `ho_open` dataset statistics (label shares only, no model output). I did not use them.

**Caveat on counts.** The probe has 1 to 6 episodes per subtype. Counts pooled over the five checkpoints (marked "ep-ckpt") reuse the same episodes, so they are not independent samples. The probe also measures training fit, not generalisation.

## Bottom line

1. **No label conflicts and no row truncation.** That rules out the two data-bug explanations.
   - An independent re-derivation reproduces all 4,600 training labels (growth 2,400, v2 1,600, kill 600) from the stored tables and specs.
   - No SFT row exceeds 3,072 tokens.
2. **The eval's 400-token generation cap makes one kill subtype impossible to pass.** All 30 kill M4 `pooled` training targets are 445 to 476 tokens long. They are always cut off at eval, so the probe scores 0/20 ep-ckpt on them. This accounts for 4 of the 25 kill failures at 3.0 passes.
3. **The dominant failure is evidence gathered, then the wrong verdict.** This holds for 15/16 v2 failures at 3.0 passes and 4/4 growth failures. For kill it is 14/25 decision errors: 11 with the proof observed, plus 3 M3 runs that stopped early after misjudging a passing QC. The 4 cap cases come on top of that. The verdict needed a small computation over numbers already in context:
   - a ratio or a doubling compared with a threshold;
   - a QC gate, including % and doublings conversions;
   - a negation;
   - a 3-valued AND/OR.

   The training target asks the model to emit `"verdict"` as the second JSON key, before the evidence values and before the note. So the whole computation has to happen latently, in one token. The `note` field is formulaic and comes after the verdict, so it never helps.

   Division is not the bottleneck: the model also fails with the ratio already in hand. Examples:
   - M1 negated inhibitory, 3/3 with `ratio_mean` observed;
   - M3 QC 5.274 vs 4.4;
   - b50e: 1,418,000 ≥ 1,186,000.

   Its errors fall back to a default (CTRL_RATIO: 35/46 ep-ckpt gold supported → pred refuted), so the comparison is not being done at all.
4. **The most plausible fix is format-only, and it passes the frozen scorer.** Write the verdict as `evidence → note with the explicit computation → verdict`. I replayed this through the frozen parser and scorer:
   - all 2,200 v2 and kill oracle trajectories and all 2,400 growth trajectories stay strict;
   - it adds about 8 tokens to ratio verdicts and about 39 to AND/OR verdicts;
   - it pushes no new target over the 400-token cap and no row over 3,072 tokens.

   A `note` key placed before `action` on every turn also stays strict on all 2,200. That version lets the stop/continue choice follow a written QC check.
5. **Kill's remaining failures are planning failures.** These are M2 budget allocation: the model picks a v2-style 2-groupby route instead of the 1-action `compare` or covering `groupby`. Kill has only 150 episodes per mechanic, so each subtype gets a handful of examples. 36 of its 61 ever-failed episodes moved from fail to pass during training, and the cosine schedule ends at 3.0 passes.

## 1. Stability: do the same episodes fail at every checkpoint?

| Family | Failures at 3.0 | Failed at all 5 checkpoints | Passed at an earlier checkpoint | Of all ever-failed episodes |
|---|---|---|---|---|
| growth | 4 | 4 | 0 | 22: 11 learned monotonically (`f…fP…P`), 7 oscillating then pass, 4 always fail |
| v2 | 16 | 8 | 8 (5 monotone regressions `P…Pf…f`, 3 oscillating) | 34: 8 always fail, 7 learned, 11 oscillating then pass, 5 regressed, 3 oscillating then fail |
| kill | 25 | 17 | 8 (6 monotone regressions, 2 oscillating) | 61: 17 always fail, 24 learned, 12 oscillating then pass, 6 regressed, 2 oscillating then fail |

**How to read this.**

- **Stable failures** are mostly systematic: the same wrong verdict at every checkpoint. Examples are v2 9f40 `rrrrr` against gold supported, and M3 d55e `sssss` against gold unresolved.
- **Kill is still learning.** 36 episodes moved from fail to pass. The cosine schedule runs over 3 passes, so learning rate is near zero by 2.5 to 3.0 passes, and the flat 75 → 75 at the end is not evidence of convergence.
- **v2 is churning.** Its 82 → 75 → 76 → 78 → 84 trajectory and 8 late regressions point at boundary-type cases, ratio and OR, flipping between checkpoints.

## 2. Evidence: did the model gather what the oracle gathers?

"Proof observed" means the frozen scorer (re-run on the model's own replies) finds that the observations contained a decisive alternative and, for M1, that every governing protocol section was read. The re-run reproduced `strict` for all 1,500 records.

| Family, failures at 3.0 | Proof observed | Same action set as oracle | Different route (proof still observed in most) |
|---|---|---|---|
| growth, 4 | 4 | 3 (+1 superset) | 0 |
| v2, 16 | 15 | 4 | 12 |
| kill, 25 | 15 (incl. the 4 M4 pooled cap cases) | 5 (+7 superset) | 13 |

Over all checkpoints the share of failures with proof observed is 54/54 for growth, 100/105 for v2 and 99/174 for kill.

Kill's 10 "not observed" failures at 3.0 break down as:

- **5 M2 budget plans.**
- **1 M2 with the right verdict but no proof cited (f207).**
- **3 M3 stopped early.** The model ran the QC compare, misjudged a passing QC as failing, wrote "QC fails", and answered `unresolved` with budget left. This is a decision error that masquerades as missing evidence.
- **1 M1 budget-binding plan (c3ff).** The oracle reads ctrl, t0 and count in one `inspect rows`. The model spent its last action on a QC `compare`.

## 3. Failure taxonomy at 3.0 passes (45 failures; counts are episodes)

| Class | n | What the correct verdict needed | One-shot without visible work? |
|---|---|---|---|
| **A. Eval cap**: oracle verdict longer than 400 tokens | 4 kill | M4 `pooled`: cite 36 raw GR values and take their mean | Impossible as rendered. The reply is cut at 400 tokens and parses as invalid. |
| **B1. Ratio of two observed means, then a threshold**, often through wording polarity ("drop of less than 78%" means ratio > 0.22) | 8 v2 CTRL_RATIO, 1 kill M2 (c9bc) | divide two 3 to 7 digit numbers (often picked out of an 8 to 16 group `groupby`), then compare | Unreliable. The model used `compare`, which returns the ratio directly, in 0 of 180 CTRL_RATIO ep-ckpts. But it also fails trivial comparisons (b50e: 1,418,000 ≥ 1,186,000). Errors are 35/46 ep-ckpt gold supported → pred refuted, a fallback default, while training is balanced 67/67/66. The comparison is skipped, not mis-computed. |
| **B2. 3-valued AND/OR over parts**, often stats from raw rows | 5 v2 (4 OR, 1 AND), 1 growth `either` | per part, a median or range of 3 to 4 raw values against T; then compose supported/refuted/unresolved | Unreliable. v2 compound strict is 0.38 when the model's route uses raw `rows` and 0.74 with summarize/compare routes (~9 episodes; confounded with episode). |
| **B3. Protocol rule application with the value in hand** | 5 kill M1 | 3 negated `inhibitory` claims with ratio ≤ cut-off, predicted `supported` every time; 1 replicate count against an amended minimum (n=4 vs min 4); 1 failed-QC amendment ignored | Hard. Count-based terms (inhibitory, cytotoxic) fail 26/45 ep-ckpt against 13/90 for GR terms. The note already says "amendment A2 applies" but is written after the verdict. |
| **B4. QC gate**: ctrl/t0 against T, with ratio, % or doublings forms | 7 kill M3 | 4 failing QC ignored (gave the no-QC verdict); 3 passing QC judged failing, then stopped | Hard for % and doublings, which need a conversion first (1+p/100, 2^x). Failing-QC strict is 9/20 ep-ckpt for the ratio form and 0/15 for % and doublings. |
| **B5. Near-threshold doubling**: 2×endpoint ≤ vehicle | 3 growth | e.g. 2×1114 = 2228 vs 2184; 2×7839 = 15678 vs 15083 | Margin-limited. Growth `half` and `both` cases within 5% of threshold pass 19/35 ep-ckpt; those beyond 25% pass 155/165. |
| **B6. GR from raw counts** | 1 kill M4 `gr_counts` | per-row GR = 2^(log2(x/x0)/log2(xc/x0)) − 1, then the mean | Beyond one-shot greedy without written arithmetic. |
| **C. Plan or route error, evidence not gathered** | 5 kill M2, 1 kill M1, 1 v2 OR | choose the testable part from the "Cell lines / Concentrations in this table" lists and the 1-action route under budget 1 or 2 | Learnable. Everything needed is public (checked in `kgen.py`: `x` parts are visibly absent, and budget ≥ the number of tested parts). It is a planning-pattern deficit. |
| **D. Right verdict, proof not cited** | 1 v2, 1 kill | cite the disjunct that holds, or the part checked | Cited the false OR disjunct. This is a symptom of not computing which part holds. |
| **E. Runaway verdict (not cap-forced)** | 1 v2 | AND of two REPLICATE parts | Long raw-row citation hit 400 tokens; the cut-off verdict was also wrong. |

**Two examples per class:**

- **A.**
  - 2eefca5714: target 469 tokens; `stop=length` on both verdict turns.
  - a133cba337: target 446 tokens; same.
- **B1.**
  - 2a6d167220: 2732/5820 = 0.469 ≤ 0.54, so supported; predicted refuted with the same two values cited. Same actions as oracle.
  - 9f40eb5559: 3558/4369 = 0.814 > 0.74, so supported; predicted refuted.
  - Also c64881927b: read `mean[0.0316]` as dose 0.316.
- **B2.**
  - 8f88770ead (OR): 0.987 < 0.87 is false and 0.2166 ≤ 0.14 is false, so refuted. Predicted supported, citing the 0.2166 part.
  - 33c447894f (OR): median 1.013 ≥ 1.13 is false and the other part has no rows, so unresolved. Predicted supported.
- **B3.**
  - 7d438fd9d1: "falls short of strong inhibition"; ratio 0.280 ≤ 0.6, so inhibition holds and the claim is refuted. Predicted supported.
  - 7a6fde3389: same pattern with ratio 0.351 ≤ 0.5 (amended).
- **B4.**
  - 03246a73e3: QC 5.274 ≥ 4.4 passes. The note said "QC fails"; stopped with budget left and answered unresolved.
  - d55e109682: QC fails (120% form). Gave the no-QC verdict `supported` at all 5 checkpoints.
- **B5.**
  - 7b412df2bc: 2228 vs 2184.
  - 30721683cd: 15678 vs 15083.
- **C.**
  - ad91c7f975 (budget 1): used one `groupby` (count only), so had no ctrl and answered "no rows". The oracle used one `compare`.
  - 298ef23a54 (budget 1): checked a part whose dose is not in the listed concentrations instead of the one testable part.
- **D.**
  - abdb126fa0: cited the false disjunct.
  - f207772700: proof not cited.

## 4. Training data: label conflicts and truncation

**Labels.**

- **Re-derivation.** `labels.py` re-derives every training verdict from the stored table and structured spec. It reuses the second implementation in `v2/code/verify_independent.py` for v2 operators, and re-implements kill M1 (amendment scoping, QC, negation), M3 (QC forms), M4 (GR from counts, floor) and growth from the rule text. Result: **0 mismatches in 4,600**.
- **Exact-prompt conflicts.** The existing gate G1d also reports 0 identical prompts with different targets.
- **Near-identical cases.**
  - Kill conditions are unique per episode (`dedup_keys`).
  - In v2, 270 conditions recur across episodes. Among single-operator claims there are 65 same-condition, same-type pairs with opposite verdicts. Every one is explained by the claim: cmp 16, T 8, T+cmp 11, T+stat 13, T+cmp+stat 7, delta/min_n 6, stat 2. In the 2 pairs with identical specs, the condition is absent from one episode's table, so the label is unresolved. These are legitimate minimal pairs, not noise.
- **Not a label problem, but relevant.**
  - Training margins are thin by design: v2 AND/OR/REPLICATE have 34–43% of items within 2 margin units of T; M3 QC `rel_gap` has a median of 9.6% and a minimum of 2.0%.
  - About 10% of v2 oracle trajectories (22% of AND/OR) contain a verbatim repeated action, the "look" route. It burns a budget unit and pushes the model onto raw-row routes.
- **Exposure.** The TOKENS.json `design_2_1` ratios (kill 0.25×, v2 0.375×) are row-token ratios against a per-decision design, and mostly reflect the multi-turn row format. They do not mean kill is 4× under-trained.
  - In trained decisions, kill has 1,727 per pass against a design of 2,400 (0.72×). v2 has 5,294 against 4,800 (1.10×).
  - v2 and kill already carry about 63% of trained (completion) tokens: 446k + 181k of ~988k.
  - The real limit is per-subtype count: 150 kill episodes per mechanic, spread over up to 15 subtypes.

**Truncation.**

- **Training rows.** No row is over 3,072 tokens (max 2,988), so none was dropped or truncated. 24 v2 and 24 kill rows are between 2,800 and 3,000.
- **Eval generation cap of 400 new tokens** (`eval_v2sft.py --max-new` default):
  - 30/150 kill M4 targets (all `pooled`) are over 400 tokens;
  - 9/250 v2 AND and 9/250 v2 OR verdict targets are over 400 (none in the probe).

  These targets are trained but can never be emitted whole at eval.

## 5. V4 changes, ranked

1. **Compute-first targets.** This change has two parts.

   **(a) Verdict turn.** Emit `{"action":"verdict","evidence":[…],"note":"<explicit computation>","verdict":…}`. Build the note from observed values only, for example:
   - `ratio 2732/5820 = 0.469 <= 0.54? -> supported`
   - `QC ctrl/t0 5.274 >= 4.4? pass; ratio 0.593 <= 0.2? -> refuted`
   - `part 1: … false; part 2: no rows; OR -> unresolved`
   - for negated terms: `strong inhibition holds; claim negated -> refuted`
   - for %/doublings QC: state the converted threshold (`>= 2^1.7 = 3.249`)

   Verified strict on all 4,600 v2, kill and growth training trajectories (`reorder_check.py`, `reorder_check_growth.py`). It adds about 8 tokens to ratio verdicts and about 39 to AND/OR verdicts.

   **(b) Every action turn.** Put a short `note` key before `action`: a plan on the first turn, and the check of the last observation afterwards (e.g. `QC 5.274 >= 4.4? pass; next: measurement`). This lets the stop/continue and route choices follow a written check. Part (a) cannot do that, because a reply starting `{"action": "verdict"` has already decided to stop.

   Verified strict on all 2,200 v2 and kill trajectories (`note_first_check.py`). Costs:
   - about 20–45 tokens per episode for single claims and about 82 for AND/OR;
   - one v2 OR row reaches 3,087 tokens, over 3,072 (Halo would drop it), and the largest AND row is 3,065; trim these.

   Mechanics: the parser takes the last JSON object containing `action`, and both scorers ignore key order and extra keys.

   - **Targets:**
     - (a) covers B1, B2, B3, B4-ignored-failing QC and B5: 9, 6, 5, 4 and 3 episodes, 27 of 45 failures at 3.0 passes.
     - (b) adds the 3 M3 early stops and gives class C (7) a place to write its plan.
   - **Expected effect:** the comparison becomes explicit copy-and-compare for B1, B3, B4 and B5. B2 improves where per-part stats are given. Rough guess: +6 to +10 points on v2 and kill training fit, +2 to +3 on growth.
   - **Confidence:** medium-high on direction, medium on size.
   - **Assumptions and risks:**
     - A computation inside `note` is acceptable under budget A ("thinking off": no think block, but visible JSON text). That is the owner's call.
     - The note's arithmetic must be exact in every target; generate it from the table.
     - The format differs from JM-style targets. Growth is the JM benchmark, so apply it there only if that comparison allows.

2. **Make every target fit the 400-token eval cap.** Regenerate M4 `pooled`, and the 18 long v2 AND/OR items, with fewer condition rows or citations so the verdict stays at or below ~350 tokens. The alternative is raising `--max-new`, but that is an eval-protocol change and would break comparability with V3 and JM unless every arm reruns.
   - **Expected effect:** frees 4 kill probe episodes (0/20 now).
   - **Held-out (inference, not checked):** I did not open any held-out file. Held-out `pooled` items come from the same generator, so they presumably hit the same cap for every arm. Regenerating training items changes the probe, not the held-out comparison.
   - **Confidence:** high that it is necessary. Low that pooled then passes: a 36-value mean is beyond one-shot arithmetic, and the note cannot hold a full running sum. Consider replacing `pooled` with ≤ 8-row conditions.
3. **More kill examples per weak subtype.** Raise the episode count, for example 2–3× per mechanic, weighted to:
   - M1 negated count-terms (inhibitory, cytotoxic);
   - M3 %/doublings QC, both pass and fail;
   - M2 `single`/`skip_*`/`or2` with the 1-action route.

   Today each M1/M2/M3 subtype has only about 5–15 training episodes. Optionally extend the schedule, since the cosine ends at 3.0 and kill was still moving: 24 learned monotonically, 12 oscillated and ended passing, 6 regressed.
   - **Expected effect:** helps class C (planning, using public prompt information) and the learned-late or oscillating kill cases.
   - **Confidence:** medium. More passes alone do nothing for the stable systematic v2 and growth failures.

4. **Canonical efficient oracle routes.**
   - Ratio claims: `compare` in claim order, so the observation contains the ratio. Drop `compare_rev`, which returns the reciprocal and needs a threshold inversion.
   - Compound claims: `summarize` (which returns range and median) rather than raw rows.
   - Remove the duplicate "look" action (~10% of v2).
   - **Expected effect:** B2 needs no raw-row stats, and the M2 single-action plan gets the right pattern. The model currently never picks `compare` for CTRL_RATIO.
   - **Confidence:** low-medium. The model also fails with the ratio in hand (M1 inhibitory, M3 QC, b50e), so removing the division alone fixes little without change 1.
   - **Trade-off:** less route diversity; check that against the plan-shape quotas.
   - **Limit:** it does not fix M1 negation, because the model fails there with the ratio already in hand.
5. **Not needed:** label fixes (no conflicts found), and more passes alone. More passes help only the learned-late kill cases; the systematic v2 and growth failures are stable over 1.0–3.0 passes.

**Unfixable or doubtful at 8B with thinking off and greedy decoding:**

- **M4 `pooled`** (36-value mean) and **M4 `gr_counts`** (per-row log2 formula). These are arithmetic the model cannot do latently, and a note short enough for the cap cannot hold the work. Treat them as a capacity limit unless the items shrink to a few rows.
- **Near-threshold growth doubling** (≤ 5% margin). Only a written product (change 1) gives a realistic chance.

Everything else looks like a format or exposure problem, not a capacity limit.

## Files (all in `assay_lab/v3/fitdiag/`)

- **`collect.py` → `episodes.json`:** per-episode, per-checkpoint strict, prediction, proof_observed (scorer re-run) and oracle-action match.
- **`taxonomy.py` → `taxonomy.json`:** class and subclass of every failure (episode × checkpoint).
- **`labels.py` → `labels.json`:** independent label re-derivation (0/4,600 mismatches).
- **`target_tokens.py` → `target_tokens.json`:** per-turn target tokens against the 400-token cap.
- **`reorder_check.py` → `reorder_check.json`** and **`reorder_check_growth.py`:** compute-first verdict replay, strictness and token cost.
- **`note_first_check.py` → `note_first_check.json`:** `note` placed before `action` on every turn, replayed for strictness, token cost and row length.
- **`show.py`:** prints one probe episode with its oracle and model trajectories.
