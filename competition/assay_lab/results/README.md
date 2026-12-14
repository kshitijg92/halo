# Methods Reader · results

The [source-swapping test](source_swap/README.md) asks who made a measurement. It separates source coverage, explicit errors and the resulting decision. See [the release notes](../PUBLIC_COPY.md) for article credits and the paper-ID check.

## Could an easier-to-parse answer explain the gain?

A curator might count a measurement twice when a paper quotes an older result. The reader extracts seven fields from the paper. A fixed rule examines six fields for an explicit reason to exclude a claim. The score is F1 on exclusions. A pass only means that no disqualifying evidence was found.

Mean F1 was **0.732438 → 0.793843** (+6.14 percentage points). Base and r3 used the same prompt, rule, two H200s, and 163 claims from 95 papers. These are repeated presentations of the same claims. The 28 reference exclusions had equal weight per presentation. When the first reply was unreadable, one retry was allowed. Final unreadable replies counted as errors.

| Seed | Model | TP | False alarms | Misses | Unreadable | Retries | F1 | Client s |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 1 | base | 24 | 14 | 4 | 2 | 15 | 0.7273 | 289.6 |
| 1 | r3 | 25 | 10 | 3 | 0 | 3 | 0.7937 | 114.6 |
| 2 | base | 24 | 15 | 4 | 3 | 17 | 0.7164 | 286.9 |
| 2 | r3 | 26 | 11 | 2 | 1 | 4 | 0.8000 | 103.7 |
| 3 | base | 26 | 15 | 2 | 1 | 22 | 0.7536 | 299.3 |
| 3 | r3 | 26 | 12 | 2 | 3 | 3 | 0.7879 | 137.6 |

Across the three presentations, the net reductions were **+11 false alarms** and **+3 misses**. Unreadable replies are already part of those counts. F1 is 2 TP / (2 TP + FP + FN). We average the unrounded seed fractions. The table shows the scorer's four-place display and the headline rounds the base up and r3 down to six places.

**Both replies readable.** The change in the number of correct responses on that subset is bounded by **+8 to +18** over the three passes. The full net change is +14. Removing pairs with an unreadable base answer can remove at most 6 wins. Removing pairs with an unreadable r3 answer can remove at most 4 losses. This addresses a simple output-format explanation. It does not identify the source of better answers or estimate the causal effect of format.

We also bound false alarms fixed and new false alarms separately. If the two marginal counts are a and b in a population of n, their intersection is between max(0, a + b − n) and min(a, b). Apply that rule to the same 135 reference negatives or the same 28 reference positives at each seed. The [per-seed bounds](analysis.json) do not require access to individual predictions. They are logical constraints, independent of sampling uncertainty.

## Could unreadable answers account for the gain?

We asked two separate questions after the run. Each uses only the recorded counts and the [unchanged retry rule](../methods_eval/methods_eval/vendor/build_prompts.py). The columns show exclusion F1. We round observed percentages to the nearest hundredth, round the ceiling up and round the floor down. The middle columns are bounds, independent of each other. Compare each to the opposite model's **observed** column.

| Seed | Base observed | Base ceiling with every invalid answer fixed | r3 floor without second answers | r3 observed |
|---|---:|---:|---:|---:|
| 1 | 72.73% | 76.48% | 73.33% | 79.37% |
| 2 | 71.64% | 77.15% | 74.19% | 80.00% |
| 3 | 75.36% | 77.15% | 78.78% | 78.79% |
| Mean | 73.24% | 76.92% | 75.43% | 79.38% |

1. **Give the base full credit for every unreadable reply.** The [scorer](../methods_eval/methods_eval/vendor/score_run1.py) counts each one as a false alarm or a miss according to the reference class. For each seed let I be the number unreadable after retry. Try every split of I that fits the error totals. Correcting d misses adds d to TP, subtracts d from FN and subtracts I − d from FP. Take the largest F1.
2. **Remove the benefit of every r3 retry.** The first response receives a second attempt only if the parser cannot read it. An unreadable second reply is already wrong. At most 10 − 4 = 6 correct decisions could have depended on a second reply over all passes. For each seed allow the largest possible number of correct decisions to become wrong. Try every split into lost true positives and lost true negatives and take the smallest F1. That leaves at least **443 correct first replies** across the three passes. Base had **435 correct including retries**.

The two checks hold the generated responses fixed. They cannot predict what a different prompt, shorter budget, constrained decoder or fresh generation would do. The estimates share observations with the headline. They are sensitivity calculations, with no additional model runs or claims.

## Completion length

The mean across scored replies was 9,856.5 tokens for base and 2,345.8 for r3. This includes a retry in place of a discarded first answer. There were 54 and 10 retries over 489 claim presentations per model. Counting the discarded first answers too, the reduction lies between 72.8% and 79.9%.

For each arm, subtract 0.05 from the reported average for a lower bound. For an upper bound add 0.05 and 16,384 × retries / 489. The 0.05 allows for rounding to tenths and 16,384 is the maximum completion length. To bound the reduction, use one minus the largest feasible trained-to-base ratio and one minus the smallest. These are arithmetic bounds on returned tokens. They leave out transport failures, input tokens, time and cost.

## Which measurement answers which question?

| Series | Mean exclusion F1 | Change in points | Setup |
|---|---:|---:|---|
| Original server study | 0.720647 → 0.814782 | +9.41 | Separate jobs, two GPUs requested as H100, type unrecorded |
| First reproduction | 0.710933 → 0.807195 | +9.63 | Separate two-H200 jobs |
| Paired release check | 0.732438 → 0.793843 | +6.14 | Single two-H200 job, first complete comparison |

All three series use the same cohort and the same model pair. The [release decision](plan.md) preceded the third. The job validated 140 supplied prompts and reconstructed 23 of 23 from 18 papers with 0 omitted. Earlier attempts at the paired release job produced no scores (2 starts). The [job record](counts.json) also records its software versions, revisions, evaluation archive digest and attempt history. Changes to cards and attribution files can move the latest Hub revision. For the earlier incomplete runs and their replacement rule see [recovery](recovery/README.md).

## What the comparison leaves open

- A direct question to the base model was competitive in the offline study. Its uncertainty interval includes no difference. The release comparison holds the seven-field request fixed.
- A person reviewed the 43 AI-flagged claims. For 40, the decision was saved after the reviewer saw additional AI opinions. The other 120 retained first-pass labels. The [selection analysis](selection/README.md) records the audit and an alternative label set. The [training quote audit](training/README.md) separates matches in paper excerpts from matches in prefilled answers. SCALE-1 measures agreement with the training teacher.
- A separate test of 128 fictional requests found that unwrapped JSON went from 127 to 17 correct. Another 104 r3 responses had a correct call inside a code block. Using the native interface and explicitly requiring a call gave 127 and 126. [Tool-format test](tools/README.md) · [Attribution swaps and general checks](transfer/README.md)

The [review queue and label sensitivity analysis](sensitivity.md) estimates how many records a curator might revisit and how much the result depends on the unreviewed reference labels.

## Verify

From this directory, run `python3 -I -B -S check_release.py --short` to check the six scores using only the standard library. Without `--short` it also returns all bounds. [Evaluation code digests](evaluators.json) · [Original and separate H200 results](history/README.md) · [Model evaluation](../methods_eval/README_EVAL.md)

## Combine six newly measured results

The [offline combiner](combine_results.py) accepts six new aggregate `result.json` files from the published evaluator. Set `B1`, `B2` and `B3` to the **file paths** from the base runs in seed order. Set `T1`, `T2` and `T3` to the three trained runs. From this results directory run

```bash
python3 -I -B -S combine_results.py --base "${B1:?}" "${B2:?}" "${B3:?}" \
  --trained "${T1:?}" "${T2:?}" "${T3:?}"
```

This command checks the supplied aggregates and prints their own comparison. It does not run a model, inspect predictions, access the network, overwrite the original measurements or require the new scores to agree with ours. This version checks the three input hashes, the pinned rule files and coverage of all 163 claims. A served model name may be an alias. Check both server launches and weight revisions separately. Keep the original output directories private. Use the same hardware, settings and sequence of runs when testing reproducibility.

## Other inputs

[Separate check for independently written items](new_items/README.md). This optional path uses no cases or answers from the measured comparison and cannot reproduce or update its score.
