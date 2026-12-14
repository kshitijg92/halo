# Assay Lab · which part of the answer changed?

The primary score was **0.042522 → 0.848142** (+80.56 percentage points). On the 67 growth challenges the count of correct verdicts was **26/67 → 55/67**. With strict proof required the count was **5/67 → 47/67**. On the second task, both members of a pair had to pass. Strict pairs were **2/192 → 191/192**.

The [overlap audit](overlap/README.md) separates shared wording and repeated entities from repeated observations. [Release notes](../PUBLIC_COPY.md) document the portable data reconstruction.

## Could a second refit preserve visible answers?

Across two ARC sets, with thinking enabled, the original parser counted 157 successes for V3C against 133 for the base. It could accept an answer inside unfinished output. Requiring a visible answer on those same generations changed the comparison to **133 → 53**. Of 99 base successes that V3C lost, at least 94 ended with an unfinished block.

We tried one more fit from the same base. With thinking enabled on 80 additional questions, visible successes were **64 → 24 → 76** for base, V3C and V3D. Unclosed replies numbered 0 → 55 → 0. On 64 exact instructions with thinking on, the models scored **56 → 46 → 44**. V3D lost 18.75 percentage points against the base, exceeding our 10-point limit. We kept V3C after V3D missed our [criteria for replacement](repair/README.md). We did not measure V3D on the known final split. This leaves a substantial risk when the model is asked to use other response formats.

## What did each model do with the evidence?

In a separate [development comparison](repair/README.md), V3C gained 43 strict successes over the base on 56 growth challenges. In at least 22 of those gains, the scoring rule could already have reached the correct verdict from the observations available to the base. The base lacked verdict credit on 28 of the gains. It had the verdict but lacked sufficient citations on the other 15.

V3C cited sufficient evidence on 48 challenges and gave 49 correct verdicts. V3D cited sufficient evidence on 51 and gave 42 correct verdicts. On 9 challenges V3D cited enough evidence but earned no verdict credit. This comparison used one seed. It does not change the primary score.

## Same job, same evidence

| Seed | Model | Verdict /67 | Strict /67 | Regular verdict /67 | Regular strict /67 | Pairs /192 | Strict members /384 | CLI mean | Client s |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | base | 26 | 5 | 26 | 2 | 2 | 44 | 0.0425 | 243.4 |
| 1 | V3C | 55 | 47 | 58 | 58 | 191 | 383 | 0.8481 | 225.7 |
| 2 | base | 26 | 5 | 26 | 2 | 2 | 44 | 0.0425 | 241.2 |
| 2 | V3C | 55 | 47 | 58 | 58 | 191 | 383 | 0.8481 | 226.4 |
| 3 | base | 26 | 5 | 26 | 2 | 2 | 44 | 0.0425 | 242.6 |
| 3 | V3C | 55 | 47 | 58 | 58 | 191 | 383 | 0.8481 | 232.8 |

Each seed contributes (growth strict / 67 + strict pairs / 192) / 2. The primary mean uses exact counts. The CLI rounds each fraction and the result to four decimals. The manifest rounds baseline upward and V3C downward to six places. The regular layout repeats the same growth cases. It contributes no extra cases. The reported task counts matched across the greedy repetitions. Matching counts cannot establish identical decisions. Repetition does not increase the number of distinct cases.

## How much improvement can the verdict alone explain?

A strict success requires a correct verdict and sufficient evidence. Subtract strict from verdict-only successes to count correct verdicts that missed strict credit. The change in strict successes equals the net change in correct verdicts plus the net reduction in correct but non-strict answers. These are accounting identities. A single model response can change in several ways at once.

| Seed | Net more strict | Net more correct verdicts | Net fewer correct but non-strict | No verdict credit to strict | Correct but non-strict to strict |
|---:|---:|---:|---:|---:|---:|
| 1 | +42 | +29 | +13 | 21–41 | 1–21 |
| 2 | +42 | +29 | +13 | 21–41 | 1–21 |
| 3 | +42 | +29 | +13 | 21–41 | 1–21 |

A case with no verdict credit can be wrong, missing or malformed. The JSON key `wrong_verdict_to_strict_bounds` includes all three. The last two columns bound the number of individual switches possible on the same 67 challenges. With marginal counts a and b over n cases, the intersection lies between max(0, a + b − n) and min(a, b). Compute each interval separately. Endpoints need not occur together. The [analysis](analysis.json) gives the same bounds for the regular layout and the individual members of pairs. These are deterministic constraints, independent of sampling uncertainty. We did not inspect individual evaluation predictions.

## Which kinds of failure did the trained reader overcome?

Look inside the 192 Cell Painting pairs at their 384 individual cases. Group the base failures into those with no credited verdict and those with a credited verdict but no strict success. If V3C failed on F cases in all, at most F cases in either group can still fail. Subtract F from the size of a group, with a floor of zero, for the minimum number now passing. The maximum is the smaller of the original group size and the total number passing under V3C.

| Seed | No base verdict credit | Base verdict only | V3C failures | No verdict credit to strict | Verdict only to strict |
|---:|---:|---:|---:|---:|---:|
| 1 | 222 | 118 | 1 | 221–222 | 117–118 |
| 2 | 222 | 118 | 1 | 221–222 | 117–118 |
| 3 | 222 | 118 | 1 | 221–222 | 117–118 |

These are separate bounds, computed from totals over the same cases. The transitions need not reach both lower endpoints at once. They concern individual cases and do not give extra weight to this task. [Bounds for each seed](analysis.json)

## What if the base got perfect evidence for free?

We gave the base strict credit for **every verdict it already got right**. We even allowed the most favorable grouping compatible with the paired counts. This hypothetical ceiling averages **0.404968**. V3C actually scored **0.848142** under the original rules. Even that ceiling falls short. Giving free evidence to every already credited verdict cannot recover the full difference.

| Seed | Base verdicts /67 | Correct members C /384 | Strict members S | Strict pairs A | Pairs with two correct verdicts | Base ceiling | V3C observed |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 26 | 162 | 44 | 2 | 2–81 | 0.404968 | 0.848142 |
| 2 | 26 | 162 | 44 | 2 | 2–81 | 0.404968 | 0.848142 |
| 3 | 26 | 162 | 44 | 2 | 2–81 | 0.404968 | 0.848142 |

If J pairs have two credited verdicts, then C − J pairs have at least one. At least S − A pairs already contain a strict success, and each strict success needs a credited verdict. So J can be at most C − (S − A) and at most floor(C / 2). It is at least A and at least C − 192. We use the upper endpoint. The checker verifies the interval against all 7,380 possible assignments of credit to one through four fictional pairs.

The [plan](proof_credit_plan.md) preceded this adapter's evaluation and followed the original studies. This calculation preserves verdict credit. A model can gain that credit by producing a usable response where it once timed out or submitted an invalid action. The comparison cannot isolate reasoning, format or memory. [Full counts and fractions](proof_credit.json) · [Offline checker](proof_credit.py)

## What remains in doubt?

The [fictional contrast](contrast/README.md) holds the opening fixed and changes an observation. It counts cases where the response cited sufficient evidence but chose the wrong label. The [general checks](general/README.md) ask whether the model still produces usable answers in other settings. Neither experiment identifies what proportion of decisions came from memory.

The evaluation uses small, fixed action menus. A program solved both development sets, and a classifier with a fixed executor solved 192/192 final Cell Painting pairs. There are only six final growth cell lines. Cases within a cell line may share errors. The benchmark measures performance against explicit rules on historical data. It cannot establish clinical utility or discovery.

The [refit decision](plan.md) preceded training. The evaluation split had been used for earlier models. This comparison measures the release model on an established task. Earlier V3 and V3T behavior, wrong-record counts and general diagnostics belong to those models. Neither the original data nor their weights enter this release recipe.

## Recheck the arithmetic

From this directory run `python3 -I -B -S check_release.py --short`. Omit `--short` for all six scores and the bounds. Run `python3 -I -B -S proof_credit.py` for the evidence calculation. [Aggregate run record](counts.json) · [Evaluator digests](evaluators.json) · [Training log](training.json) · [Source reconstruction](lineage.md) · [Full evaluation](../README.md)

## Combine six newly measured results

The [offline combiner](combine_results.py) accepts six new aggregate `result.json` files from the published evaluator. Set `B1`, `B2` and `B3` to the **file paths** from the base runs in seed order. Set `T1`, `T2` and `T3` to the three trained runs. From this results directory run

```bash
python3 -I -B -S combine_results.py --base "${B1:?}" "${B2:?}" "${B3:?}" \
  --trained "${T1:?}" "${T2:?}" "${T3:?}"
```

This command checks the supplied aggregates and prints their own comparison. It does not run a model, inspect predictions, access the network, overwrite the original measurements or require the new scores to agree with ours. This version expects the exact submitted LoRA digest and the seven pinned evaluation files. A separately trained adapter can have a different hash. For a fresh training run use the individual evaluator scores and the formula above. The combiner does not establish which base weights were loaded. Keep the original output directories private. Use the same hardware, settings and sequence of runs when testing reproducibility.

## Other inputs

[Separate check for independently written items](new_items/README.md). This optional path uses no cases or answers from the measured comparison and cannot reproduce or update its score.
