# Who made this measurement?

We held the numbers, the highlighted result and the inventory of words fixed. Two symbols swapped places in a credit line. That swap changed whether the highlighted result came from the current article or an earlier one. Each question had its own conversation. A model had to identify the right source on **both** versions to solve a swap.

The [frozen design](DESIGN.md) uses 16 original fictional excerpts. Each has two source swaps, one for each version of an irrelevant credit line. These give 32 comparisons and 64 prompts. Both models returned 64 readable replies on the first try. The inputs contain no real paper excerpts, and no model answer appears in this archive.

| Outcome | Base | Trained r3 |
|---|---:|---:|
| Gave a source on both versions | 19/32 | 29/32 |
| Solved both versions, primary for this check | 19/32 | 24/32 |
| Solved all four versions of an excerpt | 8/16 | 11/16 |
| Correct source on one prompt | 47/64 | 53/64 |
| Explicitly wrong source | 1/64 | 6/64 |
| Source unspecified | 16/64 | 5/64 |
| Correct final exclusion decision | 56/64 | 56/64 |
| Both final decisions correct on a swap | 25/32 | 24/32 |
| Switched source when only the unrelated credit changed, among explicit pairs | 0/21 | 2/29 |

**What improved?** The two models solved 17 swaps together. The trained reader gained seven and lost two. Neither reader solved the remaining six. The base got every swap right where it named both sources. That puts every gain among swaps where the base left at least one source unspecified. Giving a source more often helped the trained reader here and produced more explicit mistakes. The two readers chose different sets of questions to answer. Conditional accuracy on those sets cannot establish how training changed reasoning.

**What changed for a curator?** Each model got 56 decisions right. The trained reader fixed four decisions and lost four others. It missed five exclusions instead of seven, and raised three false alarms instead of one. When the source is unspecified, the fixed rule can still accept a result. Better attribution coverage need not improve the total number of correct decisions.

**How independent are the comparisons?** The 32 swaps share 16 excerpts. A post hoc [accounting check](coverage.py) enumerates the integer tables consistent with both models' paired successes and all-four totals. Exactly one table fits. The trained reader improved on five excerpts, tied on nine and did worse on two. The script also gives conservative bounds from the individual margins. It identifies no particular excerpt or prediction.

| Swaps solved per excerpt | r3 solved 0 | r3 solved 1 | r3 solved 2 |
|---|---:|---:|---:|
| Base solved 0 | 3 | 0 | 2 |
| Base solved 1 | 0 | 0 | 3 |
| Base solved 2 | 0 | 2 | 6 |

**Costs outside this task.** On 16 new everyday requests for plain JSON, strict success with thinking disabled fell from 14 to 1. Allowing a single code fence gives 15 and 13 respectively. With thinking enabled, strict success was 14 for each. Sampling and token limits also differ between modes. The larger [tools comparison](../tools/README.md) measures another set of requests.

This is one paired server run after model selection, using seed 1, two H200s, vLLM 0.32.0 and the same base and merged weights as the release. It tests observable source assignment on short, artificial examples. It supplies no estimate of memorization, evidence of a particular internal mechanism or guarantee about a new paper. The primary real-paper comparison remains [separate](../README.md).

## Reproduce the check

The stored scores refer to the original [plan](plan.json). The [portable plan](portable/plan.json) changes only the evaluator loader digest to account for relocated imports. The loader pins the full new list of dependencies. The reader, fixture, prompts, keys, decoding and scoring are identical. [The two sets of digests](../../PUBLIC_COPY.md) distinguish archived results from a new run.

Run the following commands from this directory. The first three use the standard library alone. The tests run without a model or network.

~~~bash
python3 -I -B -S verify.py source_swap.json
python3 -I -B -S coverage.py source_swap.json
python3 -I -B -S portable/repeat_swap.py --check
python3 -I -B -S portable/tests.py ../../methods_eval
python3 -I -B -S portable/tests_verify.py ../../methods_eval
python3 -I -B -S test_coverage.py
python3 -I -B -S portable/test_repeat.py ../../methods_eval
~~~

For a fresh paired run in the [original environment](source_swap_check.json), make two H200s and port 8000 available, with room for both pinned snapshots. The launcher loads model code from the pinned snapshots via vLLM. Review it before use. It serves one model at a time on loopback, keeps the paired scores in memory, and writes aggregates to a new file. The original run used the same reader and server options on a hosted machine. This portable launcher was tested on synthetic responses. A new run can vary with server scheduling.

~~~bash
python3 -I -B portable/repeat_swap.py --out repeat.json
python3 -I -B -S portable/verify.py repeat.json
~~~

The [input generator](fixture.py), [reader](reader.py) and [design](DESIGN.md) have the hashes in the [plan](plan.json). The [aggregate file](source_swap.json) contains the scores for both arms and their paired totals. Its [receipt](source_swap_check.json) records the original model revisions, server and checksums. The independent verifier checks internal consistency. We did not retain individual answers for this exercise.


## Reference strategies

These are exact expectations under five stated guessing rules. They assume valid answers, with all unrelated fields unspecified. The [offline calculation](verify.py) enumerates the allowed four-answer patterns for an excerpt. The F1 expectation for independent guessing averages the score over independent binomial true and false positive totals. No model results enter this calculation.

| Rule | Correct origins / 64 | Solved contrasts / 32 | Complete excerpts / 16 | Expected exclusion F1 |
|---|---:|---:|---:|---:|
| Always this article | 32 | 0 | 0 | 0.00% |
| Always a prior article | 32 | 0 | 0 | 66.67% |
| Independent fair guesses | 32 | 8 | 1 | 49.80% |
| Guess the orientation of each known pair | 32 | 16 | 4 | 50.00% |
| Guess one orientation and repeat it across the two credits | 32 | 16 | 8 | 50.00% |

A deterministic reader using only the word counts gives the same answer to both versions and solves zero contrasts. An independent guesser choosing a prior article with probability *p* solves both with probability *p*(1 − *p*), at most one quarter. A guesser who knows which two inputs form a pair and knows the sources differ can force opposite answers, getting both right half the time. The runner gives each prompt its own conversation and hides the pairing and key. These rules illustrate how assumptions matter. None supplies a significance threshold.

## Relation to the release comparison

The release metric scores a decision based on any disqualifying field. It can be correct without an explicit source, since missing source information alone does not trigger exclusion. Conversely, the reader can name the correct current source and still exclude the figure for an unsupported reason. These cases separate the source and decision columns.

The class mix also changes the F1 scale. Always excluding gives 2 × 32 / (2 × 32 + 32) = 66.67% here and 2 × 28 / (2 × 28 + 135) = 29.32% on the documented release mix. Both figures are arithmetic examples. The point of this separate exercise is to test credit assignment in differently worded short excerpts. It leaves performance on unseen real papers open.
