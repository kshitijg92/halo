# Can the model still finish an answer?

**V3D missed at least one development rule. We kept V3C and stopped before a V3D run on the known final split.** On 80 additional ARC questions with thinking enabled, visible successes were 64 → 24 → 76 in the order base, V3C, V3D. Unclosed replies numbered 0 → 55 → 0 in the same order. With thinking disabled the models got 66 → 69 → 73 right. With thinking enabled on 64 exact instructions, they got **56 → 46 → 44** right. These are selected question sets. The organizer's general evaluation can differ.

## Why we tried again

Across the two earlier ARC panels with thinking enabled, a permissive script could count an answer letter inside unfinished output. It gave V3C **157/192** against **133/192** for the base. Requiring a visible answer on those same generations gave V3C **53/192** and left the base unchanged. We use visible answers throughout this check.

V3C gained 19 successes and lost 99 compared with the base. Of those 99 losses, 94–98 had an unclosed block. At least 90 ended that way at a stop token. A larger token allowance alone cannot ensure a model continues after it emits a stop token. There is no way to tell from these counts what answer the model would have returned if it had continued. [Earlier panel counts](previous.json) · [How the ranges work](design/DIAGNOSTICS.md)

For V3D we started over from the same Qwen3-8B base, kept the 13,023 retained examples and added 1,953 short exercises with programmatically checked answers. Each of 21 task types contributed 93 rows. The new targets include brief computed statements between the structural tags, followed by an ordinary answer. We also changed the rate and training duration. The measurement cannot separate the contributions of those changes. The [render check](training/preflight.json) covers 17,128 original assistant turns. It verified that the new marker skipped 5,147 earlier turns quoted in user inputs.

## Same questions, three models

Each row covers the same 80 questions. On the 79-question set excluding one near match to a historical smoke question, the base, V3C and V3D scored **63 → 23 → 75** with thinking on and **65 → 68 → 72** with it off.

| Mode | Arm | Visible correct | Single letter correct | Parsed | Unclosed | At end token¹ | At limit¹ | Nonempty closed | Empty closed | No block | Malformed | Tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| on | base | 64 | 23 | 65 | 0 | 0 | 0 | 80 | 0 | 0 | 0 | 61,071 |
| on | V3C | 24 | 14 | 25 | 55 | 54 | 1 | 11 | 14 | 0 | 0 | 14,495 |
| on | V3D | 76 | 76 | 80 | 0 | 0 | 0 | 79 | 1 | 0 | 0 | 3,654 |
| off | base | 66 | 22 | 72 | 0 | 0 | 0 | 0 | 0 | 80 | 0 | 991 |
| off | V3C | 69 | 47 | 75 | 0 | 0 | 0 | 0 | 0 | 80 | 0 | 573 |
| off | V3D | 73 | 73 | 78 | 0 | 0 | 0 | 0 | 0 | 80 | 0 | 252 |

¹ The stop columns subdivide unclosed replies only. Token totals include all generated output and the stop token when present. On uses sampling and an 8,192-token allowance. Off uses greedy decoding and 48 tokens. Prompt suffixes also differ. A written block by itself says nothing about whether a computation is sound.

With thinking on, V3D gained 53 and lost 1 against V3C. Among the 53 successes V3D gained over V3C, 52–53 followed an unclosed V3C reply and 0–1 followed a readable wrong answer. The remaining category, other unparseable replies, accounts for 0. The base also answered 43–44 of the gains correctly. The paired tables preserve exact counts for each outcome separately. The ranges give the smallest and largest overlap consistent with the indicated tables. They describe missing joint information. They do not account for sampling uncertainty.

## Where could the scorer extract an answer from both models?

| Panel and condition | All, base | All, V3D | Both readable | Base there | V3D there | Gains after no parsed base answer |
|---|---:|---:|---:|---:|---:|---:|
| repeat · ARC, on | 65/96 | 90/96 | 68 | 65 | 62–64 | 26–28 |
| repeat · ARC, off | 80/96 | 87/96 | 88 | 80 | 79–87 | 0–8 |
| repeat · MMLU | 58/128 | 87/128 | 74 | 58 | 56–72 | 15–31 |
| repeat · GSM8K | 89/96 | 91/96 | 96 | 89 | 91 | 0 |
| fresh · ARC, on | 64/80 | 76/80 | 65 | 64 | 63–64 | 12–13 |
| fresh · ARC, off | 66/80 | 73/80 | 72 | 66 | 67–72 | 1–6 |
| fresh · GSM8K, on | 29/32 | 31/32 | 29 | 29 | 28 | 3 |
| fresh · GSM8K, off | 30/32 | 31/32 | 32 | 30 | 31 | 0 |

On the repeated ARC panel with thinking enabled, the two models were both readable on **68** questions. Within that subset the base had **65** correct and V3D had **62–64**. They were both correct on 61. The interval counts the possible additional successes after a readable wrong answer. On other questions our parser found a letter for one model only. A human could still understand some replies where the parser failed.

We can also compare **V3C directly with V3D** on the new ARC set with thinking enabled. Both models gave a parseable answer on 25 questions. There V3C got **24** right and V3D got **23–24**. There were 55 more questions where only V3D returned a parseable choice. V3D got **52–53** of those right. The two ranges are linked by the total number of correct answers.

This comparison conditions on the models’ answers. It cannot estimate underlying knowledge, identify a reasoning process or tell us what would happen if we forced a different format. The ranges reflect the limits of the recorded counts. They do not measure sampling uncertainty. We specified the gain categories before evaluation. We added this readable-subset table after inspecting the repeated-panel result. The [independent enumeration](shared_answers.py) checks the [possible counts](shared_answers.json) for both panels, including the other model comparisons and the 79-question sensitivity check.

## All decision checks

Gained and lost compare **V3D to the simultaneous base**. A dash marks an arm absent from that job. One run on each input, same order and decoding rule in each arm. Counts reflect the specified answer parser. The repeated tools distinguish call requests from plain replies. BFCL uses a custom syntax checker on selected cases. The new instruction set uses eight templates with eight variants each. [New panel](fresh/job/DESIGN.md) · [Repeat panel](repeat/job/DESIGN.md) · [Matched bounds](bounds.json)

| Panel | Measure | n | Base | V3C | V3D | Gained | Lost | Within tolerance |
|---|---|---:|---:|---:|---:|---:|---:|---|
| new | ARC, on | 80 | 64 | 24 | 76 | 13 | 1 | yes |
| new | ARC, off | 80 | 66 | 69 | 73 | 7 | 0 | yes |
| new | GSM8K, on | 32 | 29 | 31 | 31 | 3 | 1 | yes |
| new | GSM8K, off | 32 | 30 | 31 | 31 | 1 | 0 | yes |
| new | Exact instructions, on | 64 | 56 | 46 | 44 | 2 | 14 | no |
| new | Exact instructions, off | 64 | 42 | 44 | 37 | 0 | 5 | yes |
| reused | ARC, on | 96 | 65 | — | 90 | 29 | 4 | yes |
| reused | ARC, off | 96 | 80 | — | 87 | 8 | 1 | yes |
| reused | MMLU | 128 | 58 | — | 87 | 31 | 2 | yes |
| reused | GSM8K | 96 | 89 | — | 91 | 4 | 2 | yes |
| reused | BFCL, call syntax | 96 | 92 | — | 91 | 1 | 2 | yes |
| reused | BFCL, irrelevant tool | 48 | 37 | — | 37 | 0 | 0 | yes |
| reused | Bare JSON, calls | 128 | 120 | — | 109 | 0 | 11 | yes |
| reused | Bare JSON, direct | 32 | 32 | — | 32 | 0 | 0 | yes |
| reused | Native format, calls | 128 | 128 | — | 128 | 0 | 0 | yes |
| reused | Native format, direct | 32 | 32 | — | 32 | 0 | 0 | yes |

We allowed up to eight fewer correct ARC answers on the new set in each mode and at most four unclosed replies with thinking enabled. A loss exceeding ten percentage points in another complete row triggers a hold. The minimum ordinary development score was 0.70. The tests are engineering tolerances, with low precision in small groups. They cannot establish statistical equivalence. Checks outside tolerance were **fresh_follow_on**. [Plan](design/DECISION.md) · [Preflight correction](design/AMENDMENT.md) · [Interpretation](design/BOUNDARIES.md) · [Decision](selection.json)

## Did the same instructions get easier?

With thinking enabled, V3D gained 9 correct responses over V3C and lost 11. That is 20 changes in correctness across 64 instructions. Counts of closed blocks for base, V3C and V3D were 64 → 64 → 64. Counts reaching the token limit were 0 → 0 → 0. Each row below covers eight variants of one instruction. This breakdown is exploratory. Only the whole condition determined whether the loss was within tolerance.

| Exact instruction | Base | V3C | V3D | V3D gains | V3D losses |
|---|---:|---:|---:|---:|---:|
| Copy a ticket code twice | 6 | 0 | 8 | 8 | 0 |
| Reverse word order | 8 | 8 | 2 | 0 | 6 |
| Bracket the second word | 8 | 8 | 5 | 0 | 3 |
| Select two values | 8 | 8 | 6 | 0 | 2 |
| Change case in the middle copy | 8 | 6 | 7 | 1 | 0 |
| Transpose a table | 2 | 0 | 0 | 0 | 0 |
| Mask numbers | 8 | 8 | 8 | 0 | 0 |
| Replace a word | 8 | 8 | 8 | 0 | 0 |
| All 64 | 56 | 46 | 44 | 9 | 11 |

[Instruction generator](fresh/job/new_draw.py) · [All subgroups and both settings](fresh/scores.json)

## Ordinary development split

| Arm | Growth verdict | Strict | Regular strict | Pairs strict | Growth reworded | Imaging reworded | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 17/56 | 0/56 | 6/56 | 7/160 | 4/56 | 14/453 | 0.0219 |
| V3C | 49/56 | 43/56 | 53/56 | 160/160 | 50/56 | 442/453 | 0.8840 |
| V3D | 42/56 | 42/56 | 51/56 | 159/160 | 49/56 | 432/453 | 0.8719 |

The mean gives equal weight to strict growth challenges and strict imaging pairs. The table uses the official evaluator's rounded rates. Reworded versions reuse cases and cannot increase the effective sample size. The secondary analysis matched the primary counts. [Development totals and transitions](development.json)

## What changed on the same cases?

A strict gain can start with a correct verdict that lacked sufficient evidence. It can also start with a wrong or missing verdict. The latter cannot be explained by adding citations to an unchanged verdict. Both models can change what they inspect. This descriptive count cannot identify a learning mechanism. For an imaging pair, verdict credit requires both verdicts to be correct.

| Split / seed | Comparison | Task | Strict before | New from no verdict credit | New from verdict only | Lost | Strict after |
|---|---|---|---:|---:|---:|---:|---:|
| dev / 1 | base → V3C | challenge | 0/56 | +28 | +15 | −0 | 43/56 |
| dev / 1 | base → V3C | pairs | 7/160 | +137 | +16 | −0 | 160/160 |
| dev / 1 | base → V3D | challenge | 0/56 | +28 | +14 | −0 | 42/56 |
| dev / 1 | base → V3D | pairs | 7/160 | +137 | +15 | −0 | 159/160 |
| dev / 1 | V3C → V3D | challenge | 43/56 | +1 | +2 | −4 | 42/56 |
| dev / 1 | V3C → V3D | pairs | 160/160 | +0 | +0 | −1 | 159/160 |



The [paired tables](shifts.json) also cover regular layouts, the move from regular to challenge and individual members. To reproduce the arithmetic, take strict before, add the two gain columns and subtract the number lost. The table is a secondary analysis of aggregate counts. It has no role in model selection.

## Give every correct verdict its evidence for free

Keep verdict credit fixed. Give the model perfect supporting evidence even when it failed to inspect it. The last column is the most that could earn. In a pair, both verdicts must already be correct. These replay counts give that number directly. The older V3C result in the parent directory had only a bound for the final pairs. Percentages here round to the nearest 0.01 point.

| Split / seed | Model | Growth verdict | Both image verdicts | Strict mean | Free evidence |
|---|---|---:|---:|---:|---:|
| dev / 1 | base | 17/56 | 23/160 | 2.19% | 22.37% |
| dev / 1 | V3C | 49/56 | 160/160 | 88.39% | 93.75% |
| dev / 1 | V3D | 42/56 | 159/160 | 87.19% | 87.19% |

## Where the growth answer broke down

First we applied the scoring rule to everything opened for the target. Next we checked whether the actual citations supported the case label. Strict credit also requires the model to give that label. The last column counts sufficient citations with no verdict credit. An unresolved case may require little information.

| Split / seed | Model | Rule matches on opened facts | Sufficient citations | Strict | Sufficient but wrong |
|---|---|---:|---:|---:|---:|
| dev / 1 | base | 27/56 | 1 | 0 | 1 |
| dev / 1 | V3C | 48/56 | 48 | 43 | 5 |
| dev / 1 | V3D | 51/56 | 51 | 42 | 9 |

For each comparison, the [supplementary plan](design/ASSAY-CREDITS.md) also gives a lower bound on new strict wins for cases where the first model already had enough information. See `min_gains_even_though_first_already_had` in the [tables](shifts.json). These counts cannot establish an internal reasoning process.

## One observation can change the verdict

This [fictional task](../contrast/README.md) held the opening fixed while one observable value changed. Every pair contains one answer that can be decided and one that remains unresolved. V3C comes from the earlier run. The base and V3D ran together. The challenge has no selection threshold.

| Rule | Model | Both cited enough | Both verdicts correct | Both strictly correct | Twice unresolved |
|---|---|---:|---:|---:|---:|
| both | base | 0/24 | 0/24 | 0/24 | 0/24 |
| both | V3C (earlier) | 24/24 | 0/24 | 0/24 | 24/24 |
| both | V3D | 16/24 | 0/24 | 0/24 | 15/24 |
| either | base | 0/24 | 0/24 | 0/24 | 4/24 |
| either | V3C (earlier) | 5/24 | 2/24 | 2/24 | 9/24 |
| either | V3D | 2/24 | 0/24 | 0/24 | 9/24 |

Separate input checks bind the original 48 fictional pairs. The job includes a hash of an earlier ARC file but runs only the fictional task. These results cannot distinguish an internal strategy or quantify the use of memory.

## Reproduction

The 5 completed jobs and 0 earlier failed attempts used one H200 each on Hugging Face Jobs. Total creation-to-finish time was 10,844.9 seconds including startup. Training itself took 5,699.9 seconds. The stored adapter digest is **86f3381c953add0e64d126510f14c51c6cd9543c83df44edb201b94be3a7f5cd**. [Software and timings](jobs.json) · [Training record](fit.json) · [Commands and inputs](REPRODUCE.md)

Run the [offline checks](check_diagnostics.py) with Python 3.11 or later. These verify the file hashes, aggregates and selection rule. They cannot independently verify the generation of every response. All evaluations here are development work on a previously identified failure. None adds a point to the primary metric.

~~~bash
python3 -I -B -S check_diagnostics.py
python3 -I -B -S diagnostic_tests.py
~~~
