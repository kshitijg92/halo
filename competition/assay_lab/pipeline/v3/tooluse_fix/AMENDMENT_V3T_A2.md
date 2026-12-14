# V3T amendment A2: rehearsal rows overlap the tool-use eval by function name; sensitivity analysis defined before it is computed

Written by the coordinator (main session) on Sun Dec  6 01:37:29 PST 2026 (`date`). Written before any split of tool-use results by overlap has been computed or seen.

## A2.1 Finding (portable-rebuild lane, Dec 6)
- **No eval question appears in the rows.** The query-cosine check worked, and the probe for main and holdout questions found 0 hits.
- **Function names do overlap.** In `rows/tooluse_rehearsal.jsonl` (sha 0ccde9cb…), 119 function schemas in 115 of the 1,993 rows have namespaced names whose last dotted segment equals an eval function name:
  - 58 match the main 600 only, 19 the holdout 380 only, and 42 both;
  - 44 of the 119 share at least half their description words with the same-named eval function;
  - 2, in 2 rows, have a description identical to the main set's `get_exchange_rate`.
- **Cause: a bug in `decontam.py`.** `norm_name` keeps only `[a-z0-9]`, so `finance.get_exchange_rate` became `financegetexchangerate` and never matched `getexchangerate`.
- **The generator prompt showed no BFCL question, schema or function name** (`gen_prompts.py` docstring). The overlaps therefore came from gpt-oss-120b's own output. The decontamination claim in PREREG_V3T was wrong for function names.

## A2.2 The rows stay as they are
- The 1,993 rows are V3T's pinned training input; changing them would mean a new model.
- Nothing in A1 is rewritten.
- Whether to retrain without the overlapping rows is the user's decision, made after A2.4 is computed.

## A2.3 Sensitivity analysis (descriptive; fixed now)
**Definitions.** Normalise a function name with `lower()`, then take the last `.`-separated segment.

| Name | Definition |
|---|---|
| F_R | All normalised names of functions declared in any row's tools block, plus all normalised names in any assistant tool call, across `rows/tooluse_rehearsal.jsonl`. |
| O_name | Eval items, in each of the main 600 and holdout 380, item files as `eval/gen_tooluse_v3t.py` loads them, where any offered function's normalised name is in F_R. |
| O_desc | Items in O_name where at least one same-name pair (eval function, rehearsal function) has description token overlap ≥ 0.5. |
| C | The complement of O_name in each set. |

Token overlap for O_desc is |A∩B| / min(|A|, |B|) over lowercase `[a-z0-9]+` tokens, after removing BFCL's sentence " Note that the provided function is in Python 3 syntax."

**Statistics.** Use gate (a)'s statistic as `eval/analyze_tooluse_v3t.py` computes it: paired item bootstrap, B = 10,000, a fresh `numpy.random.default_rng(20261204)` per set and subset, percentile interval. Apply it to the already-scored per-item results of base, V3 and V3T_s20261202 in `eval/fetched/tooluse/{main,holdout}`, restricted to:
1. **C (primary):** per set, overall AST and irrelevance (no-call) accuracy, for V3T − base, V3 − base and V3T − V3.
2. **O_name and O_desc:** the same rows, plus item counts per category.
3. **Interaction:** (V3T − V3 on O_name) − (V3T − V3 on C), from independent item bootstraps of O_name and C (B = 10,000; one rng 20261204, drawing O_name first, then C); percentile interval. Report it for overall AST and irrelevance, per set.

Category sizes in C will be unequal; report them. No other subsets, thresholds or statistics count as results.

## A2.4 How it is read (fixed now)
- **If, on C, both sets, the 95% upper bound of V3T − base is ≥ 0 on overall AST and on irrelevance:** V3T's tool-use claim stands with the overlap disclosed, and it is stated on C.
- **Otherwise:** the claim is restricted to what C supports, and the coordinator brings the result to the user before the submission switch is final. A1's override rested on tool use, so the user decides again; options include a retrain without the overlapping rows.
- **The interaction row is descriptive.** It measures how much of V3T's change is specific to overlapping functions.
- **Seed 2:** the same analysis runs on the seed-2 eval when it exists.

## A2.5 Future data
- Any newly generated tool-use or V4 rows get a check before use:
  - a normalised last-segment name check against both eval sets (0 hits required);
  - the A2.3 description check (0 at ≥ 0.5).
- V4 keeps the 1,993 rows byte-identical as its brief requires, so V4 inherits this overlap and A2's analysis applies to it the same way.

## A2.6 Disclosure
The model card and writeup state the decontamination bug, the counts in A2.1, that no eval question appears, and the A2.3 result whatever it is.
