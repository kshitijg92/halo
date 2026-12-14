# V3T amendment A3 (DRAFT): V3Tc, a clean V3T retrain without the rehearsal rows that overlap the tool-use eval

Drafted by the v3t-clean-prep lane on Sun Dec 6 2026 (`date`), for the coordinator to review and hash before any launch. It is written before V3Tc exists: no V3Tc training, eval or result has been run or seen.

## A3.1 Why
- A2.1 found that rehearsal rows share function names with the tool-use eval. The cause was the `norm_name` bug in `decontam.py`.
- A2.2 left V3T's 1,993 rows unchanged and made a retrain the user's decision.
- The user decided that if A2's check fails, V3T is retrained overnight without the overlapping rows. A3 defines that retrain, **V3Tc**, in advance, so the coordinator can launch it at once.
- A3 does not change A1 or A2, and changes nothing about V3T.

## A3.2 What V3Tc is
V3Tc is V3T with only the rehearsal rows filtered. Everything else is unchanged.
- **Rows.** V3's 11,991 SFT rows, byte-identical and in V3's order, plus 1,800 of V3T's 1,993 rehearsal rows. The kept lines are byte-identical and in their original order.
- **Mix.** `tooluse_fix/mix_v3t.py` run unchanged with `--rows/--out/--manifest`: seed 20261202, the same insertion procedure.
  - The rehearsal rows land at different positions from V3T's, because N and K differ.
  - Halo reshuffles every row with the run seed anyway.
- **Recipe.** V3T seed 1's hashed Modal YAML (sha e396b4a4…) with exactly 4 keys changed: `dataset`, `max_steps`, `save_steps`, `output_dir`.
  - Seed 20261202, the same as shipped V3T, for a like-for-like comparison.
  - Schedule by `schedule_v3.plan(13,791)`: 862 updates per pass, save every 431 steps, max_steps **2,586** (3.0 passes).
  - The last checkpoint, 2586, is evaluated with no selection.

| Item | Value |
|---|---|
| Cleaned rows `tooluse_fix_clean/rows/tooluse_rehearsal_clean.jsonl` | 1,800 rows, sha256 `ebfdcf15fd17b1471da780a1951afa4a44d6c818240abe803f2339e5036f672a` |
| Mix `tooluse_fix_clean/v3tc_sft.jsonl` | 13,791 rows, sha256 `05a164d867fb0cc5428626ccc4f9761e86ed86d23cdc53c156164a61a07fa42d` |
| Checks (all asserted) | deleting the rehearsal lines gives `v3_sft.jsonl` (9eccdd1e…); the rehearsal lines are exactly the cleaned file's lines; the V3 token total equals V3's manifest (15,852,010); 0 rows over 3,072 tokens; rehearsal = 6.57% of row tokens (V3T: 7.29%) |
| Run | `/vol/runs/V3Tc_s20261202`, label `V3Tc_s20261202` (dev label `V3Tc_s20261202_A`) |

## A3.3 Drop rules (applied to V3T's rows, sha 0ccde9cb…; `clean_rows.py`, report `rows/CLEAN_REPORT.json`)
**Row functions.** Every function the row declares in its tools block, plus every name in an assistant `<tool_call>`.

**Eval functions.** Every function offered in any item of main 600 or holdout 380. The items are loaded exactly as `eval/gen_tooluse_v3t.py` loads them: same paths, sha pins and counts.

A row is dropped if either rule matches:
- **Name rule.** `re.sub(r"[^a-z0-9]", "", name.lower().split(".")[-1])` of any row function equals the same normalisation of any eval function.
  - This is stricter than A2.3's norm, which keeps `_`.
- **Description rule.** Any declared function's description has token overlap ≥ 0.8 with any eval function's description, whatever the names.
  - Overlap is |A∩B| / min(|A|,|B|) over lowercase `[a-z0-9]+` tokens, with BFCL's Python-3 sentence removed. Both sides must have ≥ 6 tokens.

| Dropped by | Rows |
|---|---:|
| Name rule | 131 (main only 69, holdout only 19, both 43) |
| Description rule | 90 |
| Both | 28 |
| **Total** | **193** (kept 1,800) |

- **Coverage of A2's rows.** All 125 rows that `overlap/overlap_sets.py` counts under A2.1's rule are among the 193.
  - A2.1 states 115 rows. The AST-only variant in `overlap/rebuild_count_variants.txt` also gives 115 rows, but 120 schemas where A2.1 says 119, so the row count only coincides; the exact rule is not recorded.
- **Recheck** of the written file: 0 name hits, 0 description hits.

| Category | Before | After | Dropped |
|---|---:|---:|---:|
| simple | 199 (10.0%) | 192 (10.7%) | 7 |
| multiple | 299 (15.0%) | 264 (14.7%) | 35 |
| parallel | 299 (15.0%) | 289 (16.1%) | 10 |
| parallel-multiple | 598 (30.0%) | 532 (29.6%) | 66 |
| irrelevance (no-call) | 598 (30.0%) | 523 (29.1%) | 75 |

The category plan shares are not restored; there is no resampling or replacement. No eval question appears in any file of this lane, only function names and counts.

## A3.4 Evaluation (`eval/spec_eval_v3tc.json`, derived mechanically from V3T seed 1's hashed eval spec, sha 755bc424…)
The job is the same 7 steps, scripts, limits and task sets as V3T seed 1, with these changes:
- the label becomes V3Tc;
- the adapter becomes `/vol/runs/V3Tc_s20261202/checkpoint-2586`;
- step 0 checks that step 2586 is the last checkpoint;
- tool use runs on base and V3Tc only, with no V3 arm (as in seed 2);
- outputs go under `/vol/out/v3/tooluse_fix_clean/eval/`.

The hashed `gen_tooluse_v3t.py` runs unchanged through `relabel_v3t.py` (pinned) and a thin entry point, `eval/relabel_v3tc.py`. That entry point exists only because `relabel_v3t.main()` accepts `V3T_s\d{8}` labels only.

## A3.5 It is descriptive: who decides
- Nothing in A3 ships a model automatically.
- `ship_rule_v3tc.py` runs `ship_rule_v3t.py` unchanged, gates (a)–(d), on V3Tc.
  - Its ship flag is forced false by the label override.
  - The gates are reported as a validation of V3Tc against the same bars V3T faced.
- **Which model ships, V3T or V3Tc, is the user's decision.** The user sees:
  - A2's result (`tooluse_fix/overlap/OVERLAP_A2.json`, A2.4 reading);
  - V3Tc's gates (a)–(d);
  - the comparisons in A3.6.

## A3.6 Comparisons to report (fixed now; statistics are the existing ones, unchanged)
1. **V3Tc − base on tool use, all items.** Gate (a)'s statistic (`analyze_tooluse_v3t.analyze_set`: paired item bootstrap, B = 10,000, fresh `default_rng(20261204)` per set). Per set (main 600, holdout 380), on overall AST and irrelevance, with the four AST categories as descriptive rows. (After-run step 4.)
2. **V3Tc − base on tool use, A2's set C**, plus O_name and O_desc, using C exactly as A2 defined it (`overlap/OVERLAP_SETS.json`, from the original 1,993 rows).
   - Statistic: A2.3's, via `overlap/analyze_overlap.py`'s functions, unchanged (`eval/overlap_v3tc.py`).
   - There is no interaction row, because V3Tc's eval has no V3 arm. (Step 7.)
3. **V3Tc − V3 on the task sets.** Gate (c): growth dev challenge, CP dev, GH-L, GH-X, GH-I, against V3 seed 1's pinned outputs. (Step 5.)
4. **V3Tc − V3T on the task sets.** Gate (c)'s statistics with V3T seed 1's fetched outputs as the comparator. This is descriptive; the comparator pins are V3's and mismatch by design. (Step 6.)
5. **G4.** Gate (b) (`ship_rule_v3.rule3`) on V3Tc's G4 file: MMLU, ARC, GSM8K, IFEval prompt-strict, V3Tc − base. (Steps 2–3, 5.)

V3Tc − base on the task sets is reported as V3T's was (step 5's reported-only block). No other subsets, thresholds or statistics count as results.

## A3.7 Known limits (stated before any result)
- **One seed.** V3Tc has one seed. V3T's second seed (A1.3) is still training at drafting time. A V3Tc − V3T difference therefore mixes the data change with seed noise.
- **Different item mix.** V3Tc trains on 193 fewer rehearsal rows, and the category mix shifts slightly (A3.3).
  - It differs from V3T in more than the overlap.
  - The description rule (62 rows by description only) also removes rows with near-generic descriptions that share no name with the eval.
- **Arms from different containers.** V3Tc − V3T on tool use is not computed: base is shared, but the V3T arm comes from another container.
- **Set C reflects V3T's rows.** C is defined on V3T's rows. V3Tc has 0 name overlap with all items, so for V3Tc the split by C is only for comparability with A2.
