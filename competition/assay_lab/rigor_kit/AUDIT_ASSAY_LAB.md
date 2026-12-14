# Assay Lab rigor audit (halo_rigor 0.1.0)

Generated 2026-12-04T11:08:44-08:00 by `assay_lab/rigor_kit/audit_assay_lab.py`; regenerate with `cd assay_lab/rigor_kit && python3 audit_assay_lab.py`. CPU only, standard library, no network. Development artifacts only: the kit's sealed-set guard refuses any `final_*` path, and none was opened. This is a snapshot: other agents were writing new pre-registrations and launching runs while it ran, and inputs are explicit file lists, so new results are not picked up until the audit is rerun.

## Incident replays

| incident | check | status (incident / fix) | numbers the kit computed |
|---|---|---|---|
| A. Oracle SFT targets not inferable | leakage inferability | FLAG / fix PASS | oracle: 70 prompts with 2+ targets, 144/1020 rows; 72/192 pairs. Fixed export: 0/192 pairs |
| B. Intent leak via paraphrase_id | leakage hidden-field | FLAG / fix PASS | `paraphrase_id` predicts intent for 55/56 held out (chance 17/56); spells it out in 56/56 |
| C. Non-deterministic evaluation | determinism | FP8 FLAG / bf16 PASS, PASS | FP8 identical-argv reruns: 12/56 identical, strict 1 vs 5 (three runs: 0, 1, 5). bf16: 56/56 growth, 320/320 CP members identical |
| D. Underpowered gate | compare | FLAG | J seeds 150, 154, 156 of 160; margin 4 < J seed range 6; decision flips across seeds (-6, -2, +0); C has 1 seed |
| E. Update-count confound | compare (budgets) | FLAG | J vs G: 198 vs 62 updates (epochs equal); also J vs C: 198 vs 136 |
| F. Script at ceiling | baseline-ceiling | FLAG / FLAG | growth rules 56/56 vs best tuned 33/56; CP router_exec 160/160 vs best tuned 156/160 |
| G. Pre-registration records (extra) | prereg verify | FLAG | 7 of 13 prereg documents state a clock time 5+ min after their real hash time (max 38 min); CP Stage 0: pinned baselines.py and freeze.py edited after the first dev baseline outputs (disclosed in the erratum and re-frozen in FREEZE_CP_STAGE0.json at 19:46:30) |

All six requested incidents reproduce from files on disk, with one caveat on C: the brief's 'three identical reruns' is only two. The two `local_checks` reruns share an identical argv. The first 0/56 run came from `eval/growth_base/run_growth_base.py`, whose meta records no argv. So the clean replay is the pair (1 vs 5 strict, 12/56 identical trajectories), and the three-way table is shown for completeness.

Replay G is a known, handled event that the kit also catches. CP Stage 0 pinned `baselines.py`, `freeze.py` in AMENDMENT1, and both were edited after the first dev baseline outputs were written. `PREREG_CP_STAGE0_AMENDMENT1_ERRATUM.md` discloses both edits: a pooled-paraphrase aggregation bug, and a change to the hashed file list. Its diff shows that only the pooled rows changed. `FREEZE_CP_STAGE0.json` (19:46:30) then hashes the erratum and the new code. The kit flags the edit because AMENDMENT1's promise ('hashed before any baseline was run on any development case') no longer covers `baselines.py`. Quote the erratum wherever pooled CP paraphrase baselines appear.

## New findings about the current pipeline

1. **A cheap script beats every tuned arm on the growth paraphrase set, by a wide margin.** The train-only word-overlap router scores 54/56 on `growth_paraphrase_dev` (its own RESULTS.json). The best tuned seed scores 31/56, and G and J range 25-31. The frozen four-regex rules parser (47/56) also beats every tuned seed. `PROJECT_DECISION_RECORD.md` and `growth_paraphrase_dev/SUMMARY.md` quote the script numbers, and `modal/STAGE1_RESULTS.md` quotes the tuned ones without the script reference; none of the three puts them side by side. On this set the tuned models lose a robustness that a word-overlap router keeps. On the challenge layout, the same train-only router (it saw only the four training phrasings) scores 39/56, also above the best tuned seed (33/56). On CP paraphrase the script is at or above the tuned arms, but within noise we cannot size yet: router_exec 444/453 against the best tuned seed 439/453, with C on one seed. So on every dev set with a script reference, a script scores at or above the best tuned seed. Any 'learned' claim needs a set where the script fails.
2. **J vs C is budget-confounded too, in the Stage 1 gate and in the new 3 x 3 comparison.** J trained 198 optimizer updates and C 136 (1.46x), with 109666 against 70502 target tokens. These come from the Halo logs. The 3.2x J-vs-G gap is already flagged, and `PREREG_GROWTH_REPAIR` matches it with a G198 arm. `STAGE1_RESULTS.md` and `PREREG_J_VS_C_3SEED` both record 136 and 198 steps, but neither names the gap as a confound, and the new C seeds again train 136 steps. That is fine for the prereg's stated question (which checkpoint ships). It is not fine for a causal reading such as 'adding growth rows costs CP accuracy': J also trained 1.46x longer.
3. **Times written inside pre-registrations are unreliable in 7 of 13 documents.** Each states a clock time 5 or more minutes after the file was actually hashed. Read naively, some would look post hoc: Stage 1 AMENDMENT1 says '~02:20', later than the first Stage 1 evaluation result (01:54:33), but its file was hashed at 01:48:24. `modal/STAGE1_RESULTS.md` records the real times for Stage 1 by hand; the kit makes the check mechanical for every prereg. The newest preregs (`J_VS_C_3SEED`, `GROWTH_REPAIR`) state times within a minute of their hash times.
4. **No train/dev contamination was found, and no hidden-field leak remains in any shipped dev file.** Train prompts against the dev sets give a maximum distinctive-content containment of 0.36. That holds for growth regular, challenge and paraphrase, and for CP dev and dev paraphrase, against J's full recipe. As a positive control, one CP dev item (ids removed) pasted into the growth training rows is caught: containment 1.00, LEAK_EXACT_OVERLAP, LEAK_NEAR_DUPLICATE. The pre-fix oracle export reaches 0.17 against CP dev. Scanning every non-claim public field of the growth and CP dev files against intent, verdict, failure mode and claim type finds no leak. The competition README says the judges check for duplicates; this is the same check, run before they do.
5. **The Halo runs match their recipes.** For G, C and J (seed 20261202), Halo's log shows `Num examples` 492 / 1,080 / 1,572 against dataset rows 492 / 1,080 / 1,572, filtered-out counts 0 / 0 / 0, and `Total optimization steps` 62 / 136 / 198 against HF arithmetic on the recipe (62 / 136 / 198).

## Gaps (what this audit does not cover)

- **Train against final is not checked.** The final sets are sealed by design. Run the overlap and hidden-field checks once, with `HALO_RIGOR_ALLOW_SEALED=1`, immediately before the single final run, and record that run.
- **Baseline per-case scores are aggregates.** Growth rules, router_exec and the paraphrase routers are read as k/n from their result files. When k = n, per-case is exact (every case passes); otherwise only totals are compared.
- **The CP paraphrase gate (J - C >= +23) has one C seed.** The `J_VS_C_3SEED` run in progress will give C three seeds; rerun this audit then.
- **Lock times are file mtimes for most sidecars.** Only two sidecars carry a `(hashed <time>)` line. The kit's own `prereg lock` records the real clock; use it from now on.
- **The overlap check is lexical**, on word 5-grams with template text removed. It catches copies and near-copies, not semantic paraphrases of training items.

## Pre-registration records

| study | document | hashed at (PST) | time stated in the document | stated - hashed (min) | pins changed | results older than lock | flags |
|---|---|---|---|---|---|---|---|
| CP Stage 0 | PREREG_CP_STAGE0.md | 19:12:03 | 2026-12-03, about 19:10 PST | -2 | - | - | none |
| CP Stage 0 | PREREG_CP_STAGE0_AMENDMENT1.md | 19:28:54 | 2026-12-03, about 19:30 PST | +1 | 2 of 28 | 0 of 9 | PREREG_EDITED_AFTER_RESULTS |
| Growth paraphrase | PREREG.md | 19:43:36 | 2026-12-03 ~19:50 PST | +6 | 0 of 1 | 0 of 3 | PREREG_STATED_TIME_AFTER_LOCK |
| Base measurement | PREREG_BASE_MEASUREMENT_2026-12-03.md | 19:50:13 | 2026-12-03 ~20:10 PST | +20 | - | - | PREREG_STATED_TIME_AFTER_LOCK |
| Base measurement | PREREG_BASE_MEASUREMENT_AMENDMENT1.md | 20:24:57 | 2026-12-03, about 20:25 PST | +0 | 0 of 16 | 0 of 431 | none |
| Local SFT diagnostic | PREREG_LOCAL_SFT_DIAGNOSTIC_2026-12-04.md | 01:20:29 | 2026-12-04 ~01:45 PST | +24 | - | - | PREREG_STATED_TIME_AFTER_LOCK |
| Local SFT diagnostic | PREREG_LOCAL_SFT_DIAGNOSTIC_AMENDMENT1.md | 01:32:32 | 2026-12-04 ~01:40 PST | +8 | 0 of 2 | 0 of 8 | PREREG_STATED_TIME_AFTER_LOCK |
| Stage 1 (Modal) | PREREG_STAGE1_MODAL_2026-12-04.md | 01:26:29 | 2026-12-04 ~02:05 PST | +38 | - | - | PREREG_STATED_TIME_AFTER_LOCK |
| Stage 1 (Modal) | PREREG_STAGE1_MODAL_AMENDMENT1.md | 01:48:24 | 2026-12-04 ~02:20 PST | +32 | - | - | PREREG_STATED_TIME_AFTER_LOCK |
| Stage 1 (Modal) | PREREG_STAGE1_MODAL_AMENDMENT2_RUNAGENT.md | 01:49:59 | 2026-12-04 ~01:52 PST | +2 | - | - | none |
| Stage 1 (Modal) | PREREG_STAGE1_MODAL_AMENDMENT3_RUNAGENT.md | 01:51:34 | 2026-12-04 ~02:00 PST | +8 | 0 of 4 | 0 of 9122 | PREREG_STATED_TIME_AFTER_LOCK |
| J vs C, 3 x 3 seeds (in progress) | PREREG_J_VS_C_3SEED_2026-12-04.md | 10:43:04 | 2026-12-04 10:43:04 PST | -0 | 0 of 1 | - | none |
| Growth repair (in progress) | PREREG_GROWTH_REPAIR_2026-12-04.md | 10:42:46 | 2026-12-04 10:42:40 PST | -0 | 0 of 1 | - | none |

### Pre-registration verify: PREREG_CP_STAGE0_AMENDMENT1.md: **FLAG**

Check `prereg.verify` (halo_rigor 0.1.0).

Inputs:
- prereg: `assay_lab/cellpainting/PREREG_CP_STAGE0_AMENDMENT1.md`
- locks: `PREREG_CP_STAGE0.sha256 (2026-12-03T19:12:03-08:00), PREREG_CP_STAGE0_AMENDMENT1.sha256 (2026-12-03T19:28:54-08:00)`

Findings:
- **HIGH** `PREREG_EDITED_AFTER_RESULTS`: code/baselines.py no longer matches its pin in PREREG_CP_STAGE0_AMENDMENT1.sha256, and its last edit (2026-12-03T19:42:06.220-08:00) is after the first results file (2026-12-03T19:42:06.199-08:00).
- **HIGH** `PREREG_EDITED_AFTER_RESULTS`: code/freeze.py no longer matches its pin in PREREG_CP_STAGE0_AMENDMENT1.sha256, and its last edit (2026-12-03T19:46:21.903-08:00) is after the first results file (2026-12-03T19:42:06.199-08:00).
- **INFO** `PREREG_PIN_SUPERSEDED`: code/menu.py: pinned as 094c667e0937 in PREREG_CP_STAGE0.sha256, re-pinned as 15784624c222 in PREREG_CP_STAGE0_AMENDMENT1.sha256 (a documented amendment).
- **INFO** `PREREG_PIN_SUPERSEDED`: code/env.py: pinned as 9fb46d021fcf in PREREG_CP_STAGE0.sha256, re-pinned as 510dc8cee1a1 in PREREG_CP_STAGE0_AMENDMENT1.sha256 (a documented amendment).
- **INFO** `PREREG_PIN_SUPERSEDED`: code/assign_claims.py: pinned as 1756210316b5 in PREREG_CP_STAGE0.sha256, re-pinned as 34653e861c2c in PREREG_CP_STAGE0_AMENDMENT1.sha256 (a documented amendment).
- **INFO** `PREREG_PIN_SUPERSEDED`: code/check_set.py: pinned as 1d56efcdbf4d in PREREG_CP_STAGE0.sha256, re-pinned as fc4de6c5d7f7 in PREREG_CP_STAGE0_AMENDMENT1.sha256 (a documented amendment).
- **INFO** `PREREG_PIN_SUPERSEDED`: code/baselines.py: pinned as 15fd68c7eb5b in PREREG_CP_STAGE0.sha256, re-pinned as c968f843466d in PREREG_CP_STAGE0_AMENDMENT1.sha256 (a documented amendment).
- **INFO** `PREREG_PIN_SEALED_SKIPPED`: code/templates_final.py matches the sealed final-set pattern and was not opened.

*Pinned files (checked against their latest pin)*

| file | pinned in | pinned sha256 | now | mtime |
|---|---|---|---|---|
| PREREG_CP_STAGE0.md | PREREG_CP_STAGE0_AMENDMENT1.sha256 | 05b6973398f5 | unchanged | 2026-12-03T19:12:03-08:00 |
| code/build.py | PREREG_CP_STAGE0_AMENDMENT1.sha256 | 1606283fa385 | unchanged | 2026-12-03T19:06:11-08:00 |
| code/sources.py | PREREG_CP_STAGE0_AMENDMENT1.sha256 | dd2a3821e18f | unchanged | 2026-12-03T19:11:43-08:00 |
| code/make_cache.py | PREREG_CP_STAGE0_AMENDMENT1.sha256 | 28e5c879090d | unchanged | 2026-12-03T18:48:17-08:00 |
| code/engine.py | PREREG_CP_STAGE0_AMENDMENT1.sha256 | 5047204923a9 | unchanged | 2026-12-03T18:51:01-08:00 |
| code/menu.py | PREREG_CP_STAGE0_AMENDMENT1.sha256 | 15784624c222 | unchanged | 2026-12-03T19:23:22-08:00 |
| code/env.py | PREREG_CP_STAGE0_AMENDMENT1.sha256 | 510dc8cee1a1 | unchanged | 2026-12-03T19:24:10-08:00 |
| code/assign_claims.py | PREREG_CP_STAGE0_AMENDMENT1.sha256 | 34653e861c2c | unchanged | 2026-12-03T19:24:10-08:00 |
| code/check_set.py | PREREG_CP_STAGE0_AMENDMENT1.sha256 | fc4de6c5d7f7 | unchanged | 2026-12-03T19:24:25-08:00 |
| code/baselines.py | PREREG_CP_STAGE0_AMENDMENT1.sha256 | c968f843466d | CHANGED (now 81d1da562f22) | 2026-12-03T19:42:06-08:00 |
| code/paraphrase.py | PREREG_CP_STAGE0_AMENDMENT1.sha256 | 4a2cbfc3b7df | unchanged | 2026-12-03T19:02:32-08:00 |
| code/rules_baseline.py | PREREG_CP_STAGE0_AMENDMENT1.sha256 | f71800006422 | unchanged | 2026-12-03T18:56:49-08:00 |
| code/templates_train.py | PREREG_CP_STAGE0_AMENDMENT1.sha256 | e384516b528e | unchanged | 2026-12-03T18:52:31-08:00 |
| code/templates_dev.py | PREREG_CP_STAGE0_AMENDMENT1.sha256 | 6bf05d38683e | unchanged | 2026-12-03T18:58:58-08:00 |
| code/templates_final.py | PREREG_CP_STAGE0_AMENDMENT1.sha256 | 2ee55297afab | sealed: not opened |  |
| code/cpg_match.py | PREREG_CP_STAGE0.sha256 | 649f07fce9d1 | unchanged | 2026-12-03T19:05:04-08:00 |
| code/check_meta.py | PREREG_CP_STAGE0.sha256 | d07ff9da5496 | unchanged | 2026-12-03T18:47:03-08:00 |
| PREREG_CP_STAGE0_AMENDMENT1.md | PREREG_CP_STAGE0_AMENDMENT1.sha256 | 9ceedc458f58 | unchanged | 2026-12-03T19:28:48-08:00 |
| code/proofs.py | PREREG_CP_STAGE0_AMENDMENT1.sha256 | d70040f34c7e | unchanged | 2026-12-03T19:22:56-08:00 |
| code/verify_recompute.py | PREREG_CP_STAGE0_AMENDMENT1.sha256 | 92698cbff2c8 | unchanged | 2026-12-03T19:28:01-08:00 |
| code/test_scorer_replay.py | PREREG_CP_STAGE0_AMENDMENT1.sha256 | 00585771a7b0 | unchanged | 2026-12-03T19:25:32-08:00 |
| code/train_selfcheck.py | PREREG_CP_STAGE0_AMENDMENT1.sha256 | 8b614487a012 | unchanged | 2026-12-03T19:25:44-08:00 |
| code/freeze.py | PREREG_CP_STAGE0_AMENDMENT1.sha256 | 4c0887d2a5e2 | CHANGED (now 45fa6911e572) | 2026-12-03T19:46:21-08:00 |
| runs/test_scorer_replay.json | PREREG_CP_STAGE0_AMENDMENT1.sha256 | b55c0dc3da2f | unchanged | 2026-12-03T19:25:32-08:00 |
| runs/train_selfcheck_v02.json | PREREG_CP_STAGE0_AMENDMENT1.sha256 | 98e4c4ba1d7e | unchanged | 2026-12-03T19:25:46-08:00 |
| runs/check_train.json | PREREG_CP_STAGE0_AMENDMENT1.sha256 | c34b3f3109a9 | unchanged | 2026-12-03T19:24:29-08:00 |
| cases/train_public.jsonl | PREREG_CP_STAGE0_AMENDMENT1.sha256 | 6c5be255dfc3 | unchanged | 2026-12-03T19:24:29-08:00 |
| cases/train_hidden.jsonl | PREREG_CP_STAGE0_AMENDMENT1.sha256 | 693ef55d0f0f | unchanged | 2026-12-03T19:24:29-08:00 |

Notes:
- Results ordering uses file mtimes; downloaded results carry download times, which can only make them look later, not earlier.

## A. Target inferability

### Target inferability: CP oracle export sft_singleturn.jsonl: **FLAG**

Check `leakage.inferability` (halo_rigor 0.1.0).

Findings:
- **HIGH** `LEAK_TARGET_NOT_INFERABLE`: 70 distinct prompts map to more than one target, covering 144 of 1020 rows. No prompt-only policy can fit more than 92.9% of these rows: the targets depend on information the prompt does not show. By group: 72 of 192 groups hold such a conflict.

*Example conflicting prompts*

| prompt messages | rows | targets (count) |
|---|---|---|
| 1 | 2 | {"action": "control", "args": {"acquisition": "all"}, "name": "dmso"} (x1); {"action": "inspect", "target": "layout"} (x1) |
| 1 | 2 | {"action": "inspect", "target": "layout"} (x1); {"action": "inspect", "target": "acquisitions"} (x1) |
| 1 | 2 | {"action": "control", "args": {"acquisition": "all"}, "name": "dmso"} (x1); {"action": "inspect", "target": "acquisitions"} (x1) |

Notes:
- Prompts are compared exactly and after normalisation (Unicode NFKC, case folding, whitespace). Targets are compared as canonical JSON when they parse as JSON.

### Target inferability: CP executor_variant sft_singleturn.jsonl: **PASS**

Check `leakage.inferability` (halo_rigor 0.1.0).

Findings: none.

Notes:
- Prompts are compared exactly and after normalisation (Unicode NFKC, case folding, whitespace). Targets are compared as canonical JSON when they parse as JSON.

### Target inferability: growth train sft.jsonl: **PASS**

Check `leakage.inferability` (halo_rigor 0.1.0).

Findings: none.

Notes:
- Prompts are compared exactly and after normalisation (Unicode NFKC, case folding, whitespace). Targets are compared as canonical JSON when they parse as JSON.

## B. Hidden-field leakage

### Hidden-field leakage: growth paraphrase, reconstructed with paraphrase_id (label `rule`): **FLAG**

Check `leakage.hidden_field` (halo_rigor 0.1.0).

Findings:
- **HIGH** `LEAK_HIDDEN_FIELD`: public field `paraphrase_id` predicts hidden `rule` for 55/56 cases held out (chance 17/56; permutation p = 0.0050).
- **HIGH** `LEAK_LABEL_LITERAL`: public field `paraphrase_id` spells out the hidden `rule` value in 56/56 cases (it appears in 56).

*Fields scored by held-out prediction of the label (best of exact-value lookup and token naive Bayes; leave-one-row-out)*

| field | role | distinct values | held-out correct | chance | lift | label spelled out | permutation p |
|---|---|---|---|---|---|---|---|
| paraphrase_id | scanned | 32 | 55/56 | 17/56 | 0.679 | 56/56 | 0.005 |
| claim | task input | 32 | 46/56 | 17/56 | 0.518 | 8/56 | 0.005 |
| description.condition.cell_line | scanned | 8 | 25/56 | 17/56 | 0.143 | 0/56 | - |
| budget | scanned | 1 | 17/56 | 17/56 | 0 | 0/56 | - |
| description.measurement_rule | scanned | 1 | 17/56 | 17/56 | 0 | 0/56 | - |
| description.table | scanned | 56 | 17/56 | 17/56 | 0 | 0/56 | - |
| family | scanned | 1 | 17/56 | 17/56 | 0 | 0/56 | - |
| menu.control.args.ref | scanned | 1 | 17/56 | 17/56 | 0 | 0/56 | - |
| menu.control.cost | scanned | 1 | 17/56 | 17/56 | 0 | 0/56 | - |
| menu.control.name | scanned | 1 | 17/56 | 17/56 | 0 | 0/56 | - |
| menu.verdict.cost | scanned | 1 | 17/56 | 17/56 | 0 | 0/56 | - |
| menu.verdict.evidence | scanned | 1 | 17/56 | 17/56 | 0 | 0/56 | - |
| menu.verdict.verdict | scanned | 1 | 17/56 | 17/56 | 0 | 0/56 | - |
| description.condition.compound | scanned | 36 | 15/56 | 17/56 | -0.036 | 0/56 | - |
| description.condition.dose_uM | scanned | 17 | 11/56 | 17/56 | -0.107 | 0/56 | - |

Notes:
- Fields declared as task input (the text the model is meant to read) are scored but never flagged: a claim is supposed to predict its intent.
- Permutation p is computed only for fields whose lift reaches the threshold; its floor is 1/(permutations+1).
- Rows are held out one at a time. If rows come in matched groups (pairs), pass a group regex so a pair-mate cannot vouch for its partner.

### Hidden-field leakage: growth paraphrase (fixed) (label `rule`): **PASS**

Check `leakage.hidden_field` (halo_rigor 0.1.0).

Findings: none.

*Fields scored by held-out prediction of the label (best of exact-value lookup and token naive Bayes; leave-one-row-out)*

| field | role | distinct values | held-out correct | chance | lift | label spelled out | permutation p |
|---|---|---|---|---|---|---|---|
| claim | task input | 32 | 46/56 | 17/56 | 0.518 | 8/56 | 0.005 |
| description.condition.cell_line | scanned | 8 | 25/56 | 17/56 | 0.143 | 0/56 | - |
| budget | scanned | 1 | 17/56 | 17/56 | 0 | 0/56 | - |
| description.measurement_rule | scanned | 1 | 17/56 | 17/56 | 0 | 0/56 | - |
| description.table | scanned | 56 | 17/56 | 17/56 | 0 | 0/56 | - |
| family | scanned | 1 | 17/56 | 17/56 | 0 | 0/56 | - |
| menu.control.args.ref | scanned | 1 | 17/56 | 17/56 | 0 | 0/56 | - |
| menu.control.cost | scanned | 1 | 17/56 | 17/56 | 0 | 0/56 | - |
| menu.control.name | scanned | 1 | 17/56 | 17/56 | 0 | 0/56 | - |
| menu.verdict.cost | scanned | 1 | 17/56 | 17/56 | 0 | 0/56 | - |
| menu.verdict.evidence | scanned | 1 | 17/56 | 17/56 | 0 | 0/56 | - |
| menu.verdict.verdict | scanned | 1 | 17/56 | 17/56 | 0 | 0/56 | - |
| description.condition.compound | scanned | 36 | 15/56 | 17/56 | -0.036 | 0/56 | - |
| description.condition.dose_uM | scanned | 17 | 11/56 | 17/56 | -0.107 | 0/56 | - |

Notes:
- Fields declared as task input (the text the model is meant to read) are scored but never flagged: a claim is supposed to predict its intent.
- Permutation p is computed only for fields whose lift reaches the threshold; its floor is 1/(permutations+1).
- Rows are held out one at a time. If rows come in matched groups (pairs), pass a group regex so a pair-mate cannot vouch for its partner.

### Other public dev files scanned for hidden-field leaks

| file and label | status | rows | fields scanned | most predictive scanned field |
|---|---|---|---|---|
| growth dev regular (label `rule`) | PASS | 56 | 13 | description.condition.cell_line (25/56 vs chance 17/56) |
| growth dev regular (label `verdict`) | PASS | 56 | 13 | description.condition.dose_uM (29/56 vs chance 24/56) |
| growth dev challenge (label `rule`) | PASS | 56 | 13 | description.condition.cell_line (25/56 vs chance 17/56) |
| growth dev challenge (label `verdict`) | PASS | 56 | 13 | description.condition.dose_uM (29/56 vs chance 24/56) |
| CP dev (label `verdict`) | PASS | 320 | 6 | item_id (135/320 vs chance 128/320) |
| CP dev (label `fm`) | PASS | 320 | 6 | budget (96/320 vs chance 96/320) |
| CP dev (label `claim_type`) | PASS | 320 | 6 | budget (112/320 vs chance 112/320) |
| CP dev paraphrase (held out by pair, across styles) (label `verdict`) | PASS | 906 | 6 | item_id (374/906 vs chance 363/906) |
| CP dev paraphrase (held out by pair, across styles) (label `fm`) | PASS | 906 | 6 | budget (274/906 vs chance 274/906) |

CP rows are held out by matched pair (`_x`/`_y` stripped from the case id). On the paraphrase file, the pair is also held out across its paraphrase styles. The styles of one pair share `item_id` and labels, so holding out one style at a time lets `item_id` look up its own label (904/906). That would be a grouping artifact, not a leak into new items.

## C. Determinism

### Evaluation determinism: FP8 local, identical command: **FLAG**

Check `determinism` (halo_rigor 0.1.0).

Findings:
- **HIGH** `EVAL_NONDETERMINISTIC_SCORES`: identical reruns give different totals (1, 5; range 4). A single run's score is not reproducible; report the spread or fix the stack before gating on it.
- **HIGH** `EVAL_NONDETERMINISTIC_TRAJECTORIES`: only 12/56 trajectories are identical between fp8_repro and fp8_repro2 (expected all for greedy decoding).

*Pairwise agreement*

| run A | run B | identical trajectories | unit score agreement | total A | total B |
|---|---|---|---|---|---|
| fp8_repro | fp8_repro2 | 12/56 | 52/56 | 1 | 5 |

### Evaluation determinism: FP8 local, three runs: **FLAG**

Check `determinism` (halo_rigor 0.1.0).

Findings:
- **HIGH** `EVAL_NONDETERMINISTIC_SCORES`: identical reruns give different totals (0, 1, 5; range 5). A single run's score is not reproducible; report the spread or fix the stack before gating on it.
- **HIGH** `EVAL_NONDETERMINISTIC_TRAJECTORIES`: only 11/56 trajectories are identical between fp8_run1_growth_base and fp8_repro (expected all for greedy decoding).

*Pairwise agreement*

| run A | run B | identical trajectories | unit score agreement | total A | total B |
|---|---|---|---|---|---|
| fp8_run1_growth_base | fp8_repro | 11/56 | 55/56 | 0 | 1 |
| fp8_run1_growth_base | fp8_repro2 | 13/56 | 51/56 | 0 | 5 |
| fp8_repro | fp8_repro2 | 12/56 | 52/56 | 1 | 5 |

### Evaluation determinism: bf16 Modal growth: **PASS**

Check `determinism` (halo_rigor 0.1.0).

Findings: none.

*Pairwise agreement*

| run A | run B | identical trajectories | unit score agreement | total A | total B |
|---|---|---|---|---|---|
| bf16_run1 | bf16_rep2 | 56/56 | 56/56 | 0 | 0 |

### Evaluation determinism: bf16 Modal CP dev: **PASS**

Check `determinism` (halo_rigor 0.1.0).

Findings: none.

*Pairwise agreement*

| run A | run B | identical trajectories | unit score agreement | total A | total B |
|---|---|---|---|---|---|
| bf16_run1 | bf16_rep2 | 320/320 | 160/160 | 8 | 8 |

## D. Seed noise and decision rules

### Arm comparison: CP dev pairs, J vs C (no budgets: score noise only): **FLAG**

Check `compare` (halo_rigor 0.1.0).

Findings:
- **HIGH** `UNDERPOWERED_DECISION_RULE`: the decision margin (4) is smaller than the seed range observed (J 6). A one-seed decision under this rule can flip with the seed.
- **HIGH** `DECISION_FLIPS_ACROSS_SEEDS`: the rule `J - C >= -4` passes at some seed pairings and fails at others (-6, -2, +0).
- **MEDIUM** `SEED_SPREAD_UNKNOWN`: arm `C` has one seed, so its seed-to-seed spread is unknown (not zero). Comparisons against it understate the noise.
- **MEDIUM** `DECISION_INDETERMINATE`: the threshold -4 lies inside the 95% interval of `J - C` (-8.33 to 2; mean -2.67); this sample cannot tell which side of the rule the arms are on.

*Seeds per arm*

| arm | seeds | totals | mean | range | sd |
|---|---|---|---|---|---|
| J | 3 | 150 / 154 / 156 | 153.33 | 6 | 3.06 |
| C | 1 | 156 | 156.00 | unknown (1 seed) | - |

*J - C per seed pairing (rule: J - C >= -4)*

| A run | B run | difference | meets rule |
|---|---|---|---|
| J_s20261202 | C_s20261202 | -6 | no |
| J_s20261203 | C_s20261202 | -2 | yes |
| J_s20261204 | C_s20261202 | +0 | yes |

*J versus C: paired per-case difference*

| units | mean total difference | case wins / losses | 95% CI (cases) | 95% CI (cases + seeds) | clusters |
|---|---|---|---|---|---|
| 160 | -2.67 | 4 / 8 | -6.67 to 1.33 | -8.33 to 2 | 24 |

### Arm comparison: CP dev paraphrase units, J vs C: **FLAG**

Check `compare` (halo_rigor 0.1.0).

Findings:
- **MEDIUM** `SEED_SPREAD_UNKNOWN`: arm `C` has one seed, so its seed-to-seed spread is unknown (not zero). Comparisons against it understate the noise.

*Seeds per arm*

| arm | seeds | totals | mean | range | sd |
|---|---|---|---|---|---|
| J | 3 | 429 / 431 / 432 | 430.67 | 3 | 1.53 |
| C | 1 | 439 | 439.00 | unknown (1 seed) | - |

*J - C per seed pairing (rule: J - C >= 23)*

| A run | B run | difference | meets rule |
|---|---|---|---|
| J_s20261202 | C_s20261202 | -10 | no |
| J_s20261203 | C_s20261202 | -8 | no |
| J_s20261204 | C_s20261202 | -7 | no |

*J versus C: paired per-case difference*

| units | mean total difference | case wins / losses | 95% CI (cases) | 95% CI (cases + seeds) | clusters |
|---|---|---|---|---|---|
| 453 | -8.33 | 10 / 30 | -15 to -1.67 | -17.33 to -1 | 24 |

### Arm comparison: growth challenge, J vs G (clustered by cell line): **FLAG**

Check `compare` (halo_rigor 0.1.0).

Findings:
- **MEDIUM** `DECISION_INDETERMINATE`: the threshold 3 lies inside the 95% interval of `J - G` (0.33 to 11.67; mean +5.33); this sample cannot tell which side of the rule the arms are on.
- **LOW** `UNDERPOWERED_DECISION_RULE`: the decision margin (3) equals the largest seed range observed (3).

*Seeds per arm*

| arm | seeds | totals | mean | range | sd |
|---|---|---|---|---|---|
| J | 3 | 31 / 33 / 33 | 32.33 | 2 | 1.15 |
| G | 3 | 26 / 26 / 29 | 27.00 | 3 | 1.73 |

*J - G per seed pairing (rule: J - G >= 3)*

| A run | B run | difference | meets rule |
|---|---|---|---|
| J_s20261202 | G_s20261202 | +5 | yes |
| J_s20261203 | G_s20261203 | +7 | yes |
| J_s20261204 | G_s20261204 | +4 | yes |

*J versus G: paired per-case difference*

| units | mean total difference | case wins / losses | 95% CI (cases) | 95% CI (cases + seeds) | clusters |
|---|---|---|---|---|---|
| 56 | +5.33 | 13 / 1 | 0.67 to 10.67 | 0.33 to 11.67 | 8 |

### Arm comparison: growth regular, J vs G (clustered by cell line): **FLAG**

Check `compare` (halo_rigor 0.1.0).

Findings:
- **HIGH** `UNDERPOWERED_DECISION_RULE`: the decision margin (1) is smaller than the seed range observed (J 2, G 3). A one-seed decision under this rule can flip with the seed.

*Seeds per arm*

| arm | seeds | totals | mean | range | sd |
|---|---|---|---|---|---|
| J | 3 | 42 / 40 / 41 | 41.00 | 2 | 1.00 |
| G | 3 | 39 / 36 / 38 | 37.67 | 3 | 1.53 |

*J - G per seed pairing (rule: J - G >= -1)*

| A run | B run | difference | meets rule |
|---|---|---|---|
| J_s20261202 | G_s20261202 | +3 | yes |
| J_s20261203 | G_s20261203 | +4 | yes |
| J_s20261204 | G_s20261204 | +3 | yes |

*J versus G: paired per-case difference*

| units | mean total difference | case wins / losses | 95% CI (cases) | 95% CI (cases + seeds) | clusters |
|---|---|---|---|---|---|
| 56 | +3.33 | 13 / 7 | 0.67 to 6 | 0 to 7.33 | 8 |

## E. Training-budget confounds

### Arm comparison: training budget only: **FLAG**

Check `compare` (halo_rigor 0.1.0).

Findings:
- **HIGH** `TRAINING_BUDGET_CONFOUND`: `J` and `G` were trained with different budgets: optimizer_updates 198 vs 62 (3.19x); train_examples 1572 vs 492 (3.20x); unmasked_tokens 109666 vs 39164 (2.80x); attended_tokens 4738000 vs 540500 (8.77x); total_flos 2.927e+17 vs 2.691e+16 (10.88x). Epochs are equal (2 and 2), so equal epochs do not mean equal training. A difference between them may be a training-amount effect; compare at matched updates or tokens before attributing it to the data.
- **HIGH** `TRAINING_BUDGET_CONFOUND`: `J` and `C` were trained with different budgets: optimizer_updates 198 vs 136 (1.46x); train_examples 1572 vs 1080 (1.46x); unmasked_tokens 109666 vs 70502 (1.56x); attended_tokens 4738000 vs 4197000 (1.13x); total_flos 2.927e+17 vs 2.066e+17 (1.42x). Epochs are equal (2 and 2), so equal epochs do not mean equal training. A difference between them may be a training-amount effect; compare at matched updates or tokens before attributing it to the data.

*Training budget, J versus G (per seed; from Halo logs and trainer state)*

| field | J | G | ratio | same across seeds |
|---|---|---|---|---|
| optimizer_updates | 198 / 198 / 198 | 62 / 62 / 62 | 3.19x | yes |
| epochs | 2 / 2 / 2 | 2 / 2 / 2 | 1.00x | yes |
| train_examples | 1572 / 1572 / 1572 | 492 / 492 / 492 | 3.20x | yes |
| unmasked_tokens | 109666 / 109666 / 109666 | 39164 / 39164 / 39164 | 2.80x | yes |
| attended_tokens | 4738000 / 4738000 / 4738000 | 540500 / 540500 / 540500 | 8.77x | yes |
| total_flos | 2.927e+17 / 2.93e+17 / 2.94e+17 | 2.691e+16 / 2.684e+16 / 2.681e+16 | 10.88x | yes |
| effective_batch | 16 / 16 / 16 | 16 / 16 / 16 | 1.00x | yes |

*Training budget, J versus C (per seed; from Halo logs and trainer state)*

| field | J | C | ratio | same across seeds |
|---|---|---|---|---|
| optimizer_updates | 198 / 198 / 198 | 136 | 1.46x | yes |
| epochs | 2 / 2 / 2 | 2 | 1.00x | yes |
| train_examples | 1572 / 1572 / 1572 | 1080 | 1.46x | yes |
| unmasked_tokens | 109666 / 109666 / 109666 | 70502 | 1.56x | yes |
| attended_tokens | 4738000 / 4738000 / 4738000 | 4197000 | 1.13x | yes |
| total_flos | 2.927e+17 / 2.93e+17 / 2.94e+17 | 2.066e+17 | 1.42x | yes |
| effective_batch | 16 / 16 / 16 | 16 | 1.00x | yes |

Notes:
- Cases were resampled independently. If cases share a template, source or cell line, pass a cluster map so the interval is not too narrow.

## F. Baseline ceiling

### Baseline ceiling: growth challenge (56 cases): **FLAG**

Check `baseline_ceiling` (halo_rigor 0.1.0).

Findings:
- **HIGH** `BASELINE_AT_CEILING`: script `rules` scores 56/56, the ceiling. A non-learned script already solves this set, so a tuned score here cannot show the task needed learning.
- **HIGH** `BASELINE_MATCHES_OR_BEATS_TUNED`: script `rules` (56/56) matches or beats the best tuned seed (`J`, 33/56; seeds 31, 33, 33).
- **HIGH** `BASELINE_MATCHES_OR_BEATS_TUNED`: script `train_router` (39/56) matches or beats the best tuned seed (`J`, 33/56; seeds 31, 33, 33).

*Totals*

| system | kind | seeds | total (per seed) | n | best rate |
|---|---|---|---|---|---|
| G | tuned | 3 | 26 / 26 / 29 | 56 | 51.8% |
| J | tuned | 3 | 31 / 33 / 33 | 56 | 58.9% |
| rules | script | - | 56 | 56 | 100.0% |
| train_router | script | - | 39 | 56 | 69.6% |

Notes:
- Suggested honest wording: On this set a non-learned script (`rules`) scores 56/56 and the best tuned seed 33/56. The tuned model does not beat a script here; report it as matching (or approaching) a scripted pipeline, and make any learned-model claim on a set where the script fails.

### Baseline ceiling: growth regular (56 cases): **FLAG**

Check `baseline_ceiling` (halo_rigor 0.1.0).

Findings:
- **HIGH** `BASELINE_AT_CEILING`: script `rules` scores 56/56, the ceiling. A non-learned script already solves this set, so a tuned score here cannot show the task needed learning.
- **HIGH** `BASELINE_MATCHES_OR_BEATS_TUNED`: script `rules` (56/56) matches or beats the best tuned seed (`J`, 42/56; seeds 42, 40, 41).
- **HIGH** `BASELINE_AT_CEILING`: script `train_router` scores 56/56, the ceiling. A non-learned script already solves this set, so a tuned score here cannot show the task needed learning.
- **HIGH** `BASELINE_MATCHES_OR_BEATS_TUNED`: script `train_router` (56/56) matches or beats the best tuned seed (`J`, 42/56; seeds 42, 40, 41).

*Totals*

| system | kind | seeds | total (per seed) | n | best rate |
|---|---|---|---|---|---|
| G | tuned | 3 | 39 / 36 / 38 | 56 | 69.6% |
| J | tuned | 3 | 42 / 40 / 41 | 56 | 75.0% |
| rules | script | - | 56 | 56 | 100.0% |
| train_router | script | - | 56 | 56 | 100.0% |

Notes:
- Suggested honest wording: On this set a non-learned script (`rules`) scores 56/56 and the best tuned seed 42/56. The tuned model does not beat a script here; report it as matching (or approaching) a scripted pipeline, and make any learned-model claim on a set where the script fails.

### Baseline ceiling: growth paraphrase (56 cases): **FLAG**

Check `baseline_ceiling` (halo_rigor 0.1.0).

Findings:
- **HIGH** `BASELINE_MATCHES_OR_BEATS_TUNED`: script `train_router` (54/56) matches or beats the best tuned seed (`G`, 31/56; seeds 31, 27, 25).
- **HIGH** `BASELINE_MATCHES_OR_BEATS_TUNED`: script `rules` (47/56) matches or beats the best tuned seed (`G`, 31/56; seeds 31, 27, 25).

*Totals*

| system | kind | seeds | total (per seed) | n | best rate |
|---|---|---|---|---|---|
| G | tuned | 3 | 31 / 27 / 25 | 56 | 55.4% |
| J | tuned | 3 | 30 / 28 / 28 | 56 | 53.6% |
| train_router | script | - | 54 | 56 | 96.4% |
| rules | script | - | 47 | 56 | 83.9% |

Notes:
- Suggested honest wording: On this set a non-learned script (`train_router`) scores 54/56 and the best tuned seed 31/56. The tuned model does not beat a script here; report it as matching (or approaching) a scripted pipeline, and make any learned-model claim on a set where the script fails.

### Baseline ceiling: CP dev (160 pairs): **FLAG**

Check `baseline_ceiling` (halo_rigor 0.1.0).

Findings:
- **HIGH** `BASELINE_AT_CEILING`: script `router_exec` scores 160/160, the ceiling. A non-learned script already solves this set, so a tuned score here cannot show the task needed learning.
- **HIGH** `BASELINE_MATCHES_OR_BEATS_TUNED`: script `router_exec` (160/160) matches or beats the best tuned seed (`C`, 156/160; seeds 156).

*Totals*

| system | kind | seeds | total (per seed) | n | best rate |
|---|---|---|---|---|---|
| C | tuned | 1 | 156 | 160 | 97.5% |
| J | tuned | 3 | 150 / 154 / 156 | 160 | 97.5% |
| router_exec | script | - | 160 | 160 | 100.0% |
| rules | script | - | 147 | 160 | 91.9% |

Notes:
- Suggested honest wording: On this set a non-learned script (`router_exec`) scores 160/160 and the best tuned seed 156/160. The tuned model does not beat a script here; report it as matching (or approaching) a scripted pipeline, and make any learned-model claim on a set where the script fails.

### Baseline ceiling: CP dev paraphrase (453 units): **FLAG**

Check `baseline_ceiling` (halo_rigor 0.1.0).

Findings:
- **HIGH** `BASELINE_MATCHES_OR_BEATS_TUNED`: script `router_exec` (444/453) matches or beats the best tuned seed (`C`, 439/453; seeds 439).

*Totals*

| system | kind | seeds | total (per seed) | n | best rate |
|---|---|---|---|---|---|
| C | tuned | 1 | 439 | 453 | 96.9% |
| J | tuned | 3 | 429 / 431 / 432 | 453 | 95.4% |
| router_exec | script | - | 444 | 453 | 98.0% |
| rules | script | - | 417 | 453 | 92.1% |

Notes:
- Suggested honest wording: On this set a non-learned script (`router_exec`) scores 444/453 and the best tuned seed 439/453. The tuned model does not beat a script here; report it as matching (or approaching) a scripted pipeline, and make any learned-model claim on a set where the script fails.

## Halo recipe audits (Stage 1 runs, seed 20261202)

### Halo recipe: arm G, seed 20261202 (halo_config.yaml): **PASS**

Check `recipe` (halo_rigor 0.1.0).

Inputs:
- recipe: `assay_lab/modal/results/runs/G_s20261202_meta/halo_config.yaml`
- run_log: `assay_lab/modal/results/logs/G_s20261202.log`

Findings: none.

*Datasets*

| dataset (recipe) | read from | rows |
|---|---|---|
| overnight_assay/growth_stage0/train/sft.jsonl | (as written) | 492 |

Notes:
- Expected updates use HF Trainer arithmetic: epochs x ceil(ceil(rows / (batch x world)) / grad_accum).

### Halo recipe: arm C, seed 20261202 (halo_config.yaml): **PASS**

Check `recipe` (halo_rigor 0.1.0).

Inputs:
- recipe: `assay_lab/modal/results/runs/C_s20261202_meta/halo_config.yaml`
- run_log: `assay_lab/modal/results/logs/C_s20261202.log`

Findings: none.

*Datasets*

| dataset (recipe) | read from | rows |
|---|---|---|
| assay_lab/cellpainting/sft/executor_variant/sft_singleturn.jsonl | (as written) | 1080 |

Notes:
- Expected updates use HF Trainer arithmetic: epochs x ceil(ceil(rows / (batch x world)) / grad_accum).

### Halo recipe: arm J, seed 20261202 (halo_config.yaml): **PASS**

Check `recipe` (halo_rigor 0.1.0).

Inputs:
- recipe: `assay_lab/modal/results/runs/J_s20261202_meta/halo_config.yaml`
- run_log: `assay_lab/modal/results/logs/J_s20261202.log`

Findings: none.

*Datasets*

| dataset (recipe) | read from | rows |
|---|---|---|
| overnight_assay/growth_stage0/train/sft.jsonl | (as written) | 492 |
| assay_lab/cellpainting/sft/executor_variant/sft_singleturn.jsonl | (as written) | 1080 |

Notes:
- Expected updates use HF Trainer arithmetic: epochs x ceil(ceil(rows / (batch x world)) / grad_accum).

Overlap of J's full training mix (growth + CP rows) against each dev file:

| eval file | status | exact | contained | near | max containment | median containment |
|---|---|---|---|---|---|---|
| challenge.jsonl | PASS | 0 | 0 | 0 | 0.119 | 0.037 |
| regular.jsonl | PASS | 0 | 0 | 0 | 0.364 | 0.186 |
| paraphrase.jsonl | PASS | 0 | 0 | 0 | 0.133 | 0.04 |
| dev_public.jsonl | PASS | 0 | 0 | 0 | 0.167 | 0 |
| dev_para_public.jsonl | PASS | 0 | 0 | 0 | 0.25 | 0 |

### Train/eval overlap: CP oracle export vs CP dev: **PASS**

Check `leakage.overlap` (halo_rigor 0.1.0).

Findings: none.

*Eval items closest to a training prompt (containment = share of the item's distinctive shingles found in one training prompt)*

| eval item | distinctive shingles | containment | jaccard | raw jaccard (with template) | train row |
|---|---|---|---|---|---|
| dev_p008_x | 36 | 0.167 | 0.083 | 0.489 | 704 |
| dev_p008_y | 36 | 0.167 | 0.083 | 0.489 | 704 |
| dev_p019_x | 28 | 0.143 | 0.068 | 0.492 | 628 |
| dev_p019_y | 28 | 0.143 | 0.068 | 0.492 | 628 |
| dev_p027_x | 28 | 0.143 | 0.068 | 0.492 | 628 |
| dev_p027_y | 28 | 0.143 | 0.068 | 0.492 | 628 |
| dev_p035_x | 28 | 0.143 | 0.068 | 0.492 | 628 |
| dev_p035_y | 28 | 0.143 | 0.068 | 0.492 | 628 |

Notes:
- Shingles are word 5-grams. Shingles found in more than 50% of the eval items, or in more than 50% of the unique training prompts, are treated as template text and dropped before comparing, because templated prompts share most of their words. The raw Jaccard column keeps them. With fewer than 20 eval items only the training side defines the template.

### Train/eval overlap: positive control: growth rows + 1 planted CP dev item: **FLAG**

Check `leakage.overlap` (halo_rigor 0.1.0).

Findings:
- **HIGH** `LEAK_EXACT_OVERLAP`: 2 of 320 eval items appear verbatim (after normalisation) in the training prompts.
- **MEDIUM** `LEAK_NEAR_DUPLICATE`: 8 of 320 eval items share at least 80% of their distinctive 5-gram content with one training prompt.

*Eval items closest to a training prompt (containment = share of the item's distinctive shingles found in one training prompt)*

| eval item | distinctive shingles | containment | jaccard | raw jaccard (with template) | train row |
|---|---|---|---|---|---|
| dev_p008_x | 36 | 1 | 1 | 1 | 492 |
| dev_p008_y | 36 | 1 | 1 | 1 | 492 |
| dev_p000_x | 36 | 0.861 | 0.756 | 0.987 | 492 |
| dev_p000_y | 36 | 0.861 | 0.756 | 0.987 | 492 |
| dev_p016_x | 36 | 0.861 | 0.756 | 0.987 | 492 |
| dev_p016_y | 36 | 0.861 | 0.756 | 0.987 | 492 |
| dev_p024_x | 36 | 0.861 | 0.756 | 0.987 | 492 |
| dev_p024_y | 36 | 0.861 | 0.756 | 0.987 | 492 |

Notes:
- Shingles are word 5-grams. Shingles found in more than 50% of the eval items, or in more than 50% of the unique training prompts, are treated as template text and dropped before comparing, because templated prompts share most of their words. The raw Jaccard column keeps them. With fewer than 20 eval items only the training side defines the template.
