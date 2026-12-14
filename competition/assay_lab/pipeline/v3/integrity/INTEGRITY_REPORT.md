# V3 data-integrity checks: raw-row overlap and claim-sentence removal

Written Sat Dec 5 2026, 11:28 PST (times from `date`). Check 1 ran 11:16 → 11:28 PST, Check 2 11:23 → 11:27 PST. Numbers are in `check1_rows.json`, `check1_rows_items.jsonl` (one line per held-out item) and `check2_claims.json`; the scripts are `check1_rows.py` and `check2_claims.py`, all in `assay_lab/v3/integrity/`.

## Verdict

- **The V3 open held-out sets are clean on raw data.** Kill, v2, growth and CP each share 0 raw rows with V3 training (0 of 100 / 525 / 600 / 300 source cases). That holds under every row key and an identifier-free measurement probe. The growth dev sets (regular, challenge, paraphrase) share 0 table rows.
- **Two legacy dev families are contaminated.**
  - Neither is in the V3 ship rule (PREREG_V3 §5). Neither is evaluated by any V3 spec: `train/spec_v3_s20261202.json`, `spec_v3_v2rerun_{V3,refs}.json` and `spec_v3_evalcmd_dev.json` point only at `eval/open/*` or `submission/eval_data_dev`.
  - Neither ships in the judges' dev bundle: `submission/eval_data_dev/` holds only `growth/` and `cellpainting/`.
  - **Kill dev (`v2/kill` M1–M4 test):** 67 of 100 items share raw rows with V3 kill training. That is 12,655 of 57,630 rows; per item, the median share is 0.50 of the table and the maximum 1.0.
  - **v2 dev:** every multi-center item shares its whole table with V3 v2 training. That is 24 of 40 `v2_test` and 28 of 41 `v2_ext` items, each 572/572 rows. The Cell Painting items in both sets are clean.
- **Root cause.** The V3 unit ledger labels BRCA lines from `overnight_assay/protocol.json`'s BRCA line split (per `build_ledger.py`; that file was not opened here), and labels multi-center Centers 2–5 `train` (D5). It has no entry for the units the v2-era dev sets were built on:
  - 16 V3 `train` lines are v2-kill **test** lines;
  - Centers 2–5 were the v2 pilot's **test** source.
- **Check 2: yes, at the item-text level, but only just.**
  - Dropping the 373 training items whose claim is one of the 4 regular-layout sentences cuts the growth-dev-regular flags from 30/56 to 1/56.
  - Also dropping 9 near-verbatim variants cuts them to 0/56, with a max of 0.9495.
  - The 0.95 line is cleared by a margin of 0.0005. The JSON case block alone stays above 0.95 for 43 of 56 items. The cause is the shared format, not shared data.
  - The clear is specific to these 56 items. Unseen items in the same layout could still cross 0.95: after (ii), 9 of these 56 are above 0.93.

## Check 1: raw-data-row overlap

### Method

**Row identity.** It comes from each table's own schema (column `dim` + `scale`), never from column names or positions.
- **Growth-type rows** are keyed by:
  - the alias-canonical line, or the site, or plate + well;
  - the agent;
  - the dose in µM (value ÷ scale, 3 s.f.).
- **Measures** (GR, count, ctrl, t0) are kept at 4 s.f.
- **Replicate indices are ignored,** because the builders renumber them after thinning.
- **Wide rows** are exploded per replicate.
- **CP rows** are keyed by plate, imaging run and well. Treatment names are dropped, since they are per-source pseudonyms.

**When a row counts as shared.** A held-out row is shared if any of its atoms equals a training atom on one of three keys:
- ids + every measure present (the strict key);
- ids + GR;
- ids + count.

These keys make `brca_gr`-only and `brca_counts`-only tables comparable with `brca_long`. Multi-center rows also get a site-free MCF10A count key, because growth-family tables carry the same rows as `MCF10A-GM (<centre>)` with no site column.

**Sets compared.**
- **Training:** each family's `train.jsonl`, whose episode ids equal the SFT meta ids (5,800).
- **Open sets:** deduplicated to source cases, by `pair_key`, or by `hidden.item_id` for CP. The renders' tables are identical (0 differ).
- **Dev:** `test_public.jsonl` ids only, with their `tables/<id>.json`.

**Distributions.**
- **"Union"** is the share of a held-out item's rows found anywhere in that family's training set.
- **"Best partner"** is the largest share held by a single training item, which is comparable to Halo's 26–27/28.

### Validation

- **Halo's two pairs reproduce, and are larger on the full tables.** Halo saw 27/28 and 26/28 inside its 2,000-char cut.
  - `kill_test_M3:k3te_024` vs `v3train:kill:6f58555f…` shares 72 of 504 rows.
  - `kill_test_M4:k4te_011` vs `v3train:kill:5e900324…` shares 36 of 490 rows.
  - k4te_011's best partner over the full table is a different train item, which shares 72 rows.
- **rid cross-check.** Kill dev and V3 kill both draw from `assay_lab/v2/data/canon_brca.json`.
  - Value-shared rows: 12,655, and every one has its rid in V3 kill train.
  - Non-shared rows: 12,047, and none does.
  - There are 0 disagreements.
- **Column shuffle:** 100 of 100 tables give identical keys after a random column permutation.
- **The comparator can fire:** keys recur within training (kill 93,969, v2 61,107, growth 1,328, CP 852 keys in 2 or more items).
- **Identifier-free probe** on the (count, ctrl, t0) triple alone, against kill + v2 train:
  - open kill and open v2 show 0 (18,044 and 41,869 rows tested);
  - kill dev shows 67 items;
  - `v2_test` 24 and `v2_ext` 28, the same items as the keyed comparison.

### Counts

Union-fraction bins are 0 / (0, .1] / (.1, .25] / (.25, .5] / (.5, .75] / (.75, 1) / 1.0. The median and max are among items with at least one shared row.

| Pair | n | ≥1 shared row | rows shared / total | union-fraction bins | union median / max | best-partner median / max |
|---|---|---|---|---|---|---|
| (a) kill train vs **V3 open kill** | 100 | **0** | 0 / 19,469 | 100/0/0/0/0/0/0 | n/a | n/a |
| (a) kill train vs **kill dev M1–M4** | 100 | **67** | 12,655 / 57,630 | 33/0/6/28/24/7/2 | 0.495 / 1.0 | 0.140 / 0.321 |
| (a), M1 | 25 | 25 | 4,089 / 8,682 | 0/0/4/12/8/1/0 | 0.473 / 0.809 | 0.140 / 0.319 |
| (a), M2 | 25 | 12 | 2,787 / 21,750 | 13/0/0/4/5/2/1 | 0.561 / 1.0 | 0.161 / 0.282 |
| (a), M3 | 25 | 9 | 1,638 / 16,841 | 16/0/2/3/3/0/1 | 0.471 / 1.0 | 0.143 / 0.222 |
| (a), M4 | 25 | 21 | 4,141 / 10,357 | 4/0/0/9/8/4/0 | 0.553 / 0.942 | 0.130 / 0.321 |
| (b) v2 train vs **V3 open v2** | 525 | **0** | 0 / 42,775 | 525/0/…/0 | n/a | n/a |
| (b) v2 train vs **v2_test** | 40 | **24** | 13,728 / 30,752 | 16/0/0/0/0/0/24 | 1.0 / 1.0 | 0.357 / 0.357 |
| (b) v2 train vs **v2_ext** | 41 | **28** | 16,016 / 30,800 | 13/0/0/0/0/0/28 | 1.0 / 1.0 | 0.357 / 0.357 |
| (c) growth train vs V3 open growth | 600 | 0 | 0 / 2,160 | all 0 | n/a | n/a |
| (c) CP train vs V3 open CP | 300 | 0 | 0 / 11,566 (acquisition × compound) | all 0 | n/a | n/a |
| (extra) growth train vs growth dev regular / challenge / paraphrase (public table rows) | 56 / 56 / 56 | 0 / 0 / 0 | 0 / 112 each | all 0 | n/a | n/a |

**CP plate level.** Training uses 12 plates. Open uses BR00116993 and BR00116994. They share 0 plates.

**Pooled training (kill + v2 + growth).** The model trained on all families together, so the pooled view matters too.
- **Kill dev:** the same 67 items flag, with 15,390 rows shared. Their partners are v2 989, kill 784 and growth 456 train items.
- **v2 dev:** the same 24 + 28 items flag. Their partners are v2 and growth (257 growth multi-center episodes).
- **Open kill / open v2:** 0.

### Worst 5 (by union fraction)

| Held-out item | rows | shared | union | best train partner (shared) |
|---|---|---|---|---|
| `kill_test_M2:k2te_007` | 373 | 373 | 1.000 | `v3train:kill:18ff819b690e17a2f44a2788` (72) |
| `kill_test_M3:k3te_021` | 324 | 324 | 1.000 | `v3train:kill:3a2b4eed31241b1ade051193` (72) |
| `kill_test_M4:k4te_024` | 308 | 290 | 0.942 | `v3train:kill:c9bc18506f38284aa5e4c618` (44) |
| `kill_test_M2:k2te_022` | 396 | 369 | 0.932 | `v3train:kill:b48e5a136127c0dcef339ffc` (72) |
| `kill_test_M2:k2te_004` | 480 | 444 | 0.925 | `v3train:kill:1af8b1a99a6ea28999d62c33` (63) |
| `v2_test:v2te_000` … `v2te_004` | 572 | 572 | 1.000 | `v3train:v2:fee96cbc35aa8e9cc2c89d64` (204); 320 partners |
| `v2_ext:v2hx_000` … `v2hx_004` | 572 | 572 | 1.000 | same partner (204); 320 partners |

- Every v2-dev multi-center item is the full 572-row Centers 2–5 table, so all 24 + 28 tie at 1.0. The 5 listed are the first 5 by id.
- The worst 5 of each kill mechanic are in `check1_rows.json`.

### Root cause

**Kill dev.**
- **How V3 kill picks lines.** `v3/kill/code/kgen.py` `Brca(split)` keeps every BRCA record whose line has V3 ledger label == split. Its `table()` then pads the focus pair with 1–2 random other lines and agents, so whole (line, agent) blocks travel into training tables. The best partner often shares exactly one 72-row block; other best-partner overlaps are 36–135 rows.
- **Where the ledger labels come from.** `ledger/build_ledger.py` takes them from `overnight_assay/protocol.json`, the growth stage-0 split.
- **How v2-kill split its lines.** It used its own rule (`v2/kill/PREREG_KILL.md` §2): a line is test if `int(sha256("v2kill-2026-12-04|line|<name>")) % 2 == 1`. That rule, recomputed here, classes every BRCA line in the 100 kill-dev tables as test.
- **The overlap.** 16 of those test lines are V3 `train`: HCC1937, SUM149, UACC812, PDX1258, SUM229PE, SUM190PT, MCF7, T47D, BT20, HCC1806, MDAMB415, HCC1143, MDAMB157, HCC1500, HCC1569, SUM52PE.
  - Every shared row comes from one of these 16 lines, across 302 (line, agent) blocks.
  - **Source table:** both sides read `assay_lab/v2/data/canon_brca.json` (V3 via `kgen.BRCA_FILE`), which is why the rids match one to one.
  - The pooled overlap with v2 and growth training comes from the same 16 lines. V3 v2 reads its own `v3/v2/data/canon_brca.json`. V3 growth reads `overnight_assay/grvalues.csv` and `source_rl/grvalues_merged.csv` directly (per `growth/gen.py`; neither file opened here).
- **The 33 clean items.** 31 are the CP-table items, on Stain2 dev plates labelled `dev_existing`. The other 2 are BRCA items.
- **Side note.** The kill-dev tables also hold rows from 4 V3 `ho_open` lines and 3 `ho_sealed` lines (AU565, HCC1395, UACC893, ZR751; BT549, EFM19, HCC1419).
  - This has no training effect.
  - It does mean kill dev is not independent of the V3 held-out sets.

**v2 dev.**
- **The v2 pilot's design.** Train on BRCA, test on multi-center + Cell Painting (`v2/code/gen.py` docstring). `v2/sft/make_heldout_ext.py` reuses "the same two test sources".
- **What V3 did with Centers 2–5.** V3 made them a training lab, by D5 in `DESIGN_V3.md` and `CONTRACT.md`. `build_ledger.py` hard-codes `mc_center2..5: train`.
- **Who consumed them.** `v3/v2/gen.py` `load_sources("train")` loads them for 320 v2 episodes, and the growth builder for 264.
- **The overlap.** All 572 Centers 2–5 records, the whole multi-center table in every v2-dev multi-center item, are in V3 training.
- **Source tables.**
  - Dev reads `assay_lab/v2/data/canon_mc.json`, through the v2 pilot `gen.py` `load("mc")`.
  - V3 v2 training reads `v3/v2/data/canon_mc.json`, rebuilt by `v3/v2/code/sources.py`.
  - V3 growth's multi-center episodes use the same Centers 2–5 records.
  - `DESIGN_V3.md` and `sources.py` describe both canons as coming from the same study, `grvalues_merged.csv` (Niepel 2019, MCF10A).
- **The CP half is clean,** because CP dev plates are `dev_existing`.

**Why G1c did not catch either.**
- **Prompt level only.** G1c compares dev files at prompt level, on the public case JSON. v2 and kill tables live in the hidden table, and the model sees only action results.
- **Content gate scope.** The content-aware gate, which does read data lines, runs only on the V3 held-out files, and those are clean.
- **Kill dev is report-only.** It is in `REPORT_ONLY` in `run_gates.py`, and its 1/1/7 prompt-level flags did not block.

### Proposed split fix (not applied)

**The split fix.** Add the v2-era held-out units to the ledger under a held-out label: the 16 v2-kill test lines that V3 now labels `train`, and multi-center Centers 2–5 as "v2 pilot test". Then rebuild V3 training from the units still labelled `train`.
- **Needs a new ledger version.** `ledger/additions/` may add but never relabel.
- **Training touched:** 2,544 of 5,800 episodes (kill 444, v2 963, growth 1,137), which is 4,170 of 11,991 SFT rows (34.8%).
- **Held-out touched:** 0. All 181 kill-dev and v2-dev items become clean.
- **Costs:**
  - it reverses D5, so growth and v2 lose their only second lab (Centers 2–5: 584 episodes);
  - it needs a rebuild and a retrain.

**Narrower variants.** These cannot be expressed in the ledger, which labels lines and labs, not rows. They need a row or block exclusion list read by the builders.

| Variant | Training touched | Held-out touched | Notes |
|---|---|---|---|
| Row-level exclusion (drop train episodes holding any dev raw row) | 1,748 episodes (kill 351, v2 799, growth 598); 2,609 SFT rows (21.8%) | 0 | Smallest retrain. |
| Block-level exclusion, by (line \| site, agent) | 1,758 episodes (kill 351, v2 802, growth 605); 2,629 SFT rows (21.9%) | 0 | For v2 dev this equals dropping Centers 2–5 (584 episodes, 961 SFT rows), because each dev table holds the whole multi-center set. |

**No-retrain alternative.** Retire the overlapping dev items as V3 evidence.
- **Training touched:** 0.
- **Held-out touched:** 119 items. That is kill dev 67 (M1 25, M2 12, M3 9, M4 21), `v2_test` 24 and `v2_ext` 28.
- **What survives.** Keep the 62 clean items if these sets are reported at all: kill 33 (31 CP + 2 BRCA) and v2 CP 29.
- **Effect on V3's claims.** None. They rest on the open sets and the growth and CP dev sets, which are clean.

Per dev family:
- **Kill dev only:** B1 drops 1,171 episodes (1,665 SFT rows); B3 drops 1,960 (3,209).
- **v2 dev only:** B1 drops 577 (944); B2 and B3 drop 584 (961).

**Process fix, for any future build.**
- **Record the v2-era held-out units in the ledger:** the v2-kill test lines, plus Centers 2–5 as "v2 pilot test". Additions cannot relabel, so this needs a new ledger version.
- **Add this row comparator to G1c for the dev files, fail-closed,** so table overlap is gated, not just prompt text.

## Check 2: does removing the verbatim claim sentences clear the growth-dev-regular flags?

### Method and inputs

**Inputs.** The A_item union and the Halo tool's own saved embeddings (`runs/A_item/union_s1…embeddings.npy`). Cosine is strictly > 0.95. The 4 sentences map to intents through `claim_spec.claim_type`:

| Sentence | Intent |
|---|---|
| "The endpoint count is below the starting count." | loss |
| "…at most half the matched control endpoint." | half |
| "…below the starting count and at most half…" | both |
| "…below the starting count or at most half…, or both." | either |

The 56 dev-regular items split 17 / 16 / 7 / 16 across loss / half / both / either.

**Baseline.** It reproduces exactly: 30/56 regular and 36/1,575 dev.

**How (ii) was embedded.** It needed claim-only embeddings, which were not saved.
- The 3,632 unique training claims plus the 4 sentences were embedded on CPU with the local model in the G1e venv.
- The pooling is the same as `embed_texts`. It was re-implemented, because the `deduplication.py` import chain opens a path containing "final".
- **Self-check:** re-embedding 40 items reproduces the tool's saved vectors to within 2.4e-7.

### Counts

| Removal | Train items dropped (loss / half / both / either) | SFT rows dropped (loss / half / both / either) | Dev regular flagged > 0.95 | max | All dev flagged |
|---|---|---|---|---|---|
| none | 0 | 0 | **30 / 56** (loss 10, half 7, both 4, either 9) | 0.9734 | 36 |
| (i) the 4 verbatim sentences | 373 (89 / 103 / 94 / 87) | 906 (178 / 206 / 271 / 251) | **1 / 56** (either) | 0.9534 | 7 |
| (ii) plus near-verbatim > 0.95 | 382 (89 / 103 / 97 / 93) | 931 (178 / 206 / 280 / 267) | **0 / 56** | 0.9495 | 6 |

- **What (ii) adds.** It adds 2 variant sentences (9 items):
  - "Not only is the endpoint count below the starting count, it is also at most half the matched control endpoint." (both; 3 items; 0.953)
  - "The endpoint count meets either criterion or both: …" (either; 6 items; 0.952)
- **The (i) survivor.** `growth_dev_regular:107fd6a22fb46f1ff172` is flagged at 0.9534 by an item carrying the second variant.
- **The 6 remaining dev flags are not growth.** They are `v2_test` 2, `cp_dev_para` 1 and kill dev 3.

### Margin and what drives the similarity

Dev-regular items above each cosine threshold:

| Threshold | none | (i) | (ii) |
|---|---|---|---|
| > 0.95 | 30 | 1 | 0 |
| > 0.945 | 39 | 4 | 2 |
| > 0.94 | 45 | 6 | 3 |
| > 0.93 | 51 | 14 | 9 |
| > 0.90 | 56 | 48 | 48 |

**Attribution.** Each dev item was re-scored against growth training on each part of its text separately, after (ii):
- **Case block only** (compact condition JSON + table): 43/56 still exceed 0.95 (median best 0.960, max 0.984). Without removal it is 45/56.
- **Claim sentence only:** 0/56 (max 0.942).
- **Claim's share of the text:** about 9% of an item's MiniLM tokens (median 14 of 167).

**Reading.**
- **The two parts together.** The flags come from the conjunction of an identical claim sentence and a case block that is close in format: the same `{"cell_line","compound","dose_uM"}` JSON and the same table header layout.
- **No shared data.** No flagged partner shares line + compound (G1e), and Check 1 finds 0 shared raw rows between growth dev and growth train.
- **The claim decides.** Once the identical sentence is gone, the claim difference is just enough to pull the full item under 0.95.
- **Claim wording is a weak separator.** MiniLM puts different-intent claims at 0.93–0.94 to the canonical sentences, with "and" vs "or" barely moving the score.
- **What would still flag.**
  - A judge that embeds the case or table text alone would flag about 43/56 whatever we remove.
  - At 0.94 instead of 0.95, 3 still flag after (ii).

## Files and access

- **`assay_lab/v3/integrity/`:**
  - `check1_rows.py`, `check1_rows.json`, `check1_rows_items.jsonl`;
  - `check2_claims.py`, `check2_claims.json`;
  - `emb/` (claim, case-block and self-check embeddings, with their texts);
  - `_guard.py`, an audit hook for the two scripts only. It refuses reads of `final`, `/sealed/`, `train/logs`, results and model-output dirs and off-limits areas, and any write outside `integrity/`. 0 refusals in every script run.
  - `check*_stdout.txt`.
- **Unguarded orientation reads** (shell / inline Python, read-only):
  - the builders (`v3/kill/code/kgen.py`, `v3/v2/gen.py`, `v3/v2/code/{gen,sources}.py`, `v2/code/gen.py`, `v2/sft/make_heldout_ext.py`);
  - the ledger and `build_ledger.py`;
  - `gate/GATES.json` (G1c entries) and `gate/G1E_HALO.{md,json}`, the G1e tools, inputs and embeddings;
  - `DESIGN_V3.md`, `PREREG_V3.md` and `v2/kill/PREREG_KILL.md`;
  - `v2/kill/items/gen_report.json`;
  - four V3 run specs.
  - The PREREG §5 excerpt includes JM's dev reference numbers, which are ship-rule thresholds in a prereg document. No result file and no V3 or open-set score was read.
- **One write outside `integrity/`:** a schema-printing helper in the session scratchpad (`/tmp/replay/scratch/schemas.py`), written before `integrity/` existed. It imported the three `grammar.py` modules (`v3/kill/code`, `v3/v2/code`, `v2/code`) read-only, with bytecode off, to print schema dims and scales.
- **Not opened:**
  - any path containing `final` or `/sealed/`;
  - `v3/train/logs/`, `v3/results/`, `eval/open/oracle_replay/`;
  - the v2 `out/`, `audit/` and `logs/` dirs and `*_RESULTS.md`;
  - `overnight_assay/`, `day1_tests/`.
- **No model outputs, scores, paid calls or GPU.** Check 2 embedded on CPU only. Python ran with `-I -B`: stdlib for Check 1, the G1e venv for Check 2. HF caches and TMPDIR pointed at `integrity/`.
- **Held-out inputs were used for their tables and `units` only:**
  - kill-dev and v2-dev tables are `tables/<case_id>.json` for `test_public` ids, with no `test_hidden` files;
  - V3 open records are the eval files themselves;
  - no verdicts were used, and no model output was read.
