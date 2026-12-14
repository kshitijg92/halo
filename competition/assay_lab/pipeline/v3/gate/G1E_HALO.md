# G1e with Halo's own near-duplicate tool

Written Fri Dec 4 2026, 20:12 PST. Tool runs 19:55:10 → 20:04:07 PST; analysis re-run 20:10. Numbers are in `G1E_HALO.json`. Inputs, logs and scripts are in `gate/work/g1e_halo/`.

## Verdict

- **Exact duplicates: none at item level in any pair. 0 dev items are exact duplicates in either field.**
  - The only exact duplicates are 42 V3 open CP items (train wording) whose turn-1 prompt is character-identical to a V3 CP training row.
  - The CP first prompt carries only the claim plus fixed text, and those 42 claims are verbatim training claims.
- **Item text, V3 train vs the dev sets (A): 36 of 1,575 dev items above 0.95 (max 0.973).**
  - 30 are growth dev regular (30 of 56). All 56 regular claims appear verbatim in V3 train, and 21 of the 30 flagged items have a flagged partner with the same claim sentence.
  - No partner above 0.95 shares the same cell line + compound.
  - Of the rest, 2 are v2_test, 1 is CP dev_para, and 3 are kill dev.
  - 2 of the 3 kill-dev items share 26–27 of 28 raw table rows with a V3 kill train item. Kill dev is report-only, and G1c's content gate already counts 7 overlapping items in M4.
- **Item text, JM train vs the dev sets (C): 53 of 1,575 (max 0.996).**
  - All 53 are growth dev regular (53 of 56), and all 56 regular claims appear verbatim in JM train.
  - JM flags more of the scored set than V3 does.
- **Item text, V3 train vs the V3 open held-out (B): 510 of 3,050 (max 0.999).**
  - 417 are CP. They are the same claim templates as training with a different threshold, plus a one-plate acquisition block that differs only in barcode, acquisition ID and well count. No partner above 0.95 shares a plate barcode.
  - 91 are growth, 2 are kill.
  - Our own held-out set looks like near-copies of training to this tool.
- **Full rendered prompt: everything flags.** A 1,575/1,575, B 3,050/3,050, C 1,394/1,575 (C's misses are the v2/kill dev items, which JM never trained on).
  - MiniLM reads the first 512 tokens. The claim starts at token 154–320, and the rest of the window is fixed preamble, rules and menu.
  - Run on the training file alone, the tool drops 11,980 of 11,991 V3 rows and 2,662 of 2,664 JM rows.
  - Prompt-level dedup cannot tell our items apart. Which text field the judges dedup on is a question for the organizers, not a data problem.
- **Halo's default threshold is 0.95.** "Default" and "0.95" are one run. A 0.90 count is shown as an extra, from the same embeddings.

## Tool and defaults (run unchanged)

`submission/halo/scripts/before_training/deduplicate_dataset.py` (sha256 3d3aab5c…) with `halo/data/deduplication.py` (bf4a81f5…).

| Setting | Default |
|---|---|
| Model | `sentence-transformers/all-MiniLM-L6-v2` |
| `--similarity_threshold` | 0.95 (cosine strictly greater) |
| `--dedup_batch_size` (block) | 100,000 |
| `--dedup_steps` | 3 reshuffled passes (seed 42) |
| `--model_max_length` | 512 |
| `--batch_size` | 32 |
| `--device` | auto |
| `--text_field` | required |

- Embeddings are mean-pooled and L2-normalised.
- Search is faiss `IndexFlatIP.range_search`, applied greedily within a block: each kept row drops every neighbour above the threshold.
- Our largest union is 15,041 rows, so every run was one block. No log has the "compared only within blocks" warning.

Model: local copy at Hub commit 1110a243fdf4706b3f48f1d95db1a4f5529b4d41; `model.safetensors` sha256 53aa5117…; safetensors and tokenizer files only.

Environment:
- A uv venv. `uv sync` refused, because the lock needs uv ≥ 0.10.5 and the local uv is 0.10.4.
- So `uv.lock`'s main dependencies were installed as exact pins with `uv pip install` (torch 2.11.0+cu130, transformers 5.24.1, datasets 5.0.1, faiss-cpu 1.14.2), using the lock's NCCL/cuBLAS overrides and the shared `~/.cache/uv`.
- Skipped: `causal-conv1d` (sdist only, needs nvcc), `gram-newton-schulz` and `tracelens` (git). The dedup path imports none of them.
- `submission/halo` is on `sys.path` through a `.pth` file, so nothing was built inside `submission/`.
- `python -I -B`, Hub offline, all caches in the work dir.
- GPU: RTX 4080 SUPER under `flock gpu.lock`, run as systemd unit `g1e-halo-dedup` (MemoryMax 12G, TZ pinned).

Commands. W is `assay_lab/v3/gate/work/g1e_halo`. All 26 tool runs are in `W/runs/COMMANDS.txt`.

```
# (1) planned G1e method: train rows first, one pass, one block, 0.95; saves the embeddings the analysis uses
W/venv/bin/python -I -B submission/halo/scripts/before_training/deduplicate_dataset.py \
  --output_path W/runs/A_item/union_s1.dedup.jsonl --dataset W/data/A_item_union.jsonl --text_field item_text \
  --keep_fields id split --model_id W/model/all-MiniLM-L6-v2 --similarity_threshold 0.95 --dedup_steps 1 \
  --dedup_batch_size 1000000 --model_max_length 512 --save_embeddings
# (2) judge-like: Halo defaults throughout (only the model path is local, since the Hub is offline)
W/venv/bin/python -I -B submission/halo/scripts/before_training/deduplicate_dataset.py \
  --output_path W/runs/A_item/union_default.dedup.jsonl --dataset W/data/A_item_union.jsonl --text_field item_text \
  --keep_fields id split --model_id W/model/all-MiniLM-L6-v2 --save_embeddings
# (3) each split alone (eval at s1; train at s1 and at defaults), reusing slices of (1)'s / (2)'s embeddings via --load_embeddings
```

The same commands run for `B_item`, `C_item`, `A_prompt`, `B_prompt` and `C_prompt`, with `--text_field prompt` for the prompt files.

## How counts were made

- **Headline (exact).**
  - From the tool's own saved embeddings, every train × eval cosine.
  - An eval item is flagged when any train row exceeds 0.95.
  - The default-run embeddings give the same counts (max abs difference 0.0).
- **The planned subtraction undercounts.** Eval rows dropped in the union, minus those dropped when eval runs alone, gives A 6, B 152 and C 13, against exact counts of 36, 510 and 53. Two reasons:
  - A train partner is often itself dropped by an earlier train row (chain effect: 26% of V3 train items drop within train).
  - Many eval rows already drop within the eval set.
  - The counts are kept in the JSON, but don't use them as the number.
- **Consistency.** In all 12 union runs, every dropped row has a surviving neighbour above 0.95, and no two survivors exceed 0.95.
- **Exact duplicates** are string identity of the whole text field, eval vs any train row.
- **Unit checks** run over every train partner above 0.95, not only the closest. They look for:
  - a shared CP plate barcode;
  - the same growth cell line + compound;
  - identical case content;
  - raw data rows shared in any column order.

Text fields:
1. **`item_text`** follows `run_gates.item_text`:
   - growth = claim + compact(condition) + compact(table);
   - CP = claim + the `inspect:acquisitions` observation;
   - v2/kill = claim + first 200 table rows;
   - all cut at 2,000 chars.
   - The case content matches run_gates' replay extras with 0 mismatches.
   - Train side: one row per unique episode or case, using the claim as trained. That means after W2's re-wording (5,368 of 5,800 claims, 93%, changed). The older `work/g1e/*_union_item_text.jsonl` files predate that re-wording.
2. **`prompt`.**
   - Train side: every SFT row, with all messages except the final target, joined by blank lines.
   - Eval side: the turn-1 prompt each family's eval loop renders: growth SYSTEM + compact({case, observations, inspections_remaining}); CP `menu.first_prompt`; v2/kill `public.prompt`.
   - The renderer reproduces V3's turn-1 SFT rows exactly (growth 2,400/2,400, CP 1,098/1,098, v2 1,600/1,600, kill 600/600; 102 CP turn-1 rows had been dropped by W8 as exact duplicates). JM's 1,080 CP rows all start with `menu.first_prompt`.

Sets:
- **V3 train:** 5,800 episodes behind `train/v3_sft.jsonl` (11,991 rows).
- **JM train:** `eval/jm/jm_growth.jsonl` (1,584 rows = 209 cases) + `cellpainting/sft/executor_variant/sft_singleturn.jsonl` (1,080 rows = 384 cases), from spec `modal/specs/jm_s20261202.json`.
- **Dev:** the 11 G1c `dev:*` files.
  - Growth dev regular/challenge were read from `submission/eval_data_dev/growth/dev/`. These are the allowlisted, freeze-hash-checked copies of the `overnight_assay` files G1c used; `overnight_assay/` was not opened.
- **Open:** `v3/eval/open/*.jsonl`, 3,050 records = 1,525 episodes × (train wording, eval wording).

## Results at 0.95 (default)

| Pair, field | n_train | n_eval | eval items > 0.95 | (extra) > 0.90 | max cos | exact dup | train×eval pairs > 0.95 | default run, union: eval / train dropped | train alone, dropped (s1 / default) |
|---|---|---|---|---|---|---|---|---|---|
| A, item | 5,800 | 1,575 | **36** | 626 | 0.9734 | 0 | 53 | 927 / 1,534 | 1,525 / 1,532 |
| B, item | 5,800 | 3,050 | **510** | 1,662 | 0.9990 | 0 | 2,112 | 1,170 / 1,600 | (same train set as A) |
| C, item | 593 | 1,575 | **53** | 361 | 0.9959 | 0 | 533 | 952 / 399 | 398 / 398 |
| A, prompt | 11,991 | 1,575 | **1,575** | 1,575 | 0.9976 | 0 | 5,947,844 | 1,573 / 11,979 | 11,980 / 11,978 |
| B, prompt | 11,991 | 3,050 | **3,050** | 3,050 | 1.0000 | **42** (CP open, train wording) | 10,516,896 | 3,047 / 11,978 | (same train set as A) |
| C, prompt | 2,664 | 1,575 | **1,394** | 1,394 | 0.9980 | 0 | 1,590,168 | 1,571 / 2,663 | 2,662 / 2,662 |

### Item text: flagged eval items by file (V3 = A, JM = C), with max cosine

| Dev file | n | claim verbatim in V3 / JM train | V3 > 0.95 | V3 max | JM > 0.95 | JM max |
|---|---|---|---|---|---|---|
| cp_dev_public | 320 | 0 / 0 | 0 | 0.938 | 0 | 0.940 |
| cp_dev_para_public | 906 | 0 / 0 | 1 | 0.951 | 0 | 0.945 |
| growth_paraphrase_dev | 56 | 0 / 0 | 0 | 0.942 | 0 | 0.945 |
| growth_dev_regular | 56 | **56 / 56** | **30** | 0.973 | **53** | 0.996 |
| growth_dev_challenge | 56 | 0 / 0 | 0 | 0.946 | 0 | 0.932 |
| v2_test | 40 | 0 / 0 | 2 | 0.955 | 0 | 0.611 |
| v2_ext | 41 | 0 / 0 | 0 | 0.940 | 0 | 0.615 |
| kill_test_M1–M4 (report only) | 100 | 0 / 0 | 3 (M3 1, M4 2) | 0.960 | 0 | 0.613 |

| Open file (B) | n | claim verbatim in V3 train | > 0.95 | max |
|---|---|---|---|---|
| growth, train wording | 600 | 599 | 90 | 0.989 |
| growth, eval wording | 600 | 0 | 1 | 0.955 |
| CP, train wording | 300 | 42 | **275** | 0.999 |
| CP, eval wording | 300 | 0 | **142** | 0.975 |
| v2, train / eval wording | 525 / 525 | 0 / 0 | 0 / 0 | 0.948 / 0.945 |
| kill, train / eval wording | 100 / 100 | 0 / 0 | 1 / 1 | 0.958 / 0.958 |

### What flagged items share with any train partner above 0.95 (item text)

| Pair | Flagged (cross pairs) | Same claim sentence | Shared CP barcode | Same growth line + compound | Identical case content | Shared raw data rows |
|---|---|---|---|---|---|---|
| A | growth 30 (42), v2 2 (6), cp 1 (1), kill 3 (4) | growth 21 | 0 | 0 | 0 | **kill 2** |
| B | cp 417 (1,940), growth 91 (170), kill 2 (2) | cp 21, growth 59 | 0 | 0 | 0 | 0 |
| C | growth 53 (533) | growth 51 | 0 | 0 | 0 | 0 |

- The 2 kill rows-sharing items in A:
  - `kill_test_M3:k3te_024` shares 27 of 28 table rows with `v3train:kill:6f58555fb5bb15800749b40a`: the same PDX1258 × Taselisib/GDC0032 measurements, columns permuted.
  - `kill_test_M4:k4te_011` shares 26 of 28 with `v3train:kill:5e900324b97f3fdb938d259e` (HCC1500 × Ipatasertib/GDC0068).
  - In both pairs the claims are about other conditions; the shared rows are context rows of the same BRCA table.
  - This is only among flagged items, inside the 2,000-char item text. G1c's content gate counts more kill-dev overlap (M2 1, M3 1, M4 7).
- Closest-partner detail for growth flags: in A, 17 of 30 share one of cell line or compound; in B, 52 of 91; in C, 28 of 53. None shares both.

### Three example pairs per pair and field (ids, then the first 150 chars of each text)

A, item:
1. 0.9734 eval `growth_dev_regular:90406bbc0f12168a5f0c` vs train `v3train:growth:d286634d6935d4d88ab966d8`
   - eval: "The endpoint count is below the starting count or at most half the matched control endpoint, or both.\n{\"cell_line\":\"MDAMB436\",\"compound\":\"BSJ-03-124\","
   - train: "The endpoint count is below the starting count and at most half the matched control endpoint.\n{\"cell_line\":\"MDAMB231\",\"compound\":\"BSJ-01-175\",\"dose_uM"
2. 0.9710 eval `growth_dev_regular:df0f63f57011dd0da86f` vs train `v3train:growth:92b532e107b23405c4d6907f`
   - eval: "The endpoint count is at most half the matched control endpoint.\n{\"cell_line\":\"MDAMB468\",\"compound\":\"Palbociclib/PD0332991\",\"dose_uM\":0.1}\n[[\"ref\",\"ce"
   - train: "The endpoint count is at most half the matched control endpoint.\n{\"cell_line\":\"MDAMB415\",\"compound\":\"Palbociclib/PD0332991\",\"dose_uM\":0.031623,\"replic"
3. 0.9687 eval `growth_dev_regular:de25b9d28ff8dd48bb56` vs train `v3train:growth:5724f3862b3e066688dbe30a`
   - eval: "The endpoint count is below the starting count and at most half the matched control endpoint.\n{\"cell_line\":\"SUM44PE\",\"compound\":\"BSJ-01-175\",\"dose_uM\""
   - train: "The endpoint count is below the starting count or at most half the matched control endpoint, or both.\n{\"cell_line\":\"HS578T\",\"compound\":\"BSJ-03-123\",\"d"

B, item:
1. 0.9990 eval `open_cp_train_wording:c11c76320a51ce9e6ff6dfbb` vs train `v3train:cp:c2af39e4c53c29cdd1d6b4b8`
   - eval: "A proportion greater than 54% of treatment wells demonstrated activity above the 95th percentile of DMSO controls in valid acquisitions.\nref: inspect:"
   - train: "A proportion greater than 47% of treatment wells demonstrated activity above the 95th percentile of DMSO controls in valid acquisitions.\nref: inspect:"
2. 0.9987 eval `open_cp_train_wording:118986ade35aaa14c3dc376f` vs train `v3train:cp:1471cbad868dc4d0bc0069b5`
   - eval: "The observed activity fraction in treatment wells exceeds 0.36 when compared to DMSO’s 95th percentile threshold.\nref: inspect:acquisitions\naction: ac"
   - train: "The observed activity fraction in treatment wells exceeds 0.38 when compared to DMSO’s 95th percentile threshold.\nref: inspect:acquisitions\naction: ac"
3. 0.9985 eval `open_cp_train_wording:a3716e5f3f5c33a570d224d5` vs train `v3train:cp:8ed2be5c86290543fe12c5c7`
   - eval: "Over 54% of treated wells stand out morphologically from the DMSO negative-control wells.\nref: inspect:acquisitions\naction: acquisitions (cost 1); bud"
   - train: "Over 64% of treated wells stand out morphologically from the DMSO negative-control wells.\nref: inspect:acquisitions\naction: acquisitions (cost 1); bud"

C, item:
1. 0.9959 eval `growth_dev_regular:679166ca42a433e92c13` vs train `jmtrain:growth:ce41a42997b8490809da`
   - eval: "The endpoint count is below the starting count or at most half the matched control endpoint, or both.\n{\"cell_line\":\"MDAMB468\",\"compound\":\"Ceritinib/LD"
   - train: "The endpoint count is below the starting count or at most half the matched control endpoint, or both.\n{\"cell_line\":\"MDAMB361\",\"compound\":\"Ceritinib/LD"
2. 0.9943 eval `growth_dev_regular:1af88dd4b429cfbff43f` vs train `jmtrain:growth:6ddcdd79d5686f832425`
   - eval: "The endpoint count is below the starting count.\n{\"cell_line\":\"SUM44PE\",\"compound\":\"BSJ-01-175\",\"dose_uM\":0.01}\n[[\"ref\",\"cell_line\",\"compound\",\"dose_uM"
   - train: "The endpoint count is below the starting count.\n{\"cell_line\":\"SUM229PE\",\"compound\":\"BSJ-01-175\",\"dose_uM\":0.001}\n[[\"ref\",\"cell_line\",\"compound\",\"dose_"
3. 0.9914 eval `growth_dev_regular:833e5e80a95596749724` vs train `jmtrain:growth:4361bbf1a32d8cf328cd`
   - eval: "The endpoint count is below the starting count.\n{\"cell_line\":\"MDAMB436\",\"compound\":\"ABT-737\",\"dose_uM\":0.31623}\n[[\"ref\",\"cell_line\",\"compound\",\"dose_u"
   - train: "The endpoint count is below the starting count.\n{\"cell_line\":\"MDAMB330\",\"compound\":\"ABT-737\",\"dose_uM\":0.031623}\n[[\"ref\",\"cell_line\",\"compound\",\"dose_"

A, prompt:
1. 0.9976 eval `cp_dev_para_public:dev_p141_y__notebook` vs train `v3row:cp:3904:d39bb7b1149784d7603e1f97`
2. 0.9974 eval `cp_dev_public:dev_p129_y` vs train `v3row:cp:1887:04a5bf53a7dc68ca8bce1716`
3. 0.9973 eval `cp_dev_para_public:dev_p000_y__notebook` vs train `v3row:cp:945:923d9bc50550b45ac36c84cb`
   - In all three pairs, eval and train both start: "# Assay Lab: Cell Painting audit\n\nA colleague made a claim about public Cell Painting morphology profiles. Investigate it with the actions below (one "

B, prompt:
1. 1.0000 eval `open_cp_train_wording:6ce752d8157b93433bee3563` vs train `v3row:cp:1870:4003d14193ed856660daf1d5`
2. 1.0000 eval `open_cp_train_wording:e42aeaa92332d1a59a709188` vs train `v3row:cp:2543:68c3ffbc77db103010989012`
3. 1.0000 eval `open_cp_train_wording:d2b9822680ca41cae2310c69` vs train `v3row:cp:1994:1f4e5bd685352987c897a4a4`
   - In all three pairs, eval and train start with the same text as A's prompt examples.

C, prompt:
1. 0.9980 eval `growth_dev_regular:f4ae45b0f38f5ee097d1` vs train `jmrow:growth:117`
2. 0.9975 eval `growth_dev_regular:833e5e80a95596749724` vs train `jmrow:growth:75`
3. 0.9971 eval `growth_dev_regular:1af88dd4b429cfbff43f` vs train `jmrow:growth:188`
   - In all three pairs, eval and train both start: "You are auditing a growth assay. Respond with one JSON action per turn. Select the named condition and follow the measurement rule. Use these JSON sha"

### 512-token truncation (prompt field)

| Eval prompts | MiniLM tokens (median) | claim starts at token |
|---|---|---|
| CP dev, dev_para, open | 1,916–1,926 | 320 |
| growth dev and open | 647–710 | 184–188 |
| v2 / kill dev and open | 1,148–1,578 | 154 (kill M1: 178) |

- The claim is always inside the window. But 154–320 tokens before it, and most tokens after it, are fixed text.
- So two prompts with different claims and cases still score 0.98–1.00.

## JM vs V3

- **Dev, item text:** V3 flags 36 and JM flags 53.
  - On the scored families (growth + CP): V3 31 (30 regular + 1 CP para) vs JM 53 (all regular).
  - Growth dev regular is the difference: 30/56 vs 53/56, max 0.973 vs 0.996. Both training sets contain all four regular-layout claim sentences verbatim. JM's growth training is only those four sentences; V3 mixes them with re-worded claims, so fewer V3 items sit close to any one regular item.
  - V3 adds 2 v2_test and 3 kill flags. JM has no v2/kill training (max 0.61).
- **Dev, prompt:** V3 flags all 1,575; JM flags the 1,394 growth + CP prompts. Both are boilerplate.
- **Within the training file:**
  - JM's file has 1,287 exact duplicate lines (1,092 copies in `jm_growth.jsonl` by design, plus 195 in the CP file). V3 has 0.
  - At item level the tool removes 398 of JM's 593 cases (67%) and 1,525 of V3's 5,800 (26%).

## What would make a judge's dedup flag us

1. **Prompt-level dedup** flags every eval item and 99.9% of our own training rows, for both JM and V3. That reflects the shared prompt scaffold under a 512-token cut. Ask the organizers which text they embed (the claim, the case, or the whole prompt) and whether shared system/tool text is excluded.
2. **Growth regular-layout items** reuse training claims word for word:
   - All 56 dev regular claims are verbatim in both training sets.
   - JM: 53/56 above 0.95; V3: 30/56.
   - If the final regular layout uses the same four sentences, expect the same on the judges' copy.
   - No partner shares the same cell line + compound.
3. **CP items in our own format** (CPJUMP1 A549, one acquisition, templated claim with a threshold):
   - Up to 0.999 against V3 train: 417 of 600 open items, with no shared plates.
   - 42 open items (train wording) are exact prompt duplicates of a training row.
   - CP dev items (JUMP pilot U2OS) sit just under the line: 1 of 1,226 above 0.95 and 401 above 0.90.
   - Fresh CP items built like our open set would flag; ones built like dev mostly would not.
4. **Kill dev:** 2 flagged items share 26–27 of 28 raw table rows with V3 kill train items. Report-only today, but it is data overlap, not just format.
5. **Within-set near-duplication:** a judge running the tool on our training file alone removes 26% (V3) or 67% (JM) of items at item level. JM's file also has 1,287 exact duplicate lines.

## Timings (from `date` and the tool logs)

| Step | Time |
|---|---|
| venv + exact-pin install (from uv cache) | 19:46:58 → 19:47:44 |
| Input build (stdlib, guarded) | about 11 s |
| Model download | about 3 s |
| CPU smoke test (C eval, 1,575 items) | 111 s of embedding (14 rows/s), hence the GPU |
| GPU batch (26 tool runs) | 19:55:10 → 20:04:07 (8 min 57 s) |
| Per-run embedding time | item unions 2–10 s; prompt unions 10–32 s; each run 12–47 s wall |
| Analysis (final) | 20:10:26 → 20:10:40 |

One C_item log reports `-0.18s` for its embedding: the WSL clock stepped during that run. Nothing else is affected.

## Deviations and access notes

- **Install route:** `uv sync` was not used, because the lock needs uv ≥ 0.10.5 and the local uv is 0.10.4. Three deps were skipped (above). The install used the shared `~/.cache/uv`.
- **Growth dev source:** growth dev regular/challenge came from the `submission/eval_data_dev` copies, not `overnight_assay/`.
- **Blocked search:** one recursive grep over `assay_lab`/`submission` (looking for a recorded hash) was blocked by the permission classifier before it ran. Nothing was read.
- **Not opened:** `overnight_assay/`, any path containing `final` or `/sealed/`, and `v3/train/logs/`. The builder's guard logged 0 refusals.
- **No paid jobs:** no `modal` command and no paid job.

## Files

- **Inputs:** `gate/work/g1e_halo/data/{A,B,C}_{item,prompt}_{union,train,eval}.jsonl` and `data/BUILD_REPORT.json` (self-checks).
- **Runs:** `gate/work/g1e_halo/runs/<pair>_<field>/*.dedup.{jsonl,log}`, the `.npy` embeddings, and `runs/COMMANDS.txt`.
- **Scripts:** `gate/work/g1e_halo/tools/` (`lock_to_reqs.py`, `build_inputs.py`, `run_all.sh`, `analyze.py`, `assemble.py`, `env.sh`).
- **Analysis:** `gate/work/g1e_halo/analysis/g1e_halo_analysis.json`. It lists every flagged item with its closest train partner, plus the all-partner unit checks.
