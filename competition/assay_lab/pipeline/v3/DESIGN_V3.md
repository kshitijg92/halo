# Assay Lab V3: dataset design, gates and work breakdown

Design only. Nothing was trained, launched on Modal or Tinker, or downloaded. Started from `date` = Fri Dec 4 13:52:17 PST 2026. The finished time is at the end of this file.

**What I read.** PROJECT_LOG.md; GAP_ANALYSIS_JM.md; v2/sft/DIAGNOSTICS.md; v2/kill/KILL_RESULTS.md; submission/halo/AGENTS.md; competition/submission.yaml; SPEC.md; the growth builder in `overnight_assay/growth_stage0/` (README, build.py, design.json, growth.py, prepare_core.py, manifest.json summaries); the rigor kit's `leakage.py`; JM-R `pool/PROVENANCE.md`; Halo's `deduplicate_dataset.py` docs. Three read-only inventory agents covered the Cell Painting builder and env, the v2 builder with kill mechanics M1–M4, and the shipped eval command, rigor kit, JM-R lane and Halo dedup rules. No `final_*` file or final data file was opened by me or by them; the briefs forbade it. No read was denied.

**Disclosure.** I read `growth_stage0/design.json`, which holds the four challenge sentences. Those sentences are the dev and final challenge wording, so **I must not author V3 wording.** In this design they are only inputs to the overlap gate.

**Scratch prototypes** (both run with `python3 -I -B`, read-only on project data, writing only to `assay_lab/v3/scratch/`):
- `scratch/growth_capacity.py` → `growth_capacity.json`: BRCA capacity per historical split.
- `scratch/growth_proto.py` → `growth_proto.json`: 4,000 replicate-aware growth episodes (2–5 row tables, permuted columns, three plan shapes). All 4,000 are strict when replayed through the **frozen** growth `Episode`.

---

## 0. Decisions needed from the user before the build starts

| # | Decision | My recommendation | Why it can't wait |
|---|---|---|---|
| **D1** | **Split change: add a new sealed held-out test, `final_v3_*`, alongside the existing `final_*` sets** (section 3, G2). | **JOIN, don't replace.** The existing finals stay the pre-registered primary and the organizers' metric. V3's sealed sets become separate families, reported per family and never pooled. Each held-out family is split by cluster into an **open** half, which drives the V3-vs-JM ship decision, and a **sealed** half, which is hashed before V3 training and opened once in the single final run. **Needs the user's OK: it is a split change.** | Sealing has to happen before any V3 model is scored. Builders need the unit ledger on Dec 5 morning. |
| **D2** | **What counts as model-generated text (G5)?** (a) Text *sampled from a model as data*: paraphrase pools, protocol documents. (b) *Template strings a coding agent writes into generator code*. | Treat (a) as `generated_with`: cleared sources only. Choose (b) explicitly. Under the strict reading, every existing template is affected: the growth regular sentences (Codex), the CP train templates and the v2/kill templates (Claude-agent code). | Under the strict reading, the wording pipeline (W2) can only use a Nebius open-weight model the parallel lane clears, or text the user writes. **The JM-R lane already trains on a Claude-written pool** (`jmr/pool/PROVENANCE.md`: "A Claude (Opus 5.5) subagent wrote this pool"), which conflicts with the rule as stated. |
| **D3** | Modal budget for V3, as a full envelope. | One seed ≈ **$15–25** (§5). If V3 ships: seeds 2–3, **+$26–40**. The single final run (existing finals + V3 sealed, base and the shipped model) ≈ **$3–5**. **Total ≈ $45–70 beyond current spend.** The ~$15 left under the $60 cap after JM-R was reserved for our own final run, so the whole envelope is new money. | The run can't launch without it. |
| **D4** | Whether the BRCA cell lines shared with the growth final (BT20, HS578T, MCF10A (GM), MCF7, MDAMB231) stay in training. | **Keep them**, as JM did, and disclose it. Dropping them would make the growth final a fresh-line test, but costs ~13% of growth rows and breaks comparability with JM. | Changes the unit assignment. |
| **D5** | The role of the HMS **center-1** MCF10A workbooks (20358–60, in `overnight_assay/cross_study/`). They come from the **same center as the growth final's source** (HMS 20256), although the final was already filtered against them, with 0 matching triples. | **Hold them out for evaluation only**, as GH-X, labelled **"new lab, *trained* cell line and compounds"**. Train the second growth lab on **multi-center Centers 2–5**: 504 valid rows, other centers, all MCF10A. That breaks the single-source confound and keeps the growth final as a test of transfer to another HMS experiment. **Facts that weaken GH-X** (checked in `source_rl/grvalues_merged.csv`):<br>• That file also holds **318 "Center 1A" (HMS) rows** and 128 rows with a blank center. Both are banned from training under this option.<br>• Centers 2–5 share **62 of their 183 (agent, dose) conditions** with Center 1A.<br>• MCF10A is in training (BRCA `MCF10A (GM)` and Centers 2–5).<br>So GH-X measures a new lab and new plates on a familiar line and familiar drugs, not a fresh biology. | Decides the growth source ledger. |
| **D6** | Held-out CP plates. None are on disk (§1.2). | **Approve a download** of ≥ 4 unused public CPJUMP1 A549 compound plates (a timepoint or density not in train, dev or final). **Unverified:** I have not checked that such plates exist with the needed metadata. W3 confirms from the public CPJUMP1 plate list before any download. Use eval-partition compounds, so both plates and compounds are fresh. Fallback: carve one re-imaged barcode plus its HighExp re-imaging out of train, which gives ~60 pairs (descriptive only) and costs train variety. | Without a download, CP held-out is small. |
| **D7** | Does V3's sealed held-out enter the shipped `eval_command`? This changes the primary metric (open decision 2b). | **Keep the default command and its primary unchanged** (finals, ~28 min for 6 runs). Add an opt-in `--v3-sealed` for the growth and CP sealed families (+~8–10 min per run, HF). The v2 and kill families are reported in the writeup from our own run. | Sets the shape of W7's output. |

---

## 1. Inventory of existing generators and envs

(Sections 1.1, 1.6 and 1.7 come from my own reading. Sections 1.2–1.5 come from the inventory agents and were spot-checked as noted.)

### 1.1 Growth builder: `overnight_assay/growth_stage0/` (Codex's; read-only)

- **Files.** `build.py` (selection and rendering), `growth.py` (`decide`, `Episode`, `MENU`, `RULE_TEXT`, `SYSTEM`, `prompt`), `prepare_core.py` (demonstrator → `train/sft.jsonl`, 492 rows), `baselines.py` (rules, router, `next_action`), `verify.py`, `design.json` (hashed pre-registration), `manifest.json`.
- **Sources:**
  - BRCA LSP `grvalues.csv`, tag 1.1.1. Cell lines are split by `overnight_assay/protocol.json` into 38 train, 8 dev and 12 historical *test* lines. The test lines were excluded from Stage 0.
  - The final uses **HMS LINCS 20256** (`sources/Screen20256_density_all.xls`, 6 lines). The builder dropped any final measurement triple that matched BRCA, the merged multi-center CSV or the three center-1 workbooks; it found 0 of 117,797 matching.
- **What it varies:**
  - intent (loss, half, both, either), assigned by hash;
  - mask: none 1/2, `time_zero` null 1/4, `vehicle` null 1/4;
  - the dose of the distractor row.
  - Two renderings: regular and challenge. Each is **1 sentence per intent and 1 column order**. Train uses regular only.
- **Limits:**
  1. **Unique-condition filter.** The builder keeps only conditions with exactly one CSV record. That leaves 2,900 of 57,729 valid train rows, and only **56 with a true loss**, which is why "supported" fell short of quota (34 of 209).
     - I checked (`scratch/growth_capacity.py`): duplicated conditions are distinct replicate measurements, usually 3–4 per condition, sharing one time-zero.
     - **With an explicit replicate column, train holds 12,412 true-loss rows, 18,337 true-half rows and 11,614 rows where both hold.** That supports thousands of distinct supported cases.
  2. **Table shape.** Always 2 rows and the same 7 columns.
  3. **Demonstrator.** It opens `time_zero` first and stops at the first decisive clause, so the class-B states never appear (GAP §4).
  4. **Wording.** 4 claim sentences in total.
  5. **Env.** `control`/`verdict` only, budget 2, and `decide()` knows only the 4 intents. New growth intents would need a new rule text, which shifts the prompt away from the frozen eval. **Don't add any.**
- **Reuse.** The frozen `Episode` accepts 2–6 row tables, any column order and any plan shape. The prototype replayed 4,000 episodes: all strict, verdict mix 2,182 / 798 / 1,020 before balancing.
- **Capacity by historical split** (rows with a same line+compound partner, replicates included): train 38 lines, 65 compounds, 2,392 line×compound groups. The 12 historical test lines (AU565, BT474, BT549, CAL51, EFM19, HCC1395, HCC1419, HCC1954, MCF10A, PDX1206, UACC893, ZR751) have 19,033 valid rows and have never been trained on in this project. Codex's Dec 2–3 runs were scored on them.
- **Other growth-format sources already on disk** (read-only, Codex's):
  - **HMS center-1 workbooks** (`overnight_assay/cross_study/`, Niepel 2019, MCF10A): scientists A/B/C, accessions 20358/20359/20360. They carry plate and well IDs, with about 1,495 eligible wells for scientist A over 9 plates.
  - **Multi-center study** (`source_rl/grvalues_merged.csv`, which is the same study as v2's `canon_mc`). Checked inline with `python3 -I -B`:
    - Centers 2–5: 572 records, 504 valid, of which 44 are true-loss and 260 true-half;
    - **also 318 "Center 1A" (HMS) rows and 128 rows with a blank center**;
    - all MCF10A, 8 agents.
  - **Final audit:** the growth final was filtered against both sources, with 0 matching triples (README).
  - **Prior use:** Codex scored earlier, non-Qwen-LoRA arms on 120 center-1 cases and 80 Centers 2–5 cases.

### 1.2 Cell Painting builder and env: `assay_lab/cellpainting/`

*Access note: the CP inventory agent ran `head -12 templates_final.py`, which is builder code, and saw three final-split template sentences. It did not relay them, and neither this file nor the agent's report contains them. That agent is not a builder.*

- **Builder.** `code/build.py`, `sources.py`, `templates_{train,dev,final}.py`, `assign_claims.py` and `make_cache.py`.
  - Seeds: train 3, dev 1, final 5.
  - The pair RNG is keyed on `[20261204, SEED, pid]`, so a new seed gives about 192 new pairs.
  - Building takes 22 s (train) and 46 s (dev) once the caches exist.
  - **Every write goes to `CP = Path(__file__).parents[1]`.** A V3 run must work on a *copy* of `code/`, not a symlink, with ids renamed away from `train_pNNN` and `split="train"` kept (the engine reads that field).
- **What it varies:**
  - FM1 replicate, FM2 specificity, FM3 replicate SU/RU and FM4 activity, 48 pairs each in train;
  - T uniform on 0.35–0.65 at 2 decimals; all 31 values are already used;
  - structures A1f/A2/A3/C1/C2/x1m/xc/x2, with traps on refuted members;
  - templates: 14 ids × 3 wordings per claim type (126 train texts); dev and final have 8 × 2 per type.
  - Verdicts in train: 156 / 156 / 72.
- **Sources** (plates pairwise disjoint across splits; `check_disjoint`):
  - **Train:** 12 barcodes, 15 acquisitions. Stain3 BR00115125–131 and 134, HighExp re-imagings of 125, 126 and 128, and CPJUMP1 A549 BR00117008/09/054/055.
  - **Dev:**
    - Stain2 BR00112197/198/201/202/204, plus 197 Repeat and Binned, and Redone 113818/821;
    - CPJUMP1 A549 015/016/017/019;
    - ORF 020/021.
  - **Final** (named from builder code only):
    - Stain4 BR001166xx;
    - Stain5 BR00120523–538 and 270–277, including Confocal;
    - CPJUMP1 U2OS BR00117010–013;
    - Target-2 BR00121434/435/440.
  - **Compounds:** moa splits 40 train / 50 eval and cmp splits 104 / 156. **Dev and final share the eval partition.** One cross-layout leak: BRD-K32730239.
- **Env** (`env.py`, `menu.py`, `proofs.py`): 13 actions; budget 3 cost units; at most 3 actions plus the verdict.
  - `inspect`: acquisitions, layout.
  - `analysis`: retrieval, retrieval_all_pairs, same_position_match_rate, replicate_similarity, activity_fraction, activity_summary, dmso_consistency, edge_effect.
  - `control`: position, position_all_pairs, dmso.
  - Proof rules:
    - For supported and refuted members, "every usable analysis value is, on its own, a sufficient proof".
    - Unresolved proofs must cover all supplied data. They name `retrieval_all_pairs`, `position_all_pairs`, `dmso_consistency` and `activity_fraction` explicitly.
- **SFT rows** (`sft/executor_variant`): 1,080 single-turn rows and 885 distinct prompts.
  - Targets use only 6 of the 13 actions: verdict 384, inspect layout 240, inspect acquisitions 144, retrieval 120, dmso 120, position 72.
  - **Never used:** retrieval_all_pairs, position_all_pairs, same_position_match_rate, replicate_similarity, activity_fraction, activity_summary, dmso_consistency, edge_effect. **Fails G3 today.**
  - No target episode uses more than 2 actions.
- **Limits:**
  1. **No unused plates on disk.** `downloads/pilot` holds only final barcodes, including Confocal 274–277, which are re-imagings of final barcodes and therefore banned.
  2. **`v2/data/canon_cp.json` is built from `cache_dev.pkl`, which is CP dev data.**
  3. Real variety is small: 3 re-imaged barcodes, 4 cmptr plates and 40 + 104 compounds. A new seed mostly re-draws compound subsets, so its evidence is close to existing pairs.
  4. Dev has structures train lacks (A2 with 3 plates, A3 with 3 acquisitions, ORF plates).
  5. Modality shift: the final adds Confocal and Bray imagings.
  6. Train mixes densities 80/120 in replicate pairs; dev and final never do.

### 1.3 v2 operator builder and sources: `assay_lab/v2/`

- **Operators** (`code/grammar.py`, `gen.py`):
  - atoms LEVEL, CTRL_RATIO (vehicle ratio, net loss, CP vs negative control), REPLICATE, TREND, CONSISTENCY and AT_LEAST_K;
  - two-part AND and OR, three-valued.
  - `HELDOUT_OPS` = TREND, CONSISTENCY, AT_LEAST_K.
- **Menu** (a different vocabulary from growth and CP, but the same envelope):
  - `inspect schema | rows{where}`;
  - `analysis summarize{where, column(s)} | groupby{where, by, column}`;
  - `control compare{a, b}`.
  - Budget 4 actions plus a free verdict.
  - Strict = verdict, plus valid citations (0.005 or 1%), plus a proof keyed on canonical cell-set hashes. Any route that covers the same cells works.
- **Sources** (`data/canon_*.json`):
  - **BRCA:** 113,205 records, 57 lines, 68 agents, 31,805 conditions, mostly 3–4 replicates. Effectively unlimited.
  - **Multi-center** (Niepel 2019, MCF10A only, Centers 2–5): 572 records. **Nearly exhausted for held-out operators.** The licence is unverified (the user allows it).
  - **Cell Painting:** JUMP-MOA Stain2, 7 physical plates, 9 acquisitions, 50 masked compounds. **These are the CP family's dev-side plates. Confirm against §1.2.**
- **Schemas:** brca_long, brca_wide (nM, wide replicates), mc_long and cp_long; the kill test adds cp_qc and brca_counts.
- **Tables:** 48–1,654 rows.
- **Limits:**
  1. V2-SFT trained on BRCA only, 200 items, plans of 1–2 actions and **0 `groupby`/`inspect` targets** (DIAGNOSTICS).
  2. Wording is 2–3 frames per (operator, source, form) plus synonyms. Templates are keyed by source, not split.
  3. **Unresolved is predictable from surface cues:**
     - multi-center REPLICATE/TREND unresolved items always use Center 2;
     - LEVEL/CTRL_RATIO unresolved items draw doses from a fixed 12-value list.
     - A V3 generator must break these cues; gate G7 runs `hidden-field`.
  4. `dupcheck.json` found 11 (agent, dose, GR) overlaps between BRCA and multi-center, which are not disclosed in PILOT_RESULTS.
  5. 6 kill-train compounds appear in v2 test/ext items.
- **Episodes:** at most 5 assistant turns. Per-turn prompts are a median 2.4k and at most 3.8k tokens (base Qwen). The longest SFT row is 2,312 tokens.

### 1.4 Kill-test mechanics M1–M4: `assay_lab/v2/kill/`

- **What exists.** `kgen.py`, `kengine.py`, `koracle.py` and `kprompt.py`, all seeded; 30 train and 25 test items per mechanic, 20 kept. All 100 test items are oracle-strict and auditor-confirmed.
- **What each mechanic varies:**
  - **M1, protocol document:** 5 terms, cut-offs, statistic and replicate minimums, 3 amendments, and flip/apply/none modes. Adds `inspect protocol{section}`.
  - **M2, budget pressure:** budget equal to the oracle length; single, k-of-n and AND items.
  - **M3, QC confounders:** edge wells, plate QC, growth QC.
  - **M4, compute the statistic:** raw rows only, 30-row display, list citations.
- **Provenance.** Protocol text is seeded f-string templating; no LLM is called per item. The templates were written by Claude agents, which falls under D2(b).
- **Limits** (auditors):
  - M1: every unresolved comes from a replicate floor, and the budget never binds.
  - M2: the budget never forces a choice between parts.
  - M3: only 2 failing plates; the growth-QC traps sit on 2 lines (HCC1395 and HCC1500, which are BRCA historical-*test* lines); no QC ratio near 2.0. **M3 is capped by its small confounder pool.**
  - M4: the cap never binds.
  - The near-duplicate "same-condition check" has **no code**, only prose and adjudication.
- **Episodes:** 3–6 turns. Mean prompt tokens per episode, summed over turns: 10.8k / 5.0k / 8.7k / 3.4k for M1–M4.
- **Untuned Inkling Small already solves all four with 2 demos** (KILL_RESULTS). They enter V3 as **variety and action coverage**, not as a headroom claim.

### 1.5 JM-R wording pool and renderer: `assay_lab/jmr/` (read-only, in progress)

- **Pool.** 72 sentences, 18 per intent, written by **a Claude (Opus 5.5) subagent** in a clean room (`pool/PROVENANCE.md`). 71 survive the filter: p055 was dropped at L3 0.60 against a challenge sentence.
- **Filter** (`POOL_FILTER_RULE.md`):
  - Drop on exact tokens, word-trigram overlap |∩|/min ≥ 0.50, or `difflib` ratio ≥ 0.75. References are the 60 dev paraphrase candidates and the 4 challenge sentences.
  - A blind labeler then decides the intent. Mistral's flag is advisory.
  - At least 12 per intent must survive.
- **Renderer.** `make_jmr.py` re-renders JM's 2,664 rows with a pool sentence at p = 3/4 plus column permutations. It was still being written at 13:54.
- **For V3:** the filter rule and the renderer pattern are reusable. **The pool is not, until D2 is settled.**

### 1.6 Verifier, scorer and env (shipped eval command)

- **Location.** `submission/halo/competition/assay_lab/`: `run_eval.py`, `assay_eval/` and `envs/{growth,cellpainting}`, each sha-pinned in `assay_eval/paths.py`.
- **What it scores:**
  - growth `challenge` + `regular` (dev 56, final 67) and dev `paraphrase`;
  - CP `pairs` (dev 160, final 192) and dev `paraphrase_units` (453).
- **Primary** = (growth challenge rate + CP pair rate) / 2.
- **Strict:**
  - Growth: the cited target-row facts must make `decide()` return the hidden verdict, using only controls opened in the episode.
  - CP: every citation must be opened and within 0.005 or 1%, and the citations must contain a hidden `decisive` set.
- **Prompt formats differ by family:**
  - Growth re-renders a fresh system+user prompt each turn, with history inside the user JSON, through `chat.jinja`.
  - CP grows a multi-turn chat under Qwen3's own template.
  - Both SFT files are single-turn rows, and nobody has checked that CP's training render matches its eval render (inventory agent). V3 adds that check as gate G6.
- **Wall time** (H100, HF, dev 1,450 trajectories): base 13.0 min, JM 10.1 min. vLLM 4.3 min, 132 s of it load; 4 of 1,450 flip strict.
- **Adding a family** touches `FAMILIES`, the hardcoded `primary`, `PINNED` and the set lists in `paths.py`, `verify_data`'s `OPTIONAL`, and `SHA256SUMS`.
- **Dev runners** (`assay_lab/eval/runner/`) already include a growth `train` layout for train-fit checks.

### 1.7 Rigor kit overlap checks: `assay_lab/rigor_kit/halo_rigor/checks/leakage.py`

- **`overlap`:**
  - Text: NFKC + casefold, word 5-gram shingles (blake2b).
  - Template removal: shingles in more than 50% of either side's items are dropped, so **run it per eval family**, with each file holding at least 20 items.
  - Findings: exact (high), contained ≥ 0.999 (high), near ≥ 0.8 containment or Jaccard (medium).
  - Lexical only, using an inverted index. Never timed above a few thousand rows.
  - CLI: `python3 -m halo_rigor leakage overlap --train … --eval … --json-out`. Exit codes: 0 pass, 1 flag, 2 error or sealed path refused.
- **Other checks:** `hidden-field` (does a public field predict the label?), `inferability` (identical prompt, different target), `recipe` (refuses sealed paths and cross-checks counts).
- **Missing:** a split-disjointness-by-unit check and a train-vs-train near-duplicate check. **V3 adds both** (W6).

### 1.8 How the judges measure near-duplicates

- **Undocumented.**
  - AGENTS.md:138: "the judges check for exact and near duplicates, test on fresh items and run a general check for regressions". README.md:110 says the same.
  - No method, threshold or regression suite appears anywhere in `submission/halo`. The Competition Terms page was not fetched (no downloads).
- **The closest local signal** is Halo's own `scripts/before_training/deduplicate_dataset.py`: all-MiniLM-L6-v2 embeddings, `--model_max_length` 512, cosine > 0.95, keyed on one `--text_field`. Nothing says the judges use it.
- **Risk.** Our prompts share a long fixed preamble (system prompt, measurement rule, menu). An embedding check on whole rendered prompts may call *any* two items of one family near-duplicates, even with disjoint data and wording. G1 therefore measures both ways and publishes both numbers (section 3).

---

## 2. Axes of variety and proposed sizes

### 2.0 Principles

1. **One global unit ledger.** The same BRCA CSV, center workbooks and CP plates feed growth, v2 and kill items. Every data unit (source, cell line, compound core ID, plate barcode with all its acquisitions, center or scientist, table id) is assigned **exactly once**, to one of `train`, `ho_open`, `ho_sealed`, `dev_existing`, `final_existing` or `banned`. Every episode, in every family, may touch only units carrying its own label.
   - **The split key differs per family, because some unit types are necessarily shared:**
     - **Growth:** normalised cell line + lab (center or scientist) + source row id. **Compounds are shared** across all BRCA lines (65 train compounds, 55 on the test lines), and this is stated, not hidden.
     - **CP:** plate barcode (all its acquisitions) + compound partition (train vs eval).
     - **v2 and kill:** table id + cell line + center + plate.
   - **Cell-line normalisation:** `MCF10A`, `MCF10A (GM)` and `MCF10A-GM (<center>)` are one line. MCF10A is in training, so **the BRCA test-line MCF10A is dropped from GH-L**, leaving 11 lines. GH-X's MCF10A is labelled "trained line" (D5).
2. **Regenerate, don't reuse.**
   - No existing v2 or kill item enters V3. Their units cross the ledger: the CP canon is dev data, BRCA items span dev and test lines, and M3's traps sit on HCC1395.
   - Every item is regenerated from source under the ledger with the existing generator code, copied into `assay_lab/v3/`.
3. **Scored families keep at least JM's exposure.** The scored metric is growth challenge plus CP pairs, and J vs G198 showed that diluting growth exposure costs growth. The selected checkpoint must have seen at least **3,168 growth row-passes and 2,160 CP row-passes**, JM's numbers. The family mix is set by tokens (§5), not rows.
4. **Structure first, wording last.** Builders emit episodes with a formal `claim_spec` and a placeholder rendering taken from allowed strings. The wording pipeline (W2) re-renders claim text in a final pass, as JM-R does. Sources, schemas, table shapes and plan shapes need no generated text, so G5 clearance never blocks them.
5. **Families keep their frozen envs and menus.** One model faces three action vocabularies (growth `control`, CP's 13 actions, v2 `inspect/summarize/groupby/compare/rows`, plus kill variants). That is acceptable because each prompt carries its own menu. Do not add growth intents: `decide()` and `RULE_TEXT` know four, and changing the rule text moves prompts off the frozen eval.

### 2.1 Family sizes: training (≈ 5,800 episodes, ≈ 16k decision rows, ≈ 20M prompt tokens per pass)

| Family (env) | Episodes | Rows (≈ decisions/ep) | Tokens/row | Tokens/pass | Train units |
|---|---:|---:|---:|---:|---|
| **Growth** (frozen growth env) | 2,400 | 5,760 (2.4) | ~620 | 3.6M | all 38 BRCA train lines (dev lines banned; the 12 historical-test lines are held out) + multi-center Centers 2–5 (D5), **~300** of the 2,400. That source has 504 valid rows and only 44 true-loss rows, so it caps loss/both-supported at ~40 each; its Center 1A and blank-center rows are banned |
| **CP** (frozen CP env) | 1,200 (600 pairs) | 3,360 (2.8) | ~1,000 | 3.4M | the 15 train acquisitions, train-partition compounds, builder seeds 6–9 |
| **v2 tool menu** (v2 engine) | 1,600 | 4,800 (3.0) | ~1,800 | 8.6M | BRCA train lines; a **new CP canon from `cache_train`** (train plates only); Centers 2–5 |
| **Kill M1, M2, M4, M3-growth-QC** (kill engine) | 600 (150 each) | 2,400 (4.0) | ~2,000 | 4.8M | as v2. **M3 plate-QC and edge traps live on dev plates**, so they are dropped from training unless W5 finds QC failures on train plates. |
| **Total** | **≈ 5,800** | **≈ 16,300** | | **≈ 20M** | |

Rows are one per decision state, as now: each turn re-renders the prompt with its history. Growth and CP give 56% of rows but 34% of prompt tokens. Their exposure floors (3,168 and 2,160 row-passes) are met after 0.55 and 0.65 passes. Every episode is strict under its oracle (G0).

### 2.2 Axis targets

| Axis | Target (training) | Held out for evaluation |
|---|---|---|
| **Sources / labs** | BRCA LSP (growth, v2, kill); multi-center Centers 2–5 (growth, v2); CP Stain3 + CPJUMP1 A549 train plates (CP, v2, kill). Two **slots** for scouted sources (S1, S2). **Acceptance:** licence recorded; replicate-level numbers; a cluster unit for splitting; ≥ 500 eligible rows; no overlap with any final source name. **NCI-60:** download approved, never fetched. It reports percent-growth rather than raw counts, so it most likely fits **v2 operators** (LEVEL on GI50, TREND over concentration), not the growth env. W4 checks this. | BRCA historical-test lines (12); HMS center-1 scientists A/B/C (D5); new CP plates (D6); one scouted source if it arrives by Dec 5 noon |
| **Claim types / operators** | Growth: 4 intents, 200 episodes in each of the 12 intent×verdict cells. CP: FM1–FM4, 150 pairs each. v2: LEVEL, CTRL_RATIO (3 forms), REPLICATE, AND, OR, ≥ 200 episodes each. Kill: M1, M2, M4, M3-growth-QC, 150 each. | v2 **TREND, CONSISTENCY, AT_LEAST_K**, implemented on BRCA (W4) so the held-out-operator set is not tied to the 38 multi-center units |
| **Claim wording** | Growth ≥ 30 new sentences per intent + the 4 frozen regular ones (frozen at p ≈ 0.15). CP ≥ 20 new per claim type + allowed existing train templates. v2 ≥ 8 frames per operator × form. Kill ≥ 4 frames per sub-type. All from the train pool (W2). | A separately generated **eval pool**: growth ≥ 12 per intent, CP ≥ 8 per type, v2 ≥ 4 per operator. Different prompts, and if possible a different cleared model. Overlap-filtered against the train pool and all protected texts (G1b). |
| **Table schemas / column orders** | Growth: 7-column permutations in the **train class** (`sha256(order) mod 3 ≠ 0`, and never the CHALLENGE order), ≥ 600 distinct orders; 2–6 rows (1/3 two-row); replicate column shown when any panel row has replicate > 1; `density` only for sources that have it. v2: brca_long, brca_wide (nM), mc_long, a new cp_long from train plates; per-item column permutation; µM/nM rendering. | Growth **held-out order class** (`mod 3 = 0`, which includes the CHALLENGE order). v2: one held-out schema variant per source (e.g. wide ↔ long), used only in the eval. |
| **Action coverage** | Every action in every menu appears in training targets (G3). v2: `groupby` in ≥ 20% of episodes, `inspect` in ≥ 25%, `rows` in ≥ 10%, multi-`summarize` composition in ≥ 10%. CP: all 13 actions (see G3 for the non-decisive ones). M1: `inspect protocol` in every M1 episode. | n/a |
| **Verdict balance** | Each family's verdict targets 28–40% per class. Each claim-type × verdict cell ≥ 30 episodes (growth ≥ 150). Unlike JM's 16% supported, the growth supported share comes from distinct replicate rows (12,412 true-loss rows exist). | Eval sets stratified the same way, reported per class |
| **Plan shapes** | Growth: minimal (stop at the first decisive clause) 40%, complete (open every relevant control) 30%, reversed control order 30%. ≥ 50 episodes in each of the five GAP class-B states, e.g. both/loss-false/vehicle-null → refuted and either/loss-true/vehicle-null → supported. Target-row nulls: 40% (t0 20%, vehicle 20%). CP: trap ordering (re-imaging pair listed first) in ≥ 25% of replicate retrievals; both control types; unresolved via missingness proofs. v2: 1–4 actions, alternate routes (the engine accepts any route over the same cells). **Recovery rows** (≤ 3% of v2/kill rows): an invalid action sits in the *history*, never in a target, and the target is the valid next action. | — |
| **Episode length** | Growth 2–3 decisions; CP 2–4; v2 2–5; kill 3–6. Per-family histogram reported. **Every row ≤ 3,072 tokens** (G6). | Same envs, so the same caps |

## 3. Gates (each is a concrete check in `v3/gate/run_gates.py`, exit nonzero on failure)

- **G0. Oracle validity.**
  - 100% of episodes replay to `strict = True` through their family's **frozen** scorer (growth `Episode`, CP `env.score_trajectory`, v2 engine, kill engine).
  - A second, independent verdict implementation agrees on 100%: the growth decide re-implementation from `growth_paraphrase_dev`, CP `verify_recompute.py`, v2 `verify_independent.py`.
  - Re-run after the W2 re-render.
- **G1. Split by data unit, wording and near-duplicates.**
  - **(a) Ledger disjointness.** For every episode, the set of units it touches (target, distractors, every table row's source unit, plate barcodes including all acquisitions, compound core IDs, centers) is a subset of the units labelled with its split, under that family's split key (§2.0). Shared unit types (BRCA compounds, the MCF10A line in GH-X) are listed explicitly in `ledger/shared_units.json` and reported. Zero unlisted violations. A new check (the rigor kit has none): `v3/gate/ledger_check.py`.
  - **(b) Wording.**
    - The eval pool is written separately from the train pool.
    - Rigor-kit `leakage overlap` on claim text, train pool vs eval pool, at **threshold 0.5** (stricter than the default 0.8): 0 exact, 0 contained, 0 near.
    - The same test of the train pool against the protected texts: the 4 challenge sentences, the 60 dev paraphrase candidates, the CP dev and paraphrase-dev templates, and the JM-R filter's reference list.
    - The CP **final** templates are checked by a sealed subprocess that reads `templates_final.py` and prints only pass/fail counts.
  - **(c) Episode overlap.** Rigor-kit `leakage overlap` runs **per eval family file**, each with ≥ 20 items so that per-family template shingles drop. It compares all V3 train rows against every HO file and every existing dev file. Gate: 0 exact, 0 contained, 0 near at 0.8. Containment p90 and max are reported.
  - **(d) Train-side.** `inferability` = 0: no identical prompt has two targets. A new train-vs-train exact-prompt duplicate count, capped at 1% of rows.
  - **(e) Judge proxy (the judges' method is undocumented, §1.8).** Halo's `scripts/before_training/deduplicate_dataset.py` (MiniLM, 0.95) runs in the Halo image (CPU) on train ∪ each HO family, over two text fields:
    1. `item_text` = claim + condition + table only;
    2. the full rendered prompt.
    - **Gate on (1): 0 cross-split pairs above 0.95.**
    - (2) is reported, not gated, because the shared system prompt, rule and menu may push any two items of one family above 0.95. The dataset card states this as a fact, with both numbers.
- **G2. Sealed finals untouched.**
  - **(a) Path guard.** Every V3 generator and gate imports `v3/guard.py`. It installs a `sys.addaudithook` that raises on `open` of any deny-listed path:
    - `**/final_*`, and `*_final.*` / `*final*` **inside data, case and split directories only** (`cellpainting/{data,cases}/`, `growth_stage0/final/`, `v2/**/final*`). Builder *code* such as `templates_final.py` stays readable: G1b's sealed subprocess reads it. `assign_claims.py` imports `templates_final` lazily (line 26, final split only), so W3's copy builds train only and stubs that import;
    - `cellpainting/data/cache_final.pkl`;
    - `overnight_assay/growth_stage0/final/**` and `growth_stage0/sources/Screen20256*`;
    - `**/Screen2025[678]*`, `cellpainting/downloads/pilot/**`;
    - `v2/data/canon_cp.json` for training builds;
    - `v3/sealed/**` outside the seal step.
    - The selftest must refuse each pattern. Gate runs log the guard's refusal count, which must be 0.
  - **(b) Banned by source name** (worked out from builder code and freeze notes only):
    - Growth: HMS LINCS 20256/20257/20258.
    - CP final barcodes: Stain4 BR001166xx; Stain5 BR00120523–538 and 270–277, including Confocal; CPJUMP1 U2OS BR00117010–013; Target-2 BR00121434/435/440.
    - **CP eval-partition compounds**, which dev and final share, are banned from training, plus BRD-K32730239.
    - CP dev barcodes are banned from training: Stain2 BR00112197/198/201/202/204 including Repeat and Binned, Redone 113818/821, CPJUMP1 015/016/017/019, ORF 020/021.
    - Growth dev lines (8) are banned from training.
  - **(c) New sealed set** `assay_lab/v3/sealed/`.
    - W7 writes it in a process that prints only counts.
    - It then writes `SHA256SUMS` and a `SEALED.stamp`, and adds the path to the rigor kit's sealed list.
    - **Nothing opens it** until the single final run, which covers the existing finals and the V3 sealed families together.
- **G3. Action coverage.**
  - For every menu, every action name, including each control and analysis name, appears in ≥ max(40, 2% of the family's rows) training targets.
  - **CP caveat.** `proofs.py` accepts "every usable analysis value" as a proof for supported and refuted members, and names `retrieval_all_pairs`, `position_all_pairs`, `dmso_consistency` and `activity_fraction` for unresolved ones. W3 must enumerate, from the hidden `decisive` refs over the train items, which of the 8 unused actions can be decisive.
    - Those that can appear in strict oracle routes.
    - **Those that cannot (possibly `edge_effect`, `activity_summary`, `same_position_match_rate`) appear only as one non-decisive orientation step inside the budget-3 limit, never as the cited proof.**
    - The gate output lists which actions fall in which class.
- **G4. Regression guard.**
  - A separate lane is measuring general ability for base vs JM now. No output path was found (searched at `date` 13:58:22); the coordinator fills it in.
  - The V3 checkpoint runs the same suite.
  - **Rule:** V3's drop vs base must not exceed JM's by more than that suite's own noise band.
  - **Decision point before launch:** if the lane shows JM regressing, add a self-replay slice (5–10% of rows) before launching V3. Its outputs would come from **Qwen3-8B base** on permissively licensed general prompts, with thinking off. **The slice passes through G5 like everything else:** `qwen3-8b-base` and the prompt source are added to the allowlist only on the user's or the clearance lane's say-so.
- **G5. Provenance of model-generated text.**
  - Every natural-language string that can enter a prompt lives in `v3/strings/registry.jsonl` with `{id, text, author, how, licence_note}`: claim frames, lexicon entries, rule sentences, protocol sections, descriptions.
  - Generators may emit only registry ids.
  - **Gate:** `set(authors used) ⊆ v3/strings/allowlist.yaml`.
    - The initial allowlist is `source-metadata` (column names and values from the data) plus whatever D2 rules for the frozen existing strings.
    - `nebius:<model>` is added only when the parallel lane clears it.
    - Claude, Mistral and Inkling are **not** on it.
  - The manifest's `generated_with` is filled automatically from the model authors actually used.
- **G6. Render parity and length.**
  - For each family, 200 sampled training states are re-rendered through the **eval harness's own path** and must be token-identical to the training row's prompt:
    - growth: `prompt()` + `chat.jinja`;
    - CP: the multi-turn chat under Qwen3's template, as `cp_runner` builds it. This is unverified today (§1.6).
    - If CP differs, V3 CP rows are rendered as the eval renders them (multi-turn `messages`, last assistant turn trained).
  - Every row is ≤ 3,072 tokens, with **zero rows filtered**: the Halo collator dump count equals the file row count.
  - The completion boundary is checked as in `preflight.py`.
- **G7. Balance and shortcuts.**
  - Verdict share 28–40% per family, and the cell minimums from §2.2.
  - Rigor-kit `hidden-field` on every public field per family and HO file. No field may predict the label above chance; this kills the v2 Center-2 and fixed-dose cues.
  - `inferability` = 0.

## 4. Held-out evaluation design

**Reporting.** Per family and per set, never pooled. Each set reports:
- strict, verdict accuracy, per-class recall, invalid-action rate and tokens;
- V3 − base and V3 − JM, with cluster-bootstrap intervals, using JM's existing `analyze_jm.py` method.

The binomial half-width below is a **lower bound**: with few clusters the cluster bootstrap is wider. For reference, JM's 56 cases over 8 lines gave difference intervals 11–12 cases wide, about ±10–11 pp.

Every growth and CP held-out case is rendered **twice**, in train-pool wording with a train-class layout and in eval-pool wording with a held-out layout, as a **paired** wording contrast on identical data.

| Set (family) | Units (clusters) | Open n | Sealed n | Binomial ±95% at p = 0.5 (open) | Measures |
|---|---|---:|---:|---|---|
| **GH-L** growth, held-out lines | BRCA historical-test lines except MCF10A: 6 open / 5 sealed | 300 cases × 2 renders | 250 × 2 | ±5.7 pp, **5–6 clusters → expect ±9–12 pp** | new cell lines; wording and layout contrast |
| **GH-X** growth, held-out lab (D5) | HMS center-1 scientist A, 9 plates (open); B + C, 18 plates (sealed) | 300 × 2 | 400 × 2 | ±5.7 pp; 9 plate clusters | new lab and plates on a **trained line and compounds** (D5 facts); same center as the final's source |
| **CH-P** CP, held-out plates (D6) | ≥ 4 new CPJUMP1 A549 plates × eval-partition compounds; split by plate | 150 pairs × 2 renders | 150 × 2 | ±8 pp on pairs; ~2 plate clusters per side → **descriptive** | new plates and compounds; wording contrast |
| **VH** v2, operator × source 2×2 | ops {train, held-out} × source {BRCA held-out lines, HMS center-1 (held-out lab, D5)} | 200 / 200 / 75 / 50 | same | ±6.9 pp on the main 200 cells; the lab cells are **descriptive** (one cell line, few centers) | held-out operators separated from held-out sources (fixes the V2-SFT confound) |
| **MH** kill M1/M2/M4/M3-growth-QC | held-out lines | 4 × 25 | 4 × 25 | ±20 pp per mechanic → **descriptive** | mechanics on fresh units |
| **Existing dev** (growth 3 layouts, CP dev + paraphrase) | as frozen | 1,450 traj. | — | as before | comparability with JM; **dev-informed** (GAP read dev), so not clean |
| **Existing finals** | sealed | — | growth 67, CP 192 pairs | — | the organizers' primary; opened once |

- **Totals.** Open ≈ 2,300 episodes per model, sealed ≈ 2,500, plus the existing dev and finals.
- **Wall time, estimated from measured rates:**

  | Measured rate (H100, HF) | |
  |---|---|
  | growth | ≈ 0.25 s per case |
  | CP | ≈ 0.6 s per member |
  | v2 / kill | ≈ 2–3 s per item at batch 20 |

  - Open sets: about 30 min per tuned model on HF, ~40 min for base. vLLM (×2.3): about 13–18 min.
  - Base + JM + V3 on the open sets: ≈ 1.8 h HF (≈ $8.5) or ≈ 50 min vLLM (≈ $4).
  - **Recommendation:** run the V3 sets on vLLM, with an HF parity re-run on a 10% stratified subsample, because vLLM flipped 4 of 1,450. Keep the existing dev and finals on HF.
  - Under D7's default the organizers' run is unchanged (~28 min). With `--v3-sealed` (growth + CP sealed only) it grows by ≈ 8–10 min per run on HF, about 1.3 h for 6 runs. Their 30-minute rerun budget excludes evaluation.
- **Ship rule.** Pre-register before launch. V3 replaces JM only if all three hold:
  1. On the existing dev sets, V3 (one seed) minus JM's 3-seed mean is not below −(noise band) on growth challenge or CP pairs. The **noise band** is the larger of JM's and G198's 3-seed range on that set: growth challenge 2 cases (G198 34–36), CP pairs 6 (JM 149–155).
  2. On the open held-out sets, V3 − JM is **positive, meaning the 95% cluster-bootstrap interval excludes 0**, on GH-L in held-out wording, and not negative (interval upper bound > 0) on GH-X.
     - JM is a single fixed checkpoint per seed, so the comparison uses JM seed 20261202 (matching V3's seed) and reports the other JM seeds alongside.
  3. G4 passes.
  - Otherwise JM ships, and V3's held-out numbers go in the writeup.

## 5. Training plan for the first big run

- **Track and stack:** `ft-hf`, Qwen3-8B, **Halo** SFT, as JM. JM's recipe stays: LoRA r 16, α 32 on q/k/v/o/gate/up/down; lr 1e-4; warmup 5; effective batch 16; completion-only loss; max_length 3,072; `chat.jinja`.
- **Only the data and the schedule change.**
- **One seed** (20261202) first.
- **Passes chosen by train fit, not fixed at 6.44.**
  - Cosine schedule planned for **3 passes** (≈ 3,060 updates). Save at 1.0, 1.5, 2.0, 2.5 and 3.0 passes.
  - At each save, greedy-score a fixed **train-fit probe** of 400 training episodes, 100 per family, stratified by claim type and verdict, through the frozen scorers.
  - **Pick the earliest checkpoint where every family's probe strict is ≥ 95% for growth/CP and ≥ 90% for v2/kill**; otherwise take 3.0 passes.
  - If any family is under 85% at 3.0 passes, report it and do **not** extend without the user's OK. v2's earlier fit was 72% at 6.44 passes; G198 reached 205/209 at 6.44.
  - Pre-register: the rule uses training data only, so it is clean. Early checkpoints are not annealed, which is accepted and disclosed.
- **Cost by analogy with JM:**
  - JM per seed: 334 updates in ≈ 1,070 s of training (≈ 3.2 s per update), on an estimated ~4M prompt tokens over its 2 epochs (my estimate from ~600-token growth rows and ~1,000-token CP rows); container ≈ 1,760 s ≈ $2.3, so H100 ≈ $4.7/h.
  - V3: ≈ 20M prompt tokens per pass → ≈ **1.5 h ≈ $7 per pass**, scaling by tokens, since rows are longer. This assumes JM's tokens/s holds at 2–3k-token rows; W8 measures it in the dry tokenization.
  - 3 passes ≈ $21. Stopping at 2 passes ≈ $14.
  - Plus the probes (5 × ~3 min ≈ $1.2), the open held-out eval (≈ $4 vLLM) and the existing dev eval (≈ $0.8).
  - **One seed ≈ $15–25.** Seeds 2–3 for 3-seed reporting, if V3 ships: +$13–20 each at the chosen pass count.
  - About $15 of the $60 cap is left after JM-R, so **D3 is needed**.
- **Levers if the budget is short:**
  - kill 600 → 300 episodes (−2.4M tokens/pass);
  - v2 rows capped at 2,000 tokens;
  - checkpoint selection capped at 2 passes.
- **Ordering.** No training starts until G0–G7 pass, the prereg is hashed, and the sealed set is stamped.

## 6. Work breakdown (parallel builders) and critical path

**Shared contract (W0) first.** Everything writes under `assay_lab/v3/`, imports `v3/guard.py`, emits the episode schema below and is run with `python3 -I -B` under `systemd-run --user` with MemoryMax.

```
{"episode_id", "family", "env": "<name>@<sha>", "split": "train|ho_open|ho_sealed",
 "units": {"source","lab","cell_line","compound":[...],"plate":[...],"table_id","cluster"},
 "public": {...exact frozen-env public case...}, "hidden": {...},
 "claim_spec": {...formal semantics...}, "string_ids": [...],
 "axes": {"claim_type","operator","verdict","schema_id","column_order","n_rows","plan_shape","n_actions","nulls"},
 "trajectory": [...oracle actions...], "oracle": {"strict": true, ...},
 "generator": {"name","seed","code_sha256"}}
```

| Task | Inputs | Outputs | Acceptance | Agent-h |
|---|---|---|---|---:|
| **W0 Contract + ledger + guard** | this doc; D1/D4/D5/D6 answers | `v3/contract/schema.json`, `validate.py`; `v3/ledger/units.json` (every unit → one label); `v3/guard.py` + selftest; `v3/strings/{registry.jsonl, allowlist.yaml}`; quota table | every unit of the 4 families assigned; the guard refuses every deny-list pattern in its selftest; the validator rejects a malformed episode | 2 |
| **W1 Growth generator** | BRCA `grvalues.csv` and `protocol.json`; Centers 2–5 CSV; center-1 workbooks (HO only); frozen `growth.py` (imported, `-B`); `scratch/growth_proto.py` | `v3/growth/{train,ho_open,ho_sealed}.jsonl` | G0 100%; 12 cells × ≥ 150 train episodes; ≥ 50 in each class-B state; ≥ 600 train column orders, none in the held-out class; G1a; G7 | 3 |
| **W2 Wording pipeline** | formal semantics per claim type; protected-text list; the cleared Nebius model, *if* the parallel lane clears one; D2 ruling | `v3/strings/{train_pool, eval_pool}.jsonl` with authors; `rerender.py` applied to all families' episodes | equivalence: every growth sentence agrees with its intent on the 2,785-point PARA grid, via two independent formula translations; CP/v2 via spec checker; G1b; G5. **Deadline Dec 5 14:00.** Fallbacks in order: (i) the D2(b) ruling allows agent-written frames; (ii) allowed frozen strings only, with the writeup saying class A is not addressed | 3–4 |
| **W3 CP generator** | a *copy* of `cellpainting/code/` in `v3/cp_build/`; train caches; `proofs.py`; D6 plates (download if approved) | `v3/cp/*.jsonl`; `action_roles.json` (decisive vs orientation per action) | seeds 6–9 with ids `v3tr_p*`; G0; G3 (13 actions, with roles listed); trap ordering ≥ 25%; G6 CP render parity proven; no eval-partition compound in train | 4 |
| **W4 v2 generator** | copy of `v2/code/`; BRCA; a new `canon_cp_train` from `cache_train`; Centers 2–5 (train); a **new `canon_center1`** from the center-1 workbooks (HO only, needs `openpyxl` via `uv run --with`); NCI-60 feasibility (download approved; record URL + sha256) | `v3/v2/*.jsonl` including the 2×2 HO cells | TREND, CONSISTENCY and AT_LEAST_K implemented on BRCA; multi-route oracle plans; groupby ≥ 20%, inspect ≥ 25%; Center-2 and fixed-dose cues broken (G7 hidden-field passes); G0 | 4 |
| **W5 Kill mechanics** | copy of `v2/kill/code/`; ledger | `v3/kill/*.jsonl` | M1, M2, M4 and M3-growth-QC regenerated on train units; M1 budget binds in ≥ 25% of items; M2 forces a choice between parts in ≥ 25%; every row ≤ 3,072 tokens; a same-condition dedup **in code** (today it is prose only); G0 | 2.5 |
| **W6 Gate runner** | rigor kit (imported read-only); Halo `deduplicate_dataset.py` (in the image) | `v3/gate/run_gates.py` → `GATES.json`; `ledger_check.py`; the provenance and render-parity checks | runs G0–G7 end to end on prototype outputs by Dec 5 10:00, then on the full build; fails loudly; selftest with one planted violation per gate | 3 |
| **W7 Eval set builder + seal** | HO episodes from W1, W3, W4, W5; W2 eval pool; dev runners | `v3/eval/open/*` (paired renders) and a V3 runner (`assay_lab/eval/runner` style; `run_eval.py` is touched only per D7); `v3/sealed/` + `SHA256SUMS` + stamp | per-family files ≥ 20 items; sizes as §4; the sealed write prints counts only; a CPU replay of the oracle on open sets scores 100% | 2.5 |
| **W8 Integration + training package** | all train episodes; JM recipe; Halo docs | `v3/train/v3_sft.jsonl` (+ per-family manifests, token counts); recipe YAML; train-fit probe (400); `PREREG_V3.md` + sha; Modal run spec (not launched by builders) | G6 (length, zero filtered, render parity); exposure floors met at ≤ 1 pass; token totals within ±15% of §2.1; a dry tokenization of all rows | 3 |

**Critical path to a trained checkpoint by Dec 7** (needs D1–D7 tonight):

1. **Dec 4 evening:** the user answers D1–D7. W0 (2 h).
2. **Dec 5, 00:00–10:00:** W1, W3, W4 and W5 run in parallel (2.5–4 h each); W6 is built against prototypes; W2 runs alongside, pending clearance.
3. **Dec 5, 10:00–14:00:** W7 and W8; full gate run; fix loop. **Hard stop for W2 at 14:00**, after which its fallback applies.
4. **Dec 5, ~15:00:** prereg hashed and the sealed set stamped. **Launch seed 1 on Modal** (≤ 4.5 h with saves and probes).
5. **Dec 5, ~20:00:** checkpoint selected by train fit. Open held-out eval for base, JM and V3, plus the existing dev sets, plus the G4 suite (~1.5 h).
6. **Dec 6:** ship decision per §4. If V3 ships: seeds 2–3 (~$26–40, needs budget) and the eval command re-timed.
7. **Dec 7:** checkpoint final. The single sealed run (existing finals + V3 sealed) happens once, after the ship decision.

That leaves one full day (Dec 6) for a fix-and-rerun.

## 7. Top risks

1. **Provenance (G5) touches existing data, not only V3.**
   - The growth regular sentences were written by Codex. The CP, v2 and kill templates were written by Claude agents. **The JM-R pool now training on Modal was written by a Claude subagent.**
   - If D2 takes the strict reading, JM-R's data conflicts with the stated rule, and V3 wording depends on a Nebius clearance that does not exist yet.
2. **The judges' near-duplicate method is unknown.** An embedding check on whole prompts may flag any two templated items as near-duplicates. Our defence is disclosure plus G1e's item-level gate, not a guarantee.
3. **Dilution.** v2 and kill take about 66% of tokens. J vs G198 showed that diluting growth exposure costs growth. The exposure floor, the train-fit stop and the ship rule against JM contain this but do not remove it.
4. **One seed, wide intervals.** JM's seeds spread ±3 growth cases, and CP's C seeds ran 145–157. Held-out sets have 6–9 clusters per side. A V3 − JM difference under ~10 pp will read as "within noise".
5. **Cost and time.** One seed is $15–25 and ~4.5 h of wall time, which needs D3. A failed build gate on Dec 5 afternoon pushes the launch into the night.
6. **CP has nothing new on disk.** A clean CP held-out needs a download (D6), and new train seeds mostly re-draw compound subsets, which caps CP's real variety.
7. **The CP render mismatch is unverified.** Training uses single-turn rows; the eval grows a multi-turn chat. If they differ, both JM and V3 CP numbers carry it. W3 and W8 must check.
8. **Dev is already dev-informed** (GAP and V2-DIAG read dev failures), so V3 − JM on dev is not clean. Only the V3 sealed sets and the existing finals are.

---
Finished: see the `date` line appended below.
Finished drafting: `date` = Fri Dec  4 14:08:57 PST 2026
Revised after advisor review (ledger split keys, MCF10A, D3 envelope, ship rule, guard scope): `date` = Fri Dec  4 14:12:13 PST 2026
