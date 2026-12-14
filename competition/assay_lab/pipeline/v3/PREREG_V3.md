# V3: retrained Assay Lab adapter on the V3 dataset (pre-registration, seed 20261202)

- **Author:** the V3 build driver, a Claude Opus 5.5 subagent.
- **When:** `date` read **2026-12-04 19:09:35 PST** when this text was finished. The hash and its time are in `PREREG_V3.sha256`.
- **Scope:** one training run, seed 20261202, on Modal per the run spec below. It is **not launched by this agent**; the coordinator decides the launch.
  - No final data (`final_*` files or `final/` directories) has been opened, uploaded or scored.
  - The CP final template module (`cellpainting/code/templates_final.py`) was imported once by the driver inside the sealed guard for the G1b hash compare, with counts only printed (§7). The design-phase `head` exposure is listed in §1.
  - The V3 sealed set is stamped and has not been looked at (§6).
- **No V3 results exist.** No V3 training or V3 model evaluation has run. The only executions on V3 data were:
  - CPU oracle replays (scripted, no model), which score 100% strict on every train, open and sealed file;
  - tokenizer counts;
  - Nebius calls that generated and checked wording (§7).

## 1. Disclosures (before any V3 result)

- **The design is informed by dev results.** V3 follows from JM's dev failures (`assay_lab/eval/GAP_ANALYSIS_JM.md`) and the JM-R dev results (`assay_lab/jmr/JMR_RESULTS.md`; for example the "either" supervision imbalance). Every existing-dev number below is a tuned-on-dev reading. **The clean evidence is the V3 open held-out sets (§5.2), the sealed sets and the single locked final run.**
- **What the V3 agents saw:**
  - The designer read the 4 dev challenge sentences (`design.json`).
  - During design, an inventory agent saw three CP final-template sentences through `head`. They were not relayed.
  - Builders and the gate read the protected dev wording (growth dev paraphrases, CP dev templates and paraphrases, v2 test and ext claims) **programmatically**, for overlap checks only.
  - W5 loaded old v2 kill items whose M2–M4 tables came from CP dev data. It printed lengths only and reused none.
  - W4b printed about 60 raw NCI-ALMANAC lab-1A rows before its split existed. The 14 plates among them that fell into the sealed half were dropped; ALMANAC is not used in this seed anyway.
- **Process slips, all without content exposure:**
  - W1 tried to grep a transcript under `~/.claude`. It was blocked and nothing was read.
  - W4 created and immediately deleted a `.pyc` in the read-only `assay_lab/v2/code/__pycache__`.
  - Some ad-hoc `python3 -c` checks (W4b, W8a, W7) ran without `-I` or the guard. They read only non-denied project files.
  - The guard refused 3 directory opens: W7's cleanup of its own replay work directories under `v3/sealed/`. These were directory paths only, no file content. The driver acknowledged them in `gate/guard_refusals_ack.jsonl`.
- **Kill protocol text:** M1's protocol documents are assembled in code from short agent-written section templates: 36 registry entries, `kind` protocol, author `agent-code:claude` (19 frozen from the earlier v2 kill code, 17 new). These count as D2 agent templates, not as bulk-generated protocol documents. This reading is the driver's and is flagged for confirmation.
- **Wording provenance** is detailed in `GENERATION.md`:
  - The bulk paraphrases come from Nebius `Qwen/Qwen3-30B-A3B-Instruct-2507`, with `openai/gpt-oss-120b` as a checker only.
  - Agent-written templates (≤12 per cell per builder) and the **JM-R pool** (71 sentences written by a Claude Opus 5.5 clean-room subagent; provenance in `assay_lab/jmr/pool/PROVENANCE.md`) are disclosed as agent work. The user approved them in the D2 answer at 14:15 PST, "Templates OK, bulk via open", whose question named this pool. They word 494 of the 2,400 growth train claims.
- **Build-rule changes made by the driver before any result**, each logged where it was made:
  - `contract/quotas.json` `_changes`: growth class-B and plan-shape minimums are now set by the OR/AND-discriminative rule; a CP verdict-share exception matches JM's CP training mix (40.6/40.6/18.8%); an optional ALMANAC cell was added and not used.
  - Gate code: G7 reads that exception; G2 accepts acknowledged refusals only; G1c judges held-out case content, not shared template text; G6 checks W8's exact token and parity files; and the CP training rows are the files G1d and G3 judge.
  - The G4 scorer applies the REGRESS reading (§5.3).
- **Limits of the open sets, known before results:**
  - **Growth OR/AND content is thin.** The open growth set measures OR/AND weakly:
    - GH-L both × refuted has no pass-then-fail evidence.
    - The either × supported patterns (time-zero only / vehicle only / both) are 10/3/12 on GH-L and 8/10/7 on GH-X.
    - OR/AND behaviour is therefore read mainly from the dev challenge and paraphrase sets, which are dev-informed.
  - **Growth renders differ in claim wording only.** Both use held-out-class column orders, so the planned layout contrast is not part of the pairing.
  - **v2 rule-line wording shifts.** v2 train prompts use 10 freshly worded rule-line variants, while the held-out episodes keep the frozen v2 rule lines. Both VH renders carry this shift.
- **Shared units with the finals** (D4, disclosed):
  - The BRCA lines shared with the growth final stay in training.
  - Line names shared across sources are listed in `ledger/units.json`, which also holds the shared exceptions.

## 2. Arm: V3, seed 20261202

**Recipe.** JM's recipe, unchanged except for the data and the schedule:

- Halo 1.3.0 (the JM image) and Qwen3-8B (`/vol/qwen3-8b`, the same weights);
- `overnight_assay/recipe.yaml` (sha256 ed5159d1…) read unchanged, except dataset, output_dir, seed and max_length 3,072;
- LoRA r 16, alpha 32, 7 projections;
- lr 1e-4, cosine schedule, 5 warmup steps;
- per-device batch 4 × gradient accumulation 4 = 16;
- completion-only loss, bf16, `chat.jinja` (sha256 ff1dfe03…) with an empty think block.

**The schedule change** (`train/train_halo_v3.py`, sha256 bd1be1f1…; it is a copy of `modal/train_halo.py` (sha256 52146005…), and the diff is in `train/TRAINER_DIFF.txt`):

- the cosine schedule spans **3 passes**: 750 updates per pass, `max_steps` 2,250;
- checkpoints are saved every 375 steps (save_total_limit 7);
- the run asserts at the end that every checkpoint exists.

**Data.** `train/v3_sft.jsonl` (sha256 9eccdd1e…16e1c5ea): **11,991 rows**, each once per pass, in a family-interleaved order with seed 20261202. That is 15.85M tokens per pass, counted exactly with the Qwen3-8B tokenizer and Halo's row rendering, which was validated 32/32 against JM's collator dump.

| Family | Episodes | Rows | Mean / max tokens | Token share | Source episodes (W2 train-wording render) |
|---|---:|---:|---|---:|---|
| growth | 2,400 | 5,840 | 621 / 869 | 22.9% | `wording/rendered/growth_train.jsonl` fe36e77d… |
| Cell Painting | 1,200 | 3,951 (60 exact duplicates and 42 conflicting first-turn rows dropped; see note) | 1,970 / 2,315 | 49.1% | `wording/rendered/cp_train.jsonl` 9a1569cf… |
| v2 tool-menu | 1,600 | 1,600 (multi-turn; 5,294 decisions) | 2,014 / 2,983 | 20.3% | `wording/rendered/v2_train.jsonl` 1e54a8cb… |
| kill mechanics | 600 | 600 (multi-turn; 1,727 decisions) | 2,036 / 2,988 | 7.7% | `wording/rendered/kill_train.jsonl` f47560c9… |

- **Length:** 0 rows over 3,000 tokens, and so 0 over 3,072. Halo drops nothing.
- **Render parity (G6):** every row's context is byte- and token-equal to the real eval rollout under a scripted oracle, and every episode scores strict (`train/PARITY.json`, baa99a26…; run against the W2-rendered inputs).
- **Exposure:** CP reaches JM's floor (1,080 rows × 2 epochs) at 0.55 pass.
- **Conflict rule (note):** after the re-wording, 39 CP first-turn prompts (claim plus fixed description, no data yet) were identical across episodes whose oracle routes start with different valid actions. For each such prompt, `train/render_sft.py` keeps only the rows with the most frequent target (ties broken by smallest target sha256) and drops 42 rows, so that the inferability gate G1d passes.

## 3. Checkpoint selection (training data only)

- **Probe:** `train/probe400.jsonl` (sha256 aa788def…), 100 training episodes per family, stratified by claim type × verdict, seed 20261202.
- **When it runs:** greedy, through `eval/run_v3_eval.py` (sha256 ee57c07a…), at steps 750, 1,125, 1,500, 1,875 and 2,250 (1.0, 1.5, 2.0, 2.5 and 3.0 passes).
- **Rule** (`eval/select_ckpt_v3.py`, sha256 a77eb14f…):
  - choose the **earliest** checkpoint where the probe strict score is **≥ 95% for growth and CP and ≥ 90% for v2 and kill**;
  - otherwise take step 2,250 (3.0 passes);
  - if any family is below 85% at 3.0 passes, report it and do **not** extend training without the user's OK;
  - fail closed if any probe result is missing.
- Early checkpoints are not annealed. This is accepted and disclosed.

## 4. Evaluations (all on the selected checkpoint)

1. **Existing dev sets.** Run exactly as for JM and JM-R (`modal/mkspec.py` growth()/cp(), budget A, unmerged adapter, HF): growth challenge, regular and paraphrase (56 cases each); CP dev (160 pairs) and dev_para.
2. **V3 open held-out sets** (`eval/open/*.jsonl`; `eval/W7_MANIFEST.json` 4424662f…). Each case is rendered twice, in train-pool wording and in eval-pool wording.

   | Set | Cases | Clusters | File sha256 |
   |---|---|---|---|
   | **GH-L**, growth held-out BRCA lines | 300 | 6 lines | growth fd8a020a… |
   | **GH-X**, growth held-out lab (HMS center-1, scientist A) | 300 | 9 plates | growth fd8a020a… |
   | **CH-P**, CP new CPJUMP1 plates | 150 pairs | 3 plate sets; descriptive | cp 3aa00e7f… |
   | **VH**, v2 2×2 (train/held-out operators × BRCA/center-1 sources) | 200 / 200 / 75 / 50 | 21 / 45 / 1 / 1; center-1 cells are point estimates | v2 13a5a2f3… |
   | **MH**, kill M1–M4 | 25 each | 6 / 19 / 6 / 5; descriptive | kill 825533e7… |

   Base, JM s20261202, JM s20261203 and JM s20261204 run on the same open sets in a separate job (`train/spec_v3_open_refs.json`).
3. **G4 regression guard:**
   - The REGRESS items (`assay_lab/regress/ITEMS_MANIFEST.json`) are generated with `modal/gen_regress.py` on the selected adapter and scored locally by `eval/g4_regress_v3.py` (sha256 f321ab75…).
   - Base and JM outputs are reused from the REGRESS main run.
   - IFEval is scored by `lab_regress.py::score_ifeval`.

**Reporting.** Per family and per set, never pooled:

- strict, verdict accuracy, per-class recall, invalid-action rate;
- V3 − base and V3 − JM with 95% intervals: a paired cluster bootstrap over the `hidden.cluster` units, B = 10,000, numpy `default_rng(20261204)`;
- both renders, plus the wording contrast (eval − train wording on identical cases).

The runner prints an inline summary with a B = 2,000 bootstrap. That summary is descriptive only; the ship-rule numbers use B = 10,000 as stated above.

**Ship-rule statistic, pinned before any result:**

- The unit is the per-episode strict outcome (0/1) from `run_v3_eval.py` on the eval-wording render of the set.
- The difference is V3 strict rate − JM s20261202 strict rate, paired by `case_id` (both models run on identical episodes).
- **Bootstrap.** Resample `hidden.cluster` units with replacement (B = 10,000, numpy `default_rng(20261204)`). Within each draw, take every case of the drawn clusters and recompute both rates on the same draw. The interval is the 2.5th to 97.5th percentile of the differences.
- **Code.** The analysis script is written and its sha256 recorded before any V3 or reference result file is read.

## 5. Ship rule (V3 replaces JM only if all three hold)

1. **Existing dev, no regression beyond noise.**
   - Growth challenge: V3 strict ≥ JM 3-seed mean (38.33 of 56) − 2, i.e. **≥ 37 cases**. The noise band is the larger 3-seed range of JM and G198.
   - CP dev pairs: V3 ≥ 153.00 − 6, i.e. **≥ 147 of 160**.
2. **Open held-out:**
   - **GH-L in eval wording:** V3 − JM s20261202 strict has a 95% cluster-bootstrap interval that **excludes 0 on the positive side**.
   - **GH-X in eval wording:** the interval's **upper bound is > 0**.
   - The JM s03/s04 comparisons are reported alongside.
3. **G4 passes.** On each benchmark's primary metric (MMLU accuracy, ARC-Challenge accuracy, GSM8K flexible accuracy, IFEval prompt-level strict), V3 − base must show **no distinguishable drop**, the REGRESS pre-stated reading: the 95% paired item-bootstrap upper bound is not < 0 (B = 10,000, `default_rng(20261204)`). A missing benchmark fails closed. The JM-relative band is a secondary report only.

Otherwise JM ships, and V3's held-out numbers go in the writeup. Seeds 2–3 run only if V3 ships, and only with budget approval.

## 6. Sealed V3 held-out (D1: JOIN; the existing finals stay primary)

- **Location:** `v3/sealed/`, written only inside `guard.sealed_access`, with counts only printed.
- **Counts:**
  - growth 650 (GH-L 250, GH-X 400, from center-1 scientist B only);
  - CP 150 pairs;
  - v2 525;
  - kill 100.
  - Each case has two renders.
- **Checks:** oracle replay 100% strict, 0 ledger violations, 0 content-overlap flags.
- **Stamp:** `sealed/SHA256SUMS` and `sealed/SEALED.stamp`, sha256 **fb84df7352c30fcbd6eab53b0186f500d58571c30da2bd15aecd70c8e5b99f30 (stamp v2; v1 1319b508… was redone before this prereg to move 2 v2 eval-wording renders that were G1b near-duplicates, counts only)**.
- **Use:** it is opened once, in the single locked final run after the ship decision, together with the existing finals. The organizers' eval command keeps its default (D7); the coordinator handles the opt-in `--v3-sealed` flag.

## 7. Build gates and launch package

- **`gate/GATES.json`** (sha256 26e3d3eb…7fe0, run 2026-12-04 19:05:39 PST): `pass_with_pending`, 10 of 11 build-phase gates pass. G1e is proxy-only: 0 train/held-out pairs over 0.95 cosine in every family.
  - G4 is deferred until there is a checkpoint (§5.3).
  - G1e runs only as a proxy; the Halo dedup tool is in the image, and its commands are in `gate/g1e_halo_commands.sh`.
- **Run spec:** `train/spec_v3_s20261202.json` (sha256 23fdaba9…f071d; READY_TO_LAUNCH true). It is run by `train/lab_v3.py`, which is `modal/lab.py` with an 8 h timeout.
  - Steps: preflight → train → 5 probes → select → 5 dev evals → 4 open evals → G4 generation.
  - Estimates: about 4.8 h and about $22.6. The reference job (base + 3 JM seeds on the open sets) is about $22. `train/spec_v3_open_refs_min.json` (base + JM s20261202 only; the ship rule needs only those two) halves that.
- **Nebius** (wording generation and checking): $3.74 of the $10 V3 cap, with every call logged (`wording/nebius_ledger.jsonl`).
