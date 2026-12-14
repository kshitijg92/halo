> Reading copy of PREREG_V3T_DRAFT.md. A local path or job identifier was removed. The historical hash refers to the private original. See [the release notes](../../PUBLIC_COPY.md).

# V3T pre-registration (DRAFT)

Drafted Sat Dec 5 2026, 13:45–13:58 PST (`date`), by the V3T build agent; revised after the coordinator's review. **Not hashed and not in force.** The coordinator reviews it,
hashes it and puts it in force.

**The V3T training mix was frozen before any V3T output exists.**
- `v3t_sft.jsonl` (sha256 `437ab428770ba47ad76acb7e04fdb94b211acd6d4b4889a2ffe9ea4a32529b9c`) was written at 13:35:46 PST.
- No V3T training job has been launched, so no V3T checkpoint and no V3T eval output exist.
- What the build read:
  - base Qwen3-8B's outputs on the 3,360 generated candidate items (the targets);
  - none of V3's or JM's outputs, on any set;
  - the A5 600 and the 380 holdout only as item files, to render prompts. The holdout manifest records that it was built after the A5
    main run's V3 outputs on the 600 were read (by the coordinator, not by this build);
  - for cost estimates only: the STEP timing lines (step name, rc, seconds) of completed V3 and A5 job logs, and the per-model
    seconds of the A5 tool-use run; no other log content;
  - directory listings (file names only) under `assay_lab/v3/results/`, `assay_lab/modal/results/{growth,cp}/` (base names) and
    `assay_lab/regress/raw/`, to name the comparators and the IFEval convention; no file there was opened;
  - A5's synthetic dry-run analysis (`analysis__synthetic_dryrun.json`), to check the analyzer copy; `analysis_main.json` was not
    opened.

## 1. What V3T is

V3T is V3 plus tool-use rehearsal. It exists to remove the BFCL tool-use drop measured for V3 under AMENDMENT_V3_A5.
- **Data:**
  - V3's 11,991 SFT rows (`assay_lab/v3/train/v3_sft.jsonl`, sha256 `9eccdd1e…`), byte-identical and in V3's order;
  - plus 1,993 rehearsal rows inserted at seeded positions (seed 20261202), giving 13,984 rows.
  - Each rehearsal row is a tool-use prompt (Qwen3's native tools block, user query) with **base Qwen3-8B's own greedy answer**. A row
    is kept only if that answer agrees with the item's intended answer: a BFCL AST match for call items; no `<tool_call>` and no bare
    JSON for no-call items.
  - Rows by category: simple 199, multiple 299, parallel 299, parallel-multiple 598, no-call 598 (plan shares
    .10/.15/.15/.30/.30).
  - Rehearsal is 7.3% of row tokens.
  - Provenance and the CPU rebuild are in `BUILD.md`.
- **Recipe:** V3's, unchanged.
  - Halo 1.3.0 `scripts/training/sft.py`, LoRA r 16 / alpha 32, lr 1e-4 cosine with 5 warm-up steps.
  - Per-device batch 4 × gradient accumulation 4 (effective 16), max length 3,072, seed 20261202.
  - Completions-only loss on `overnight_assay/chat.jinja`.
  - The YAML is asserted equal, key for key, to V3's trainer config, except data and steps (`spec_train_v3t.meta.json`).
- **Steps:** `schedule_v3.plan(13,984)` gives 874 updates per pass and **2,622 steps = 3.0 passes**.
  - Checkpoints at 437, 874, 1311, 1748, 2185 and 2622.
  - **The checkpoint is 2622 (the last), with no selection.**
- **Seeds:** one, 20261202.

## 2. Frozen inputs

| File | sha256 |
|---|---|
| `tooluse_fix/v3t_sft.jsonl` (13,984 rows) | 437ab428770ba47ad76acb7e04fdb94b211acd6d4b4889a2ffe9ea4a32529b9c |
| `tooluse_fix/rows/tooluse_rehearsal.jsonl` (1,993 rows) | 0ccde9cbacaa0592cf0c00bfb7b3bc3cf247aad537804ec4707e8f4eb7556f6e |
| `assay_lab/v3/train/v3_sft.jsonl` (V3 part) | 9eccdd1ea39a9dc9ed80d07b6d248df5e41c57bc6255474bcd1e7a1d16e1c5ea |
| `tooluse_fix/train/qwen3-8b-assay-v3t-lora.modal.yaml` | e396b4a4d0ea91241aa79e9ac8b796bf1c0c24180502b7f3e85e0f4a8e8dc09a |
| `tooluse_fix/spec_train_v3t.json` | 35b49259d6a7850a28b8465359183f73992482444a6a3468c3522ef6634c7aae |
| `tooluse_fix/eval/spec_eval_v3t.json` | 755bc424c470fc10960d3aafb1ba190e8b6826926118a52c85ff0b670c98837e |
| A5 600 items `regress/tooluse/items/bfcl_tooluse.jsonl` | 2f2abf27abd52b9465375c7f52c03ed1647d8785ad22176d71300277d1389f68 |
| Holdout 380 `regress/tooluse/holdout/bfcl_tooluse_holdout.jsonl` | a8c2f11eb7e42e5a9807511c8d75bc3d3e9e8087927a6f505a7b40013e9f1ae5 |

**V3 comparator pins (set).** `ship_rule_v3t.py` `COMPARATOR_PINS` holds these, computed by the coordinator with ship_rule_v3's own
formulas: file sha256 for the growth, open and GH-I files, and `load_cp_dev`'s manifest sha256 for the 320 CP dev member files. A
mismatch forces `ship_v3t: false`.

| Comparator (V3 seed 1, checkpoint-2250) | sha256 |
|---|---|
| growth dev challenge `results/dev/growth/V3_s20261202_A_challenge.jsonl` | 0008bb8e65df15d0576061341554cab05af8e77b2935f6253204db2706eff701 |
| CP dev manifest `results/dev/V3_s20261202_A_dev/` | c1db42dcc300c3fdf4eda3e30d34f061f0b3eda1600d1dc003a82e751577debb |
| open growth `results/open/V3_s20261202/V3_s20261202_sel__growth__growth.jsonl` | 82d0c47f13e8aff93a50e77e488cc91ad30a7ffa87793cc4cde8a449ed8e4daa |
| GH-I `results/indep/V3_s20261202/V3_s20261202__growth__growth_indep.jsonl` | 0d8e9a0520f2a7afc3de5f129bf2d01edc7f4ad60d98fd7cf0e44eb905cc7919 |

The first three equal the `inputs_sha256` recorded in `SHIP_RULE_V3_s20261202.json`. The GH-I file had no earlier recorded hash and is
pinned in its state of Dec 5 (mtime 11:47).

The code files (`ship_rule_v3t.py`, `eval/*.py`) are hashed by the coordinator together with this file. `V3T_SFT_MANIFEST.json`
records a build date, so it is identified by its `sha256` field, not by its own hash.

## 3. Training (prepared, not launched)

- **Launcher:** `launch_train_v3t.sh`. It re-checks every pin, then runs `lab_v3.py::job` with app `assay-lab-v3-tooluse-fix-train` and
  label `v3_tooluse_fix_train_v3t`, which the spend guard counts.
- **Steps:**
  1. `train_v3t_check.py pre` checks the data sha, the row count and the schedule, and that the output dir is empty.
  2. The literal `python scripts/training/sft.py <yaml>` runs in /workspace.
  3. `train_v3t_check.py post` checks finite adapters and every planned checkpoint, then writes
     `/vol/runs/V3T_s20261202_meta/train_summary.json`.
- **Estimate:** V3 seed 1's measured 8,086.8 s, scaled by padded tokens (×1.1235), gives about 9,085 s of training and **about
  $11.53**. The step limit is 11,400 s.

## 4. Evaluations (one GPU job after training; prepared, not launched)

`eval/launch_eval_v3t.sh` runs `eval/spec_eval_v3t.json`, built by `eval/mkspec_eval_v3t.py` from the frozen manifest, on one H100 with
app `assay-lab-v3-tooluse-fix-eval` and label `v3_tooluse_fix_eval`. Every V3T step names `/vol/runs/V3T_s20261202/checkpoint-2622`
explicitly. Outputs go under `/vol/out/v3/tooluse_fix/eval/`.

| # | Step | What | Expected | Limit |
|---|---|---|---:|---:|
| 0 | `eval_v3t_check.py` | checkpoint-2622 is the last checkpoint: summary max/global step, 3.0 passes, highest on disk, norms. If not, the job stops. | 20 s | 300 s |
| 1 | `gen_tooluse_v3t.py` | base, V3T and V3 (checkpoint-2250) on the A5 600 and the 380 holdout. Base and V3 on the 600 are reruns, so all arms pair within one container. | 620 s | 1,800 s |
| 2 | `run_growth_eval.py --layout challenge` | growth dev challenge, as V3's spec step, label `V3T_s20261202_A` | 40 s | 300 s |
| 3 | `run_cp_eval.py --set dev` | CP dev (320 members, 160 pairs), as V3's spec step; out dir `…/cp/V3T_s20261202_A_dev` | 205 s | 400 s |
| 4 | `run_v3_eval.py` open growth | GH-L and GH-X, as V3's open step; stall 1,200 s per A3 | 200 s | 1,170 s |
| 5 | `run_v3_eval.py` GH-I | `v3/indep/growth_indep.jsonl`, as `indep/spec_indep_eval.json` | 75 s | 1,200 s |
| 6 | `g4_regress_v3.py gen` | G4 (MMLU, ARC, GSM8K, IFEval; 400 each), as V3's spec step | 450 s | 2,700 s |

- **Expected time** comes from the measured STEP times of V3's own jobs; cost is at $4.395/h plus 90 s per container.
  - Expected: 1,610 s, **about $2.08**.
  - Worst case, every step at its limit: 7,870 s, $9.72.
- **IFEval scoring** is one Modal CPU job with the unchanged `lab_regress.py::score_ifeval`: lm_eval 0.4.13, under $0.05.
- **Tool-use generator** (`gen_tooluse_v3t.py`). It is a copy of A5's `gen_tooluse.py` that takes the sets and models as arguments.
  - Its local render reproduces A5's expected prompt sha for the 600. The holdout's expected sha is `ee3f71fc…`, with max prompt 971
    tokens (`eval/RENDER_LOCAL_EVAL.json`).
  - The 600's batch plan equals A5's.
  - Model order is base, V3T, V3, so the cost rule can only skip V3.
  - A CPU mock test passed (`eval/tests/mock_gen_tooluse_v3t.py`).
- **Base arms.**
  - The tool-use base arm runs in the same container.
  - G4's base arm is the REGRESS main run, as for V3's rule 3; base is not regenerated.

**V3 comparators.** These are V3 seed 1's pre-registered outputs. This build named them and did not open them.
- growth dev challenge: `assay_lab/v3/results/dev/growth/V3_s20261202_A_challenge.jsonl`
- CP dev: `assay_lab/v3/results/dev/V3_s20261202_A_dev/` (320 member files, phase `V3_s20261202_A_dev`)
- GH-L and GH-X: `assay_lab/v3/results/open/V3_s20261202/V3_s20261202_sel__growth__growth.jsonl` (+ `.summary.json`)
- GH-I: `assay_lab/v3/results/indep/V3_s20261202/V3_s20261202__growth__growth_indep.jsonl` (+ `.summary.json`)
- G4, descriptive only: `assay_lab/v3/eval/g4/g4_V3_s20261202.json`

These are outputs of V3 checkpoint-2250, the checkpoint seed 1's rule chose (AMENDMENT_V3_A4). Their sha256 are pinned (§2).

**Base comparators (reported only, §5).** Also named and not opened by this build:
- growth dev challenge: `assay_lab/modal/results/growth/base_A_challenge.jsonl` (label `base_A`)
- CP dev: `assay_lab/modal/results/cp/base_A_dev/` (phase `base_A_dev`)
- GH-L and GH-X: `assay_lab/v3/results/open/base/base__growth__growth.jsonl` (label `base`)
- GH-I: `assay_lab/v3/results/indep/base/base__growth__growth_indep.jsonl` (label `base`)

## 5. Ship rule

**V3T ships instead of V3 iff (a), (b), (c) and (d) all hold. Otherwise V3 ships with the tool-use drop disclosed, and V3T is
reported.** Any missing, unreadable or malformed input fails its gate closed. Every bound passes at exactly 0 (a gate fails iff the
upper bound < 0). Computed by `ship_rule_v3t.py`.

- **(a) Tool use.** On **both** the A5 600 and the 380 holdout, each set separately, **both** of:
  - the 95% upper bound of V3T − base on **overall AST accuracy** is ≥ 0 (500 and 280 items, equal category sizes);
  - the 95% upper bound of V3T − base on **irrelevance (no-call) accuracy** is ≥ 0 (100 items in each set; correct = no decodable
    function call). "Always acting" was half of the A5 diagnosis, and 30% of the rehearsal targets it.
  - Statistic: paired item bootstrap, B = 10,000, a fresh `numpy.random.default_rng(20261204)` per set, percentile interval. The index
    matrices are drawn in the order overall, simple, multiple, parallel, parallel-multiple, irrelevance, as `analyze_tooluse.py`. On
    the 600 this reproduces A5's statistic exactly, checked on A5's synthetic dry run (`eval/tests/test_analyze_equiv.py`). The
    irrelevance bound uses the irrelevance row of the same index matrices; the draw order is unchanged.
  - Base or V3T missing, or an invalid adapter, fails.
  - Reported, not gated: the four AST categories, V3 − base (the same-container rerun) and V3T − V3, on overall AST and irrelevance.
- **(b) G4.** V3's rule 3, unchanged (`ship_rule_v3.rule3`), on `g4_V3T_s20261202.json`: on MMLU, ARC, GSM8K and IFEval prompt-strict,
  no distinguishable drop vs base.
  - Paired item bootstrap, B = 10,000, rng 20261204; fails iff the 95% upper bound < 0.
  - A missing benchmark fails.
- **(c) Task sets.** The 95% upper bound of **V3T − V3** is ≥ 0 on each of five sets:
  - **growth dev challenge:** 56 cases, clustered by dev hidden;
  - **CP dev:** 160 pairs, a pair strict iff both members are strict;
  - **GH-L and GH-X:** open growth, eval wording, 300 each, hidden clusters;
  - **GH-I:** 288 episodes, cell-line clusters.

  Statistics:
  - The first four use `ship_rule_v3.py`'s statistic, imported unchanged: a paired cluster bootstrap, B = 10,000, a fresh
    `numpy.random.default_rng(20261204)` per comparison, `integers(0, K, size=(B, K))`, numpy percentile 2.5/97.5.
  - GH-I uses `analyze_indep.analyse`, imported unchanged: a paired cluster bootstrap, B = 10,000, `random.Random(20261204)`,
    order-statistic interval. The roles are base := V3 and V3 := V3T, so its V3 − base row is V3T − V3.
  - This is a non-inferiority-to-V3 reading on every set. V3's own GH-L criterion (a gain over JM) is not reused.
- **(d) Checkpoint.** The final checkpoint, 2622 = 3.0 passes, is evaluated with no selection. The following must all name
  `/vol/runs/V3T_s20261202/checkpoint-2622`, with the norms of the training record:
  - the mix manifest;
  - `train_summary.json`;
  - the in-container `CHECKPOINT_V3T.json`;
  - the eval spec;
  - each fetched artifact's own adapter record: tool-use and G4 `validity.json`, the open and GH-I summaries, the growth meta argv
    and the CP invocation argv.
- **Labels.** These are pre-registered: `V3T_s20261202`, `V3T_s20261202_A`, `V3_s20261202_A`, `V3_s20261202_sel` and `V3_s20261202`.
  Any override forces `ship_v3t: false`.
- **Reported, not gated: V3T − base on the five task sets.** The ship-rule output carries V3T − base on growth dev challenge, CP dev,
  GH-L, GH-X and GH-I, with the same statistics as (c) (criterion "descriptive"), from the base comparators named in §4, passed as
  the optional arguments `--base-growth-dev`, `--base-cp-dev`, `--base-open` and `--base-indep`. A missing or unreadable base file is
  recorded as unavailable and fails no gate.
- **Fallback, when any gate fails.** V3 ships unchanged. The writeup discloses the tool-use drop, using the A5 numbers and this run's
  same-container V3 − base rerun on the 600 and the holdout, and reports V3T's full result as a negative or partial fix.
- **External blocker.** Any blocker outside these rules that applies to V3 also applies to V3T, because V3T contains V3's rows
  unchanged. External blockers are not evaluated here. (AMENDMENT_V3_A1 A1.4, the M1 template question, was closed on Dec 4 at 19:21,
  log row 93.)

**Tests.** `tests/test_ship_rule_v3t.py` runs on synthetic inputs only, and asserts that the rule read only files under its synthetic
directory plus the pinned episode files, the mix manifest and the spec. The ship rule runs through a wrapper that replaces
`COMPARATOR_PINS` with the synthetic comparators' sha256, so the gates run with the pins matching. It covers eleven cases:
- identical vectors: every bound is exactly 0, including irrelevance, and all pass;
- better: ship, with the reported V3T − base rows present on all five sets;
- growth worse: (c) fails;
- tool-use drop on the holdout only: (a) fails;
- irrelevance drop on the 600 only (V3T calls a tool on every no-call item; AST unchanged): (a) fails;
- IFEval missing: (b) fails;
- an artifact naming checkpoint-2185: (d) fails;
- GH-I file missing: (c) fails closed;
- base comparators missing or not given: the reported rows are unavailable, and ship stays true;
- a label override: ship is forced false;
- the real pins with synthetic comparators: every gate passes, four pin mismatches force ship false.

## 6. After the eval job (local; the commands are also in `eval/spec_eval_v3t.meta.json`)

1. **Fetch** `out/v3/tooluse_fix/eval` to `tooluse_fix/eval/fetched/`, and `runs/V3T_s20261202_meta` to `eval/fetched/V3T_meta/`.
2. **IFEval.** The path is absolute, so `REG/'raw'/run` resolves to it, and the scores are written into this lane:

   ```
   cd assay_lab/modal && APP=assay-lab-regress-v3t-ifeval modal run lab_regress.py::score_ifeval --run /workspace/participant/halo-assay-investigator/assay_lab/v3/tooluse_fix/eval/fetched/regress
   ```

   **Pre-registered fallback** (using it is not an amendment). If the absolute `--run` path fails on Modal, fetch into V3's
   convention and run with the relative name:

   ```
   modal volume get assay-lab-dec04 out/v3/tooluse_fix/eval/regress /workspace/participant/halo-assay-investigator/assay_lab/regress/raw/main_v3t/ --force
   cd assay_lab/modal && APP=assay-lab-regress-v3t-ifeval modal run lab_regress.py::score_ifeval --run main_v3t
   ```
3. **G4 score** (agentenv python). Primary:

   ```
   g4_regress_v3.py score --label V3T_s20261202 --raw /workspace/participant/halo-assay-investigator/assay_lab/v3/tooluse_fix/eval/fetched/regress --run main_v3t --g4-dir /workspace/participant/halo-assay-investigator/assay_lab/v3/tooluse_fix/eval/g4
   ```

   After the fallback, it reads from `regress/raw/main_v3t` instead:

   ```
   g4_regress_v3.py score --label V3T_s20261202 --raw /workspace/participant/halo-assay-investigator/assay_lab/regress/raw/main_v3t --run main_v3t --g4-dir /workspace/participant/halo-assay-investigator/assay_lab/v3/tooluse_fix/eval/g4
   ```
4. **Tool-use tables:** `eval/analyze_tooluse_v3t.py --raw eval/fetched/tooluse --run v3t --set both --v3t-adapter /vol/runs/V3T_s20261202/checkpoint-2622`.
5. **Ship rule** (agentenv python, from `tooluse_fix/`):

```
ship_rule_v3t.py --out SHIP_RULE_V3T.json --manifest V3T_SFT_MANIFEST.json \
  --train-summary eval/fetched/V3T_meta/train_summary.json --checkpoint-json eval/fetched/CHECKPOINT_V3T.json \
  --eval-spec eval/spec_eval_v3t.json --tooluse-raw eval/fetched/tooluse \
  --g4-json eval/g4/g4_V3T_s20261202.json --g4-validity eval/fetched/regress/validity.json \
  --v3t-growth-dev eval/fetched/growth --v3-growth-dev ../results/dev/growth \
  --v3t-cp-dev eval/fetched/cp/V3T_s20261202_A_dev --v3-cp-dev ../results/dev/V3_s20261202_A_dev \
  --v3t-open eval/fetched/open/V3T_s20261202 --v3-open ../results/open/V3_s20261202 \
  --v3t-indep eval/fetched/indep/V3T_s20261202 --v3-indep ../results/indep/V3_s20261202 \
  --base-growth-dev ../../modal/results/growth --base-cp-dev ../../modal/results/cp/base_A_dev \
  --base-open ../results/open/base --base-indep ../results/indep/base
```

If the fetch nests a directory, for example `fetched/eval/…`, adjust the V3T paths accordingly. The V3 and base paths stay as written.

## 7. Cost

| Item | USD |
|---|---:|
| Nebius item generation (spent) | 2.84 |
| Target generation (spent; 591 s wall) | about 0.83 |
| Training (estimate) | about 11.53 |
| Eval job (expected; worst case 9.72) | about 2.08 |
| IFEval CPU checker | < 0.05 |

V3-prefix GPU spend was $56.24 of $95 after the target job (coordinator, 13:34). Projected after V3T: about $70 expected ($56.24 + $11.53 + $2.08); about $81 if every training and eval step ran to its limit
(training 12,300 s of limits = $15.13, eval $9.72), still under the $95 cap.

## 8. Known limits (stated before any result)

- **Power.** Gates (c) and (a) are non-inferiority checks against an upper bound. On small sets, the growth dev challenge in
  particular (56 cases in a few clusters), the interval is wide, so a real but small loss can pass. The point differences and
  intervals are reported next to each pass.
- **Rehearsal content.** The rehearsal teaches base's own behaviour back to the model. It cannot add tool-use skill beyond base, and
  it carries base's errors only where they agree with the intended answer.
- **Pairing.** Tool-use arms pair within one container. Task-set and G4 comparators come from V3's earlier runs, with the same code
  and decoding in different containers, as in V3's own rules.
- **Agreement filter.** It keeps items base already answers correctly, which biases the rehearsal toward easier items:
  parallel-multiple agreement was 60.2%, simple 89.0%.
- **One seed.** V3T has a single seed. There is no confirmation seed in this plan.
- **Sets V3T does not run.** This plan does not run open kill, open v2 or CP-open on V3T. Every number on those sets, including the
  Baseten panel's comparisons, stays labelled V3. If V3T ships, those sets run on V3T under a separate pre-registration before any V3T
  number is quoted for them. V3's base-relative claims and its 3-seed result do not transfer to V3T automatically.

## 9. Coordinator review and freeze (Sat Dec  5 14:00:12 PST 2026, `date`)

Reviewed and frozen by the coordinator (Claude Opus 5.5, main session) before the training launch. The file keeps its `_DRAFT` name; the content as frozen here is binding, together with every file listed in `PREREG_V3T.sha256`.
- **User approval** (Dec 5 12:38, AskUserQuestion): "Fix it, raise Modal cap +$40". The Claude Modal cap went from $120 to $160; the V3-prefix guard hard stop is $95.
- **Spend before launch:** V3-prefix $56.24 (spend_v3, 13:34); Claude Modal total about $104 of $160. Projected after V3T: about $118 expected, about $129 if every step runs to its limit.
- **Changes made on coordinator review** before freezing:
  - gate (a) also requires the irrelevance (no-call) bound on both sets, because "always calls a tool" was half of the A5 diagnosis;
  - the four V3 comparator pins are set: three equal the `inputs_sha256` in V3's own `SHIP_RULE_V3_s20261202.json`, and GH-I is pinned at its current state (mtime Dec 5 11:47);
  - V3T − base is reported on the five task sets;
  - the IFEval fallback is pre-registered;
  - §8 states that the sets not run here keep their V3 labels.
- **Coordinator's knowledge, disclosed:** the coordinator has read V3's results, including the A5 tool-use drop that motivates V3T. No V3T output exists. The build lane opened no V3, JM or base output.
- **Tests:** the coordinator re-ran `tests/test_ship_rule_v3t.py`; all 11 cases passed.
