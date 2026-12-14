# Data pipeline of the ft-nemotron entry (methods reader, run r3)

This is the code that built the training set `kshgupta1/assay-lab-methods-train-nemotron` (704 rows) and ran the
SCALE-1 test. It is the code as it ran. Paths inside the scripts point at the lab's working folders, so the scripts
document each step; they do not run end to end from this folder. The full training set is on the Hub, so you do not
have to rebuild it to retrain: `competition/assay_lab/train/methods-lightning-r3.yaml` loads it directly.

Every script is CPU-only unless it says otherwise, and every Python script is run as `python3 -I -B`.

## Steps, in order

1. **Papers** (`corpus2/code/`): Europe PMC REST search for open-access articles that report a growth or viability
   assay on cancer cell lines (`search.py`), a deterministic sample (`candidates.py`), the full-text XML fetch
   (`fetch.py`, `../fulltext/ncbi_fetch.py`) and a frozen manifest of what was fetched (`freeze.py`).
2. **Claims** (`corpus2/code/`): claim units (one sentence or one table row) from the full texts (`units2.py`), then
   field extraction by `openai/gpt-oss-120b` on Nebius Token Factory (`nebius_corpus2_modal.py`, driven by
   `extract_loop.py` and `../extract/run_extract.sh`, with a hard spend stop), parsed into claim rows by `parse_claims2.py`.
3. **The task** (`gateA_methods/`): the fixed input builder that picks Methods passages for a claim (`build_inputs.py`),
   the prompts (`build_prompts.py`), the reply parser (`parse_m.py`) and the fixed rule that turns seven protocol fields
   into one decision (`rule_m.py`). Every later step reuses these files unchanged.
4. **Pools and teacher sample** (`corpus2_pool/`, `methods_dev/`): claim pools kept apart from the eval papers
   (`corpus2_pool/pool2.py`, `methods_dev/pool.py`), a deterministic teacher sample (`select_teacher.py`), and inputs and
   prompts for it (`build_inputs2.py`, `build_prompts2.py`).
5. **Teacher** (`gateA/baseten/`, `corpus2_pool/`): `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B` on Baseten writes the
   reasoning and the seven fields for each sampled claim (`gatea_baseten_modal.py`, `providers_gatea.py`, with a local
   spend ledger in `ledger.py`); `exec_c2.py` and `teacher_labels.py` turn the replies into predictions and labels.
6. **SFT rows** (`methods_train/`): teacher replies plus inputs become chat rows (`make_sft.py`); run 2a's mix
   (`run2/mix_2a.py`) led to run 2b's rows, and run r3 keeps the run-2b rows whose paper licence is CC BY or CC0, with
   no other change (`run3/filter_open.py`). The Hub form of the 704 rows, with per-row licence and attribution, is built by
   `submit_nemotron/ship/datasets/build_train_dataset.py`.
7. **Training** (`methods_train/configs/`, `methods_train/train/`): the Halo recipe r3 trained with
   (`configs/methods-lightning-r3.modal.yaml`, written by `configs/mkconfigs.py` from Halo's
   `examples/sft/nemotron_h/nemotron-3.5-lightning-ep8-lora.yaml`) and the job that ran it on Halo's
   `hopper-1.3.0` image (`train/lab_train.py`). The submitted recipe,
   `competition/assay_lab/train/methods-lightning-r3.yaml`, differs from it only in the keys listed in
   `submit_nemotron/ship/e3/CONFIG_DIFF.json` (Hub ids, pinned base revision, output folder).
8. **Evaluation**: the eval package is `competition/assay_lab/methods_eval/` (see its `README_EVAL.md`); the runs behind
   `result` in `competition/submission.yaml` are `submit_nemotron/evalrun/` (`driver.py`, `lab_evalrun.py`,
   `summarise_e2.py`, `E2_RESULTS.json`).
9. **SCALE-1** (`scale1/`): the held-out claim set (`build_set.py`), the reference labels from the same Ultra model
   (`nebius/`, `teacher_round.sh`), scoring with a paired, paper-clustered bootstrap (`score_scale.py`) and the post-hoc
   analysis of unreadable replies (`posthoc_invalid.py`). Results: `RESULTS_SCALE1.md`, `SCORE_SCALE.json`,
   `POSTHOC_INVALID.json`.

## White Circle checks (not on the shipped path)

Neither r3's training data nor its eval used White Circle. These files are the White Circle checks behind the entry's
partner section:

- `sftv2/`: a pre-registered calibration of a White Circle policy ("a stated field value contradicts its own quote")
  on 80 checks: 40 teacher answers from r3's training rows and the same 40 with one value edited against its quote. The
  verdict rule is `wc_calib.py`, the policy is `wc/wc_policies.json` and the Halo reward block is
  `wc/wc_score.template.yaml`. The first run's driver also launched other jobs and is not on this branch.
  `cleanup/wc_rerun.py` ran the paced rerun (a dated deviation, `cleanup/DEVIATION_WC_RERUN_2026-12-10.md`).
  `cleanup/compare_runs.py` wrote `cleanup/RERUN_COMPARE.json`. The published `wc_rerun.py` drops two lines that
  checked the local Modal CLI profile, so it differs from the copy hashed with that note.
- `whitecircle_dec3/`: the first grader test (Dec 3), on 8 labelled decisions of an earlier growth-table task
  (`grade.py`, `calibration.py`, `usage.py`, policy `assay-policies.json`).

## Data sources and licences

- Paper text: Europe PMC open-access full-text XML. The training set holds only rows on CC BY or CC0 papers; each row
  carries its paper's licence, licence URL and attribution.
- `openai/gpt-oss-120b`: Apache-2.0. `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B`: OpenMDW-1.1, which places no
  restriction on outputs.
- **Correction (Dec 10):** three pipeline files name the teacher's licence as the NVIDIA Open Model License
  (`corpus2_pool/teacher_labels.py:29`, the `GENERATED_WITH` string; `methods_train/baseline/mkspec_baseline.py:40`;
  `methods_train/configs/mkconfigs.py:57`). Its Hub card's terms are OpenMDW-1.1. The code is left as it ran.
- The scripts call external services only through the transports named above. API keys were held as platform secrets
  and are not in this repository.
