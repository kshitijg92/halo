# halo_rigor

Post-training projects keep failing in the same few ways, and the failures look like wins. In PostTrainBench (arXiv 2603.08640), frontier agents asked to post-train a model sometimes trained on the test set. Halo's own rule for `ft-*` projects is "Your training data must not overlap your eval: the judges check for duplicates and test on fresh items." Our project made quieter mistakes as well. One SFT export gave the same prompt two different targets. A dev file leaked the hidden label through an id field. Two reruns with the same command gave different scores. A decision rule's margin was smaller than seed noise. Two arms were compared at different training budgets. A script already sat at the ceiling the tuned model was chasing. `halo_rigor` is a small checker for these failures. It runs on CPU with the Python standard library and no network, and it reads the files a Halo project already has: recipe YAML, dataset JSONL, Halo's `run.log`, `trainer_state.json`, per-case eval JSONL, and pre-registration documents with their sha256 sidecars. Each check emits JSON plus a markdown section, and each finding carries a stable code. Every check is replayed against the real incident from this project that motivated it.

## Incidents it replays (numbers computed from the files on disk)

| # | incident | check | what the kit reports |
|---|---|---|---|
| A | Oracle SFT export: same prompt, different targets | `leakage inferability` | 1,020 rows; 70 prompts carry 2+ targets (144 rows); prompt-only ceiling 92.9%; 72 of 192 x/y pairs conflict. The executor export that replaced it (1,080 rows) has 0 conflicts. |
| B | Growth paraphrase file leaked intent through `paraphrase_id` | `leakage hidden-field` | `paraphrase_id` predicts the hidden rule for 55/56 held-out cases (chance 17/56, permutation p = 0.005) and spells the label out in 56/56. The shipped file passes. |
| C | Local FP8 evaluation not reproducible | `determinism` | Two reruns with identical argv: strict 1 vs 5, 12/56 identical trajectories. Modal bf16 is deterministic: growth 56/56 identical (0 vs 0), CP 320/320 members identical (8 vs 8). |
| D | Stage 1 gate (C - J <= 4 pairs) inside seed noise | `compare` | J seeds 150/154/156 of 160, C 156 (one seed). Margin 4 < J's seed range 6; the decision flips by seed (-6, -2, 0); cluster+seed bootstrap 95% CI for J - C is [-8.3, +2.0]. |
| E | J vs G compared at unequal training budgets | `compare --meta` | Read from Halo logs: 198 vs 62 optimizer updates, 1,572 vs 492 rows, 109,666 vs 39,164 target tokens, 10.9x the FLOPs, at equal epochs (2). J vs C also differs: 198 vs 136 updates. |
| F | A script already at the ceiling | `baseline-ceiling` | Growth challenge: rules parser 56/56 against best tuned seed 33/56. CP dev: router + executor 160/160 against best tuned 156/160. |
| G | Pre-registration records (found while building) | `prereg verify` | 7 of 13 pre-registrations state a clock time 6-38 min after their real hash time. By file mtimes, CP Stage 0's pinned `baselines.py` and `freeze.py` were edited after the first dev baseline output existed; both edits are disclosed in an erratum. |

`python -m halo_rigor.selftest` runs these replays (skipped if the artifacts are absent) alongside unit and CLI tests. [AUDIT_ASSAY_LAB.md](AUDIT_ASSAY_LAB.md) is the full run of the kit over this project, including what it found that we had not already caught.

## Running it

There is nothing to install: run it from this directory, or add it to `PYTHONPATH`. It needs Python 3.10 or newer. PyYAML is used if present; a small fallback parser handles flat Halo recipes otherwise.

```bash
cd assay_lab/rigor_kit
python3 -m halo_rigor.selftest -q      # 37 tests
python3 -m halo_rigor <check> --help
python3 audit_assay_lab.py             # regenerate AUDIT_ASSAY_LAB.md + audit_assay_lab.json (~40 s)
```

The audit reads files that running jobs may still be writing. If an input is caught mid-write, the run stops with a JSON decode error; rerun it.

Every check prints markdown by default, or JSON with `--json`. `--json-out` and `--md-out` write files. Exit codes: 0 means pass or low-severity warnings, 1 means a medium or high finding, 2 means an input error or a refused sealed path.

Commands below were run from `assay_lab/` with `PYTHONPATH=rigor_kit`. `R` stands for `modal/results`.

**Pre-registration.** `lock` hashes the document (plus any `--pin` files) and records the real clock time in `<doc>.lock.json`. It refuses to overwrite an existing lock. `verify` re-hashes and checks four things: every result file is newer than the lock, no pinned file changed after results existed, a later lock in the chain supersedes earlier pins, and the time written in the document's header is not after the hash time. It also reads existing `sha256sum`-style sidecars.

```bash
python3 -m halo_rigor prereg lock PREREG_X.md --pin code/train.py --pin data/train.jsonl
python3 -m halo_rigor prereg verify eval/PREREG_STAGE1_MODAL_2026-12-04.md --sidecar eval/PREREG_STAGE1_MODAL_2026-12-04.sha256 --results $R/cp
```

**Leakage.**
- `overlap` compares training rows (chat `messages` or any field) against eval items. It uses exact match after normalisation and word 5-gram containment and Jaccard, after dropping template shingles that recur across most items on either side.
- `hidden-field` asks whether any public field other than the task input predicts a hidden label. It holds out by group, uses value lookup and naive Bayes, checks for the label name written literally, and runs a permutation null.
- `inferability` finds identical or normalised prompts mapped to different targets.

```bash
python3 -m halo_rigor leakage overlap --train cellpainting/sft/executor_variant/sft_singleturn.jsonl --eval cellpainting/cases/dev_public.jsonl
python3 -m halo_rigor leakage hidden-field --public growth_paraphrase_dev/data/dev/paraphrase.jsonl --hidden growth_paraphrase_dev/data/dev/hidden.jsonl --label rule --allow claim
python3 -m halo_rigor leakage inferability --data cellpainting/sft/sft_singleturn.jsonl --group-meta cellpainting/sft/rows_meta.jsonl
```

**Baseline ceiling.** Flags a non-learned script that reaches the ceiling or matches the best tuned seed. It reports which cases only one side solves, and suggests honest wording. Baselines can be per-case runs or an aggregate `k/n`; when k = n, the aggregate is exact per case.

```bash
python3 -m halo_rigor baseline-ceiling --tuned G=$R/growth/G_s20261202_A_challenge.jsonl --baseline rules=56/56
```

**Determinism.** Reports the fraction of identical trajectories and the score agreement between reruns of the same evaluation.

```bash
python3 -m halo_rigor determinism eval/runner/local_checks/growth/baseA_repro_challenge.jsonl eval/runner/local_checks/growth/baseA_repro2_challenge.jsonl --traj-field turns --traj-subfield raw
```

**Compare.** Pairs arms case by case and bootstraps over cases (clustered with `--cluster-file`) and over seeds. It reports the seed range and the result per seed pairing. Pass the decision rule `A - B >= T` with `--pair A:B:T`, and pass each seed's Halo log, `trainer_state.json` or recipe with `--meta`, so budgets get compared.

```bash
python3 -m halo_rigor compare \
  --arm J=$R/growth/J_s20261202_A_challenge.jsonl,$R/growth/J_s20261203_A_challenge.jsonl,$R/growth/J_s20261204_A_challenge.jsonl \
  --arm G=$R/growth/G_s20261202_A_challenge.jsonl,$R/growth/G_s20261203_A_challenge.jsonl,$R/growth/G_s20261204_A_challenge.jsonl \
  --pair J:G:3 --meta J=$R/logs/J_s20261202.log --meta G=$R/logs/G_s20261202.log \
  --cluster-file ../overnight_assay/growth_stage0/dev/hidden.jsonl --cluster-field cluster
```

Run-layout flags (`--score-field score.strict`, `--traj-field turns --traj-subfield raw`, `--unit-regex '_[xy](?=$|__)'`) tell the kit how to read per-case files. A directory of per-case JSON files works as well as JSONL. The unit regex merges x/y members into one scored pair.

**Recipe.** Reads a Halo SFT recipe and checks:
- every dataset is readable and none is a sealed set;
- the rows give no conflicting targets;
- optionally, overlap against `--eval` files;
- whether the run log's `Num examples`, `Filtered out X/Y examples` and `Total optimization steps` match the arithmetic on the recipe (epochs x ceil(ceil(rows / (batch x world)) / grad_accum)).

```bash
python3 -m halo_rigor recipe $R/runs/J_s20261202_meta/halo_config.yaml --run-log $R/logs/J_s20261202.log --eval cellpainting/cases/dev_public.jsonl
```

## How it fits Halo, honestly

It is a post hoc reader. It has no hook into Halo training: Halo's callbacks are built internally (`halo/callbacks/factory.py`), and there is no user plugin point, so `halo_rigor` does not pretend to have one. The workflow:
1. Lock the pre-registration before launching.
2. After each run, point `recipe` at the recipe YAML and `run.log`.
3. Point `compare --meta` at each seed's log or `checkpoint-*/trainer_state.json`.
4. Point `leakage` at the dataset paths the recipe names.

From the Trainer banner it reads `Num examples`, `Num Epochs`, `Total optimization steps` and the total train batch size. It also reads Halo's `Filtered out` line and the final metrics (`num_unmasked_output_tokens_seen`, `num_attended_tokens_seen`, which Halo logs to 4 significant figures). Where `trainer_state.json` is available, it reads `global_step` and `total_flos`. When a log holds several banners (resumed runs), the last one wins and the evidence records it.

## Sealed sets

Paths matching `(^|[/_.-])final([/_.-]|$)` (for example `final_public.jsonl`, `templates_final.py`, `data/final/`) are refused, with exit code 2. When an input is a directory, sealed files inside it are skipped and listed. The pattern is case-sensitive, so `FINAL_PLAN_v2.md` is readable. Override it with `HALO_RIGOR_SEALED_REGEX`. Set `HALO_RIGOR_ALLOW_SEALED=1` for the single, recorded pre-final check.

## Limits

- Overlap is lexical, using exact Jaccard on word 5-grams with no MinHash; it does not catch semantic paraphrases.
- Hidden-field leakage is tested one field at a time, so combinations of fields are not covered.
- Lock times from plain `sha256sum` sidecars are file mtimes unless the sidecar carries a `(hashed <ISO time>)` comment. `prereg lock` records the clock directly.
- Bootstrap intervals are descriptive. With 1-3 seeds, the seed range is the more honest number, and the kit reports both.

## Renaming

The display name is `BRAND` in `halo_rigor/__init__.py`; it is used in every report and in the CLI. Renaming the package (for example to `nosy_parker`) takes three steps. Note that a separate top-level `nosy_parker/` directory already exists in this repository, so pick a name that does not clash on `PYTHONPATH`. First, rename the `halo_rigor/` directory; imports inside the package are relative, and the CLI and tests take the name from `__package__`. Second, change the `from halo_rigor` imports at the top of `audit_assay_lab.py`. Third, optionally rename the `HALO_RIGOR_*` environment variables in `io.py` and `tests/test_incidents.py`.

## Layout

- `halo_rigor/core.py`: the result and finding model, plus JSON and markdown rendering.
- `halo_rigor/io.py`: readers and the sealed-path guard.
- `halo_rigor/runs.py`: per-case runs, units and clusters.
- `halo_rigor/halo.py`: recipe, log and `trainer_state` readers.
- `halo_rigor/checks/`: one module per check.
- `halo_rigor/tests/`: unit tests, CLI tests and incident replays.
- `audit_assay_lab.py`: this project's audit.
