# Reproduce the additional checks

Run the small tests in this directory before downloading anything. No outside packages are required for the aggregate calculations.

~~~bash
python3 -I -B -S check_diagnostics.py
python3 -I -B -S diagnostic_tests.py
python3 -I -B -S previous.py
python3 -I -B -S primary_points.py --verify
python3 -I -B -S shared_answers.py --test --verify
python3 -I -B -S credit_shift.py --verify
python3 -I -B -S credit_tests.py
python3 -I -B -S paired_stats.py fresh/scores.json repeat/scores.json
~~~

The [point-by-point calculation](points.json) includes all three paired primary scores and the seven component comparisons for each model evaluated on the final split. Only the two strict rates from the challenge and pairs determine the mean. The [decision](selection.json) records four assessment jobs, the fit and the rules fixed before scoring. The report hashes there are receipts for the full internal execution records. The [file list](inventory.json) pins the public aggregates, code and designs separately. The offline verifier checks the public files. The continuation decision applied only to repeating the already known final task.

## Train the comparison adapter from scratch

To rebuild all 14,976 training rows before tokenization, use the [standalone builder](training/rebuild_v3d.py) with Python 3.11 or 3.12 and the eight unchanged ingredient packs. Set `PACKS` to the local `ingredients` directory. Use an ordinary scratch path without the substring `final`. Alternatively use `--prefix-file` instead of `--inputs` and supply the 13,023 rows from the [20-file replay](../../pipeline/v3/REBUILD_SOURCES.md). The script verifies both parts and the combined digest.

~~~bash
scratch=$(mktemp -d) || exit 1
python3 -I -B -S training/rebuild_v3d.py --inputs "$PACKS" --output "$scratch/train.jsonl"
~~~

Use a disposable checkout. From this directory set `BASE` to the local [Qwen3-8B snapshot](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218), `PRIOR` to the [unmerged V3C adapter](https://huggingface.co/kshgupta1/assay-lab-qwen3-8b-v3c-lora), and `CLEAN` to the exact 13,023-row file from [the V3C training repository](https://huggingface.co/datasets/kshgupta1/assay-lab-train-v3c). Use absolute paths. The [generator](training/rehearsal.py) alone can also regenerate the new 1,953 rows under Python 3.11 or 3.12.

~~~bash
work=$(mktemp -d) || exit 1
python -I -B preflight_recipe.py --clean "$CLEAN" --tokenizer "$BASE/tokenizer.json" --out "$work/fit"
~~~

If you ran the standalone builder too, compare the two files with `cmp "$scratch/train.jsonl" "$work/fit/train.jsonl"`. The preflight checks the original and additional rows, the training template and the token-level response markers. It requires tokenizers, Jinja2 and PyYAML. The archived [template recipe](training/v3d.yaml) describes the job before the worker resolved paths. The script above binds those inputs to the local files, pins the Hub revision of the base and chooses a new output folder. It does not require a V3D dataset on the Hub. Use the Halo 1.3.0 Hopper image on one H200. From the repository root, in the same shell, run

~~~bash
python scripts/training/sft.py "$work/fit/local.yaml"
~~~

Only the step-1872 adapter counts. The original run used a local copy of the same base. It retained the unmerged adapter. Do not merge or quantize either adapter to compare it with the reported scores. Repeated training can produce different bytes. The measured weights hash is `86f3381c953add0e64d126510f14c51c6cd9543c83df44edb201b94be3a7f5cd`. The measured adapter configuration hash is `f9f0436c5ba2b2e905c08acab4fbcba336b5cdab065a43a2662aa7141b569c93`.

## Rebuild the inputs

Return to this directory. The repository omits the public question bodies. Use the file locations and revisions in [sources.json](repeat/job/sources.json). Under `PARQUETS` use the repository name with its slash replaced by two underscores, followed by the relative path of the parquet. Provide the [pinned BFCL data](https://github.com/ShishirPatil/gorilla/tree/cd9429ccf3d4d04156affe883c495b3b047e6b64/berkeley-function-call-leaderboard/bfcl_eval/data) including `possible_answer` under `BFCL_DATA`. PyArrow 23.0.1 was used to check reconstruction. Use an expendable copy since regeneration adds three files under the job directories.

~~~bash
python -I -B recover_inputs.py --parquets "$PARQUETS" --bfcl "$BFCL_DATA"
python -I -B -S fresh/test_local.py
python -I -B -S repeat/job/tests.py
for panel in fresh repeat rules
do
    python -I -B -S "$panel/job/run_probe.py" --self-test || exit 1
done
~~~

## Score

For an exact adapter check set `V3D` to the local directory holding the measured weights. `WEIGHTS` and `CONFIG` refer to their hashes. A separately trained model with new hashes is a replication. Use its hashes for the first two commands, keep the original reports intact and record both hashes. The fictional probe binds the measured adapter in its own manifest. Running it with different weights would require a separately labeled manifest and would not verify the recorded run.

~~~bash
WEIGHTS=86f3381c953add0e64d126510f14c51c6cd9543c83df44edb201b94be3a7f5cd
CONFIG=f9f0436c5ba2b2e905c08acab4fbcba336b5cdab065a43a2662aa7141b569c93
python -I -B fresh/job/run_probe.py --model "$BASE" --prior "$PRIOR" --adapter "$V3D" \
  --adapter-sha "$WEIGHTS" --config-sha "$CONFIG" --out "$work/fresh.json" --budget-seconds 3210
python -I -B repeat/job/run_probe.py --model "$BASE" --adapter "$V3D" \
  --adapter-sha "$WEIGHTS" --config-sha "$CONFIG" --out "$work/repeat.json" --budget-seconds 2880
python -I -B rules/job/run_probe.py --model "$BASE" --adapter "$V3D" \
  --out "$work/rules.json" --budget-seconds 245 --both
~~~

For the development comparison use the [unchanged evaluator](../../README.md) from the repository root. Set `EVAL_DATA` to the path to the complete [evaluation dataset](https://huggingface.co/datasets/kshgupta1/assay-lab-eval), including the optional paraphrase files.

~~~bash
for model in "$BASE" "$PRIOR" "$V3D"
do
    python -I -B competition/assay_lab/run_eval.py --model "$model" --base-model "$BASE" \
      --data "$EVAL_DATA" --split dev --seed 1 --out-parent "$work" || exit 1
done
~~~

The optional [case comparison](paired_cases.py) reads these three local result directories. Use `--help` for the path arguments. Keep individual logs private. The published analysis uses only aggregate counts.
