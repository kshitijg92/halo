# Other inputs for the Assay Lab evaluation

The [release command](../../README.md) requires its original final manifest. For a separate check, use a new folder with the **dev** layout. This lets the existing engine and scorers read independently written items. No data from the release cohort are needed to run the example. No new model result is claimed here.

## See the file contract

Use the checkout root and Python 3.11 or later. Set `EXAMPLE_DIR` to a new path outside the checkout. The standard-library example writer refuses to overwrite any folder.

```bash
CHECK=competition/assay_lab/results/new_items/check.py
python3 -I -B -S "$CHECK" --self-test
python3 -I -B -S "$CHECK" --example "${EXAMPLE_DIR:?}"
```

The tiny example consists of an invented numeric table and a pair of fictional inventory claims. The self-test drives both frozen episode loops with scripted replies. It verifies that one unsuccessful member loses the pair, and rejects a missing case and a contradictory numeric label. This tests the software contract. It says nothing about how a reader would perform.

## Validate an independently prepared dev set

Use only recorded data that you are entitled to use. Keep the label files separate from visible claims. Give cases opaque IDs beginning with `dev_`. Do not derive an ID, display order or description from the verdict. Finalize the cases before testing either model.

| Files under the input directory | Checks |
|---|---|
| `growth/dev/challenge.jsonl` and `regular.jsonl` in the same folder | Same cases and row values. The order of rows within a table may differ. |
| `growth/dev/hidden.jsonl` | One key per case in the same order. The target exists, all rows have records, and the frozen numerical rule reproduces the supplied verdict. |
| `cellpainting/cases/dev_public.jsonl` and `dev_hidden.jsonl` in the same folder | One matching key per visible ID, exactly two members per pair and wording style, and a nonempty proof with fields available in the lookup tables. |
| `cellpainting/data/items_dev.jsonl` and `outputs_dev.json` in the same folder | Each referenced item has a complete set of lookup keys for its identifiers. The example uses dummy responses for irrelevant requests. |

This helper covers the two required families without the optional paraphrase files. Use UTF-8 JSON Lines for each file except `outputs_dev.json`, which is a single JSON object. A supplied `SHA256SUMS` must match. Set `DEV_ROOT` to the directory holding the two family folders.

```bash
python3 -I -B -S "$CHECK" --check "${DEV_ROOT:?}"
```

Validation returns seven SHA-256 fingerprints and the case counts. This is a structural check. A human still needs to verify that the claim wording agrees with the reference, that the intended evidence is sufficient within the budget and that the items are independent of the training examples.

## Optional model evaluation

Use the setup in the [main guide](../../README.md). Set `MODEL` to the base or adapter identifier, `SEED` to one of 1, 2 and 3, and `OUT` to an existing private directory for results. The following is the existing command with your dev data.

```bash
python competition/assay_lab/run_eval.py --model "${MODEL:?}" --data "${DEV_ROOT:?}" \
  --split dev --seed "${SEED:?}" --out-parent "${OUT:?}"
```

Keep the same seven hashes, engine, hardware, settings, counts and seeds for both arms. Each run writes prompts and generations as well as a score. Keep those private. Check `split` is `dev`, `partial` is false and `data_sha256` matches the helper output. Calculate the mean of the two strict rates using their counts, then average across the three seeds. Keep the individual rates, including regressions. Never pool the regular layout with the challenge layout as new cases.

The [release combiner](../combine_results.py) is intentionally restricted to the original inputs. Report an independently constructed cohort separately, with its own selection rules, provenance and denominators.
