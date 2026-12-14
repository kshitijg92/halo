# Rebuild the 13,023-row training set

The generator takes the eight training ingredients from the new dataset and 21 source files already in this checkout. It runs locally with Python 3.10 or newer. The run needs no model, tokenizer, external service, old dataset, or evaluation split.

From a checkout root with the new training dataset already downloaded, use a fresh output path and a scratch directory with room for the intermediate files.

```bash
out=$(mktemp -d) || exit 1
python3 -I -B competition/assay_lab/pipeline/v3/rebuild_clean.py \
  --inputs "${TRAIN_DATASET:?}/ingredients" --output "$out/train.jsonl"
cmp "$out/train.jsonl" "$TRAIN_DATASET/data/train.jsonl"
```

The output has SHA-256 `21ddde0a6d4ae7e312e9a5ff90abf196f17392b2fe47abe746f546252e2a3587`. Only `data/train.jsonl` is used for fine-tuning. The earlier `portable/rebuild.sh` describes a different dataset.

## From training episodes to supervised rows

The `.pack` files are ordinary gzip streams with JSON or newline-delimited JSON inside. All are data. The executable code comes from this checkout.

- `growth`, `cp`, `v2` and `kill` contain 5,216 training episodes with public claims, scoring keys for those training claims, and the sequence of selected actions. They preserve the generated wording, observations or tables and plans needed to replay each example. `items_v3tr` and `outputs_v3tr` provide acquisition identifiers and cached action results for the Cell Painting training items.
- The original renderers replay those action sequences through the pinned environments. A sequence has to satisfy the strict scorer. The same code handles duplicate rows and inconsistent next actions for a given prompt.
- `tool_calls` contains the original native prompts and greedy responses retained for rehearsal. The generator extracts the system block, constructs messages and verifies that serializing them again recovers the native text. No model inference is required at rebuild time.
- `positions` contains only integer indices. The earlier mix used a seeded, stratified merge followed by a second seeded draw for rehearsal slots. The generator uses empty positions during those draws to preserve the order of the remaining rows. It skips every empty position before writing.

| Training family | Retained episodes | Rows |
|---|---:|---:|
| Growth | 2,136 | 5,199 |
| Cell Painting | 1,200 | 3,951 |
| Table queries | 1,280 | 1,280 |
| Auxiliary reasoning tasks | 600 | 600 |
| Tool rehearsal | — | 1,993 |
| Total | 5,216 | 13,023 |

## Source boundary

We excluded 584 multicenter-study training episodes, accounting for 641 growth rows and 320 table-query rows. None of their claims, scoring data or measurements are needed for this rebuild. The retained BRCA data independently contain a cell-line label with the same prefix. We followed source row identifiers and episode provenance to distinguish them.

The original generation run balanced the sample and the mix of actions across sources. Rebuilding with the recorded choices preserves that design. A new sampling run restricted to the retained sources from the outset could choose different examples. This procedure recreates the supervised training text, with a fresh model training run required to obtain an adapter.
