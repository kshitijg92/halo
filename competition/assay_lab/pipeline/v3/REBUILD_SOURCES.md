# Rebuild the training rows from source tables

Use a neutral scratch directory for the output. A historical guard stops if the output path contains the substring "final" in any case. See [replay and portability](../../PUBLIC_COPY.md).

The [short rebuild](REBUILD_CLEAN.md) replays the released training episodes in seconds. This second path reconstructs those episodes from the public source tables and recorded training choices. It runs on CPU. Its only dataset inputs are three small files.

- `source/recipe.pack` contains the template registries, split metadata, configuration, original wording, integer enrollment and route choices, and expected hashes of the existing builders.
- `ingredients/tool_calls.pack` contains the selected rehearsal prompts and model responses. This stage does not resample the model.
- `ingredients/positions.pack` preserves historical shuffle positions.

The rebuild does not read `data/train.jsonl`, the four training episode packs, the two cached Cell Painting packs, an evaluation split or any measurements from the excluded multicenter study. The final comparison below uses `data/train.jsonl` only after generation.

## Prepare the sources

[sources_clean.tsv](sources_clean.tsv) lists relative paths, SHA-256 values and URLs for 20 inputs totaling 119,022,837 bytes. These are the BRCA profiling CSV, eleven pilot profile files and one plate map, four CPJUMP1 profile files and three Qwen tokenizer or configuration files. The tokenizer enforces the original length limits. No model weights are needed.

If you already have these files, set `raw` to a directory that follows the manifest paths. Otherwise the following Bash commands acquire just the listed public inputs. This is the only network step for the data.

```bash
set -eu
v3=competition/assay_lab/pipeline/v3
raw=$(mktemp -d)
while IFS=$'\t' read -r name digest url
do
    mkdir -p "$raw/$(dirname "$name")"
    curl -qfsSL --proto '=https' --proto-redir '=https' --retry 2 "$url" -o "$raw/$name"
    printf '%s  %s\n' "$digest" "$raw/$name" | sha256sum -c -
done < "$v3/sources_clean.tsv"
```

## Run locally

Use CPython 3.11.14 with [the pinned packages](portable/requirements.txt) on Linux. The following commands assume the checkout root is the current directory. Set `TRAIN_DATASET` to the downloaded training dataset. The active Python interpreter should use the pinned environment.

```bash
set -eu
v3=competition/assay_lab/pipeline/v3
out=$(mktemp -d)
python -I -B "$v3/rebuild_sources.py" \
  --dataset "${TRAIN_DATASET:?}" --raw "${raw:?}" --output "$out/train.jsonl"
cmp "$out/train.jsonl" "$TRAIN_DATASET/data/train.jsonl"
```

The program verifies the manifest, sources, recipe and 83 existing checkout files, then builds the training profile cache and canonical tables in a temporary directory. The growth builder uses 2,136 pairs of slot and retained BRCA row numbers. For each of 1,280 table queries the code regenerates the candidate routes and selects a recorded ordinal. The other two families use their original training generators. The program checks the digest of each rendered family, applies the same training scorer and merge as the short rebuild, and writes the file only if its 13,023 distinct rows match SHA-256 `21ddde0a6d4ae7e312e9a5ff90abf196f17392b2fe47abe746f546252e2a3587`.

The historical generation balanced examples and action patterns across sources. Those choices informed which examples survived. New sampling with a smaller source pool could yield a different dataset. This procedure reproduces the exact training text, including recorded wording and rehearsal responses. Training an adapter is a separate step.
