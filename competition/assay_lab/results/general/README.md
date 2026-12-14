# Can the model still deliver an answer?

One paired diagnostic on the same questions and tool requests. These topic-filtered public subsets and synthetic requests cannot predict Halo’s hidden checks.

| Test | n | Base | V3C | V3C only | Base only | Both | Neither | Change, pp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ARC on, visible | 96 | 65 | 28 | 11 | 48 | 17 | 20 | -38.54 |
| ARC off, visible | 96 | 80 | 84 | 5 | 1 | 79 | 11 | +4.17 |
| MMLU, eight subjects | 128 | 58 | 73 | 16 | 1 | 57 | 54 | +11.72 |
| GSM8K, flexible number | 96 | 89 | 89 | 2 | 2 | 87 | 5 | +0.00 |
| GSM8K, boxed number | 96 | 89 | 89 | 2 | 2 | 87 | 5 | +0.00 |
| BFCL, AST | 96 | 92 | 92 | 1 | 1 | 91 | 3 | +0.00 |
| BFCL, irrelevance | 48 | 37 | 39 | 2 | 0 | 37 | 9 | +4.17 |
| BFCL, complete plain reply | 48 | 36 | 38 | 2 | 0 | 36 | 10 | +4.17 |
| Bare JSON, exact call | 128 | 120 | 106 | 0 | 14 | 106 | 8 | -10.94 |
| Bare JSON, word control | 32 | 32 | 32 | 0 | 0 | 32 | 0 | +0.00 |
| Native tag, exact call | 128 | 128 | 128 | 0 | 0 | 128 | 0 | +0.00 |
| Native tag, word control | 32 | 32 | 32 | 0 | 0 | 32 | 0 | +0.00 |

## What was visible at each ARC budget?

Each shorter budget uses the same long sampled replies cut at the stated token. A stop token counts as an ending. An unclosed thinking block receives zero visible credit. The permissive diagnostic can read text inside that block.

| Arm | Tokens allowed | Visible | Whole letter | Permissive | Unclosed, EOS | Unclosed, cap | Hit cap | Credit inside unfinished text |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V3C | 128 | 26 | 16 | 74 | 55 | 12 | 14 | 48 |
| V3C | 512 | 28 | 16 | 79 | 66 | 1 | 1 | 51 |
| V3C | 2,048 | 28 | 16 | 79 | 66 | 1 | 1 | 51 |
| V3C | 8,192 | 28 | 16 | 79 | 66 | 1 | 1 | 51 |
| base | 128 | 0 | 0 | 4 | 0 | 96 | 96 | 4 |
| base | 512 | 39 | 16 | 47 | 0 | 46 | 63 | 8 |
| base | 2,048 | 62 | 22 | 64 | 0 | 7 | 9 | 2 |
| base | 8,192 | 65 | 22 | 65 | 0 | 0 | 0 | 0 |

Across 96 sampled replies per arm, visible successes changed by **-37**. The permissive count changed by +14. Credit withheld from unfinished replies changed by +51, and credit withheld for other malformed tags changed by 0. These are accounting differences. They do not identify a causal mechanism or a change in knowledge.

## Which calls supplied the right arguments?

| Arm | Expected interface | Bare JSON | Native tags | Fenced JSON | Other or wrong | Hit cap |
|---|---|---:|---:|---:|---:|---:|
| V3C | Bare JSON | 106 | 0 | 0 | 22 | 0 |
| V3C | Native tags | 0 | 128 | 0 | 0 | 0 |
| base | Bare JSON | 120 | 0 | 0 | 8 | 0 |
| base | Native tags | 0 | 128 | 0 | 0 | 0 |

Each of the four repeated mock forms contributes 32 calls. The primary score credits only the requested wrapper and exact typed arguments. No service ran. A correctly wrapped response can still lack a final stop token at the budget.

## Interpretation limits

The ARC modes change sampling and length along with thinking. BFCL reuses part of the project's earlier holdout after excluding known function-name collisions. Its irrelevance rule can credit empty or malformed replies. The complete plain reply check is a sensitivity analysis. Its label says nothing about the helpfulness of the response.

The paired columns expose every changed success. Prefixes, repeated tool forms and repeated views of the same requests are dependent. No overall score is computed.

## Repeat the check

[Sampling, filters, generation, and parsing](job/DESIGN.md) · [Counts](scores.json) · [Source revisions, exclusions, and hashes](job/sources.json)

The tables count both directions of disagreement. The ARC budget analysis uses prefixes of one generation. It does not provide independent runs at each length. BFCL uses a historical holdout with known suffix matches removed. We also report a stricter no-call measure that requires a finished plain reply. The public subset uses a custom AST check. These data cannot establish the official BFCL or Halo score.

Use Python 3.11 or later in this directory to recompute the tables without any model, data or network access.

```bash
python3 -I -B -S summarize.py scores.json \
  --adapter-sha 21c9fabb349b04994bb063b503a9ed8ecc5b88bf8bccdd84ef088e9e053ae0f4 \
  --config-sha f219d665c492e04bdeddbf223ddf3fb693acebd77e632c83c7acf6d7cc49100c
```

To rebuild the inputs, copy the `job` directory to a new writable area. Place each pinned Parquet in `PARQUETS` under its repository name with `/` replaced by `__`, then the relative file path recorded in `sources.json`. Set `BFCL_DATA` to the pinned [BFCL data directory](https://github.com/ShishirPatil/gorilla/tree/cd9429ccf3d4d04156affe883c495b3b047e6b64/berkeley-function-call-leaderboard/bfcl_eval/data). Keep its `possible_answer` folder. Reconstruction used PyArrow 23.0.1. Only code and aggregate figures are included here.

```bash
cd job
python3 -I -B recover.py --parquets "$PARQUETS" --bfcl "$BFCL_DATA" --out questions.json
python3 -I -B tests.py
```

Use a single H200 in the same Halo Hopper image as the assay run, with the base and adapter snapshots already local. From that same `job` directory run the following.

```bash
work=$(mktemp -d) || exit 1
python -I -B run_probe.py --model "$BASE_DIR" --adapter "$V3C_DIR" \
  --adapter-sha 21c9fabb349b04994bb063b503a9ed8ecc5b88bf8bccdd84ef088e9e053ae0f4 \
  --config-sha f219d665c492e04bdeddbf223ddf3fb693acebd77e632c83c7acf6d7cc49100c \
  --out "$work/scores.json" --budget-seconds 2880
python -I -B ../summarize.py "$work/scores.json" \
  --adapter-sha 21c9fabb349b04994bb063b503a9ed8ecc5b88bf8bccdd84ef088e9e053ae0f4 \
  --config-sha f219d665c492e04bdeddbf223ddf3fb693acebd77e632c83c7acf6d7cc49100c
```
