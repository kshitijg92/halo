# Assay Lab

[Article](https://assay-investigator.lovable.app/assay-lab/index.html) · [Showcase code](https://github.com/kshitijg92/assay-investigator) · [Interactive case](https://assay-investigator.lovable.app/play/index.html#page)

A claim can be right for the wrong reason. Assay Lab asks Qwen3-8B to check a claim against recorded data, open observations with a limited budget and cite what justifies its verdict. A fixed verifier scores the answer. The release adapter is **V3C**. [One-page submission](../SUBMISSION.md) · [Manifest](../submission.yaml) · [Counts](results/README.md)

## Train

Run from the checkout root in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with one H200.

```bash
python scripts/training/sft.py competition/assay_lab/train/qwen3-8b-assay-v3c-lora.yaml
```

The [recipe](train/qwen3-8b-assay-v3c-lora.yaml) uses [13,023 examples](https://huggingface.co/datasets/kshgupta1/assay-lab-train-v3c) and the base snapshot `b968826d9c46dd6066d109eabc6255188de91218`. The SFT process took 7695.7 seconds, including its saves, after staging. We trained a new LoRA on one H200. `max_steps` overrides the nominal epoch field. With 16 rows per full optimizer update, the final checkpoint is step 2442. We saved every 407 steps and used the last save. [Training log](results/training.json) · [Recipe transport and input checks](results/lineage.md)

The training file can be [regenerated from eight ingredients](pipeline/v3/REBUILD_CLEAN.md) or [rebuilt from pinned public sources](pipeline/v3/REBUILD_SOURCES.md). Neither requires the older training dataset. The former portable builder concerns the earlier study only. The December 13 refit follows a source exclusion. The evaluation had been opened during the earlier study.

## The eval command

Run from the repository root in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with one H200.
The [manifest](../submission.yaml) names the adapter and dataset.
To run both models at all three evaluation seeds, set the two variables and run the loop.

```bash
export ADAPTER=kshgupta1/assay-lab-qwen3-8b-v3c-lora
export EVAL_DATA=kshgupta1/assay-lab-eval
```

```bash
scores=$(mktemp -d) || exit 1
for seed in 1 2 3
do
  for model in Qwen/Qwen3-8B "${ADAPTER:?}"
  do
    python competition/assay_lab/run_eval.py \
      --model "$model" --data "${EVAL_DATA:?}" \
      --split final --seed "$seed" \
      --out-parent "$scores" || exit 1
  done
done
```

- `--model` takes the base model or our LoRA adapter, as a Hub id or a local directory. A directory or repo holding `adapter_config.json` is loaded as an adapter on `--base-model`. That defaults to `Qwen/Qwen3-8B` at revision `b968826d9c46dd6066d109eabc6255188de91218`, the revision every result here used.
  - Base model: `--model Qwen/Qwen3-8B`.
  - Ours: `--model kshgupta1/assay-lab-qwen3-8b-v3c-lora`, the V3C adapter.
- The tokenizer comes from the base model. Growth uses the local template, and Cell Painting uses the base tokenizer's chat template. The command checks the template's sha256 and stops if it differs.
- `--data` takes the eval dataset as a Hub dataset id or a local directory. Only the requested split's files are fetched.
- An empty cache requires public downloads. The command uses no Hub token and installs nothing. It runs on one GPU in the Halo training image (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`).
- With `--engine vllm-server` the command generates through a vLLM server in a separate container and needs no GPU of its own (see "vLLM server engine").
- Output:
  - stdout gets exactly one line, the JSON result; progress goes to stderr;
  - `--out-parent /tmp` creates a unique directory for each run and logs the path to stderr. Use `--out DIR` for an exact path that does not exist. The evaluator refuses existing paths, including empty directories. A failed check may leave an empty directory. The directory gets `result.json`, every episode (`growth_<layout>.jsonl`, `cellpainting_<set>.jsonl`) and every generation.

The result line holds `primary` and a per-family breakdown:

```json
{"primary": 0.0, "families": {
  "growth":       {"challenge": {"strict": 0, "n": 56, "rate": 0.0, ...}, "regular": {...}, "paraphrase": {...}},
  "cellpainting": {"pairs": {"strict": 0, "n": 160, "rate": 0.0, ...}, "paraphrase_units": {...}}}, ...}
```

The families are always reported separately, never pooled into one case count. Development flags (`--families`, `--limit`) set `"partial": true` and `primary: null`.

### Primary score

`primary` = the mean of two per-family strict rates:

- the **growth challenge layout** (strict cases / 56 on dev, / 67 on final);
- the **Cell Painting matched pairs** (strict pairs / 160 on dev, / 192 on final).

Each is its family's primary measure in the frozen Stage 0 design, and both exist on the final split. The paraphrase layouts exist on dev only. They are reported as diagnostics and stay out of `primary`.

The release measurement is **0.042522 → 0.848142**. We average the two exact rates at each seed and then average the three scores. The CLI rounds each fraction and its mean to four places. The manifest rounds the exact base mean upward and V3C downward to six places. [Release decision](results/plan.md) · [Full table and limits](results/README.md)

### Matched protocol and seeds

Every model runs under budget A:

| | Thinking | Decoding | New tokens per turn | Template |
|---|---|---|---|---|
| Growth | off | greedy | 128 | `envs/growth/chat.jinja` (empty think block) |
| Cell Painting | off | greedy | 400 | Qwen3's own, `enable_thinking=False` |

The weights are bf16 on one GPU, and an adapter is attached unmerged as a PeftModel, because merging into bf16 rounds the LoRA delta.

The scored comparison uses the default HF engine. `--seed` seeds Python, NumPy and PyTorch. Greedy decoding repeats the evaluation without sampling. It does not create new cases. Small numerical changes in kernels, padding, batch size or weight merging can change a greedy choice. We kept the default `--hf-mem-budget-gib 40` and `--hf-reserved-cap-gib 70`. No development flags or additional evaluation sets are used by the release command.

## Eval data

The layout `--data` points at, as a directory or a Hub dataset of the same shape:

```
growth/<split>/{challenge,regular,hidden}.jsonl         challenge and regular share case ids; hidden.jsonl holds the scorer keys
growth/<split>_paraphrase/{paraphrase,hidden}.jsonl     dev only
cellpainting/cases/<split>_{public,hidden}.jsonl
cellpainting/cases/<split>_para_{public,hidden}.jsonl   dev only
cellpainting/data/{items_<split>.jsonl, outputs_<split>.json}   precomputed outputs of every action, so every system sees byte-identical observations
SHA256SUMS                                              required for final, optional for dev
```

For `--split final`, keep the exact combined `SHA256SUMS` file with all 11 development and seven final entries. The evaluator verifies its digest before resolving model weights. It checks the selected final inputs without requiring development data files. For `--split dev`, it checks selected development inputs against the manifest when present. A Cell Painting case id of another split stops the run.

| Split | Growth cases (challenge = regular) | Cell Painting pairs | Paraphrase sets |
|---|---|---|---|
| dev | 56 | 160 | growth 56 cases; Cell Painting 453 units |
| final | 67 | 192 | none |

## Beyond the score

The [paired diagnostic](results/contrast/README.md) changes one observation in each fictional pair. The [general checks](results/general/README.md) cover selected public questions and matched tool-call interfaces. A small action menu and the success of programmatic baselines limit the interpretation. The [rigor kit](rigor_kit/README.md) contains CPU checks developed during this project.

## Earlier studies

The following numbers belong to the original adapters. Their reports predate the V3C refit. The earlier data pool included a study omitted from the release. Historical design documents, code and scoring records remain to document the decisions. Their filenames and references to a shipped model describe the earlier plan. Neither earlier adapter is the current release, and their training sets are outside the current rebuild.

The final split was opened on December 10. The [earlier results](results/final_2026-12-10/) on an H100 gave the base 4/67 strict growth challenges and 3/192 strict pairs. V3T achieved 57/67 and 192/192. V3, without rehearsal, had a higher equal-weight score. We repeated the base and V3T measurements on an H200, each in a separate job. The base then scored 5/67 and 2/192, V3T 57/67 and 192/192. This is a concrete reason to measure the base again on the same host as the release adapter. [Earlier aggregate records](results/history/README.md)

### Historical tool-use and development results

BFCL v3 non-live AST and irrelevance accuracies are in percent. These are historical full subsets. The name filter missed 130 schemas across 125 of 1,993 rehearsal rows, plus two exact description matches in the historical audit. The [new diagnostic](results/general/README.md) excludes known suffix matches and reports its own selection.

| Set | Base | V3 | V3T |
|---|---|---|---|
| Overall AST, dev 500 | 93.8 | 87.0 | 94.6 |
| Irrelevance, dev 100 | 88.0 | 60.0 | 90.0 |
| Overall AST, holdout 280 | 92.5 | 85.0 | 92.5 |
| Irrelevance, holdout 100 | 87.0 | 46.0 | 90.0 |

The thinking-off general checks found no distinguishable drop against the base. In an exploratory ARC check with thinking on, 173/400 V3T replies left their thinking block open. Scoring those as empty gave 51.00% for V3T and 74.25% for base.

These development and additional evaluations are separate from the 2026-12-10 final split. GH-I uses scaled absorbance readings from NCI-ALMANAC.

| Set | Base | V3 | V3T |
|---|---|---|---|
| Growth challenge, dev | 0/56 | 54/56 | 52/56 |
| Cell Painting pairs, dev | 8/160 | 158/160 | 159/160 |
| GH-L, held-out cell lines | 28/300 | 284/300 | 273/300 |
| GH-X, held-out lab | 32/300 | 267/300 | 267/300 |
| GH-I, independent NCI-ALMANAC test | 31/288 | 259/288 | 249/288 |
| `primary`, dev | 0.025 | 0.976 | 0.961 |

**Historical model selection.** V3T failed the preregistered GH-L criterion, losing 11 of 300 cases against V3. We kept V3T for tool-use retention after seeing that result and before opening the final split. The [dated amendment](pipeline/v3/tooluse_fix/AMENDMENT_V3T_A1.md) records the decision. V3 scored 0.975 on the final split. A second V3T training seed confirmed the GH-L loss.

On open v2, V3T originally trailed V3 by 6.1 points on 525 claims. We found 109 with contradictory or inverted wording. On the 416 correctly worded claims the gap was 6.0 points (231 versus 256).
