# Submission

## Track

- Track: `ft-hf` · **Assay Lab**
- Model: `Qwen/Qwen3-8B`
- Best-use tracks: modal, nebius, firecrawl, baseten, lovable, openrouter
- Team lead: @kshitijg92 · [Platform evidence](assay_lab/PLATFORMS.md) · [App code](https://github.com/kshitijg92/assay-investigator)
- Branch of the public fork that holds the final code: [`assay-lab-ft-hf`](https://github.com/kshitijg92/halo/tree/assay-lab-ft-hf)

## What changed and why

Can a model show why a verdict follows from the data? We trained a fresh Qwen3-8B LoRA with Halo SFT on 13,023 rows. The verifier checks the verdict and the observations the model cites. A pair passes only when both answers pass.

## Result

**Mean strict score 0.042522 → 0.848142.** Equal weights for 67 growth challenges and 192 Cell Painting pairs. One H200, bf16, greedy, thinking off, 128 and 400 tokens per turn, 40 GiB batching budget. Three seeds repeat the same cases. Means use exact counts, base rounded up and V3C down.

| Fraction successful | Base | V3C |
|---|---:|---:|
| Equal-weight primary, seed 1 | 0.042522 | 0.848142 |
| Equal-weight primary, seed 2 | 0.042522 | 0.848142 |
| Equal-weight primary, seed 3 | 0.042522 | 0.848142 |
| Growth, strict | 0.074627 | 0.701492 |
| Growth, verdict only | 0.388060 | 0.820895 |
| Regular layout, strict | 0.029851 | 0.865671 |
| Regular layout, verdict only | 0.388060 | 0.865671 |
| Cell Painting, strict pairs | 0.010417 | 0.994791 |
| Cell Painting, strict members | 0.114584 | 0.997395 |
| Cell Painting, verdict only | 0.421875 | 0.997395 |

## How to reproduce

```bash
python scripts/training/sft.py competition/assay_lab/train/qwen3-8b-assay-v3c-lora.yaml
```

Seed 20261202, one H200, 128.27 minutes, 3072 tokens, batch 4, accumulation 4. [Evaluation](assay_lab/README.md) · [Evidence and checks](assay_lab/results/README.md) · [Overlap](assay_lab/results/overlap/README.md) · [Follow-up](assay_lab/results/repair/README.md)

## What it builds on

[Pilot and reference models](assay_lab/PLATFORMS.md#other-development-references), [BRCA profiling](https://github.com/labsyspharm/brca-profiling/tree/1e5e073fde2f367c63e7e2ead96ee7bb9353d21f), [HMS LINCS](https://lincs.hms.harvard.edu/hafner-natmethods-2016/), [Cell Painting Gallery](https://github.com/broadinstitute/cellpainting-gallery#complete-datasets), [JUMP-MOA](https://github.com/jump-cellpainting/pilot-data-public/tree/c1a5dd9304d02c18605dab11aad1440f91eaa2e2), [CPJUMP1](https://github.com/jump-cellpainting/2024_Chandrasekaran_NatureMethods_CPJUMP1/tree/0d64eabc8ca665b2c75a49a03bcdbd97924b1385), [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218), [Qwen3-30B](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507), [gpt-oss](https://huggingface.co/openai/gpt-oss-120b), [BFCL](https://github.com/ShishirPatil/gorilla/tree/cd9429ccf3d4d04156affe883c495b3b047e6b64/berkeley-function-call-leaderboard), [ARC](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453), [MMLU](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe), [GSM8K](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866), [NCI-ALMANAC](https://wiki.nci.nih.gov/display/NCIDTPdata/NCI-ALMANAC), [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [IFEval](https://huggingface.co/datasets/google/IFEval/tree/966cd89545d6b6acfd7638bc708b98261ca58e84).

## Limits

We refit after dropping 961 rows and reused a known evaluation. Fixed programs are strong here. On [fictional pairs](assay_lab/results/contrast/README.md) requiring both conditions, V3C cited enough evidence in both versions on 24/24 pairs and solved 0/24. On [selected ARC questions](assay_lab/results/general/README.md) with thinking on, visible successes fell from 65 to 28 of 96. With thinking on, the base, V3C and a later refit, V3D, got 56 → 46 → 44 of 64 exact instructions right. V3D lost 18.75 percentage points against the base, exceeding our 10-point limit.

## Acknowledgment

- Rules read and accepted by: @kshitijg92, 2026-12-13
