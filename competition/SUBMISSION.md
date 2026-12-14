# Submission

## Track

- Track: `ft-nemotron` · **Methods Reader**
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Best-use tracks: modal, baseten, nebius, lovable
- Team lead: @kshitijg92 · [Platform evidence](assay_lab/PLATFORMS.md) · [App code](https://github.com/kshitijg92/assay-investigator)
- Branch of the public fork that holds the final code: [`assay-lab-ft-nemotron`](https://github.com/kshitijg92/halo/tree/assay-lab-ft-nemotron)

## What changed and why

A curator can double-count a result quoted from another paper. We trained Nemotron with Halo SFT to extract seven fields. A fixed rule checks six for reasons to exclude a claim. Passing means no exclusion was found.

## Result

**Mean exclusion F1 0.732438 → 0.793843.** First three rows only. Same 163 claims, 95 papers and 28 exclusions, one job, two H200s, vLLM TP2, bf16, thinking on, temperature 0.6, context 32768, up to 256 requests at once. We averaged exact seed scores. Base rounds up, r3 down.

| Exclusion F1 | Base | r3 |
|---|---:|---:|
| Paired release · seed 1 | 0.727273 | 0.793650 |
| Paired release · seed 2 | 0.716418 | 0.800000 |
| Paired release · seed 3 | 0.753624 | 0.787878 |
| Original server · seed 1 | 0.694445 | 0.806451 |
| Original server · seed 2 | 0.742858 | 0.825396 |
| Original server · seed 3 | 0.724638 | 0.812500 |
| Earlier offline, same claims | 0.686568 | 0.800000 |
| SCALE-1, teacher labels | 0.790811 | 0.878748 |
| Separate H200 jobs · seed 1 | 0.742858 | 0.781250 |
| Separate H200 jobs · seed 2 | 0.685715 | 0.852459 |
| Separate H200 jobs · seed 3 | 0.704226 | 0.787878 |

## How to reproduce

```bash
torchrun --nproc_per_node=8 scripts/training/sft.py competition/assay_lab/train/methods-lightning-r3.yaml
```

Seed 20261215, eight H200s, 7.45 minutes, one packed sequence per device up to 16384 tokens. [Server and client](assay_lab/methods_eval/README_EVAL.md) · [Counts and checks](assay_lab/results/README.md) · [Source swaps](assay_lab/results/source_swap/README.md)

## What it builds on

[Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/) and PMC, [Cellosaurus](https://ftp.expasy.org/databases/cellosaurus/cellosaurus.txt), [Nemotron Ultra](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16), [gpt-oss](https://huggingface.co/openai/gpt-oss-120b), [NCI-ALMANAC](https://wiki.nci.nih.gov/display/NCIDTPdata/NCI-ALMANAC), [ARC](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453), [MMLU](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe), [GSM8K](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866) and [Tsuchiya et al.](https://doi.org/10.3390/jpm11111075).

## Limits

A person reviewed 43 flagged cases, saving 40 decisions after seeing AI opinions. A direct base prompt was competitive offline. On 128 fictional requests strict JSON fell from 127 to 17 correct. Required native calls scored 127 and 126.

## Acknowledgment

- Rules read and accepted by: @kshitijg92, 2026-12-13
