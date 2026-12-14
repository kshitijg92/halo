# Assay Lab · which data went into the release?

An earlier adapter, V3T, drew on 13,984 rows. We rebuilt the source lineage and excluded every row linked to the multicenter reproducibility study. We used the retained rows, in their original order, for a fresh LoRA on the public Qwen3-8B base. No prior adapter supplied weights. The study-specific exclusion addresses a redistribution question. It is not an experiment about the value of those examples.

| Check | Result |
|---|---:|
| Multicenter episodes omitted | 584 |
| Growth episodes omitted / rows removed | 264 / 641 |
| Table-query episodes omitted / rows removed | 320 / 320 |
| Remaining assay episodes / rows | 5,216 / 11,030 |
| Unchanged rehearsal rows | 1,993 |
| Distinct training lines retained | 13,023 |
| Exact retained rows also present in the omitted set | 0 |

We matched source references to full training episodes, including surrounding evidence, and reconstructed their outputs. Matching a cell-line name alone would have flagged 166 retained rows from the independent BRCA source. The earlier sampling balanced labels and routes across sources. Retaining enrollment choices preserves some of that design. The current generation paths require no data from the excluded study.

## Two checks of the final bytes

1. [Replay](../pipeline/v3/REBUILD_CLEAN.md) starts with the recorded training episodes and action choices. It invokes the original renderers, including scorers on those training trajectories. It verifies 21 pinned checkout files.
2. [Source reconstruction](../pipeline/v3/REBUILD_SOURCES.md) begins with the source tables and 83 pinned checkout files. It also needs a compact recipe that records choices and generated wording, retained tool responses and order. The [20 source files](../pipeline/v3/sources_clean.tsv) were independently fetched without credentials on 2026-12-13 UTC. All 119,022,837 bytes matched the listed digests across the files.

Each path regenerated **65,999,314 bytes**, SHA-256 `21ddde0a6d4ae7e312e9a5ff90abf196f17392b2fe47abe746f546252e2a3587`. The full training file serves only as the comparison after regeneration. The two paths share original renderers, cached generation and ordering. Agreement checks identity of the data, not independent sampling. The historical `portable/rebuild.sh` and its source index are for the earlier dataset.

## Recipe transport

The [release YAML](../train/qwen3-8b-assay-v3c-lora.yaml) points to the public-format training and model IDs, the checkout's template and a fresh output under `/tmp`. The worker verified the train file, template and initial recipe by SHA-256. It supplied these as local paths together with the base snapshot and the output directory. For release, `model_revision` names exactly the snapshot that was materialized in the job. All training settings are unchanged. The [training log](training.json) records the initial YAML digest, actual steps, curve and in-image SFT digest. The initial YAML can be reconstructed by omitting the one `model_revision:` line from the release file.

The worker ran the public Halo 1.3.0 Hopper image's SFT program from `/workspace`. Its SHA-256 matches tag v1.3.0. The competition checkout has a later change to the VLM probe name. This is a text-only SFT run. We have not established binary identity of the full software trees. For transport we set the adapter metadata's base name and revision back to the Hub ID and measured snapshot. We did not merge or alter the LoRA tensors.
