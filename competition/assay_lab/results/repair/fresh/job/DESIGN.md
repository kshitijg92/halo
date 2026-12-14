# Can the new adapter finish answers to new questions?

The first two ARC-Challenge panels showed large losses in visible answers for V3C. Both outcomes preceded this intervention. This panel is a development check created after seeing the problem. It can change which adapter is proposed. It cannot support a blind estimate on the submitted tasks or a prediction of the organizers' private test.

## What gets tested

- Run the pinned Qwen3-8B base, V3C and V3D on the same 80 questions, with thinking enabled and then disabled. Include V3C as a historical control. The decision rule compares V3D with base. Compare changes over the exact same inputs. For ARC use the same parser, decoding settings and 8,192-token budget for enabled thinking, and greedy decoding with 48 tokens for disabled thinking. Report both visible parsed correctness and the stricter single-letter count. An unclosed or malformed thinking block earns no credit even if it contains a correct answer.
- Also report 32 different arithmetic questions using the existing GSM8K parser, with a 4,096-token limit for thinking on and 768 for thinking off. Flexible numeric matching and the stricter boxed result are separate. This probes a possible cost of shortcutting longer solutions. The flexible parser does not establish that an explanation is correct.
- For 64 independent requests across eight small instruction templates, require a normal stop and an exact visible string. Strip only outside whitespace and one complete thinking block. Preserve internal whitespace and punctuation. Try both modes, capped at 2,048 and 128 tokens respectively. These test only the eight described transformations.
- Count empty and nonempty closed blocks, unclosed replies ending at EOS or at cap, malformed markers, replies without tags, total generated tokens and visible success by block type. A nonempty block is a structural observation, and says nothing about the quality of internal processing. No generated text is retained. All sample sizes refer to input counts. The settings differ in sampling, budget and prompt suffix.

In each arm and task reset the seed to 20261213 and keep batches of 32 in the same order. Thinking on uses sampling at temperature 0.6, top-p 0.95 and top-k 20. Initial model loads and the two LoRAs use BF16 with SDPA on one H200. Each adapter starts from its own newly loaded base. No merged adapters or per-answer retries. A single pass per input and setting leaves sampling uncertainty.

## Eligibility and controls

Use the same pinned files, topic screen and physical-science filter as the broad diagnostic. In source order remove historical panels, including the earlier two sets of 96, and duplicate normalized prompts. Select 80 of 94 eligible ARC questions with Random(131220269) and 32 of 351 eligible GSM8K questions with Random(131220270). See new_draw.py for reconstruction and the independent synthetic instruction generator. Unused in the historical project panels does not imply unseen in pretraining. The 64 instruction requests are new template instances. The training exercises also contain general math and text tasks.

The dated decision rule requires the new adapter to finish with no more than four unclosed ARC replies in the thinking-enabled condition and to score within eight visible successes of base or better in each condition. Report any losses on the other measures. A clear collapse on a secondary family triggers review even if the ARC gate passes. The known broad panel, missing-evidence task and ordinary development split are separate. A completed check is never repeated to select a more favorable seed.

### Historical near match

Before inference we noticed one question very close to a historical smoke question, despite a different source position and prompt. Retain the full 80 for the declared comparison. As a sensitivity check also report the 79 whose full-prompt five-word Jaccard similarity to each of the 692 historical prompts is below 0.90. Use lowercase ASCII alphanumeric words, keeping digits, and sets of contiguous five-word windows. This calculation only affects reporting groups after generation.
