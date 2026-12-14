# V3D regression check

Repeat the existing general panel. The V3C design below is historical. We have seen the V3C results. The follow-up uses the same base, settings, questions and parser to check for regressions as stated in the V3D decision plan. It is a development check.

# Can a user still get an answer?

This secondary check compares Qwen3-8B with the final V3C adapter on the same base. The measurement plan was set on December 13, 2026 before inference for this check. It follows the project's earlier unfinished ARC replies and function-call diagnostics. These are public benchmark slices and templated probes. Do not infer a score on an organizer's hidden tests from them. This run has no role in checkpoint selection.

## Questions and predictions

1. **Does the reader finish an answer?** The primary comparison is visible accuracy on 96 ARC-Challenge questions with thinking enabled. We expect more unfinished thinking blocks and lower visible accuracy after tuning. Count unclosed replies that end at a stop token separately from replies cut off by the budget. Also show the old permissive count and the number of apparent successes that came only from unfinished blocks.
2. **Can the model supply the requested function and arguments?** The tool comparisons use 96 BFCL calls, 48 BFCL prompts with no relevant tool, and 128 fictional requests in each of two formats. Report each comparison separately. A strict JSON loss alongside retained native syntax would suggest an interface-specific change. A loss across both would broaden the concern. Both outcomes are plausible. The two formats also differ in wording, tool declaration and completion contract.
3. **Are other answers still usable?** Report 128 multiple-choice MMLU prompts, 96 GSM8K questions and 32 exact repetition controls with distractor tools in both formats. Together with ARC thinking off, these check other aspects of answer delivery.

No composite score, equivalence claim or pass threshold. For each count use its full denominator and report the two discordant cells. A tuned-only success is a win for correctness. A tuned-only timeout is a regression. The disjoint groups for a task add back to that task. Prefixes and mode changes reuse the same items. The four mock templates have repeated structure, so 128 observations give limited information on new kinds of tools.

## Inputs

The source manifest gives test revisions, paths and SHA-256 digests. Use the original file bytes. No service is called from the runner. Each source contains ordinary public evaluation questions. The separately built private payload includes prompts and references. For redistribution use the recovery code and manifest, omitting `questions.json`. The runner needs no private sessions, saved model responses or training file.

- [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge/test-00000-of-00001.parquet), [MMLU](https://huggingface.co/datasets/cais/mmlu/resolve/c30699e8356da336a370243923dbaf21066bb9fe/all/test-00000-of-00001.parquet) and [GSM8K](https://huggingface.co/datasets/openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet) use original test row order. Remove the 400 earlier evaluations, the 100 ARC and MMLU or 200 GSM8K smoke items and the earlier 96-item probe for each source. Drop duplicate prompts after case folding and whitespace normalization. In these public sources exclusion by index documents project history. It cannot establish pretraining novelty.
- The topic filter in `recover.py` limits ARC to general physical science and MMLU to eight subjects with 16 questions per subject. It also narrows the arithmetic and tool prompts. The filter was refined after inspecting aggregate vocabulary counts and before any decodes. It uses prompt wording and, for BFCL, the supplied function and answer metadata. Use the identical deterministic selection, with Python random seed 13032612. The resulting samples do not represent each full benchmark.
- [BFCL v3](https://github.com/ShishirPatil/gorilla/tree/cd9429ccf3d4d04156affe883c495b3b047e6b64/berkeley-function-call-leaderboard/bfcl_eval/data) uses a subset of the project's previously tested holdout. Its archived, hash-pinned audit excluded 45 of 380 items where a function's lowercased name after the final period matched any name in the rehearsal set. These exclusions are listed in `sources.json` and use the same rehearsal inventory as V3T. This is a lexical screen. Similar functions with different names remain possible. After topic and duplicate screening we draw 24 each from simple, multiple, parallel and parallel multiple, plus 48 irrelevance cases. We retain the same Python description suffix, native Qwen template and local scorer port. See `bfcl_ast.py` for its treatment of ASTs, argument types and parallel calls. It credits irrelevance when no call decodes, including some empty or malformed replies. Report `plain_complete` alongside it as a stricter diagnostic requiring a nonempty, ended response without a tool tag, bare JSON or unfinished reasoning. The BFCL authors' original checker is under Apache 2.0. The included port identifies changes at the top of the file and preserves the accompanying license.
- The mock requests reuse the project's fixed calendar, label, caption and length tasks from the earlier cross-interface study. The `new` key in the generator refers to that study's grouping. Only those 128 requests and 32 unrelated word repetitions are used here. For each request, hold function order, argument types and the intended call constant. Plain chat requires one bare JSON object. Native chat declares tools through the original Qwen template, requiring one requested call inside a single tool tag pair. The word controls have no one-call instruction. No function is executed. Both contracts check exact key sets and typed values, reject duplicate keys and extra text and trim outer whitespace. Report successful calls in another wrapper or a single Markdown fence separately, with no extra credit. Call categories 0 to 3 follow the generator order.

## Inference and scoring

Run from the same local copies in Halo hopper 1.3.0 on one H200. Pin the five base weight shards, tokenizer and metadata to [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218). Supply the adapter weight and configuration digests from the training record before launch. Use Transformers BF16 with SDPA, first the frozen base and then the unmerged rank-16 LoRA. Each stage shares its ordered token sequences across arms and resets the random seed to 20261213. Use left padding and batches of 32, with a final partial batch for BFCL. Stop on the first token ID 151645 or 151643. An output exactly at its budget with a final stop token counts as ended. Token counts include that stop.

| Stage order | Cap | Decoding |
|---|---:|---|
| ARC off | 48 | Greedy |
| Mock JSON | 128 | Greedy |
| Mock native | 128 | Greedy |
| BFCL | 512 | Greedy |
| MMLU | 48 | Greedy |
| GSM8K | 768 | Greedy |
| ARC on | 8,192 | Sample, temperature 0.6, top-p 0.95, top-k 20 |

The first six stages use the template's empty thinking prefix. ARC on leaves the thinking mode enabled. The two ARC modes also differ in sampling and response budget. Their contrast cannot isolate the contribution of thinking. Report cuts at 128, 512 and 2,048 tokens from the same long sampled sequences. They estimate what was visible by that point in the recorded decode. They are dependent observations. Sampling uses a batched random stream. Identical seeds do not imply identical token-level draws.

For academic questions, complete thinking blocks are stripped. Unfinished or malformed thinking tags yield no visible credit. The legacy diagnostic uses the older parser regardless of incomplete tags. Multiple choice tries a whole decorated option letter, a leading option letter, a final answer phrase or a single unambiguous standalone letter. Strict accuracy requires the first rule. GSM8K uses the last boxed number where possible and otherwise the last number, with a tolerance below one millionth. Strict accuracy requires a correct boxed number. Unparsed replies fail. All counters preserve the full denominator.

A complete result requires all seven stages in both arms and matching paired marginals. The runner writes aggregate counts after each complete stage. The default time limit is 2,880 seconds including load, with 20 seconds reserved for teardown. If the deadline interrupts a stage, no partial rate is reported for it. Mark unfinished work as missing and keep the attempt. Only a technical failure permits rerunning the exact fixed job. Keep the first complete result and all known failed attempts. No retries on wrong answers. The runner does not save decoded text, reasoning, or item-level outcomes.

## Rebuild and verify

Use Python 3.11 or newer. Place the three public parquets in a source folder at the relative paths below. Place the five BFCL files named in `sources.json` in a second folder and their four answer files in its `possible_answer/` subfolder. The recovery step requires PyArrow. It never downloads files. For example, from the source package with two sibling source folders and an existing result folder, run

```text
parquets/allenai__ai2_arc/ARC-Challenge/test-00000-of-00001.parquet
parquets/cais__mmlu/all/test-00000-of-00001.parquet
parquets/openai__gsm8k/main/test-00000-of-00001.parquet
```

```sh
python -I -B recover.py --parquets ../parquets --bfcl ../bfcl --out questions.json
python -I -B tests.py
python -I -B run_probe.py --self-test
python -I -B run_probe.py --model "$BASE" --adapter "$ADAPTER" \
  --adapter-sha "$WEIGHTS_SHA256" --config-sha "$CONFIG_SHA256" \
  --out "$RESULT_DIR/probe.json" --budget-seconds 2880
python -I -B verify.py "$RESULT_DIR/probe.json" \
  --adapter-sha "$WEIGHTS_SHA256" --config-sha "$CONFIG_SHA256"
```

Use a fresh output path per attempt. The first three checks run on CPU. The last command verifies denominators, paired cells, stage coverage, tag status, prefix and subgroup totals. It cannot reproduce a measurement without inference.
