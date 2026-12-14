# Methods Reader · shuffled footnotes and general questions

This supplement is a secondary experiment using the same frozen base and merged r3 checkpoints. The seven-field exclusion task and its three-run F1 use a different prompt and serving configuration. Here each item is a fresh single user message. These are diagnostics chosen after earlier observations, with the [design](DESIGN.md) fixed before the comparison. None are organizer tests.

## Check the published numbers without models

Extract all files together. Use Python 3.11 or later. Both commands work offline with its standard library.

~~~sh
python3 -I -B test_public.py
python3 -I -B compare.py --verify summary.json
~~~

The first command checks three source hashes, builds the 288 fictional examples and 192 other constructed prompts, exercises parsing, validates swaps and checks the grouping logic. The second recalculates rates, paired counts, subset identities and six bootstrap intervals using [the aggregate record](summary.json). Observed counts are inputs. The verifier has no stored answers or item outcomes from which to re-estimate those counts.

For each row, `gain` means only r3 succeeded, `loss` means only base succeeded. The remaining items split into joint successes and joint failures. The change in percentage points is 100 × (gain − loss) / n. Here a positive change in correct answers favors r3. Bootstrap endpoints resample complete pairs within a task and mode with replacement, seed 20261213, draws 1–20,000, sorted entries 500 and 19,500. The intervals are descriptive, unadjusted for multiple comparisons. Repeated synthetic layouts do not supply independent trials. A zero-width interval at a ceiling provides no assurance away from these items.

The table prompt asks **CURRENT** or **PRIOR** for one column. The two notes trade places while preserving the table, tag, target and bag of words. Decisive text and the correct answer both move. `both_assignments` counts the 144 pairs solved in full. `all_twelve` counts the 24 blocks with both targets, both assignments and all three tags correct. A blank tag is the literal word EMPTY. Opposed tags are always wrong. Tag sensitivity compares alignments to oppositions at unchanged target and evidence. A change in correctness is an answer switch only when both binary responses parse. The lower bound deducts every parse failure conservatively. These tests do not diagnose an internal memory mechanism.

## Optional reconstruction and inference

The download omits benchmark text, weights and all generated answers. The [question guide](QUESTIONS.md) identifies the three source parquets, exact row selection and checksums. Place them in `sources`. Use the included source revisions, Python 3.11+ with PyArrow for preparation and a fresh working directory. A model rerun requires separately obtained weights, a compatible NVIDIA runtime and a trusted copy of the competition environment. Examine all code before using it, including custom model code. The runner uses `trust_remote_code=True`.

~~~sh
python3 -I -B questions.py --source-dir sources --out prepared
cp fixture.py parsers.py run_probe.py compare.py test_public.py manifest.json prepared/
cd prepared
python3 -I -B test_public.py
python3 -I -B run_probe.py --self-test
~~~

Use a fresh directory for each rerun. The original two jobs ran separately with one H200 each, matching software and a single local model per job. Image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`. Base [NVIDIA Nemotron 3.5 Lightning BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/tree/a9904d24bcc1d289a1950fa9d2b978c47cf903b9) and the merged model from this entry. Original merged snapshot starts `61b2aa14`. Later documentation-only revisions can change the snapshot identifier. Compare checkpoint contents. The generated reports contain ordered binary outcomes for pairing and aggregate diagnostics. Keep them local. No answer text is saved.

~~~sh
python3 -I -B run_probe.py --model "${BASE_DIR:?}" --out base.json
python3 -I -B run_probe.py --model "${MERGED_DIR:?}" --out tuned.json
python3 -I -B compare.py --base base.json --r3 tuned.json --out repeat.json
python3 -I -B compare.py --verify repeat.json
~~~

Verify that the ordered input hashes agree within both modes across the two checkpoints and with the published summary. Greedy decoding can vary across environments. Generation limits, total new tokens, input tokens, parse failures, open reasoning and cap counts are separate for each arm and mode. The mock function task executes no function. A parsed formatting reply is nonempty. Only an exact match, ignoring surrounding whitespace, receives credit. Multiple-choice and numeric parsers can award credit to explanations containing the right option or number. The stricter parser is also reported. For either scoring rule the runner counts an unfinished reasoning block as a failure.
