# Methods Reader on independently written items

The [release evaluation](../../methods_eval/README_EVAL.md) measures a fixed 163-claim set. Its three file hashes are required. For other text, use this separate program with your own excerpts and references. It cannot update the benchmark or reproduce its score. We claim no new measurements here.

## Check the interface

Python 3.11 or later and its standard library are sufficient. Run the commands from the checkout root.

```bash
CHECK=competition/assay_lab/results/new_items/check.py
python3 -I -B -S "$CHECK" --self-test
```

The self-test uses invented source notes and a mock client. It exercises a valid first answer, a retry that succeeds and one that remains unreadable. It also checks that changing the labels and source IDs leaves the rendered prompt unchanged. No model or network is used.

## Prepare a local file

Each line is a JSON object with a unique `id`, a `paper` identifier shared by claims from the same document, `claim_text`, `paper_text` and a Boolean `exclude`. Use short opaque identifiers containing letters, digits, dots, underscores or hyphens. Set `exclude` to true for a documented exclusion under the [reference rule](../../methods_eval/README_EVAL.md). A false label means the source provides no reason for exclusion. It does not certify that the conditions match.

These two toy lines illustrate the file format. They are too small and too simple for an efficacy estimate.

```json
{"id":"a01","paper":"p18","claim_text":"Origin of value 8","paper_text":"Our table reports our own reading of 8.","exclude":false}
{"id":"a02","paper":"p92","claim_text":"Origin of value 9","paper_text":"We quote the value 9 from an earlier article.","exclude":true}
```

Keep references out of both text fields. Select sources independently, avoid training papers and duplicates, and assign labels before seeing any predictions. Preserve the exact wording, excerpt boundaries and document grouping. Keep the rights and citation record for each source. A change in excerpt selection may change the task.

Set `ITEMS` to the file you created. Validation prints the input and prompt hashes, item count and distinct prompt count. An exact duplicate is visible in those counts. The check cannot detect a near duplicate or validate a reference label.

```bash
python3 -I -B -S "$CHECK" --check "${ITEMS:?}"
```

## Optional local inference

Use the same [vLLM configuration](../../methods_eval/README_EVAL.md#serving-the-models) as for the measured study, with an unauthenticated server bound to loopback. Copy `input_sha256` from validation into `INPUT_SHA256`. Set `PORT` to its local port, `MODEL` to the exact served model name and `SEED` to the requested seed. Only this mode sends the rendered messages to your local server. The server can log requests. Use only material appropriate for that machine.

```bash
python3 -I -B -S "$CHECK" --run "${ITEMS:?}" --expected-sha256 "${INPUT_SHA256:?}" \
  --model "${MODEL:?}" --port "${PORT:?}" --seed "${SEED:?}"
```

The initial prompt uses the two text fields in the existing extraction template. The client, decoding, retry, parser, exclusion rule, F1 and document-level bootstrap come from the same [evaluation modules](../../methods_eval/methods_eval/). No corpus retrieval is performed here. First replies and prompts used to generate retries pass through private temporary files. The output contains only aggregate statistics, run identifiers and hashes. The optional route has a mock-client test. The reported GPU comparison used the primary command.

For a comparison, hold the file and prompts fixed for both models at seeds 1, 2 and 3. Check both hashes, coverage and exclusions on every run. Compute F1 from the unrounded counts for each seed before averaging. A zero denominator gives undefined F1. Report the counts in that case. The paper-level interval describes a single run and cannot establish uncertainty for the gain. Record source selection, labeling and all outcomes separately from the [release result](../README.md).
