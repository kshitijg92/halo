# Reconstruct the public question samples

The samples contain 96 questions each. This package provides selection metadata and parsing code. Supply your own copies of the original public **test** parquets at the pinned revisions below. Give each file the suggested local name in a folder called `sources`. Download the actual parquet files, including their original row order. A converted or recompressed file will have a different digest.

| Task | Local filename | Pinned test source |
| --- | --- | --- |
| ARC-Challenge | `arc.parquet` | [ARC-Challenge test parquet](https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge/test-00000-of-00001.parquet) |
| MMLU | `mmlu.parquet` | [All subjects, test parquet](https://huggingface.co/datasets/cais/mmlu/resolve/c30699e8356da336a370243923dbaf21066bb9fe/all/test-00000-of-00001.parquet) |
| GSM8K | `gsm8k.parquet` | [Main test parquet](https://huggingface.co/datasets/openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet) |

With Python 3.11 or newer and PyArrow available, run the following in the folder containing `questions.py`. Choose a new output directory. Specify only the tasks relevant to your comparison.

```sh
python questions.py --source-dir sources --out recovered --bench mmlu gsm8k
```

For all three tasks, omit `--bench mmlu gsm8k`. The helper reads the supplied parquets locally. It checks the source hashes, reconstructs historical exclusions and the new draw, checks every ordered source index, and verifies the exact UTF-8 JSON bytes against the frozen sample hashes. The [sample metadata](samples.json) records the SHA256 of each parquet and resulting JSON array, each source revision and every zero-based row index in presentation order.

## How rows were chosen

For each test file take 400 earlier evaluation rows by sampling without replacement with Python's `random.Random(20261204)`. Then draw a separate smoke sample with `random.Random(20261205)` from the sorted remaining source indices. Remove those 100 ARC, 100 MMLU or 200 GSM8K smoke rows as well.

* ARC has 672 eligible rows of 1,172.
* MMLU has 13,515 eligible rows of 14,042. Case folding and whitespace normalization remove 27 additional duplicate prompts after the exclusions.
* GSM8K has 719 eligible rows of 1,319. The same duplicate rule removes zero additional rows.

For MMLU and GSM8K exclude normalized prompt matches with earlier rows and keep the earliest eligible occurrence of repeated prompts. Take 96 from the sorted eligible indices using `random.Random(20261213).sample` separately for each task, retaining draw order. All selected normalized prompts are unique within each task and disjoint from those historical sets. The exclusions describe this evaluation history. Pretraining exposure remains unknown.

## Scoring

Each array gives `prompt` and `gold`. Multiple-choice tasks also include `n_options`. Send **only the prompt** to the model, as a single user turn. Use the renderer, stop tokens, mode and token limits specified for the model being tested. Apply identical settings within each base and tuned comparison. Keep array order fixed in both arms.

For the frozen Methods probe, ARC uses the same scoring function as MMLU. Call it with the name `mmlu` for either multiple-choice task. The runner removes closed reasoning and rejects unfinished replies before scoring. The sibling module `parsers.py` exposes `score(bench, item, reply)`. For ARC and MMLU the normal parser tries a whole option letter with optional decoration, a leading letter, the last answer phrase, and finally a single unambiguous letter. Strict scoring requires the whole decorated letter. GSM8K uses the number in the last boxed expression where available and otherwise the final number. It accepts absolute error below one millionth. Strict GSM8K requires a correct boxed number. An unclosed thinking block fails visible scoring. The legacy diagnostic credits parseable text even in such an unfinished reply. Count unparsed answers as failures and preserve the denominator.

The helper can also be used in memory from the folder containing the modules.

```python
from questions import rebuild
from parsers import score

items = rebuild("mmlu", "sources/mmlu.parquet")
assert len(items) == 96
assert score("mmlu", items[0], "")["correct"] is False
```
