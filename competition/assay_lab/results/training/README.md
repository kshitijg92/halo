# Does the quoted text occur in the paper excerpts?

A search of the whole user prompt finds all 4,470 nonblank quotes. That search includes an automatic extractor's prefilled answer. Restricting the search to the supplied publication excerpts leaves **two quotes in two rows that appear only in that prefill**. One is a duration, the other a treatment. This is an automated audit of the Methods Reader r3 training data. It cannot judge whether the source supports a value or whether the explanation is sound.

## Reproduce offline

Use Python 3.10 or later and the original `train.jsonl`. This check uses the standard library and emits aggregate JSON only. It requires the exact 15,095,778-byte file with SHA-256 `48f7dd6f172e77a6f6fe48c7e6accf1d4f137bd9bdd3c2a2262e03acd1971245`. Reserializing JSON changes the fingerprint.

```bash
set -o pipefail
python3 -I -B audit.py train.jsonl | cmp - results.json
```

A zero exit status means the report matches byte for byte. Run the command without the pipe to see the counts. Checksums identify the fixed template delimiters and field names. The script processes no evaluation files.

## The source boundary matters

All 704 assistant targets parse as single JSON objects with seven expected keys and value/quote pairs. All 4,436 reported values have a quote. Among 492 fields marked unstated, 34 have quotes and 458 are blank. Shape checks cannot verify domain categories or biological truth.

| Search scope | Unmatched quotes | Rows affected |
| --- | ---: | ---: |
| Main paper context, literal | 55 | 33 |
| Main paper context, normalized | 46 | 25 |
| Main context plus local claim and adjacent sentences, normalized | 34 | 18 |
| All supplied publication excerpts, literal | 11 | 11 |
| All supplied publication excerpts, normalized | 2 | 2 |
| Whole user prompt including prefill, normalized | 0 | 0 |

Normalization preserves case, harmonizes spaces, dashes and micro symbols, and strips surrounding spaces, periods and straight quotation marks from the query. Of the 46 main-context misses, 32 occur verbatim in extra Methods excerpts, 11 in the focal sentence or table and one in a neighboring sentence. Four of these 44 also occur in prefill. The two remaining flags could reflect omitted text. A hit can also be weak evidence. In the main context, 63 matching quotes contain at most two word tokens.

## Recurrence and sampling

Across 430 papers, no two user prompts are identical, even after normalization. Nine repeated answer groups cover 19 rows when excluding reasoning. Among 247,456 user-prompt pairs, 261 pairs touching **337 rows** have Jaccard similarity of at least 0.90. All share a paper. Lowering the threshold to 0.80 yields 278 pairs, still all within papers. Treat rows from the same paper as clustered.

Similarity uses sets of consecutive five-word sequences after Unicode NFKC and case folding. It removes sequences occurring in at least 5% of prompts. The report includes 1%, 10% and unfiltered checks. It cannot measure overlap with evaluation data.

The fixed 100-row sample covers 93 papers, 51 sentence rows and 49 table rows, compared with 363 and 341 in the full set. Three sampled rows miss the main context and one misses all supplied excerpts. A close neighbor exists for 37 sampled rows when compared with all 704. The sample underrepresents rows from four-row papers, with 4/100 against 80/704. Rank zero-based line numbers by SHA-256 of the UTF-8 seed in `results.json` followed by the decimal index. Take the lowest 100, breaking ties by line number. This is a reproducible retrospective sample. No human ratings are implied.
