# Rerun on the same cohort

Run `python3 -I -B -S verify_reproduction.py` from the extracted folder. It needs only Python 3.11 or newer, the standard library and [the counts](reproduction.json). No GPU, model or internet connection is required to verify the score arithmetic. Run the full evaluation separately using the article instructions to obtain fresh observations.

This is a historical check of V3T. The current release model is V3C. All scores here predate its training. The new run used the proposed release code, identical model and data snapshots, and three separate client invocations per model. We staged inputs in a private environment before evaluating. Anonymous access and a fresh training run are separate checks. Revisions refer to the snapshots tested. A subsequent readme or credit update can change a repository revision. The evaluator archive digest identifies the code bundle used for this check.

We report every completed seed. The count of container registry failures covers these evaluation jobs only. A 429 response while retrieving the container manifest produced no model report. We retried the same settings and used the first complete attempt. No scores were replaced in the original experiment. Times include different types of overhead. Do not use them as a matched serving benchmark. Aggregate similarity cannot establish that individual answers were identical.

## Assay Lab

The historical H100 repetitions shared the counts in the original archive. The file represents the common historical counts under each of their three seed labels. Rerun values come from separate aggregate outputs on an H200. Each invocation used greedy decoding and all seven pinned evaluation files. Rerun reports contain no individual decisions. A net difference of one pass can arise through several individual changes.

We score half the fraction of 67 growth challenges passed plus half the fraction of 192 strict Cell Painting pairs passed. The CLI rounds each task rate, then its mean, to four places. The verifier computes the underlying fraction directly from the counts and accepts the renderer’s rounding at a tie. That exact fraction differs slightly from the CLI and from the conservative truncation in the entry. The exact difference in percentage points uses the fractions calculated before rounding.
