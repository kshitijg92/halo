# Rerun on the same cohort

Run `python3 -I -B -S verify_reproduction.py` from the extracted folder. It needs only Python 3.11 or newer, the standard library and [the counts](reproduction.json). No GPU, model or internet connection is required to verify the score arithmetic. Run the full evaluation separately using the article instructions to obtain fresh observations.

The original scores remain the headline. The new run used the proposed release code, identical model and data snapshots, and three separate client invocations per model. We staged inputs in a private environment before evaluating. Anonymous access and a fresh training run are separate checks. Revisions refer to the snapshots tested. A subsequent readme or credit update can change a repository revision. The evaluator archive digest identifies the code bundle used for this check.

We report every completed seed. The count of container registry failures covers these evaluation jobs only. A 429 response while retrieving the container manifest produced no model report. We retried the same settings and used the first complete attempt. No scores were replaced in the original experiment. Times include different types of overhead. Do not use them as a matched serving benchmark. Aggregate similarity cannot establish that individual answers were identical.

## Methods Reader

### How many completion tokens did the same form require?

In the H200 repeat, the base model averaged 10,012 completion tokens per scored reply and r3 averaged 2,341. That is a 76.6% reduction **for scored replies**. Both used the seven-field form with thinking enabled. We use the server's completion-token count, not the length of the visible fields. Each arm has 489 observations of 163 claims across three seeds. The data include the final unreadable replies.

| Seed | Base mean | r3 mean | Extra tries on base | Extra tries on r3 |
|---|---:|---:|---:|---:|
| 1 | 10,196.4 | 2,303.8 | 14 | 4 |
| 2 | 9,774.8 | 2,337.9 | 18 | 3 |
| 3 | 10,064.9 | 2,382.7 | 16 | 5 |

The evaluation client sends at most one additional request per unreadable first reply. In the released evaluator, `methods_eval/score.py` selects one completion per claim. When the first reply fails, that means the retry, including a retry that is also unreadable. The aggregate does not give the discarded reply's length. In `methods_eval/core.py` and `methods_eval/client.py`, the cap is 16,384 tokens per completion and can fall when context is short.

Let m be a model’s mean over 489 scored replies and r its retry count. Allow for rounding to tenths. The full output per claim presentation, including earlier returned replies, is between m − 0.05 and m + 0.05 + 16,384 × r / 489. For the smallest proportional reduction, divide the tuned upper bound by the base lower bound and subtract from one. For the largest, reverse the two endpoint choices. The resulting range is 72.597% to 79.851% before rounding out to **72.5%–80.0%**. This is a deterministic range conditional on the logged counts and cap. It describes these requests only. The checker recomputes the range from the six rows and tests five malformed records.

This excludes input tokens, failed transport attempts, server work without a returned completion, and all latency or price estimates. The separate 2,208-claim comparison in the article uses a different prompt for base and measured both attempts directly.

### Scope and recovery

We use 2 TP / (2 TP + FP + FN) for each seed and average F1 across seeds with equal weights. The printed per-seed score is rounded. The arithmetic uses counts. Each repetition aims at the same 163 claims, 95 papers and 28 reference exclusions. The three historical incomplete attempts appear in the separate Methods checks download. The six retained historical counts are reproduced here.

The new jobs used two H200s, a separate server per seed and the CLI described in the article. Each arm fetched 18 XML files separately and verified all 23 reconstructed prompts before running. A separate CPU preflight ran once as well. Recovery times describe that network operation only. Each evaluator ran with 140 supplied prompts and 23 reconstructions reused across its three seeds. The inference software used sampling. There are repeated measurements of one cohort. A change between estimates neither adds papers to the study nor identifies a cause for the difference.
