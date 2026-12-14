# How many decisions might a curator need to revisit?

These are two post-hoc calculations on the same 163 claims and three passes. Neither changes the reported score. The inputs are the [recorded confusion tables](counts.json). The checker uses no text, labels for individual claims or model responses.

## A possible review queue

Suppose a curator opens every flagged claim **and** every unreadable reply. Each claim can enter the queue once per pass. The number of records to review falls in each pass, but the ranges for missed exclusions overlap. We cannot infer curator time saved or establish that fewer exclusions would escape review.

| Seed | Base reviews | r3 reviews | Fewer reviews | Exclusions outside base queue | Exclusions outside r3 queue |
|---|---:|---:|---:|---:|---:|
| 1 | 38–40 | 35 | 3–5 | 2–4 | 3 |
| 2 | 39–42 | 37–38 | 1–5 | 1–4 | 1–2 |
| 3 | 41–42 | 38–40 | 1–4 | 1–2 | 0–2 |
| All three | 118–124 | 110–113 | 5–14 | 4–10 | 4–7 |

Let X count unreadable replies on exclusions. The scorer counted those as misses and the other unreadable replies as false alarms. Reviews equal TP + FP + X. Exclusions left outside the queue equal FN − X. If U replies were unreadable, X falls between max(0, U − FP) and min(U, FN). The shorter queue in each range leaves **more** exclusions outside it. These ranges are compatible counts. The three passes are repeated presentations of one cohort.

## What if the first pass missed exclusions?

A human reviewed the 43 preliminary exclusions. For 40, the saved decision followed presentation of AI second opinions. The other 120 kept their first-pass labels. Consider one particular failure mode. Suppose x included claims should have been excluded. Use the same revised labels for all six runs and keep the replies fixed.

For the largest possible advantage to base, turn x base false alarms into true positives and x r3 true negatives into misses. The recorded totals allow those counts. For any one run a changed reference can help base by at most this much and harm r3 by at most this much. An unreadable answer stays wrong. Compute F1 twice per seed, take the difference, then average the three differences. This assumes the most unfavorable overlap of errors, which is unknown.

| Hypothetical additional exclusions | Lower bound on mean r3 gain in F1 points, rounded |
|---:|---:|
| 0 | +6.14053 |
| 1 | +3.07523 |
| 2 | +0.09982 |
| 3 | -2.78960 |

The bound crosses zero at 3 additional exclusions. The aggregate counts alone can no longer establish the sign. They do not tell us whether such a set exists. This stress test estimates neither the number of reference errors nor the probability of a reversal. It covers one direction of label change. A single paper can contribute multiple claims. An independent second reading of all the remaining claims would address this uncertainty more directly.

## Reproduce

Run `python3 -I -B -S sensitivity.py` from this folder. [Exact fractions and ranges](sensitivity.json) · [Queue rule and independent enumeration](selection/queue_bounds.py) · [Previous assessment](selection/README.md) · [Release results](README.md)
