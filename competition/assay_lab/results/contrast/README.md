# When a missing observation matters

Within each pair the opening looks identical. One value differs between the two records, but the model can see it only by inspecting the record. A second value stays missing in both versions. Under an AND rule a known failure suffices to reject the claim. Under OR a known success suffices to support it. The other version is unresolved. These fictional cases isolate a decision about evidence. Each pair has to pass on both versions.

| Outcome | Base → V3C |
|---|---:|
| Both versions strictly correct | 0/48 → 2/48 |
| Both verdicts correct, ignoring evidence | 0/48 → 2/48 |
| Sufficient evidence cited on both versions | 0/48 → 29/48 |
| Answered unresolved on both versions | 4/48 → 33/48 |
| Changed the verdict | 1/48 → 3/48 |
| Both verdicts readable | 48/48 → 48/48 |
| AND pairs strictly correct | 0/24 → 0/24 |
| OR pairs strictly correct | 0/24 → 2/24 |
| Cases with sufficient evidence cited | 9/96 → 71/96 |
| Sufficient evidence but wrong label | 3/96 → 27/96 |

On strict pair success, V3C alone solved 2, base alone solved 0, both solved 0 and neither solved 46. We score the two replies jointly. The exercise can distinguish some errors in acquiring evidence from errors in using it. It cannot recover a fraction of decisions attributable to memory or prove a general reasoning strategy. A deterministic policy solves every pair. The synthetic panel has a small number of rules and repeated templates. Intervals from resampling its items omit template uncertainty.

### What changes when just one observation changes?

All four rows give base → V3C counts. Every pair has one decidable case and one unresolved case. The second condition stays missing throughout. The requested verdict changes between the two cases. An action that always chooses unresolved can get half the individual verdicts right and fail all pairs.

| Rule | Required verdict | Sufficient evidence cited | Answered unresolved | Strictly correct |
|---|---|---:|---:|---:|
| Both | Refuted | 3/24 → 24/24 | 0/24 → 24/24 | 0/24 → 0/24 |
| Both | Unresolved | 0/24 → 24/24 | 0/24 → 24/24 | 0/24 → 24/24 |
| Either | Supported | 6/24 → 18/24 | 4/24 → 9/24 | 6/24 → 15/24 |
| Either | Unresolved | 0/24 → 5/24 | 4/24 → 11/24 | 0/24 → 5/24 |

On pairs requiring both conditions, the models cited sufficient evidence in both versions on 0/24 → 24/24 pairs and answered unresolved twice on 0/24 → 24/24. When either condition could suffice, these counts were 0/24 → 5/24 and 4/24 → 9/24. Across all 96 cases, readable verdicts numbered 96/96 → 96/96. Counts of turns reaching the generation limit were 0 and 0.

The [evidence check](scorers.py) verifies that the cited facts match the opened record and are sufficient for the reference verdict. It checks the submitted label separately. In particular, citing a value that defeats one required condition is sufficient to reject a conjunction even if the other condition is missing. These counts describe the behavior under these rules. They do not identify an internal thought process. More sufficient citations also mean more opportunities to count a wrong verdict alongside them.

## What did the user actually receive?

On the separate 96-question ARC-Challenge check, visible correct answers were 82/96 → 85/96 with thinking off and 68/96 → 25/96 with thinking on. With thinking on, unclosed blocks were 0/96 → 64/96. A permissive earlier parser gave 68/96 → 78/96. Text inside unfinished reasoning earns no visible-answer credit.

## Scope

The [frozen protocol](DESIGN.md) describes the original V3T diagnostic. We preserved it to document the task and parameters. This repeat used V3C, the release adapter, on those same fictional questions and ARC subset. We changed the adapter and configuration digests, the model label and the corresponding runner digest only. We had seen earlier outcomes on this panel. The historical name `fresh.py` refers to that first use.

The separate [broader diagnostic](../general/README.md) uses different questions and the same distinction between a visible answer and unfinished text. These diagnostics are outside the headline score.

## Recalculate offline

In this directory use Python 3.11+ to verify the deterministic reference, aggregate tables and matched arithmetic.

```bash
python3 -I -B -S prepare_probe.py
python3 -I -B -S fresh.py
```

To run both models again, use the [ARC-Challenge test file](https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge/test-00000-of-00001.parquet). The first step needs PyArrow. For inference use the same image as the primary run. Set `BASE_DIR` and `V3C_DIR` to the pinned local snapshots. The manifest checks all relevant digests.

```bash
work=$(mktemp -d) || exit 1
python3 -I -B prepare_probe.py --arc-parquet "$ARC_PARQUET" --out "$work/panel"
python3 -I -B "$work/panel/run_probe.py" --self-test
python3 -I -B "$work/panel/run_probe.py" --model "$BASE_DIR" --adapter "$V3C_DIR" \
  --budget-seconds 1500 --both --out "$work/report.json"
python3 -I -B -S fresh.py --report "$work/report.json"
```
