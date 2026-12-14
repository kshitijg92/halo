# V3T amendment A2.3: overlap sensitivity (gate (a) statistic on subsets)

Paired item bootstrap, B = 10,000, fresh default_rng(20261204) per set and subset, percentile 95%. Sets from OVERLAP_SETS.json (sha 37a7997e8554…). Positive control: pass on main and holdout.

| Set | Subset | Row | n | Base | V3 | V3T | V3T − base | V3 − base | V3T − V3 |
|---|---|---|---:|---:|---:|---:|---|---|---|
| main | C | overall_ast | 434 | 94.0 | 87.3 | 94.2 | +0.2 [-0.7, +1.2] | -6.7 [-9.4, -3.9] | +6.9 [+4.1, +9.7] |
| main | C | irrelevance | 90 | 86.7 | 61.1 | 88.9 | +2.2 [+0.0, +5.6] | -25.6 [-34.4, -16.7] | +27.8 [+18.9, +36.7] |
| main | O_name | overall_ast | 66 | 92.4 | 84.8 | 97.0 | +4.5 [+0.0, +10.6] | -7.6 [-15.2, -1.5] | +12.1 [+4.5, +21.2] |
| main | O_name | irrelevance | 10 | 100.0 | 50.0 | 100.0 | +0.0 [+0.0, +0.0] | -50.0 [-80.0, -20.0] | +50.0 [+20.0, +80.0] |
| main | O_desc | overall_ast | 35 | 88.6 | 82.9 | 94.3 | +5.7 [+0.0, +14.3] | -5.7 [-14.3, +0.0] | +11.4 [+2.9, +22.9] |
| main | O_desc | irrelevance | 7 | 100.0 | 57.1 | 100.0 | +0.0 [+0.0, +0.0] | -42.9 [-71.8, -14.3] | +42.9 [+14.3, +71.8] |
| holdout | C | overall_ast | 240 | 92.5 | 84.2 | 92.5 | +0.0 [-1.7, +1.7] | -8.3 [-12.1, -5.0] | +8.3 [+4.6, +12.1] |
| holdout | C | irrelevance | 95 | 86.3 | 46.3 | 89.5 | +3.2 [+0.0, +7.4] | -40.0 [-49.5, -30.5] | +43.2 [+32.6, +52.6] |
| holdout | O_name | overall_ast | 40 | 92.5 | 90.0 | 92.5 | +0.0 [+0.0, +0.0] | -2.5 [-7.5, +0.0] | +2.5 [+0.0, +7.5] |
| holdout | O_name | irrelevance | 5 | 100.0 | 40.0 | 100.0 | +0.0 [+0.0, +0.0] | -60.0 [-100.0, -20.0] | +60.0 [+20.0, +100.0] |
| holdout | O_desc | overall_ast | 20 | 90.0 | 85.0 | 90.0 | +0.0 [+0.0, +0.0] | -5.0 [-15.0, +0.0] | +5.0 [+0.0, +15.0] |
| holdout | O_desc | irrelevance | 3 | 100.0 | 33.3 | 100.0 | +0.0 [+0.0, +0.0] | -66.7 [-100.0, +0.0] | +66.7 [+0.0, +100.0] |

Category counts:

- main C: simple 113, multiple 103, parallel 114, parallel_multiple 104, irrelevance 90, total 524
- main O_name: simple 12, multiple 22, parallel 11, parallel_multiple 21, irrelevance 10, total 76
- main O_desc: simple 7, multiple 10, parallel 7, parallel_multiple 11, irrelevance 7, total 42
- holdout C: simple 65, multiple 53, parallel 60, parallel_multiple 62, irrelevance 95, total 335
- holdout O_name: simple 5, multiple 17, parallel 10, parallel_multiple 8, irrelevance 5, total 45
- holdout O_desc: simple 1, multiple 11, parallel 4, parallel_multiple 4, irrelevance 3, total 23

Interaction (V3T − V3 on O_name) − (V3T − V3 on C); one rng per set, O_name drawn first, then C:

| Set | Row | n O_name | n C | estimate [95%] |
|---|---|---:|---:|---|
| main | overall_ast | 66 | 434 | +5.2 [-2.7, +14.3] |
| main | irrelevance | 10 | 90 | +22.2 [-10.0, +53.3] |
| holdout | overall_ast | 40 | 240 | -5.8 [-11.2, +0.8] |
| holdout | irrelevance | 5 | 95 | +16.8 [-27.4, +58.9] |

A2.4 (on C, V3T − base upper bound ≥ 0): main.overall_ast: yes, main.irrelevance: yes, holdout.overall_ast: yes, holdout.irrelevance: yes
