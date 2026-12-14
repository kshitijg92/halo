# V3T amendment A2.3 on seed 2 (V3T_s20261203): overlap sensitivity, descriptive (A1.3)

Paired item bootstrap, B = 10,000, fresh default_rng(20261204) per set and subset, percentile 95%. Sets from OVERLAP_SETS.json (sha 37a7997e8554…), unchanged. Positive control (V3T − base, all items, vs eval_s2 reference): pass on main and holdout. V3 = V3_s20261202 scored from seed-1 raw (seed-2 eval has no V3 arm); base vectors seed-2 vs seed-1: main 0 mismatches, holdout 0 mismatches.
Seed-1 columns copied from overlap/OVERLAP_A2.json.

| Set | Subset | Row | n | Base | V3 (s1 raw) | V3T s2 | V3T − base (s2) | V3T − base (s1) | V3 − base | V3T − V3 (s2) |
|---|---|---|---:|---:|---:|---:|---|---|---|---|
| main | C | overall_ast | 434 | 94.0 | 87.3 | 93.5 | -0.5 [-1.8, +0.9] | +0.2 [-0.7, +1.2] | -6.7 [-9.4, -3.9] | +6.2 [+3.7, +9.0] |
| main | C | irrelevance | 90 | 86.7 | 61.1 | 90.0 | +3.3 [+0.0, +7.8] | +2.2 [+0.0, +5.6] | -25.6 [-34.4, -16.7] | +28.9 [+20.0, +37.8] |
| main | O_name | overall_ast | 66 | 92.4 | 84.8 | 93.9 | +1.5 [-3.0, +7.6] | +4.5 [+0.0, +10.6] | -7.6 [-15.2, -1.5] | +9.1 [+3.0, +16.7] |
| main | O_name | irrelevance | 10 | 100.0 | 50.0 | 100.0 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | -50.0 [-80.0, -20.0] | +50.0 [+20.0, +80.0] |
| main | O_desc | overall_ast | 35 | 88.6 | 82.9 | 91.4 | +2.9 [-5.7, +11.4] | +5.7 [+0.0, +14.3] | -5.7 [-14.3, +0.0] | +8.6 [+0.0, +20.0] |
| main | O_desc | irrelevance | 7 | 100.0 | 57.1 | 100.0 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | -42.9 [-71.8, -14.3] | +42.9 [+14.3, +71.8] |
| holdout | C | overall_ast | 240 | 92.5 | 84.2 | 92.9 | +0.4 [-1.2, +2.1] | +0.0 [-1.7, +1.7] | -8.3 [-12.1, -5.0] | +8.8 [+5.0, +12.5] |
| holdout | C | irrelevance | 95 | 86.3 | 46.3 | 88.4 | +2.1 [+0.0, +5.3] | +3.2 [+0.0, +7.4] | -40.0 [-49.5, -30.5] | +42.1 [+31.6, +51.6] |
| holdout | O_name | overall_ast | 40 | 92.5 | 90.0 | 92.5 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | -2.5 [-7.5, +0.0] | +2.5 [+0.0, +7.5] |
| holdout | O_name | irrelevance | 5 | 100.0 | 40.0 | 100.0 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | -60.0 [-100.0, -20.0] | +60.0 [+20.0, +100.0] |
| holdout | O_desc | overall_ast | 20 | 90.0 | 85.0 | 90.0 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | -5.0 [-15.0, +0.0] | +5.0 [+0.0, +15.0] |
| holdout | O_desc | irrelevance | 3 | 100.0 | 33.3 | 100.0 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | -66.7 [-100.0, +0.0] | +66.7 [+0.0, +100.0] |

Category counts (identical to seed 1; same item ids):

- main C: simple 113, multiple 103, parallel 114, parallel_multiple 104, irrelevance 90, total 524
- main O_name: simple 12, multiple 22, parallel 11, parallel_multiple 21, irrelevance 10, total 76
- main O_desc: simple 7, multiple 10, parallel 7, parallel_multiple 11, irrelevance 7, total 42
- holdout C: simple 65, multiple 53, parallel 60, parallel_multiple 62, irrelevance 95, total 335
- holdout O_name: simple 5, multiple 17, parallel 10, parallel_multiple 8, irrelevance 5, total 45
- holdout O_desc: simple 1, multiple 11, parallel 4, parallel_multiple 4, irrelevance 3, total 23

Interaction (V3T − V3 on O_name) − (V3T − V3 on C); one rng per set, O_name drawn first, then C:

| Set | Row | n O_name | n C | seed 2 estimate [95%] | seed 1 estimate [95%] |
|---|---|---:|---:|---|---|
| main | overall_ast | 66 | 434 | +2.9 [-4.1, +10.8] | +5.2 [-2.7, +14.3] |
| main | irrelevance | 10 | 90 | +21.1 [-11.1, +53.3] | +22.2 [-10.0, +53.3] |
| holdout | overall_ast | 40 | 240 | -6.2 [-11.7, +0.4] | -5.8 [-11.2, +0.8] |
| holdout | irrelevance | 5 | 95 | +17.9 [-26.3, +60.0] | +16.8 [-27.4, +58.9] |

A2.4 (on C, V3T − base upper bound ≥ 0), seed 2: main.overall_ast: yes, main.irrelevance: yes, holdout.overall_ast: yes, holdout.irrelevance: yes. Descriptive (A1.3); changes no decision.
