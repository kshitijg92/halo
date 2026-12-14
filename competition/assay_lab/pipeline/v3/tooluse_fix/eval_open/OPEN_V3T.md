# V3T seed 1 on open kill, open v2 and CP-open (AMENDMENT_V3T_A1 §A1.4, descriptive)

eval_wording render; ship_rule_v3 paired cluster bootstrap, B = 10000, fresh default_rng(20261204) per comparison; clusters = envs/_common.cluster_id.

| Set (n, clusters) | V3T | V3 | base | V3T − V3 [95%] | V3T − base [95%] |
|---|---:|---:|---:|---|---|
| kill (100, 21) | 52/100 | 53/100 | 3/100 | -1.0 pp [-13.2, +11.7] | +49.0 pp [+37.3, +58.6] |
| v2 (525, 61) | 248/525 | 280/525 | 63/525 | -6.1 pp [-9.4, -2.4] | +35.2 pp [+23.1, +49.2] |
| cp (300, 3) | 299/300 | 299/300 | 93/300 | +0.0 pp [+0.0, +0.0] | +68.7 pp [+50.0, +83.3] |

Comparator pins: 6 of 6 match. Complete: True.
