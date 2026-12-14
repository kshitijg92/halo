# V3T tool-use analysis: v3t_s2 / holdout

holdout: 380 items. Paired item bootstrap, B = 10,000, default_rng(20261204) fresh per set. Model status: base ok, V3_s20261202 file missing, V3T_s20261203 ok.

| Row (n) | Role | Base | V3 | V3T | V3T − base [95%] (gate) | V3 − base [95%] | V3T − V3 [95%] |
|---|---|---:|---:|---:|---|---|---|
| overall_ast (280) | PRIMARY (gate a) | 92.5 | — | 92.9 | +0.4 [-1.1, +1.8] no distinguishable change | missing: V3_s20261202 | missing: V3_s20261202 |
| simple (70) | descriptive | 94.3 | — | 95.7 | +1.4 [+0.0, +4.3] no distinguishable change | missing: V3_s20261202 | missing: V3_s20261202 |
| multiple (70) | descriptive | 95.7 | — | 94.3 | -1.4 [-4.3, +0.0] no distinguishable change | missing: V3_s20261202 | missing: V3_s20261202 |
| parallel (70) | descriptive | 91.4 | — | 90.0 | -1.4 [-4.3, +0.0] no distinguishable change | missing: V3_s20261202 | missing: V3_s20261202 |
| parallel_multiple (70) | descriptive | 88.6 | — | 91.4 | +2.9 [+0.0, +7.1] no distinguishable change | missing: V3_s20261202 | missing: V3_s20261202 |
| irrelevance (100) | GATE (a), no-call | 87.0 | — | 89.0 | +2.0 [+0.0, +5.0] no distinguishable change | missing: V3_s20261202 | missing: V3_s20261202 |

**Gate (a) on holdout (V3T − base upper bound >= 0 on overall AST: True; on irrelevance: True): True**

Diagnostics (counts):

- base: AST with <tool_call> 278, AST bare JSON no tag 0, AST decoder failures 0, irrelevance with <tool_call> 13, finish=length 2, think tags 0, mean new tokens 80.7
- V3T_s20261203: AST with <tool_call> 277, AST bare JSON no tag 0, AST decoder failures 0, irrelevance with <tool_call> 11, finish=length 1, think tags 0, mean new tokens 82.2
