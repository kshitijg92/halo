# V3T tool-use analysis: v3t_s2 / main

main: 600 items. Paired item bootstrap, B = 10,000, default_rng(20261204) fresh per set. Model status: base ok, V3_s20261202 file missing, V3T_s20261203 ok.

| Row (n) | Role | Base | V3 | V3T | V3T − base [95%] (gate) | V3 − base [95%] | V3T − V3 [95%] |
|---|---|---:|---:|---:|---|---|---|
| overall_ast (500) | PRIMARY (gate a) | 93.8 | — | 93.6 | -0.2 [-1.4, +1.2] no distinguishable change | missing: V3_s20261202 | missing: V3_s20261202 |
| simple (125) | descriptive | 96.0 | — | 96.0 | +0.0 [+0.0, +0.0] no distinguishable change | missing: V3_s20261202 | missing: V3_s20261202 |
| multiple (125) | descriptive | 97.6 | — | 96.8 | -0.8 [-2.4, +0.0] no distinguishable change | missing: V3_s20261202 | missing: V3_s20261202 |
| parallel (125) | descriptive | 91.2 | — | 92.0 | +0.8 [-1.6, +4.0] no distinguishable change | missing: V3_s20261202 | missing: V3_s20261202 |
| parallel_multiple (125) | descriptive | 90.4 | — | 89.6 | -0.8 [-4.8, +3.2] no distinguishable change | missing: V3_s20261202 | missing: V3_s20261202 |
| irrelevance (100) | GATE (a), no-call | 88.0 | — | 91.0 | +3.0 [+0.0, +7.0] no distinguishable change | missing: V3_s20261202 | missing: V3_s20261202 |

**Gate (a) on main (V3T − base upper bound >= 0 on overall AST: True; on irrelevance: True): True**

Diagnostics (counts):

- base: AST with <tool_call> 499, AST bare JSON no tag 0, AST decoder failures 0, irrelevance with <tool_call> 12, finish=length 1, think tags 0, mean new tokens 73.6
- V3T_s20261203: AST with <tool_call> 498, AST bare JSON no tag 0, AST decoder failures 0, irrelevance with <tool_call> 9, finish=length 1, think tags 0, mean new tokens 75.0
