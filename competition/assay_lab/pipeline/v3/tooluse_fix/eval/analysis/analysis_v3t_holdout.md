# V3T tool-use analysis: v3t / holdout

holdout: 380 items. Paired item bootstrap, B = 10,000, default_rng(20261204) fresh per set. Model status: base ok, V3_s20261202 ok, V3T_s20261202 ok.

| Row (n) | Role | Base | V3 | V3T | V3T − base [95%] (gate) | V3 − base [95%] | V3T − V3 [95%] |
|---|---|---:|---:|---:|---|---|---|
| overall_ast (280) | PRIMARY (gate a) | 92.5 | 85.0 | 92.5 | +0.0 [-1.4, +1.4] no distinguishable change | -7.5 [-10.7, -4.3] distinguishable drop | +7.5 [+4.3, +11.1] gain |
| simple (70) | descriptive | 94.3 | 92.9 | 95.7 | +1.4 [+0.0, +4.3] no distinguishable change | -1.4 [-4.3, +0.0] no distinguishable change | +2.9 [+0.0, +7.1] no distinguishable change |
| multiple (70) | descriptive | 95.7 | 94.3 | 94.3 | -1.4 [-4.3, +0.0] no distinguishable change | -1.4 [-5.7, +2.9] no distinguishable change | +0.0 [-4.3, +4.3] no distinguishable change |
| parallel (70) | descriptive | 91.4 | 81.4 | 90.0 | -1.4 [-4.3, +0.0] no distinguishable change | -10.0 [-17.1, -4.3] distinguishable drop | +8.6 [+1.4, +15.7] gain |
| parallel_multiple (70) | descriptive | 88.6 | 71.4 | 90.0 | +1.4 [+0.0, +4.3] no distinguishable change | -17.1 [-27.1, -8.6] distinguishable drop | +18.6 [+10.0, +28.6] gain |
| irrelevance (100) | GATE (a), no-call | 87.0 | 46.0 | 90.0 | +3.0 [+0.0, +7.0] no distinguishable change | -41.0 [-51.0, -31.0] distinguishable drop | +44.0 [+34.0, +54.0] gain |

**Gate (a) on holdout (V3T − base upper bound >= 0 on overall AST: True; on irrelevance: True): True**

Diagnostics (counts):

- base: AST with <tool_call> 278, AST bare JSON no tag 0, AST decoder failures 0, irrelevance with <tool_call> 13, finish=length 2, think tags 0, mean new tokens 80.7
- V3_s20261202: AST with <tool_call> 279, AST bare JSON no tag 0, AST decoder failures 0, irrelevance with <tool_call> 54, finish=length 0, think tags 0, mean new tokens 65.5
- V3T_s20261202: AST with <tool_call> 277, AST bare JSON no tag 0, AST decoder failures 0, irrelevance with <tool_call> 10, finish=length 0, think tags 0, mean new tokens 80.3
