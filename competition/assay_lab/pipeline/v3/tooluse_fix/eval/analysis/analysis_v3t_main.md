# V3T tool-use analysis: v3t / main

main: 600 items. Paired item bootstrap, B = 10,000, default_rng(20261204) fresh per set. Model status: base ok, V3_s20261202 ok, V3T_s20261202 ok.

| Row (n) | Role | Base | V3 | V3T | V3T − base [95%] (gate) | V3 − base [95%] | V3T − V3 [95%] |
|---|---|---:|---:|---:|---|---|---|
| overall_ast (500) | PRIMARY (gate a) | 93.8 | 87.0 | 94.6 | +0.8 [-0.2, +2.0] no distinguishable change | -6.8 [-9.4, -4.4] distinguishable drop | +7.6 [+5.0, +10.2] gain |
| simple (125) | descriptive | 96.0 | 96.0 | 96.0 | +0.0 [+0.0, +0.0] no distinguishable change | +0.0 [-4.0, +4.0] no distinguishable change | +0.0 [-4.0, +4.0] no distinguishable change |
| multiple (125) | descriptive | 97.6 | 94.4 | 97.6 | +0.0 [+0.0, +0.0] no distinguishable change | -3.2 [-6.4, -0.8] distinguishable drop | +3.2 [+0.8, +6.4] gain |
| parallel (125) | descriptive | 91.2 | 88.8 | 92.8 | +1.6 [+0.0, +4.0] no distinguishable change | -2.4 [-6.4, +0.8] no distinguishable change | +4.0 [+0.8, +8.0] gain |
| parallel_multiple (125) | descriptive | 90.4 | 68.8 | 92.0 | +1.6 [-2.4, +5.6] no distinguishable change | -21.6 [-29.6, -13.6] distinguishable drop | +23.2 [+15.2, +31.2] gain |
| irrelevance (100) | GATE (a), no-call | 88.0 | 60.0 | 90.0 | +2.0 [+0.0, +5.0] no distinguishable change | -28.0 [-37.0, -19.0] distinguishable drop | +30.0 [+21.0, +39.0] gain |

**Gate (a) on main (V3T − base upper bound >= 0 on overall AST: True; on irrelevance: True): True**

Diagnostics (counts):

- base: AST with <tool_call> 499, AST bare JSON no tag 0, AST decoder failures 0, irrelevance with <tool_call> 12, finish=length 1, think tags 0, mean new tokens 73.6
- V3_s20261202: AST with <tool_call> 500, AST bare JSON no tag 0, AST decoder failures 0, irrelevance with <tool_call> 41, finish=length 1, think tags 0, mean new tokens 65.0
- V3T_s20261202: AST with <tool_call> 499, AST bare JSON no tag 0, AST decoder failures 0, irrelevance with <tool_call> 10, finish=length 1, think tags 0, mean new tokens 74.3
