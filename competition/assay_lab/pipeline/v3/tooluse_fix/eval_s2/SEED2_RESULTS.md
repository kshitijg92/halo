# V3T seed 2 (20261203): descriptive replication of seed 1 (A1.3)

Written by the coordinator Sun Dec  6 06:36:46 PST 2026 (`date`), from `SHIP_RULE_V3T.json` (seed 1) and `eval_s2/SHIP_RULE_V3T_s2_validation.json` (seed 2). Seed 2 trained on the spawn path after the restart (AMENDMENT_V3T_S2_RESTART); same recipe, data, schedule; final checkpoint 2622, no selection. Paired bootstrap B = 10,000 as pre-registered; intervals are 95%.

| row | seed 1 (ships) | seed 2 |
|---|---|---|
| (a) tool use main AST, V3T − base (pp) | +0.8 [-0.2, +2.0] | -0.2 [-1.4, +1.2] |
| (a) tool use main irrelevance, V3T − base (pp) | +2.0 [+0.0, +5.0] | +3.0 [+0.0, +7.0] |
| (a) tool use holdout AST, V3T − base (pp) | +0.0 [-1.4, +1.4] | +0.4 [-1.1, +1.8] |
| (a) tool use holdout irrelevance, V3T − base (pp) | +3.0 [+0.0, +7.0] | +2.0 [+0.0, +5.0] |
| (b) G4 arc, V3T − base (pp) | +2.2 [+0.5, +4.0] | +1.8 [+0.0, +3.5] |
| (b) G4 gsm8k, V3T − base (pp) | +0.8 [-1.2, +2.8] | +0.2 [-1.2, +2.0] |
| (b) G4 ifeval, V3T − base (pp) | +0.3 [-3.0, +3.7] | +1.3 [-1.7, +4.3] |
| (b) G4 mmlu, V3T − base (pp) | +2.0 [-0.3, +4.5] | +1.5 [-0.5, +3.7] |
| (c) GH-L, V3T − V3 (pp) | -3.7 [-4.9, -2.5] FAIL | -2.7 [-3.7, -1.4] FAIL |
| (c) GH-X, V3T − V3 (pp) | +0.0 [-2.3, +2.2] | -0.7 [-3.4, +1.7] |
| (c) GH-I, V3T − V3 (pp) | -3.5 [-7.7, +0.4] | -2.8 [-6.6, +1.1] |
| (c) growth_dev_challenge, V3T − V3 (pp) | -3.6 [-11.1, +2.7] | -3.6 [-7.7, +0.0] |
| (c) cp_dev, V3T − V3 (pp) | +0.6 [-1.2, +3.1] | +1.2 [+0.0, +3.1] |

**Gates:** seed 1 a/b/c/d = [True, True, False, True]; seed 2 (wrapper, A1.3) = [True, True, False, True]. The rule's own gate (d) field reads False on seed 2 by construction (it pins seed 20261202); the wrapper's same predicate with seed 20261203 passes, as A1.3 states.

**Reading (A1.3: seed 2 is descriptive; seed 1 ships whatever seed 2 shows):**
- Tool use is restored on both seeds: every V3T − base AST interval includes 0; irrelevance gains are ≥ 0 on both sets for both seeds.
- General skills (G4) pass on both seeds.
- **The GH-L cost replicates:** both seeds lose 2.7–3.7 pp on GH-L against V3, with upper bounds below 0. It is a property of the recipe, not seed noise, and must be disclosed as such. GH-X, GH-I, growth-dev and CP-dev pass on both seeds.
- No seed-2 number changes the decision recorded in A1 (ship V3T s1 by user override).
