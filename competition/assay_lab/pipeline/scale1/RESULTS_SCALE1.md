# SCALE-1 results (numbers only)

**Release clarification.** In the separate 163-claim comparison, a human reviewed only 43 claims flagged by an AI audit, with AI second opinions available. The other 120 retained first-pass labels. This clarification concerns label provenance. The measurements below are unchanged.

Dec 8 2026, 22:40 PST. Pre-registered in `PLAN_SCALE1.md` (hash `PREREG_SCALE1.sha256`, 19:06:40). Scorer `score_scale.py` →
`SCORE_SCALE.json`. Post-hoc sensitivity `posthoc_invalid.py` → `POSTHOC_INVALID.json` (marked post-hoc). All hashes in `HASHLOG.txt`.

## Set and labels
- **Claims:** 4,417 held-out claims from 837 papers r3 never trained on (none from the test, dev or corpus-2 val papers).
- **Labels:** a claim is scored where the teacher's two arms agree. That leaves **4,100 scored claims from 819 papers**:
  - main 2,208 (551 papers, 397 out of scope);
  - broad 1,892 (473 papers, 986 out of scope).
- **Label sources:** Baseten 1,029 (run2), Nebius 3,071 (S2).
  - **S1 cross-provider check** (200 claims): 99.46% label agreement; out_of_scope rate 38.2% vs 39.7%; arm agreement 95.5% vs 94.5%. PASS.
  - **S2 arm agreement:** 3,071/3,299 = 93.1% (Baseten on its 1,118: 92.0%).
- **Caveat:** the reference is the same teacher (Nemotron 3 Ultra, reasoning high) whose outputs r3 was trained on. Agreement
  with it measures, in part, distillation fidelity. The separate 163-claim test (key P) with selective human review points
  the same way: r3 0.800 vs base_on_extract 0.687.

## Primary (pre-registered): out_of_scope F1, r3_extract − base_on_extract, main pool
- **+0.088 [+0.055, +0.129]**; r3 ahead in 100% of the 10,000 paper-clustered resamples.
  - r3_extract: 0.879 [0.819, 0.919] (P 0.911, R 0.849), 3 invalid.
  - base_on_extract: 0.791 [0.710, 0.849] (P 0.760, R 0.824), 62 invalid.
- The pre-registered expectation was a near tie. The primary comparison instead favours r3.

## Mean new tokens per claim (main)
Two counts. The scored attempt only, as the test reported it; and the total over both attempts, which includes the first
try on retried claims (r3 134 retries, base 1,150).

| Arm | Scored attempt | Both attempts | Both attempts vs r3 |
|---|---|---|---|
| r3_extract | 2,483 | 2,599 | — |
| base_on_extract | 10,229 | 12,534 | 4.8× more |
| base_on_direct | 8,017 | 9,390 | 3.6× more |

## All arms (out_of_scope F1 [95% CI])
| Subset | r3_extract | r3_direct | base_on_extract | base_on_direct | keyword |
|---|---|---|---|---|---|
| main (n 2,208) | 0.879 [0.819, 0.919] | 0.817 [0.755, 0.860] | 0.791 [0.710, 0.849] | 0.852 [0.790, 0.896] | 0.368 [0.252, 0.486] |
| broad (n 1,892) | 0.937 [0.868, 0.977] | 0.920 [0.884, 0.950] | 0.878 [0.810, 0.929] | 0.915 [0.863, 0.955] | 0.649 [0.558, 0.729] |
| all (n 4,100) | 0.921 [0.867, 0.954] | 0.890 [0.859, 0.915] | 0.852 [0.799, 0.891] | 0.897 [0.855, 0.927] | 0.564 [0.486, 0.637] |

## Paired differences (F1, paper-clustered bootstrap)
| Subset | r3x − base_x | r3x − base_d | r3d − base_d |
|---|---|---|---|
| main | +0.088 [+0.055, +0.129] | +0.026 [−0.015, +0.071] | −0.036 [−0.073, +0.005] |
| broad | +0.059 [+0.033, +0.095] | +0.022 [−0.012, +0.060] | +0.004 [−0.016, +0.028] |
| all | +0.069 [+0.047, +0.099] | +0.025 [−0.004, +0.056] | −0.007 [−0.025, +0.014] |
| main, Baseten labels | +0.132 [+0.073, +0.198] | +0.038 [−0.018, +0.092] | −0.046 [−0.113, +0.018] |
| main, Nebius labels | +0.069 [+0.034, +0.115] | +0.021 [−0.032, +0.076] | −0.032 [−0.077, +0.014] |
| main, ≤8 claims/paper | +0.100 [+0.057, +0.143] | +0.025 [−0.016, +0.064] | −0.032 [−0.075, +0.012] |
| open licence (all) | +0.085 [+0.052, +0.129] | +0.038 [+0.009, +0.078] | −0.017 [−0.037, +0.006] |
| NC licence (all) | +0.045 [+0.023, +0.068] | +0.004 [−0.039, +0.047] | +0.009 [−0.024, +0.046] |

Arm names: x = extract, d = direct. The r3_extract − keyword difference on main is +0.511 [+0.385, +0.634].

## POST-HOC (B 10,000): how much of the gap is the base model's invalid replies?
Most base invalids are length stops: the 16,384-token cap was hit even after the retry. On main, base_on_extract has 55
length stops and 7 other invalids; base_on_direct has 23 length stops. The pre-registered rule counts invalid as wrong.

**With every claim where either arm is invalid dropped:**
| Pair (main) | Kept | F1 | Difference |
|---|---|---|---|
| r3x − base_x | 2,143 | 0.888 vs 0.855 | +0.033 [+0.003, +0.071] |
| r3x − base_d | 2,182 | 0.884 vs 0.876 | +0.008 [−0.032, +0.047] |
| r3d − base_d | 2,184 | 0.816 vs 0.876 | −0.060 [−0.098, −0.026] |

Broad and all pools behave the same way (r3x − base_x +0.029 / +0.031, both CIs above 0).

**Reading:**
- About 60% of the primary gap is the base model not finishing within the cap. On the claims both finished, r3 still
  leads, but it is borderline (lower bound +0.003).
- Against the base model's better arm (direct), r3_extract ties at about a third of the base model's tokens (both attempts counted: 2,599 vs 9,390).
- r3's direct arm is weaker than the base model's direct arm on main.

## POST-HOC: claim-level breakdown (main, 2,208 claims)
| | vs base_on_extract | vs base_on_direct |
|---|---|---|
| Both answered, both right | 1,997 | 2,026 |
| Both answered, both wrong | 46 | 32 |
| Both answered, **only r3 right** | **65** | **70** |
| Both answered, **only base right** | **35** | **54** |
| Base failed (no usable answer), r3 right | 53 | 19 |
| Base failed, r3 wrong | 9 | 4 |
| r3 failed, base answered | 3 | 3 |

- The primary gap has two parts. The **failure part**: 53 claims where the base model gave no usable answer (mostly the
  16k cap) and r3 was right. The **accuracy part**: net +30 claims (65 vs 35) where both answered.
- Against the base model's direct format the accuracy part is net +16 (70 vs 54), and the failure part is smaller (19).

## Context from the one-time test (key P, 163 claims with selective human review)
r3_extract 0.800, base_on_extract 0.687, base_on_direct 0.788. Post hoc, r3_extract − base_on_direct is +0.012
(−0.096, +0.115). This is already in `methods_train/test/RESULTS_TEST.md`. SCALE-1 shows the same pattern at 25× the claims.

## Cost
- Nebius $69.06: S1 $3.77, S2 $65.29 (cap $90).
- Modal ~$42 (estimate was $26): first pass ~$38, retry ~$4.
- Keyword arm $0.
