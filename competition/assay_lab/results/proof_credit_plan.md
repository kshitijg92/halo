# What if the base received perfect credit for its evidence?

13 December 2026, 12:18 p.m. Pacific. This additional analysis was designed during V3C training and before its first evaluation. The evaluation set and earlier adapter outcomes are already known. Keep the previously specified three-seed primary outcome and all prompts, weights, budgets, labels and inclusion rules fixed. Keep the result of this check in either direction. The question came from the Methods Reader sensitivity analysis. The earlier articles and presentation notes predate it.

## A narrow alternative explanation

Suppose every verdict that already earned credit from base received a perfect supporting record for free. Grant it strict credit without asking which actions were feasible. Every other verdict keeps its score. Could this alone match the measured V3C strict result? This is a favorable mathematical ceiling for the base. It assumes no change in the set of questions with a credited verdict. No second inference pass or new scorer is involved.

On the 67 challenges, the ceiling is the number of base answers with a credited verdict. The 192 pairs require two credited verdicts each. On the same 384 members let C be the number of base verdicts credited, S the count of members passing strictly, and A the number of strict pairs. Then S − A pairs contain at least one strict success. If J pairs contain both credited verdicts, C − J pairs contain at least one. Hence

- J is at least max(A, C − 192).
- J is at most min(floor(C / 2), C − (S − A)).

Take the upper endpoint for the hypothetical base. Weight the two task rates equally. Compute the mean of those exact ceilings across seeds, and compare to the actual mean for the adapter. Report all seeds, denominators, exact fractions and the possible range for J. Validate the interval by enumerating every legal arrangement of up to four fictional pairs. Apply the same pair bounds to the adapter as a cross-check.

## Interpretation

If the adapter exceeds the ceiling, completing evidence for already credited base verdicts cannot account for all of the gain. If it falls within or below the ceiling the test is inconclusive. A model may submit no usable verdict. The result cannot separate producing a valid answer, learning a policy, exploiting a cue, or applying a general inference rule. It cannot quantify reasoning or memory. This is a secondary accounting exercise on a known cohort. Publish it separately from the headline, with the missing-observation diagnostic.
