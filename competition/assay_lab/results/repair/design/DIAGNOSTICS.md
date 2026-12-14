# Interpreting a change in visible answers

This supplementary analysis was specified during the fit on December 13, before any V3D evaluations. It has no role in model selection. It uses the same completions as the registered comparisons.

For a given question the model can return a correct visible answer, a parsed but wrong answer, an unclosed response, or a different unparseable response. The first two are disjoint from unclosed by construction. We kept paired two-by-two tables for correctness, parseability and unclosed responses. Each table concerns one measure, so a count of visible gains does not by itself tell us how many previously wrong answers were fixed.

For ARC and arithmetic, enumerate possible movements within the set parsed both times, fixing the known correct-correct cell. Do the same for replies unparsed both times, fixing the unclosed-unclosed cell. The remaining margins connect replies that switched parseability. For every such two-by-two block, the smallest feasible top-left cell is the excess of its row and column totals over the block size, floored at zero. The largest is their smaller total. Report integer ranges for the possible sources of gains and losses. Each endpoint is attainable for these three reported binary tables. Other recorded attributes could restrict them further. Endpoints in separate cells need not occur together.

On the new three-model panel also bound the number of gains over V3C that coincide with a correct base answer. All three pairwise correctness tables are available. Vary the count correct under all three models over the feasible integers. Report the corresponding bounds. Repeat on the 79-question sensitivity panel. The same-item question is descriptive. Its answer cannot establish what was memorized or why an output changed.

These ranges express ambiguity in the recorded counts. They exclude sampling uncertainty, do not establish equivalence or a causal effect and say nothing about the unobserved quality of a response. We will show actual successes, gains and losses, strict format, token counts and closure separately.
