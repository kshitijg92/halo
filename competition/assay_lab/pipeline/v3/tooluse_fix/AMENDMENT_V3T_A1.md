# V3T amendment A1: shipping override, seed 2, open-set evals on V3T

Written by the coordinator (Claude Opus 5.5, main session) on Sun Dec  6 01:09:16 PST 2026 (`date`). Written and hashed before any seed-2 output and before any V3T output on open kill, open v2 or CP-open.

## A1.1 The rule's verdict is unchanged
- `SHIP_RULE_V3T.json` (Dec 5 16:56) gives `ship_v3t: false`: gate (c) fails on GH-L, V3T − V3 = −11/300 (−3.7 pp), 95% interval [−4.9, −2.5] over 6 clusters.
- Gates (a), (b) and (d) pass, and all four comparator pins match.
- Every report states this verdict as it is.

## A1.2 Shipping override (a user decision, made after the results)
- **The decision.** On Dec 6 (AskUserQuestion, answer "Ship V3T (Recommended)") the user chose to ship **V3T seed 1, `/vol/runs/V3T_s20261202/checkpoint-2622`**, instead of the frozen fallback (V3).
- **Why it was recommended.** The coordinator recommended this after seeing V3T's results, and it is disclosed as a post-hoc choice. The organizers' FAQ says a fine-tune that gets worse at general tasks "loses points", and that the check covers instruction following, general knowledge, math and tool use. V3 has a distinguishable tool-use drop (AMENDMENT_V3_A5: overall AST −6.8 pp [−9.4, −4.4]; on the 600, no-call accuracy 60% against base's 88%). V3T removes it on both the 600 and the 380 holdout.
- **The judged score.** `primary` is the mean of the growth-challenge and CP-pair strict rates. On dev it is 0.025 for base, 0.976 for V3 and 0.961 for V3T.
- **Disclosed with it.** Gate (c) had zero margin: it failed on any distinguishable loss against V3. That threshold was never chosen explicitly.
- **Descriptive context.** V3's three seeds scored GH-L 284, 282 and 285 of 300; V3T seed 1 scored 273. The loss lies outside V3's seed spread, so it is read as real.

## A1.3 Second seed (descriptive replication)
- **Training.**
  - Same data `v3t_sft.jsonl` (sha256 437ab428770ba47ad76acb7e04fdb94b211acd6d4b4889a2ffe9ea4a32529b9c) and the same recipe.
  - Only the trainer seed (**20261203**) and the output dir (`/vol/runs/V3T_s20261203`) change, in new files.
  - The 30 files in `PREREG_V3T.sha256` must still verify.
  - The final checkpoint, 2622, is used with no selection.
- **Evaluation.** The same steps as `eval/spec_eval_v3t.json` with label `V3T_s20261203`, against base: tool use on the 600 and the 380, growth dev challenge, CP dev, GH-L/GH-X, GH-I and G4.
- **Reading.**
  - `ship_rule_v3t.py` is run with the seed-2 labels as a validation run. Its ship flag is forced false by the label override and carries no meaning.
  - Gates (a)–(d), V3T_s2 − base and V3T_s2 − V3 are reported.
- **Which checkpoint ships.** Seed 1 ships whatever seed 2 shows; there is no selection between seeds. If seed 2 fails gate (a), the writeup says the tool-use fix is seed-dependent.

## A1.4 Open kill, open v2 and CP-open on V3T seed 1 (descriptive)
- **Steps.** V3's own open steps (`run_v3_eval.py` on `v3/eval/open/{kill,v2,cp}.jsonl`), with label `V3T_s20261202` and the explicit adapter `/vol/runs/V3T_s20261202/checkpoint-2622`. The v2 step uses stall 1,200 s from the start (AMENDMENT_V3_A3).
- **Comparators, pinned now (sha256):**
  - V3 kill `v3/results/open/V3_s20261202/V3_s20261202_sel__kill__kill.jsonl` 42279a29250c9cdce37b867d6f618bb31bfcf3ae8739872150d1feb3de542155
  - V3 v2 `…/V3_s20261202_sel__v2__v2.jsonl` 009f8842770266b8893952f87eada42c0eb9cd8205cb5ed689799200e38b7143
  - V3 CP-open `…/V3_s20261202_sel__cp__cp.jsonl` 5e743f1e8bb54bf56725e55db8a9029fb5771753929924836cf85cc5bf8bb38d
  - base kill `v3/results/open/base/base__kill__kill.jsonl` 61c90c0ee6f25e0b08bb4a1e3ae29811768630b1cad8ff26cfa4f066ef31c2c4
  - base v2 `…/base__v2__v2.jsonl` ddd54aec0c0231c0874cc7486d8e9ea8de06c073753c52c8c6c856935e1672c9
  - base CP-open `…/base__cp__cp.jsonl` 38c9a8c19755baa571289b3bc6a4ebe26246ff2b86e7848c83b02c7ba1ac9ee8
- **Statistic.** The eval-wording render; V3T − V3 and V3T − base by `ship_rule_v3.py`'s paired cluster bootstrap (B = 10,000, `numpy.random.default_rng(20261204)`, the same clusters as V3's reporting).
- **Effect on shipping.** None of these results can reverse the decision.
- **Use.** These numbers replace V3's in any claim about the shipped model on these sets. The Baseten panel comparisons stay labelled V3, with V3T's rates reported next to them.

## A1.5 V4
- V4 is V3T plus the fit-diagnosis changes for v2 and kill. It gets its own pre-registration with a ship rule against V3T seed 1, hashed before V4 training.
- **Hard stop: Tue Dec 8 2026, 18:00 PT.** If V4's ship-rule result does not exist by then, or V4 fails its rule, V3T seed 1 ships.
- If V4's data cannot be rebuilt offline inside the 30-minute rerun limit, V4 does not ship, whatever it scores.

## A1.6 Budget
- The user reported about $99 left of the $200 Modal credit ("dont worry"). That is about $101 spent, which matches `spend.py`'s container count of $102.48. The meter-based $118 figure is withdrawn.
- The V3-prefix guard hard stop was raised from $95 to $125. Total Modal stays under the $160 cap.
