# Growth repair batch on Modal: results

Run agent, 2026-12-04, 10:29 to 11:10 PST (system clock).

- **Prereg:** `assay_lab/eval/PREREG_GROWTH_REPAIR_2026-12-04.md`, sha256 9bf037a8…, hashed at 10:42:46. The analysis script is `analyze_repair.py` (7f87bc5a…), unchanged since that hash.
- **Launches:** the first launch was at 10:43:46, and all containers had exited by 11:06.
- **Data:** development sets only. No `final_*` file was uploaded, opened or read.
- **Re-scoring:** all trajectories were re-scored independently on CPU, with 0 mismatches (below).

## Headline

Strict score out of 56: 3-seed mean, with the seed range in brackets.

| Arm | Updates | Challenge | Regular | Paraphrase | Supported recall (challenge / regular / paraphrase) |
|---|---:|---|---|---|---|
| G (Stage 1) | 62 | 27.0 [26–29] | 37.7 [36–39] | 27.7 [25–31] | 0.23 / 0.20 / 0.10 |
| **G198** | 198 | **34.7 [34–36]** | **49.7 [45–52]** | 33.3 [32–35] | 0.59 / 0.69 / 0.46 |
| **GB198** (class-balanced) | 198 | 32.7 [30–36] | 48.7 [48–49] | **36.0 [34–38]** | **0.82** / **0.72** / **0.80** |
| J (Stage 1, growth + CP rows) | 198 | 32.3 [31–33] | 41.0 [40–42] | 28.7 [28–30] | 0.36 / 0.13 / 0.10 |

**Train-fit check** on the 209 growth training cases (regular layout), seed 20261202:

| Adapter | Strict | Supported | Refuted | Unresolved |
|---|---:|---:|---:|---:|
| G (62 updates) | 168/209 | 7/34 | 89/96 | 72/79 |
| G198 | 205/209 | 33/34 | 94/96 | 79/79 |

**G under-fits its own training data**, mostly on the supported class. On the training layout, more training fixes supported recall almost completely. On dev, G198's supported recall is still 0.59 on challenge and 0.46 on paraphrase. So under-training explains much of the supported failure, but not the layout-transfer part.

## Effects distinguishable from noise

A 95% bootstrap interval over the 8 case clusters and over seeds counts as distinguishable when it excludes 0.

- **More training on the growth rows (G198 − G): distinguishable on all three layouts.** This contrast moves three things together: updates (62 → 198), passes over the growth rows (2 → 6.4) and the cosine schedule length. This batch cannot separate them.
  - Challenge +7.7 [+1.3, +15.7], regular +12.0 [+3.7, +23.0], paraphrase +5.7 [+0.3, +11.7].
  - Supported recall rises on regular (+6.3 of 13 cases) and paraphrase (+4.7).
- **Class balance (GB198 − G198): not distinguishable on strict on any layout.** Challenge −2.0, regular −1.0, paraphrase +2.7.
  - Balancing trades verdict classes. Supported recall rises (+3.0, +0.3, +4.3; not distinguishable). Refuted recall falls on challenge by 5.0 of 24 cases [−9.0, −1.7], which is distinguishable.
- **Second family at equal updates (J − G198): J is worse.**
  - Regular −8.7 [−18.3, −1.0] and paraphrase −4.7 [−9.7, −0.3] are distinguishable. Challenge −2.3 is not.
  - J's supported recall is lower on regular and paraphrase (distinguishable).
  - **At 198 updates J does not beat G198, so Stage 1's J > G is not evidence that Cell Painting rows help growth.**
  - J has 198 updates but only 2 passes over the growth rows, the same as G. On regular (41.0) and paraphrase (28.7) J sits close to G (37.7, 27.7), not to G198 (49.7, 33.3). It is close to G198 only on challenge.
  - That pattern points to growth exposure rather than update count. The contrast is confounded, as pre-stated.
  - **Open question, not run:** a J with growth exposure matched to G198, for example growth rows upweighted to about 6.4 passes.
- **Other distinguishable differences.** GB198 − G: regular +11.0, paraphrase +8.3. J − GB198: regular −7.7, paraphrase −7.3. J − G: challenge +5.3, as in Stage 1.

## Manager relevance: the two pre-stated questions

1. **Is the spread between repairs larger than seed spread?**
   - Descriptively, yes: the SD of the 4 arm means is 1.1–5.7 times the seed SE of a 3-seed mean, across the 15 situations.
   - By fixed-pair test, in 5 of 15 situations: the three layouts overall, regular/either (GB198 > G) and paraphrase/either (GB198 > J).
   - Every distinguishable pair is a 198-update growth-only arm beating G or J (and J beating G on challenge overall).
   - **The two repairs at matched updates, G198 and GB198, are not distinguishable from each other in any situation.**
   - The best arm is distinguishable from the runner-up in **0 of 15** situations.
2. **Does the best repair vary by situation? Not shown.** There is **no crossover**, that is, no arm pair in which each arm is distinguishably better in a different situation.
   - Point-estimate winners do differ: G198 on challenge and regular overall, GB198 on paraphrase overall and regular half/either, and J on challenge/both and paraphrase/half.
   - None of these leads is distinguishable.
   - On this data, a per-situation manager has no demonstrated advantage over always choosing a growth-only arm trained for 198 updates. More training on the growth rows is the dominant factor everywhere.

**Caveats** (pre-stated):

- There are 144 uncorrected intervals.
- With 3 seeds and 8 clusters, the percentile intervals are likely too narrow.
- The per-intent cells hold only 7–17 cases.
- A layout gap remains: G198 scores 34.7 on challenge against 49.7 on regular, and its supported recall on paraphrase is 0.46.

## Deviations and notes, recorded after the fact

- **The prereg was hashed twice before any launch.** The first hash (8bba02a8…, 10:42:40) was superseded at 10:42:46 (9bf037a8…). The change corrected one descriptive figure in "Why", from "about 10–11 of 13" to "9.3–11.3 of 13". No result of this batch existed at either time.
- **Budget.** The coordinator raised the cap from $4.50 for this batch alone to $9.00 for this batch and the C-seed addition together, before the prereg was hashed. The repair containers alone billed $3.88, which is under the original $4.50.
- **Container speed.** The seed 20261202 container trained at about 2.1 s/it against 1.35 s/it for the other seeds; it was the same image and spec. Both trainings stayed inside the 700 s step limit (493 s), and the results are unaffected.
- **Recipe identity.** Diffs of `halo_config.yaml`:
  - G198 against G s20261202 differs only in `max_steps: 198`, `save_strategy: steps`, `save_steps: 198` and output_dir.
  - GB198 against G198 differs only in dataset and output_dir.
- **Archived Stage 1 file versions.** The Stage 1 copies of `train_halo.py` (9b7862c5…), `run_growth_eval.py` (3cb7b3ce…) and `score_eval.py` (2bfc56a8…) are in `assay_lab/modal/archive_stage1/`. The two runner files were reconstructed by reversing the additive edits, and their hashes match.
- **Workspace meter.** It read 19.75339231 at 10:35 and 30.95339669 at 11:06. The +$11.20 includes other lanes, such as `assay-rl-*` apps, so it isn't attributed here. The Stage 1 closing reading at 02:30 was 20.33.
