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

## Tables (generated by `analyze_repair.py`, sha256 7f87bc5a…)

### Strict per seed (seeds 20261202 / 20261203 / 20261204), 3-seed mean, seed range (56 cases per layout)

| Arm | challenge per seed | mean | range | regular per seed | mean | range | paraphrase per seed | mean | range |
|---|---|---:|---|---|---:|---|---|---:|---|
| G (62 updates) | 26 / 26 / 29 | 27.00 | 26–29 | 39 / 36 / 38 | 37.67 | 36–39 | 31 / 27 / 25 | 27.67 | 25–31 |
| G198 (198 updates) | 34 / 34 / 36 | 34.67 | 34–36 | 52 / 45 / 52 | 49.67 | 45–52 | 32 / 33 / 35 | 33.33 | 32–35 |
| GB198 (198, class-balanced) | 36 / 30 / 32 | 32.67 | 30–36 | 48 / 49 / 49 | 48.67 | 48–49 | 34 / 38 / 36 | 36.00 | 34–38 |
| J (198 updates, growth+CP rows) | 31 / 33 / 33 | 32.33 | 31–33 | 42 / 40 / 41 | 41.00 | 40–42 | 30 / 28 / 28 | 28.67 | 28–30 |

### Paired differences, strict (cases of 56; a − b; 95% bootstrap interval over clusters and seeds; **D** = distinguishable from noise)

| a − b | isolates | challenge | regular | paraphrase |
|---|---|---|---|---|
| G198 − G | update count | +7.67 [+1.33, +15.67] **D** | +12.00 [+3.67, +23.00] **D** | +5.67 [+0.33, +11.67] **D** |
| GB198 − G198 | class balance | -2.00 [-7.00, +3.00] | -1.00 [-6.00, +3.67] | +2.67 [-2.00, +10.00] |
| J − G198 | second family (growth epochs also differ) | -2.33 [-6.00, +1.00] | -8.67 [-18.33, -1.00] **D** | -4.67 [-9.67, -0.33] **D** |
| GB198 − G | update count + balance | +5.67 [-3.33, +16.33] | +11.00 [+3.33, +20.33] **D** | +8.33 [+0.67, +18.00] **D** |
| J − G | Stage 1 contrast | +5.33 [+0.33, +12.00] **D** | +3.33 [+0.00, +7.33] | +1.00 [-5.00, +6.67] |
| J − GB198 | second family vs balance | -0.33 [-6.67, +5.67] | -7.67 [-15.33, -1.33] **D** | -7.33 [-13.67, -2.00] **D** |

### Verdict recall by reference verdict (3-seed mean; supported n = 13, refuted 24, unresolved 19) and strict per class

| Arm | Layout | **supported recall** | refuted recall | unresolved recall | strict sup / ref / unres | supported cases called refuted / unresolved / none (mean) |
|---|---|---:|---:|---:|---|---|
| G | challenge | **0.23** | 0.74 | 0.68 | 1.67 / 16.0 / 9.33 | 10.0 / 0 / 0 |
| G | regular | **0.20** | 0.68 | 0.98 | 2.67 / 16.33 / 18.67 | 9.33 / 1.0 / 0 |
| G | paraphrase | **0.10** | 0.75 | 0.82 | 1.33 / 12.67 / 13.67 | 11.33 / 0.33 / 0 |
| G198 | challenge | **0.59** | 0.78 | 0.79 | 6.67 / 15.67 / 12.33 | 5.33 / 0 / 0 |
| G198 | regular | **0.69** | 0.92 | 0.98 | 9.0 / 22.0 / 18.67 | 3.0 / 1.0 / 0 |
| G198 | paraphrase | **0.46** | 0.82 | 0.79 | 6.0 / 13.67 / 13.67 | 6.33 / 0.67 / 0 |
| GB198 | challenge | **0.82** | 0.57 | 0.79 | 9.33 / 11.33 / 12.0 | 2.33 / 0 / 0 |
| GB198 | regular | **0.72** | 0.88 | 0.96 | 9.33 / 21.0 / 18.33 | 2.67 / 1.0 / 0 |
| GB198 | paraphrase | **0.80** | 0.74 | 0.77 | 9.67 / 12.0 / 14.33 | 2.67 / 0 / 0 |
| J | challenge | **0.36** | 0.68 | 0.79 | 4.0 / 16.33 / 12.0 | 8.0 / 0.33 / 0 |
| J | regular | **0.13** | 0.89 | 0.95 | 1.67 / 21.33 / 18.0 | 10.33 / 1.0 / 0 |
| J | paraphrase | **0.10** | 0.86 | 0.75 | 1.33 / 15.33 / 12.0 | 11.33 / 0.33 / 0 |

### Paired differences in verdict recall by reference class (cases of the class; a − b; 95% interval)

| a − b | class (n) | challenge | regular | paraphrase |
|---|---|---|---|---|
| G198 − G | supported (13) | +4.67 [+0.00, +10.67] | +6.33 [+1.00, +13.67] **D** | +4.67 [+1.00, +10.33] **D** |
| G198 − G | refuted (24) | +1.00 [-2.67, +5.67] | +5.67 [+1.00, +11.67] **D** | +1.67 [-2.33, +5.00] |
| G198 − G | unresolved (19) | +2.00 [+0.00, +5.33] | +0.00 [-1.33, +1.33] | -0.67 [-3.00, +1.67] |
| GB198 − G198 | supported (13) | +3.00 [-0.33, +7.67] | +0.33 [-3.33, +4.00] | +4.33 [+0.00, +11.67] |
| GB198 − G198 | refuted (24) | -5.00 [-9.00, -1.67] **D** | -1.00 [-3.67, +1.00] | -2.00 [-5.00, +1.00] |
| GB198 − G198 | unresolved (19) | +0.00 [+0.00, +0.00] | -0.33 [-2.00, +0.67] | -0.33 [-2.00, +1.33] |
| J − G198 | supported (13) | -3.00 [-8.00, +0.00] | -7.33 [-15.33, -1.33] **D** | -4.67 [-10.33, -1.00] **D** |
| J − G198 | refuted (24) | -2.33 [-8.67, +2.67] | -0.67 [-3.00, +1.33] | +1.00 [-2.67, +5.67] |
| J − G198 | unresolved (19) | +0.00 [-1.33, +1.33] | -0.67 [-2.00, +0.00] | -0.67 [-3.00, +1.00] |
| GB198 − G | supported (13) | +7.67 [+0.00, +17.33] | +6.67 [+1.67, +13.33] **D** | +9.00 [+1.67, +18.67] **D** |
| GB198 − G | refuted (24) | -4.00 [-7.33, -0.67] **D** | +4.67 [-0.00, +11.00] | -0.33 [-4.33, +3.33] |
| GB198 − G | unresolved (19) | +2.00 [+0.00, +5.33] | -0.33 [-2.00, +0.67] | -1.00 [-3.33, +1.00] |
| J − G | supported (13) | +1.67 [+0.00, +5.33] | -1.00 [-3.67, +0.67] | +0.00 [-2.00, +2.00] |
| J − G | refuted (24) | -1.33 [-5.00, +2.00] | +5.00 [+0.33, +11.33] **D** | +2.67 [-0.33, +6.67] |
| J − G | unresolved (19) | +2.00 [+0.00, +5.33] | -0.67 [-2.00, +0.00] | -1.33 [-4.00, +0.67] |
| J − GB198 | supported (13) | -6.00 [-13.67, +0.00] | -7.67 [-15.33, -2.00] **D** | -9.00 [-18.00, -2.00] **D** |
| J − GB198 | refuted (24) | +2.67 [-2.00, +7.67] | +0.33 [-2.00, +3.00] | +3.00 [-0.33, +7.00] |
| J − GB198 | unresolved (19) | +0.00 [-1.33, +1.33] | -0.33 [-1.33, +0.00] | -0.33 [-2.00, +1.00] |

### Strict per intent (3-seed mean, seed range in brackets)

| Arm | challenge loss (17) | challenge half (16) | challenge both (7) | challenge either (16) | regular loss (17) | regular half (16) | regular both (7) | regular either (16) | paraphrase loss (17) | paraphrase half (16) | paraphrase both (7) | paraphrase either (16) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| G | 11.3 [10–12] | 10.0 [8–12] | 4.0 [4–4] | 1.7 [1–2] | 12.0 [10–13] | 10.7 [10–11] | 4.0 [3–5] | 11.0 [10–12] | 11.7 [11–12] | 10.0 [9–11] | 3.7 [3–4] | 2.3 [0–5] |
| G198 | 14.7 [13–16] | 12.3 [12–13] | 4.3 [4–5] | 3.3 [3–4] | 16.3 [16–17] | 15.3 [14–16] | 5.0 [4–6] | 13.0 [11–14] | 14.7 [13–17] | 10.7 [10–11] | 5.0 [5–5] | 3.0 [3–3] |
| GB198 | 14.0 [12–16] | 12.3 [11–13] | 3.3 [2–4] | 3.0 [3–3] | 15.0 [15–15] | 15.7 [15–16] | 4.0 [4–4] | 14.0 [14–14] | 15.0 [15–15] | 11.3 [10–12] | 5.0 [5–5] | 4.7 [4–6] |
| J | 12.7 [12–14] | 12.0 [12–12] | 4.7 [4–6] | 3.0 [3–3] | 12.3 [12–13] | 13.0 [13–13] | 3.7 [3–4] | 12.0 [12–12] | 11.7 [11–12] | 12.0 [11–13] | 5.0 [5–5] | 0.0 [0–0] |

### Manager relevance: best arm per situation (strict, 3-seed means)

Best − runner-up and best − worst choose the arms from the same data, so their intervals are descriptive, not tests. The tests are the fixed arm-pair intervals (last column). SD of arm means versus seed SE puts arm spread and seed noise on one scale: seed SE = pooled within-arm seed SD / √(seeds), the noise expected in a single arm's 3-seed mean.

| Situation (n) | G | G198 | GB198 | J | Best (point) | Best − runner-up (descriptive) | Best − worst (descriptive) | SD of arm means | Seed SE of a mean | Ratio | Distinguishable fixed pairs |
|---|---:|---:|---:|---:|---|---|---|---:|---:|---:|---|
| challenge / all (56) | 27.00 | 34.67 | 32.67 | 32.33 | G198 | +2.00 [-3.00, +7.00] (vs GB198) | +7.67 [+1.33, +15.67] (vs G) | 3.28 | 1.12 | 2.93 | G198>G, J>G |
| challenge / loss (17) | 11.33 | 14.67 | 14.00 | 12.67 | G198 | +0.67 [-3.33, +4.00] (vs GB198) | +3.33 [-0.67, +9.00] (vs G) | 1.48 | 0.87 | 1.71 | none |
| challenge / half (16) | 10.00 | 12.33 | 12.33 | 12.00 | G198=GB198 | +0.00 [-2.33, +2.33] (vs GB198) | +2.33 [+0.00, +5.67] (vs G) | 1.12 | 0.69 | 1.63 | none |
| challenge / both (7) | 4.00 | 4.33 | 3.33 | 4.67 | J | +0.33 [-1.00, +2.67] (vs G198) | +1.33 [+0.00, +4.01] (vs GB198) | 0.57 | 0.50 | 1.14 | none |
| challenge / either (16) | 1.67 | 3.33 | 3.00 | 3.00 | G198 | +0.33 [+0.00, +2.00] (vs GB198) | +1.67 [+0.00, +4.00] (vs G) | 0.74 | 0.24 | 3.14 | none |
| regular / all (56) | 37.67 | 49.67 | 48.67 | 41.00 | G198 | +1.00 [-3.67, +6.00] (vs GB198) | +12.00 [+3.67, +23.00] (vs G) | 5.85 | 1.29 | 4.53 | G198>G, GB198>G, G198>J, GB198>J |
| regular / loss (17) | 12.00 | 16.33 | 15.00 | 12.33 | G198 | +1.33 [-1.00, +4.00] (vs GB198) | +4.33 [+0.00, +10.33] (vs G) | 2.10 | 0.55 | 3.79 | none |
| regular / half (16) | 10.67 | 15.33 | 15.67 | 13.00 | GB198 | +0.33 [-1.00, +2.67] (vs G198) | +5.00 [+0.00, +12.67] (vs G) | 2.33 | 0.41 | 5.7 | none |
| regular / both (7) | 4.00 | 5.00 | 4.00 | 3.67 | G198 | +1.00 [-1.33, +4.00] (vs G) | +1.33 [+0.00, +3.33] (vs J) | 0.58 | 0.44 | 1.31 | none |
| regular / either (16) | 11.00 | 13.00 | 14.00 | 12.00 | GB198 | +1.00 [+0.00, +3.33] (vs G198) | +3.00 [+0.67, +6.00] (vs G) | 1.29 | 0.58 | 2.24 | GB198>G |
| paraphrase / all (56) | 27.67 | 33.33 | 36.00 | 28.67 | GB198 | +2.67 [-2.00, +10.00] (vs G198) | +8.33 [+0.67, +18.00] (vs G) | 3.93 | 1.19 | 3.3 | G198>G, GB198>G, G198>J, GB198>J |
| paraphrase / loss (17) | 11.67 | 14.67 | 15.00 | 11.67 | GB198 | +0.33 [-2.67, +3.67] (vs G198) | +3.33 [-0.33, +8.00] (vs J) | 1.83 | 0.65 | 2.84 | none |
| paraphrase / half (16) | 10.00 | 10.67 | 11.33 | 12.00 | J | +0.67 [-2.33, +3.67] (vs GB198) | +2.00 [-0.33, +5.67] (vs G) | 0.86 | 0.55 | 1.56 | none |
| paraphrase / both (7) | 3.67 | 5.00 | 5.00 | 5.00 | G198=GB198=J | +0.00 [+0.00, +0.00] (vs GB198) | +1.33 [+0.00, +3.00] (vs G) | 0.67 | 0.17 | 4.0 | none |
| paraphrase / either (16) | 2.33 | 3.00 | 4.67 | 0.00 | GB198 | +1.67 [-0.33, +4.00] (vs G198) | +4.67 [+1.00, +8.67] (vs J) | 1.93 | 0.80 | 2.42 | GB198>J |

Distinguishable arm-pair differences by situation: G vs G198: b>a in challenge/all, regular/all, paraphrase/all; G vs GB198: b>a in regular/all, regular/either, paraphrase/all; G vs J: b>a in challenge/all; G198 vs J: a>b in regular/all, paraphrase/all; GB198 vs J: a>b in regular/all, paraphrase/all, paraphrase/either

Crossovers (a distinguishably better than b in one situation and b distinguishably better than a in another): none

### Train-fit check: seed 20261202 adapters on the 209 growth training cases (regular layout)

| Adapter | strict /209 | verdict accuracy /209 | recall supported / refuted / unresolved | strict per intent loss / half / both / either |
|---|---:|---:|---|---|
| G_s20261202_A | 168 | 168 | 7/34 / 89/96 / 72/79 | 48/57 / 51/60 / 24/37 / 45/55 |
| G198_s20261202_A | 205 | 206 | 33/34 / 94/96 / 79/79 | 57/57 / 60/60 / 34/37 / 54/55 |

## Validity checks (prereg)

| Run | Num examples | Total optimization steps | Filtered out | global_step | Collator dump (input_ids / header+target+im_end) | Evaluations loading checkpoint | Valid |
|---|---:|---:|---:|---:|---|---|---|
| G198_s20261202 | 492 | 198 | 0 | 198 | 32/32 / 32/32 | 4 × checkpoint-198 | yes |
| GB198_s20261202 | 681 | 198 | 0 | 198 | 32/32 / 32/32 | 3 × checkpoint-198 | yes |
| G198_s20261203 | 492 | 198 | 0 | 198 | 32/32 / 32/32 | 3 × checkpoint-198 | yes |
| GB198_s20261203 | 681 | 198 | 0 | 198 | 32/32 / 32/32 | 3 × checkpoint-198 | yes |
| G198_s20261204 | 492 | 198 | 0 | 198 | 32/32 / 32/32 | 3 × checkpoint-198 | yes |
| GB198_s20261204 | 681 | 198 | 0 | 198 | 32/32 / 32/32 | 3 × checkpoint-198 | yes |
| C_s20261203 | 1080 | 136 | 0 | 136 | 32/32 / 32/32 | 2 × checkpoint-136 | yes |
| C_s20261204 | 1080 | 136 | 0 | 136 | 32/32 / 32/32 | 2 × checkpoint-136 | yes |

Train-fit G s20261202 evaluation loaded: /vol/runs/G_s20261202/checkpoint-62

File counts: G198_s20261202_A_challenge 56, G198_s20261202_A_paraphrase 56, G198_s20261202_A_regular 56, G198_s20261202_A_train 209, G198_s20261203_A_challenge 56, G198_s20261203_A_paraphrase 56, G198_s20261203_A_regular 56, G198_s20261204_A_challenge 56, G198_s20261204_A_paraphrase 56, G198_s20261204_A_regular 56, GB198_s20261202_A_challenge 56, GB198_s20261202_A_paraphrase 56, GB198_s20261202_A_regular 56, GB198_s20261203_A_challenge 56, GB198_s20261203_A_paraphrase 56, GB198_s20261203_A_regular 56, GB198_s20261204_A_challenge 56, GB198_s20261204_A_paraphrase 56, GB198_s20261204_A_regular 56, G_s20261202_A_train 209, C_s20261203_A_dev 320, C_s20261203_A_para 906, C_s20261204_A_dev 320, C_s20261204_A_para 906

## Independent CPU re-scoring (`verify_repair.py`: strict re-parse + frozen growth.Episode replay)

| Run | Cases (expected) | Strict (re-scored) | Verdict accuracy | Observation mismatches | Score mismatches vs saved |
|---|---:|---:|---:|---:|---:|
| G198_s20261202_A_challenge | 56 (56) | 34 | 39 | 0 | 0 |
| G198_s20261202_A_paraphrase | 56 (56) | 32 | 39 | 0 | 0 |
| G198_s20261202_A_regular | 56 (56) | 52 | 52 | 0 | 0 |
| G198_s20261202_A_train | 209 (209) | 205 | 206 | 0 | 0 |
| G198_s20261203_A_challenge | 56 (56) | 34 | 41 | 0 | 0 |
| G198_s20261203_A_paraphrase | 56 (56) | 33 | 40 | 0 | 0 |
| G198_s20261203_A_regular | 56 (56) | 45 | 45 | 0 | 0 |
| G198_s20261204_A_challenge | 56 (56) | 36 | 44 | 0 | 0 |
| G198_s20261204_A_paraphrase | 56 (56) | 35 | 43 | 0 | 0 |
| G198_s20261204_A_regular | 56 (56) | 52 | 52 | 0 | 0 |
| GB198_s20261202_A_challenge | 56 (56) | 36 | 42 | 0 | 0 |
| GB198_s20261202_A_paraphrase | 56 (56) | 34 | 39 | 0 | 0 |
| GB198_s20261202_A_regular | 56 (56) | 48 | 48 | 0 | 0 |
| GB198_s20261203_A_challenge | 56 (56) | 30 | 37 | 0 | 0 |
| GB198_s20261203_A_paraphrase | 56 (56) | 38 | 44 | 0 | 0 |
| GB198_s20261203_A_regular | 56 (56) | 49 | 49 | 0 | 0 |
| GB198_s20261204_A_challenge | 56 (56) | 32 | 39 | 0 | 0 |
| GB198_s20261204_A_paraphrase | 56 (56) | 36 | 45 | 0 | 0 |
| GB198_s20261204_A_regular | 56 (56) | 49 | 49 | 0 | 0 |
| G_s20261202_A_train | 209 (209) | 168 | 168 | 0 | 0 |

**Total mismatches: 0.**

## Spend (shared with the C-seed addition; see also J_VS_C_RESULTS.md)

| # | Container (job label) | Start (PST) | GPU-seconds (function wall) | Est. $ (incl. 90 s allowance) | Running total $ |
|---|---|---|---:|---:|---:|
| 1 | jc_C_s20261204 | 10:43 | 1079 | 1.43 | 1.43 |
| 2 | jc_C_s20261203 | 10:43 | 1226 | 1.61 | 3.03 |
| 3 | rep_s20261202 | 10:43 | 1310 | 1.71 | 4.74 |
| 4 | rep_s20261204 | 10:45 | 767 | 1.05 | 5.79 |
| 5 | rep_s20261203 | 10:45 | 828 | 1.12 | 6.91 |

GPU-seconds total: 5211 s (1.45 H100-hours) across 5 GPU containers.

| App | H100 $ | CPU $ | Memory $ | Other $ | Total $ |
|---|---:|---:|---:|---:|---:|
| assay-lab-jc-c-s20261203 | 1.48 | 0.07 | 0.09 | 0.00 | 1.64 |
| assay-lab-jc-c-s20261204 | 1.29 | 0.06 | 0.08 | 0.00 | 1.43 |
| assay-lab-rep-s20261202 | 1.57 | 0.07 | 0.09 | 0.00 | 1.74 |
| assay-lab-rep-s20261203 | 1.01 | 0.04 | 0.06 | 0.00 | 1.11 |
| assay-lab-rep-s20261204 | 0.93 | 0.04 | 0.06 | 0.00 | 1.03 |
| assay-lab-rep-src | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| **all assay-lab-rep-* and assay-lab-jc-*** | | | | | **6.94** |

Guard snapshots: `SPEND_LOG_REPAIR.md` (26 rows).
