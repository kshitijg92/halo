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
