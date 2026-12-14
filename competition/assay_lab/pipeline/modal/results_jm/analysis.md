### Growth: JM vs G198 (strict, cases of 56; 3 seeds each; 95% bootstrap over clusters and seeds)

| Layout | JM per seed | G198 per seed | JM mean | G198 mean | JM − G198 [95%] | width | Reading | J mean (reference) |
|---|---|---|---:|---:|---|---:|---|---:|
| challenge | 38 / 39 / 38 | 34 / 34 / 36 | 38.33 | 34.67 | +3.67 [-1.33, +11.00] | 12.33 | **matches G198 within noise** | 32.33 |
| regular | 48 / 51 / 50 | 52 / 45 / 52 | 49.67 | 49.67 | +0.00 [-5.67, +5.00] | 10.67 | **matches G198 within noise** | 41.00 |
| paraphrase | 44 / 38 / 40 | 32 / 33 / 35 | 40.67 | 33.33 | +7.33 [+1.67, +13.33] | 11.66 | **better** | 28.67 |

### Cell Painting: JM vs C (strict units; 3 seeds each; 95% bootstrap over pairs and seeds)

| Set (units) | JM per seed | C per seed | JM mean | C mean | JM − C [95%] | width | Reading | J mean (reference) |
|---|---|---|---:|---:|---|---:|---|---:|
| dev (160) | 155 / 155 / 149 | 156 / 157 / 145 | 153.00 | 152.67 | +0.33 [-7.33, +9.00] | 16.33 | **matches C within noise** | 153.33 |
| dev_para (453) | 432 / 438 / 423 | 439 / 436 / 416 | 431.00 | 430.33 | +0.67 [-16.33, +19.33] | 35.66 | **matches C within noise** | 430.67 |

### Growth recall and per-intent (descriptive; JM − G198 intervals as above)

| Layout | Metric | JM | G198 | JM − G198 [95%] |
|---|---|---:|---:|---|
| challenge | supported recall (cases of 13) | 10.33 | 7.67 | +2.67 [+0.00, +6.00] |
| challenge | refuted recall (cases of 24) | 20.33 | 18.67 | +1.67 [-2.67, +6.67] |
| challenge | strict loss | 15.33 | 14.67 | +0.67 [-2.33, +5.33] |
| challenge | strict half | 13.00 | 12.33 | +0.67 [-0.00, +2.67] |
| challenge | strict both | 6.00 | 4.33 | +1.67 [+0.00, +5.00] |
| challenge | strict either | 4.00 | 3.33 | +0.67 [-0.67, +2.00] |
| regular | supported recall (cases of 13) | 10.00 | 9.00 | +1.00 [-2.00, +5.00] |
| regular | refuted recall (cases of 24) | 21.67 | 22.00 | -0.33 [-3.00, +2.00] |
| regular | strict loss | 15.33 | 16.33 | -1.00 [-4.33, +1.33] |
| regular | strict half | 16.00 | 15.33 | +0.67 [+0.00, +4.00] |
| regular | strict both | 4.33 | 5.00 | -0.67 [-3.00, +1.33] |
| regular | strict either | 14.00 | 13.00 | +1.00 [-0.67, +4.00] |
| paraphrase | supported recall (cases of 13) | 9.00 | 6.00 | +3.00 [+0.00, +8.33] |
| paraphrase | refuted recall (cases of 24) | 21.33 | 19.67 | +1.67 [-1.67, +5.00] |
| paraphrase | strict loss | 15.67 | 14.67 | +1.00 [-1.33, +4.33] |
| paraphrase | strict half | 13.67 | 10.67 | +3.00 [+0.00, +7.00] |
| paraphrase | strict both | 4.67 | 5.00 | -0.33 [-2.67, +1.33] |
| paraphrase | strict either | 6.67 | 3.00 | +3.67 [+1.00, +6.34] |

| Layout | Arm | supported recall | refuted recall | unresolved recall | supported cases called refuted (mean) | tokens per case |
|---|---|---:|---:|---:|---:|---:|
| challenge | JM | 0.80 | 0.85 | 0.74 | 2.67 | 68.4 |
| challenge | G198 | 0.59 | 0.78 | 0.79 | 5.33 | 67.2 |
| challenge | J | 0.36 | 0.68 | 0.79 | 8.0 | 67.0 |
| regular | JM | 0.77 | 0.90 | 0.95 | 2.0 | 78.4 |
| regular | G198 | 0.69 | 0.92 | 0.98 | 3.0 | 78.4 |
| regular | J | 0.13 | 0.89 | 0.95 | 10.33 | 79.3 |
| paraphrase | JM | 0.69 | 0.89 | 0.81 | 3.33 | 71.9 |
| paraphrase | G198 | 0.46 | 0.82 | 0.79 | 6.33 | 69.2 |
| paraphrase | J | 0.10 | 0.86 | 0.75 | 11.33 | 67.9 |

### Cell Painting per failure mode (descriptive) and tokens per case

| Set | FM (units) | JM | C | JM − C [95%] | J (reference) |
|---|---|---:|---:|---|---:|
| dev | FM1 (36) | 32.67 | 34.67 | -2.00 [-6.00, +0.00] | 34.33 |
| dev | FM2 (48) | 47.67 | 45.33 | +2.33 [-0.33, +6.33] | 47.67 |
| dev | FM3 (40) | 39.33 | 39.67 | -0.33 [-2.33, +1.33] | 39.00 |
| dev | FM4 (36) | 33.33 | 33.00 | +0.33 [-3.33, +4.67] | 32.33 |
| dev_para | FM1 (98) | 87.67 | 93.00 | -5.33 [-14.00, +0.00] | 91.00 |
| dev_para | FM2 (137) | 133.33 | 125.33 | +8.00 [+0.00, +19.00] | 130.00 |
| dev_para | FM3 (113) | 108.33 | 110.00 | -1.67 [-7.00, +4.00] | 109.67 |
| dev_para | FM4 (105) | 101.67 | 102.00 | -0.33 [-5.67, +4.33] | 100.00 |

| Set | JM tokens per case | C tokens per case | J tokens per case |
|---|---:|---:|---:|
| dev | 72.0 | 72.0 | 72.0 |
| dev_para | 71.6 | 71.7 | 71.6 |
