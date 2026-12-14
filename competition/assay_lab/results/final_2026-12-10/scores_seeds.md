# Sealed-seeds scores (score_seeds.py)

script sha256 `ab47c61b5c758a44cecb20d6eedb6c00b4faeb8af047130f2c08ebebc496927b`

All acceptance checks pass: **True**

## Acceptance

- base_seed1: all pass (22 checks)
- base_seed2: all pass (22 checks)
- base_seed3: all pass (22 checks)
- V3T_seed1: all pass (22 checks)
- V3T_seed2: all pass (22 checks)
- V3T_seed3: all pass (22 checks)

## Per run: V3 sealed counts per render and held-out set (strict units / units)

| run | source | primary (final split) | sealed complete | growth by render / set | Cell Painting pairs by render / set |
|---|---|---|---|---|---|
| base_seed1 | sealed-seeds job | 0.0377 | True | eval_wording 67/650; eval_wording/GH-L 25/250; eval_wording/GH-X 42/400; train_wording 78/650; train_wording/GH-L 32/250; train_wording/GH-X 46/400 | eval_wording 12/150; eval_wording/CH-P 12/150; train_wording 8/150; train_wording/CH-P 8/150 |
| base_seed2 | sealed-seeds job | 0.0377 | True | eval_wording 67/650; eval_wording/GH-L 25/250; eval_wording/GH-X 42/400; train_wording 78/650; train_wording/GH-L 32/250; train_wording/GH-X 46/400 | eval_wording 12/150; eval_wording/CH-P 12/150; train_wording 8/150; train_wording/CH-P 8/150 |
| base_seed3 | Dec 10 final job | 0.0377 | True | eval_wording 67/650; eval_wording/GH-L 25/250; eval_wording/GH-X 42/400; train_wording 78/650; train_wording/GH-L 32/250; train_wording/GH-X 46/400 | eval_wording 12/150; eval_wording/CH-P 12/150; train_wording 8/150; train_wording/CH-P 8/150 |
| V3T_seed1 | sealed-seeds job | 0.9254 | True | eval_wording 579/650; eval_wording/GH-L 227/250; eval_wording/GH-X 352/400; train_wording 582/650; train_wording/GH-L 230/250; train_wording/GH-X 352/400 | eval_wording 148/150; eval_wording/CH-P 148/150; train_wording 149/150; train_wording/CH-P 149/150 |
| V3T_seed2 | sealed-seeds job | 0.9254 | True | eval_wording 579/650; eval_wording/GH-L 227/250; eval_wording/GH-X 352/400; train_wording 582/650; train_wording/GH-L 230/250; train_wording/GH-X 352/400 | eval_wording 148/150; eval_wording/CH-P 148/150; train_wording 149/150; train_wording/CH-P 149/150 |
| V3T_seed3 | Dec 10 final job | 0.9254 | True | eval_wording 579/650; eval_wording/GH-L 227/250; eval_wording/GH-X 352/400; train_wording 582/650; train_wording/GH-L 230/250; train_wording/GH-X 352/400 | eval_wording 148/150; eval_wording/CH-P 148/150; train_wording 149/150; train_wording/CH-P 149/150 |

## Points (mean strict rate over the complete runs; cut to 4 places, V3T down, base up)

| point | arm | seeds | per seed | identical per case | member differences vs the first seed | exact mean | value |
|---|---|---|---|---|---|---|---|
| growth eval_wording | base | [1, 2, 3] | {'1': '67/650', '2': '67/650', '3': '67/650'} | True | 0 | 67/650 | 0.1031 |
| growth eval_wording | V3T | [1, 2, 3] | {'1': '579/650', '2': '579/650', '3': '579/650'} | True | 0 | 579/650 | 0.8907 |
| growth train_wording | base | [1, 2, 3] | {'1': '78/650', '2': '78/650', '3': '78/650'} | True | 0 | 3/25 | 0.12 |
| growth train_wording | V3T | [1, 2, 3] | {'1': '582/650', '2': '582/650', '3': '582/650'} | True | 0 | 291/325 | 0.8953 |
| cellpainting eval_wording | base | [1, 2, 3] | {'1': '12/150', '2': '12/150', '3': '12/150'} | True | 0 | 2/25 | 0.08 |
| cellpainting eval_wording | V3T | [1, 2, 3] | {'1': '148/150', '2': '148/150', '3': '148/150'} | True | 0 | 74/75 | 0.9866 |
| cellpainting train_wording | base | [1, 2, 3] | {'1': '8/150', '2': '8/150', '3': '8/150'} | True | 0 | 4/75 | 0.0534 |
| cellpainting train_wording | V3T | [1, 2, 3] | {'1': '149/150', '2': '149/150', '3': '149/150'} | True | 0 | 149/150 | 0.9933 |

Manifest lines:

```yaml
    - {label: "held-out growth sets GH-L and GH-X, eval wording, strict rate, 3 runs per side (identical per case): base 67/650, V3T 579/650", baseline: 0.1031, value: 0.8907}
    - {label: "held-out growth sets GH-L and GH-X, train wording, strict rate, 3 runs per side (identical per case): base 78/650, V3T 582/650", baseline: 0.12, value: 0.8953}
    - {label: "held-out Cell Painting set CH-P, eval wording, matched-pair strict rate, 3 runs per side (identical per case): base 12/150, V3T 148/150", baseline: 0.08, value: 0.9866}
    - {label: "held-out Cell Painting set CH-P, train wording, matched-pair strict rate, 3 runs per side (identical per case): base 8/150, V3T 149/150", baseline: 0.0534, value: 0.9933}
```

## By-product: final-split part of the new runs vs the Dec 10 run of the same arm and seed

- base_seed1: primary 0.0377 (Dec 10: 0.0377); {'growth_challenge': '4/67 vs 4/67', 'growth_regular': '2/67 vs 2/67', 'cp_pairs': '3/192 vs 3/192'}; identical per case
- base_seed2: primary 0.0377 (Dec 10: 0.0377); {'growth_challenge': '4/67 vs 4/67', 'growth_regular': '2/67 vs 2/67', 'cp_pairs': '3/192 vs 3/192'}; identical per case
- V3T_seed1: primary 0.9254 (Dec 10: 0.9254); {'growth_challenge': '57/67 vs 57/67', 'growth_regular': '59/67 vs 59/67', 'cp_pairs': '192/192 vs 192/192'}; identical per case
- V3T_seed2: primary 0.9254 (Dec 10: 0.9254); {'growth_challenge': '57/67 vs 57/67', 'growth_regular': '59/67 vs 59/67', 'cp_pairs': '192/192 vs 192/192'}; identical per case
