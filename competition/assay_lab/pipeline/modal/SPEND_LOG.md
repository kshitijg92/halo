# Stage 1 Modal spend log (assay-lab-*)

Price basis (`modal billing rates`, 2026-12-04 01:27 PST): H100 $3.95/h, CPU $0.0473/core/h, memory $0.008/GiB/h.
Per-container estimate = H100 GPU-seconds x 3.95/3600 + requested CPU/memory floor (4 cores, 32 GiB => ~$0.45/h). Hard stop $22.

## Workspace meter (`modal billing summary --json`, this month; covers ALL workspace activity, including other agents)
| Time (PST) | metered_cost | billed | note |
|---|---:|---:|---|
| 2026-12-04 01:27 | 8.94651718 | 0 | before any assay-lab launch |
| 2026-12-04 02:30 | 20.33339231 | 0 | after all assay-lab apps stopped (0 tasks); delta +11.39 (includes any other workspace activity) |

## Snapshots (spend.py)
Finished = sum over /vol/spend container records of (wall s + 90 s cold start) x $4.395/h; running = elapsed since app creation for live
assay-lab apps; billing = `modal billing report --for today` summed over assay-lab-* apps (metered, lags). Estimate = max(billing, finished + running).

| Time | Finished | Running | Finished+running $ | Billing report $ | Estimate | Note |
|---|---|---|---:|---:|---:|---|
| 12-04 01:53 | 2 finished GPU containers, 0.11 h | 7 running, 0.16 h | $1.17 | $0.51 | **$1.17** | wave 1 running (G, baseA x3, C, J, B16k-ch) |
| 12-04 01:56 | 4 finished GPU containers, 0.29 h | 7 running, 0.41 h | $3.10 | $2.42 | **$3.10** | wave1 + B16k x3 running |
| 12-04 01:58 | 5 finished GPU containers, 0.41 h | 6 running, 0.49 h | $3.93 | $3.28 | **$3.93** | base A done; C, J, base para, B16k x3 running |
| 12-04 02:02 | 9 finished GPU containers, 0.93 h | 2 running, 0.34 h | $5.56 | $4.77 | **$5.56** | B16k done, base para done; C/J evals running |
| 12-04 02:05 | 9 finished GPU containers, 0.93 h | 6 running, 0.68 h | $7.04 | $5.61 | **$7.04** | C dev done; C para, J evals, G/J seeds running |
| 12-04 02:07 | 11 finished GPU containers, 1.12 h | 4 running, 0.70 h | $8.00 | $6.49 | **$8.00** | G seeds done; C para, J CP evals, J seeds running |
| 12-04 02:12 | 12 finished GPU containers, 1.45 h | 3 running, 0.66 h | $9.30 | $8.07 | **$9.30** | C done; J para + J seeds running |
| 12-04 02:17 | 13 finished GPU containers, 1.87 h | 2 running, 0.49 h | $10.40 | $9.15 | **$10.40** | first-seed arms complete; J seeds 20261203/4 finishing |
| 12-04 02:22 | 13 finished GPU containers, 1.87 h | 2 running, 0.68 h | $11.21 | $10.03 | **$11.21** | J seed para evals running |
| 12-04 02:30 | 15 finished GPU containers, 2.75 h | 0 running, 0.00 h | $12.08 | $10.81 | **$12.08** | FINAL: all assay-lab apps stopped, 0 tasks |

## Per-container table (from /vol/spend records; written at close)

| # | Container (job label) | GPU | Start (PST) | GPU-seconds (function wall) | Est. $ (H100 list + CPU/mem request, +90 s cold start) | Running total $ |
|---|---|---|---|---:|---:|---:|
| 1 | download:qwen3-8b | CPU | 01:30 | 824 | 0.06 | 0.06 |
| 2 | gpu:smoke | H100 | 01:47 | 36 | 0.15 | 0.21 |
| 3 | gpu:smoke2 | H100 | 01:48 | 178 | 0.33 | 0.54 |
| 4 | gpu:G_s20261202 | H100 | 01:50 | 240 | 0.40 | 0.94 |
| 5 | gpu:J_s20261202 | H100 | 01:51 | 1420 | 1.84 | 2.79 |
| 6 | gpu:baseA_rep2 | H100 | 01:51 | 244 | 0.41 | 3.19 |
| 7 | gpu:C_s20261202 | H100 | 01:51 | 1095 | 1.45 | 4.64 |
| 8 | gpu:baseA_para | H100 | 01:52 | 537 | 0.77 | 5.41 |
| 9 | gpu:baseA_1 | H100 | 01:52 | 319 | 0.50 | 5.91 |
| 10 | gpu:B16k_growth_ch | H100 | 01:52 | 403 | 0.60 | 6.51 |
| 11 | gpu:B16k_cp | H100 | 01:56 | 251 | 0.42 | 6.92 |
| 12 | gpu:B16k_growth_reg | H100 | 01:56 | 318 | 0.50 | 7.42 |
| 13 | gpu:J_s20261204 | H100 | 02:02 | 1410 | 1.83 | 9.25 |
| 14 | gpu:J_s20261203 | H100 | 02:02 | 1559 | 2.01 | 11.27 |
| 15 | gpu:G_s20261203 | H100 | 02:02 | 255 | 0.42 | 11.69 |
| 16 | gpu:G_s20261204 | H100 | 02:02 | 276 | 0.45 | 12.13 |

GPU-seconds total: 8542 s (2.37 H100-hours) across 15 GPU containers.

Modal billing report (today, metered, per app; resource breakdown):

| App | H100 $ | CPU $ | Memory $ | Other $ | Total $ |
|---|---:|---:|---:|---:|---:|
| assay-lab-G-s20261202 | 0.27 | 0.01 | 0.02 | 0.00 | 0.30 |
| assay-lab-b16k-ch | 0.49 | 0.02 | 0.03 | 0.00 | 0.54 |
| assay-lab-b16k-cp | 0.29 | 0.01 | 0.02 | 0.00 | 0.33 |
| assay-lab-b16k-growth-reg | 0.36 | 0.02 | 0.02 | 0.00 | 0.41 |
| assay-lab-basea-1 | 0.38 | 0.02 | 0.02 | 0.00 | 0.42 |
| assay-lab-basea-para | 0.61 | 0.03 | 0.04 | 0.00 | 0.68 |
| assay-lab-basea-rep2 | 0.28 | 0.01 | 0.02 | 0.00 | 0.31 |
| assay-lab-c-s20261202 | 1.21 | 0.06 | 0.08 | 0.00 | 1.34 |
| assay-lab-g-s20261203 | 0.30 | 0.01 | 0.02 | 0.00 | 0.33 |
| assay-lab-g-s20261204 | 0.33 | 0.02 | 0.02 | 0.00 | 0.36 |
| assay-lab-j-s20261202 | 1.56 | 0.08 | 0.10 | 0.00 | 1.74 |
| assay-lab-j-s20261203 | 1.72 | 0.08 | 0.11 | 0.00 | 1.91 |
| assay-lab-j-s20261204 | 1.57 | 0.08 | 0.10 | 0.00 | 1.75 |
| assay-lab-setup | 0.00 | 0.05 | 0.02 | 0.01 | 0.07 |
| assay-lab-smoke | 0.27 | 0.01 | 0.02 | 0.00 | 0.30 |
| assay-lab-src | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| assay-lab-vbuild | 0.00 | 0.01 | 0.00 | 0.00 | 0.01 |
| **all assay-lab-*** | | | | | **10.81** |
| 12-05 13:53 | 40 finished GPU containers, 20.37 h | 1 running, 0.49 h | $91.71 | $56.31 | **$91.71** | pre-V3T total check |
| 12-06 00:48 | 42 finished GPU containers, 23.32 h | 0 running, 0.00 h | $102.48 | $4.39 | **$102.48** | post-V3T + panel total check |
| 12-06 03:42 | 50 finished GPU containers, 27.62 h | 0 running, 0.00 h | $121.38 | $24.01 | **$121.38** |  |
| 12-06 06:37 | 52 finished GPU containers, 30.51 h | 0 running, 0.00 h | $134.09 | $37.50 | **$134.09** |  |
