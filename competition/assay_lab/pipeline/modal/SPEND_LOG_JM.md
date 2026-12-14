# JM batch: spend log

Price basis: H100 $3.95/h + 4 CPU ($0.0473/core/h) + 32 GiB ($0.008/GiB/h) = $4.395/h per GPU container, plus a 90 s cold-start allowance per container. Estimate = max(Modal billing report for `assay-lab-jm-*` apps, finished + running containers). `assay-rl-*`, `nosy-parker-*` and earlier batches are excluded. Sub-cap $10.00; stop launching at $9.50; the guard (`spend_jm.py --guard`, every 60 s) stops all `assay-lab-jm-*` apps when estimate + 75 s of burn reaches $10.00.

| Time (PST) | Finished containers | Running containers | Finished + running $ | Billing report $ | **Estimate $** | Note |
|---|---|---|---:|---:|---:|---|
| 12-04 11:18:55 | 0 finished, 0.000 h | 0 running, 0.000 h | $0.00 | $0.00 | **$0.00** | before launch |
| 12-04 11:20:43 | 0 finished, 0.000 h | 0 running, 0.000 h | $0.00 | $0.00 | **$0.00** | guard |
| 12-04 11:21:44 | 0 finished, 0.000 h | 1 running, 0.037 h | $0.16 | $0.00 | **$0.16** | guard |
| 12-04 11:22:45 | 0 finished, 0.000 h | 1 running, 0.054 h | $0.24 | $0.05 | **$0.24** | guard |
| 12-04 11:22:49 | 0 finished, 0.000 h | 1 running, 0.055 h | $0.24 | $0.07 | **$0.24** | pre-launch check seeds 3/4 |
| 12-04 11:23:46 | 0 finished, 0.000 h | 3 running, 0.153 h | $0.67 | $0.13 | **$0.67** | guard |
| 12-04 11:24:47 | 0 finished, 0.000 h | 3 running, 0.204 h | $0.89 | $0.30 | **$0.89** | guard |
| 12-04 11:25:48 | 0 finished, 0.000 h | 3 running, 0.255 h | $1.12 | $0.64 | **$1.12** | guard |
| 12-04 11:26:49 | 0 finished, 0.000 h | 3 running, 0.305 h | $1.34 | $0.87 | **$1.34** | guard |
| 12-04 11:27:50 | 0 finished, 0.000 h | 3 running, 0.356 h | $1.57 | $1.11 | **$1.57** | guard |
| 12-04 11:28:51 | 0 finished, 0.000 h | 3 running, 0.407 h | $1.79 | $1.28 | **$1.79** | guard |
| 12-04 11:29:52 | 0 finished, 0.000 h | 3 running, 0.458 h | $2.01 | $1.62 | **$2.01** | guard |
| 12-04 11:30:55 | 0 finished, 0.000 h | 3 running, 0.510 h | $2.24 | $1.82 | **$2.24** | guard |
| 12-04 11:31:56 | 0 finished, 0.000 h | 3 running, 0.561 h | $2.46 | $2.06 | **$2.46** | guard |
| 12-04 11:32:57 | 0 finished, 0.000 h | 3 running, 0.612 h | $2.69 | $2.29 | **$2.69** | guard |
| 12-04 11:33:59 | 0 finished, 0.000 h | 3 running, 0.663 h | $2.91 | $2.53 | **$2.91** | guard |
| 12-04 11:35:00 | 0 finished, 0.000 h | 3 running, 0.714 h | $3.14 | $2.77 | **$3.14** | guard |
| 12-04 11:36:01 | 0 finished, 0.000 h | 3 running, 0.765 h | $3.36 | $3.00 | **$3.36** | guard |
| 12-04 11:37:02 | 0 finished, 0.000 h | 3 running, 0.816 h | $3.59 | $3.16 | **$3.59** | guard |
| 12-04 11:38:03 | 0 finished, 0.000 h | 3 running, 0.867 h | $3.81 | $3.64 | **$3.81** | guard |
| 12-04 11:39:05 | 0 finished, 0.000 h | 3 running, 0.918 h | $4.04 | $3.88 | **$4.04** | guard |
| 12-04 11:40:06 | 0 finished, 0.000 h | 3 running, 0.970 h | $4.26 | $3.95 | **$4.26** | guard |
| 12-04 11:41:07 | 0 finished, 0.000 h | 3 running, 1.020 h | $4.48 | $4.19 | **$4.48** | guard |
| 12-04 11:42:09 | 0 finished, 0.000 h | 3 running, 1.071 h | $4.71 | $4.42 | **$4.71** | guard |
| 12-04 11:43:09 | 0 finished, 0.000 h | 3 running, 1.122 h | $4.93 | $4.80 | **$4.93** | guard |
| 12-04 11:44:10 | 0 finished, 0.000 h | 3 running, 1.173 h | $5.16 | $4.90 | **$5.16** | guard |
| 12-04 11:45:12 | 0 finished, 0.000 h | 3 running, 1.224 h | $5.38 | $5.27 | **$5.38** | guard |
| 12-04 11:46:13 | 0 finished, 0.000 h | 3 running, 1.275 h | $5.60 | $5.37 | **$5.60** | guard |
| 12-04 11:47:14 | 0 finished, 0.000 h | 3 running, 1.326 h | $5.83 | $5.80 | **$5.83** | guard |
| 12-04 11:48:15 | 0 finished, 0.000 h | 3 running, 1.377 h | $6.05 | $6.03 | **$6.05** | guard |
| 12-04 11:49:16 | 0 finished, 0.000 h | 3 running, 1.427 h | $6.27 | $6.28 | **$6.28** | guard |
| 12-04 11:50:18 | 0 finished, 0.000 h | 3 running, 1.479 h | $6.50 | $6.53 | **$6.53** | guard |
| 12-04 11:51:19 | 1 finished, 0.521 h | 2 running, 1.000 h | $6.69 | $6.56 | **$6.69** | guard |
| 12-04 11:52:20 | 2 finished, 1.027 h | 1 running, 0.517 h | $6.79 | $6.79 | **$6.79** | guard |
| 12-04 11:53:21 | 3 finished, 1.551 h | 0 running, 0.000 h | $6.82 | $6.99 | **$6.99** | guard |
| 12-04 11:56:10 | 3 finished, 1.551 h | 0 running, 0.000 h | $6.82 | $7.04 | **$7.04** | FINAL after all JM containers exited |
