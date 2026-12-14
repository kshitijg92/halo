# Dec-4 daytime batch (growth repair + C seeds): spend log

Price basis: H100 $3.95/h + 4 CPU ($0.0473/core/h) + 32 GiB ($0.008/GiB/h) = $4.395/h per GPU container, plus a 90 s cold-start allowance per container. Estimate = max(Modal billing report for `assay-lab-rep-*` and `assay-lab-jc-*` apps, finished + running containers); `assay-rl-*` and Stage 1 apps are excluded. Sub-cap (coordinator message received between 10:35 and 10:41 PST, 2026-12-04): $9.00 for both batches together. Stop launching at $8.50; the guard (`spend_rep.py --guard`, every 60 s) stops all `assay-lab-rep-*` and `assay-lab-jc-*` apps when estimate + 75 s of burn reaches $9.00. The first row of this file was taken under the earlier $4.50 repair-only cap.

| Time (PST) | Finished containers | Running containers | Finished + running $ | Billing report $ | **Estimate $** | Note |
|---|---|---|---:|---:|---:|---|
| 12-04 10:35:49 | 0 finished, 0.000 h | 0 running, 0.000 h | $0.00 | $0.00 | **$0.00** | before launch |
| 12-04 10:41:31 | 0 finished, 0.000 h | 0 running, 0.000 h | $0.00 | $0.00 | **$0.00** | guard test |
| 12-04 10:43:21 | 0 finished, 0.000 h | 0 running, 0.000 h | $0.00 | $0.00 | **$0.00** | guard |
| 12-04 10:44:22 | 0 finished, 0.000 h | 3 running, 0.105 h | $0.46 | $0.00 | **$0.46** | guard |
| 12-04 10:45:23 | 0 finished, 0.000 h | 3 running, 0.156 h | $0.69 | $0.15 | **$0.69** | guard |
| 12-04 10:46:24 | 0 finished, 0.000 h | 5 running, 0.291 h | $1.28 | $0.38 | **$1.28** | guard |
| 12-04 10:47:26 | 0 finished, 0.000 h | 5 running, 0.376 h | $1.65 | $0.85 | **$1.65** | guard |
| 12-04 10:48:27 | 0 finished, 0.000 h | 5 running, 0.461 h | $2.03 | $1.23 | **$2.03** | guard |
| 12-04 10:49:28 | 0 finished, 0.000 h | 5 running, 0.546 h | $2.40 | $1.63 | **$2.40** | guard |
| 12-04 10:50:30 | 0 finished, 0.000 h | 5 running, 0.632 h | $2.78 | $2.01 | **$2.78** | guard |
| 12-04 10:51:31 | 0 finished, 0.000 h | 5 running, 0.717 h | $3.15 | $2.01 | **$3.15** | guard |
| 12-04 10:52:32 | 0 finished, 0.000 h | 5 running, 0.802 h | $3.52 | $2.38 | **$3.52** | guard |
| 12-04 10:53:33 | 0 finished, 0.000 h | 5 running, 0.887 h | $3.90 | $2.95 | **$3.90** | guard |
| 12-04 10:54:34 | 0 finished, 0.000 h | 5 running, 0.972 h | $4.27 | $3.67 | **$4.27** | guard |
| 12-04 10:55:35 | 0 finished, 0.000 h | 5 running, 1.057 h | $4.64 | $4.07 | **$4.64** | guard |
| 12-04 10:56:41 | 0 finished, 0.000 h | 5 running, 1.148 h | $5.04 | $4.50 | **$5.04** | guard |
| 12-04 10:57:43 | 0 finished, 0.000 h | 5 running, 1.234 h | $5.42 | $4.93 | **$5.42** | guard |
| 12-04 10:58:44 | 1 finished, 0.238 h | 4 running, 1.071 h | $5.76 | $5.32 | **$5.76** | guard |
| 12-04 10:59:46 | 2 finished, 0.493 h | 3 running, 0.875 h | $6.01 | $5.68 | **$6.01** | guard |
| 12-04 11:00:48 | 2 finished, 0.493 h | 3 running, 0.927 h | $6.24 | $5.95 | **$6.24** | guard |
| 12-04 11:01:49 | 2 finished, 0.493 h | 3 running, 0.978 h | $6.47 | $6.20 | **$6.47** | guard |
| 12-04 11:02:50 | 3 finished, 0.818 h | 2 running, 0.686 h | $6.61 | $6.43 | **$6.61** | guard |
| 12-04 11:03:52 | 3 finished, 0.818 h | 2 running, 0.720 h | $6.76 | $6.56 | **$6.76** | guard |
| 12-04 11:04:53 | 4 finished, 1.183 h | 1 running, 0.377 h | $6.86 | $6.75 | **$6.86** | guard |
| 12-04 11:05:54 | 5 finished, 1.572 h | 0 running, 0.000 h | $6.91 | $6.88 | **$6.91** | guard |
| 12-04 11:06:23 | 5 finished, 1.572 h | 0 running, 0.000 h | $6.91 | $6.94 | **$6.94** | FINAL: all rep/jc containers exited |
| 12-04 11:15:35 | 5 finished, 1.572 h | 0 running, 0.000 h | $6.91 | $6.94 | **$6.94** | closing reading before handback |
