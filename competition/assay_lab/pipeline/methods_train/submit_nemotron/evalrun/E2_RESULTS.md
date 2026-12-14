# E2 results: out_of_scope F1, extract arm, key P (generated 2026-12-09 01:59:39 PST)

Sources: `/workspace/participant/halo-assay-investigator/assay_lab/methods_train/submit_nemotron/evalrun/out/base/job_summary.json`, `/workspace/participant/halo-assay-investigator/assay_lab/methods_train/submit_nemotron/evalrun/out/base_rerun1/job_summary.json`, `/workspace/participant/halo-assay-investigator/assay_lab/methods_train/submit_nemotron/evalrun/out/ours/job_summary.json`, `/workspace/participant/halo-assay-investigator/assay_lab/methods_train/submit_nemotron/evalrun/out/ours_rerun1/job_summary.json`

## Mean F1 over seeds 1, 2, 3

| model | seed 1 | seed 2 | seed 3 | mean | sd | n |
|---|---|---|---|---|---|---|
| base (Lightning bf16) | 0.6944 | 0.7429 | 0.7246 | 0.7206 | 0.0245 | 3 |
| ours (r3 checkpoint-66) | 0.8065 | 0.8254 | 0.8125 | 0.8148 | 0.0097 | 3 |
| ours − base | | | | 0.0942 | | |

## E1: ours at seed 20261214 (outside the mean)

| F1 | CI95 | tp | fp | fn | invalid | n |
|---|---|---|---|---|---|---|
| — | | | | | | |

## One-time test (primary result, unchanged)

| arm | F1 | CI95 | tp | fp | fn | invalid | n |
|---|---|---|---|---|---|---|---|
| r3_extract | 0.8000 | [0.6154, 0.9091] | 26 | 11 | 2 | 1 | 163 |
| base_on_extract | 0.6866 | [0.4737, 0.8219] | 23 | 16 | 5 | 4 | 163 |
| r3 − base_on | 0.1134 | | | | | | |

## Every run

| label | role | seed | status | exit | F1 | CI95 | tp | fp | fn | invalid | n | NC rebuilt | mean tokens | retries | wall s | used |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | base | 1 | ok | 0 | 0.6944 | [0.4762, 0.8350] | 25 | 19 | 3 | 3 | 163 | 23/23 | 9917.5 | 19 | 1550.3 | mean |
| base | base | 2 | ok | 0 | 0.7429 | [0.5333, 0.8750] | 26 | 16 | 2 | 1 | 163 | 23/23 | 10005.5 | 13 | 947.5 | mean |
| base | base | 3 | ok | 0 | 0.7059 | [0.4783, 0.8533] | 24 | 16 | 4 | 4 | 160 | 20/23 | 10200.3 | 16 | 994.4 | no: incomplete (partial or n < 163) |
| base_rerun1 | base | 3 | ok | 0 | 0.7246 | [0.5106, 0.8615] | 25 | 16 | 3 | 4 | 163 | 23/23 | 9561.6 | 22 | 2186.1 | mean |
| ours | ours | 20261214 | ok | 0 | 0.8308 | [0.6545, 0.9367] | 27 | 10 | 1 | 0 | 162 | 22/23 | 2307.0 | 2 | 1380.3 | no: incomplete (partial or n < 163) |
| ours | ours | 1 | ok | 0 | 0.8065 | [0.6207, 0.9195] | 25 | 9 | 3 | 2 | 163 | 23/23 | 2527.4 | 7 | 856.6 | mean |
| ours | ours | 2 | ok | 0 | 0.7500 | [0.5294, 0.8837] | 24 | 13 | 3 | 1 | 161 | 21/23 | 2322.8 | 2 | 962.6 | no: incomplete (partial or n < 163) |
| ours | ours | 3 | ok | 0 | 0.8125 | [0.6316, 0.9189] | 26 | 10 | 2 | 1 | 163 | 23/23 | 2349.7 | 4 | 960.5 | mean |
| ours_rerun1 | ours | 2 | ok | 0 | 0.8254 | [0.6364, 0.9429] | 26 | 9 | 2 | 1 | 163 | 23/23 | 2392.2 | 1 | 1064.5 | mean |

## Jobs

| label | role | status | vLLM | parity match | wall s |
|---|---|---|---|---|---|
| base | base | ok | 0.32.0 | True | 3812.3 |
| base_rerun1 | base | ok | 0.32.0 | True | 2493.6 |
| ours | ours | ok | 0.32.0 | True | 4421.3 |
| ours_rerun1 | ours | ok | 0.32.0 | True | 1312.0 |
