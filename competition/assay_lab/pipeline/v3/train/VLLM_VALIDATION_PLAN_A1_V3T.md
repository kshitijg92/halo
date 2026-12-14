# VLLM_VALIDATION_PLAN amendment A1: the model becomes V3T (draft for the coordinator to hash)

Drafted by lane submit-v3t on Sun Dec 6 2026 (`date`), before any vLLM-server launch for V3 or V3T. Nothing here has run on a GPU.
The frozen plan `VLLM_VALIDATION_PLAN.md` (sha256 `704ff96c…dbeee`, frozen Sat Dec 5 12:22:43 PST 2026) is not edited. Its 9 pins
in `VLLM_VALIDATION_PLAN.sha256` verified OK when this draft was written.

## A1.1 The change: the model only

The shipped model is now **V3T seed 20261202, `/vol/runs/V3T_s20261202/checkpoint-2622`** (adapter sha256 `7582b656…08fe5947`;
`AMENDMENT_V3T_A1.md` §A1.2). Everywhere the plan says V3 (`/vol/runs/V3_s20261202/checkpoint-2250`), read V3T at this path. The
V3 validation never ran, so no V3 vLLM-server result exists.

Unchanged: the vLLM image (`halo:vllm-0.32.0-1.3.0`), the server line apart from the `--lora-modules` path, `--max-lora-rank 16`
(V3T is r 16, alpha 32, like V3), concurrency 64 by default and 1 in the conditional step, the step order and limits, the
acceptance band items 1–5 and their thresholds, the two-spec split and the conditional concurrency-1 rule from the coordinator
freeze, the role of a pass, and the "Not covered" list.

## A1.2 Files (V3T copies; only the adapter and labels are substituted)

| V3 file (frozen) | V3T file | Substitutions |
|---|---|---|
| `spec_v3_vllm_server_dev_main.json` | `spec_v3t_vllm_server_dev_main.json` | adapter path (server `--lora-modules` and each V3 step's `--model`); labels `V3_s20261202` → `V3T_s20261202`, `smoke_V3_limit2` → `smoke_V3T_limit2`; out root `/vol/out/v3/vllm_server/` → `/vol/out/v3/vllm_server_v3t/` |
| `spec_v3_vllm_server_dev_conc1.json` | `spec_v3t_vllm_server_dev_conc1.json` | the same |
| `assay_lab/modal/launch_v3_vllm_server_mode.sh` | `assay_lab/modal/launch_v3t_vllm_server_mode.sh` | APP `assay-lab-v3-vllm-server-v3t` (inside the V3 guard's `assay-lab-v3-*` prefix); label and log `v3t_vllm_server_dev_<mode>`; the V3T spec; two refusal checks before launch (the 9 frozen pins verify; this amendment's hash file exists and verifies) |

The out root changes because two of the frozen outputs carry no model label (`…/server`, where `server.log` is opened in append
mode, and `…/base`). A V3T run would otherwise share them with any later V3 run.

`lab_vllm_server.py`, `run_eval.py`, `engine_vllm_server.py`, `resolve.py` and `compare_dryrun.py` are used as frozen, byte for
byte.

## A1.3 The HF reference (a consequence of the model change, not a new criterion)

Band items 1–4 compare the server engine with "the HF dry run". For V3 that was the HF eval-command run
`assay_lab/v3/results/evalcmd/V3_s20261202` (`primary` 0.9759). **V3T has no HF eval-command run yet.** Its dev counts so far
(growth challenge 52/56, CP pairs 159/160, about 0.961) come from the older lab runners and are not used as the reference.

- **V3T reference.** Step 1 of the V3T layout dry run (`spec_v3t_evalcmd_layout2.json`: `run_eval.py`, HF engine, dev, the
  staged adapter, the Hub base at the pinned revision), output `/vol/out/v3/evalcmd_layout2/V3T_s20261202`. Item 2's centre is
  that run's `primary`, with the band still ±0.02.
- **Base reference.** Unchanged: `submission/modal/out/hf1/base` (`primary` 0.0250).
- **Order.** Run the layout dry run before the vLLM job, or at least before the comparison. If the layout run's default part
  disagrees with the lab-runner counts, report the disagreement; it does not move the band.
- **Known difference.** The V3 reference used `--base-model /vol/qwen3-8b`, and the V3T reference uses the Hub base at the
  pinned revision. The layout meta expects identical generations. The vLLM server still serves `/vol/qwen3-8b`, as in the plan.

## A1.4 Compare step (the plan's command with V3T paths)

```bash
cd /workspace/participant/halo-assay-investigator
modal volume get assay-lab-dec04 out/v3/vllm_server_v3t assay_lab/v3/results/ --force
modal volume get assay-lab-dec04 out/v3/evalcmd_layout2/V3T_s20261202 assay_lab/v3/results/evalcmd_layout2/ --force
O=assay_lab/v3/results/vllm_server_v3t; H=assay_lab/v3/results/evalcmd_layout2/V3T_s20261202
python3 -I -B submission/local/compare_dryrun.py \
  $O/V3T_s20261202_a  V3T_server_a  $H \
  $O/base             base_server   submission/modal/out/hf1/base \
  $O/V3T_s20261202_b  V3T_b_vs_a    $O/V3T_s20261202_a \
  --json submission/local/results/compare_vllm_server_v3t.json
# only if band item 5 fails and conc1 ran:
#   $O/V3T_s20261202_c1 V3T_c1 $H   $O/V3T_s20261202_c1 V3T_c1_vs_a $O/V3T_s20261202_a
```

## A1.5 Cost

The pricing is $4.395 per H100 hour plus 90 s per container. No vLLM-server run has ever been measured, so these figures are
bounds, not measurements.

- **Main job.** About $1.1 using the plan's own timings (2.5 min start-up, smoke 1 min, two V3T runs of 3 min, base 4.5 min).
  About $3.0 if every run took as long as the HF engine's measured dev times (V3 686 s, `v3_evalcmd_dev.log`; base 13.0 min).
  The function's 4,200 s timeout caps it at $5.24.
- **Conditional conc1 job.** About $2.2 (start-up, smoke, 25 min), capped at $5.24.

Both run under the V3 spend guard.
