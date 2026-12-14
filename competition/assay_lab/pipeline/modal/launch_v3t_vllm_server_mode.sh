#!/bin/bash
# V3T variant of launch_v3_vllm_server_mode.sh (lane submit-v3t, Dec 6 2026). PREPARED, NOT LAUNCHED: it starts a paid Modal H100
# job, so only the coordinator runs it. Plan: v3/train/VLLM_VALIDATION_PLAN.md as amended by VLLM_VALIDATION_PLAN_A1_V3T.md
# (model V3T seed 20261202, /vol/runs/V3T_s20261202/checkpoint-2622; band and criteria unchanged).
# Changes from the V3 launcher: APP assay-lab-v3-vllm-server-v3t (inside the V3 guard's assay-lab-v3-* prefix), label and log
# v3t_vllm_server_dev_<mode>, spec spec_v3t_vllm_server_dev_<mode>.json, and two pre-launch checks (the frozen plan's pins, and the
# A1 amendment's hash file, which the coordinator writes). Usage: launch_v3t_vllm_server_mode.sh main|conc1.
# 'conc1' runs only if V3T runs a and b disagree (band item 5).
set -u
MODE=${1:?main|conc1}
case "$MODE" in main|conc1) ;; *) echo 'mode must be main or conc1'; exit 2;; esac
R=/workspace/participant/halo-assay-investigator
# Pre-launch pins: the 9 files frozen with the plan (launcher, server, run_eval.py, engine, resolve, compare) must be unchanged.
( cd $R && grep -E '^[0-9a-f]{64}  ' assay_lab/v3/train/VLLM_VALIDATION_PLAN.sha256 | sha256sum -c --quiet ) || { echo 'refusing: VLLM_VALIDATION_PLAN.sha256 pins do not verify'; exit 6; }
# The amendment must be hashed by the coordinator before launch.
A1H=$R/assay_lab/v3/train/VLLM_VALIDATION_PLAN_A1_V3T.sha256
[ -s "$A1H" ] || { echo "refusing: $A1H missing (the coordinator hashes the A1 amendment first)"; exit 7; }
( cd $R && grep -E '^[0-9a-f]{64}  ' "$A1H" | sha256sum -c --quiet ) || { echo "refusing: $A1H does not verify"; exit 7; }
SPEC=$R/assay_lab/v3/train/spec_v3t_vllm_server_dev_$MODE.json
[ -s "$SPEC" ] || { echo "refusing: $SPEC missing"; exit 4; }
EXTRA=""
for f in $(cd $R && find submission/halo/competition/assay_lab submission/eval_data_dev -type f -not -path '*/__pycache__/*' -not -name '*.pyc' -not -path '*/rigor_kit/*' | sort); do
  case "$f" in *final*|*/sealed/*) echo "refusing $f"; exit 3;; esac
  EXTRA="$EXTRA,$f"
done
EXTRA="${EXTRA#,}"
cd $R/assay_lab/modal
LOG=$R/assay_lab/modal/logs/v3t_vllm_server_dev_$MODE.log
mkdir -p $R/assay_lab/modal/logs
[ -e "$LOG" ] && { echo "refusing: $LOG exists"; exit 5; }
APP=assay-lab-v3-vllm-server-v3t EXTRA_FILES="$EXTRA" PYTHONDONTWRITEBYTECODE=1 /workspace/participant/.local/bin/modal run --detach lab_vllm_server.py::job --label v3t_vllm_server_dev_$MODE --spec $SPEC > $LOG 2>&1
echo "EXIT $?" >> $LOG
