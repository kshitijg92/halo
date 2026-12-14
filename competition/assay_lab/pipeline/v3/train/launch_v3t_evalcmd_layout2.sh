#!/bin/bash
# V3T variant of assay_lab/modal/launch_v3_evalcmd_layout2.sh (lane submit-v3t, Dec 6 2026). PREPARED, NOT LAUNCHED: it starts a
# paid Modal H100 job, so only the coordinator runs it. Placed in v3/train because the lane may write only v3t-named files here.
# Eval-command dry run for V3T seed 20261202 from the submission layout (APP assay-lab-v3-evalcmd-l2-v3t): v3/train/lab_v3.py::job
# with spec_v3t_evalcmd_layout2.json. Step 0 stages the adapter as it will be uploaded (submission/local/stage_v3t_adapter.py, sha
# 7582b656...); step 1 runs the manifest's eval_command on dev with the Hub base model (V3T's first run through run_eval.py, and the
# HF reference for the vLLM A1 check); step 2 adds --v3-sealed on the OPEN V3 sets. Expected numbers: spec_v3t_evalcmd_layout2.meta.json.
# Changes from the V3 launcher: the V3T stage helper and card in EXTRA_FILES, spec/label/log/APP names, and a pre-launch pin check.
set -u
R=/workspace/participant/halo-assay-investigator
( cd $R && grep -E '^[0-9a-f]{64}  ' assay_lab/v3/train/VLLM_VALIDATION_PLAN.sha256 | sha256sum -c --quiet ) || { echo 'refusing: VLLM_VALIDATION_PLAN.sha256 pins (run_eval.py, resolve.py, ...) do not verify'; exit 6; }
grep -q '7582b65607ad9c2cbcfe155e4ca4e9ffba7066576301ee68df55ee3c08fe5947' $R/submission/local/stage_v3t_adapter.py || { echo 'refusing: stage_v3t_adapter.py does not pin the V3T adapter sha'; exit 6; }
EXTRA=""
for f in $(cd $R && find submission/halo/competition/assay_lab submission/eval_data_dev submission/v3_open_mirror -type f -not -path '*/__pycache__/*' -not -name '*.pyc' -not -path '*/rigor_kit/*' | sort) submission/local/stage_v3t_adapter.py submission/local/model_card_v3t.md; do
  case "$f" in *final*|*/sealed/*) echo "refusing $f"; exit 3;; esac
  EXTRA="$EXTRA,$f"
done
EXTRA="${EXTRA#,},$(tr -d '\n' < $R/assay_lab/v3/train/extra_files_v3.txt)"
cd $R/assay_lab/v3/train
LOG=$R/assay_lab/v3/train/logs/v3t_evalcmd_layout2.log
[ -e "$LOG" ] && { echo "refusing: $LOG exists (already launched?)"; exit 2; }
APP=assay-lab-v3-evalcmd-l2-v3t EXTRA_FILES="$EXTRA" PYTHONDONTWRITEBYTECODE=1 /workspace/participant/.local/bin/modal run --detach lab_v3.py::job --label v3t_evalcmd_layout2 --spec $R/assay_lab/v3/train/spec_v3t_evalcmd_layout2.json > $LOG 2>&1
echo "EXIT $?" >> $LOG
