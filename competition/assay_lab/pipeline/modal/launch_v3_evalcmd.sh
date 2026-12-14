#!/bin/bash
# Eval-command dev dry run for V3 seed 1 (APP assay-lab-v3-evalcmd): v3/train/lab_v3.py::job with the eval-command tree
# (submission/halo/competition/assay_lab minus rigor_kit, plus submission/eval_data_dev; dev only) as EXTRA_FILES, as launch_jmr.sh did.
set -u
R=/workspace/participant/halo-assay-investigator
EXTRA=""
for f in $(cd $R && find submission/halo/competition/assay_lab submission/eval_data_dev -type f -not -path '*/__pycache__/*' -not -name '*.pyc' -not -path '*/rigor_kit/*' | sort); do
  case "$f" in *final*|*/sealed/*) echo "refusing $f"; exit 3;; esac
  EXTRA="$EXTRA,$f"
done
EXTRA="${EXTRA#,},$(tr -d '\n' < $R/assay_lab/v3/train/extra_files_v3.txt)"
cd $R/assay_lab/v3/train
LOG=$R/assay_lab/v3/train/logs/v3_evalcmd_dev.log
APP=assay-lab-v3-evalcmd EXTRA_FILES="$EXTRA" PYTHONDONTWRITEBYTECODE=1 /workspace/participant/.local/bin/modal run --detach lab_v3.py::job --label v3_evalcmd_dev --spec $R/assay_lab/v3/train/spec_v3_evalcmd_dev.json > $LOG 2>&1
echo "EXIT $?" >> $LOG
