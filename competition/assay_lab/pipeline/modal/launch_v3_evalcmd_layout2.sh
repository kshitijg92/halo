#!/bin/bash
# PREPARED, NOT LAUNCHED (Dec 5). Launch only with the participant's explicit go-ahead: it starts a paid Modal H100 job.
# Second eval-command dry run for V3 seed 1 from the submission layout (APP assay-lab-v3-evalcmd-l2): v3/train/lab_v3.py::job
# with spec_v3_evalcmd_layout2.json. Step 0 stages the adapter as it will be uploaded (submission/local/stage_v3_adapter.py);
# step 1 runs the manifest's eval_command on dev with the Hub base model; step 2 adds --v3-sealed on the OPEN V3 sets
# (submission/v3_open_mirror). Expected numbers: spec_v3_evalcmd_layout2.meta.json.
# EXTRA_FILES: the eval-command tree (minus rigor_kit), the dev eval data, the open mirror, the staging helper and model card,
# plus extra_files_v3.txt. Nothing named final or under a sealed/ directory is sent.
set -u
R=/workspace/participant/halo-assay-investigator
EXTRA=""
for f in $(cd $R && find submission/halo/competition/assay_lab submission/eval_data_dev submission/v3_open_mirror -type f -not -path '*/__pycache__/*' -not -name '*.pyc' -not -path '*/rigor_kit/*' | sort) submission/local/stage_v3_adapter.py submission/local/model_card_v3.md; do
  case "$f" in *final*|*/sealed/*) echo "refusing $f"; exit 3;; esac
  EXTRA="$EXTRA,$f"
done
EXTRA="${EXTRA#,},$(tr -d '\n' < $R/assay_lab/v3/train/extra_files_v3.txt)"
cd $R/assay_lab/v3/train
LOG=$R/assay_lab/v3/train/logs/v3_evalcmd_layout2.log
[ -e "$LOG" ] && { echo "refusing: $LOG exists (already launched?)"; exit 2; }
APP=assay-lab-v3-evalcmd-l2 EXTRA_FILES="$EXTRA" PYTHONDONTWRITEBYTECODE=1 /workspace/participant/.local/bin/modal run --detach lab_v3.py::job --label v3_evalcmd_layout2 --spec $R/assay_lab/v3/train/spec_v3_evalcmd_layout2.json > $LOG 2>&1
echo "EXIT $?" >> $LOG
