#!/bin/bash
# Launch one JM-R seed container: APP=assay-lab-jmr-s<seed>, lab.py::job (unchanged) with the JM-R growth file and the eval-command
# tree (submission/halo/competition/assay_lab minus rigor_kit, plus submission/eval_data_dev; dev only) added as EXTRA_FILES.
# Output: assay_lab/jmr/logs/jmr_s<seed>.log, ending with "EXIT <rc>". Usage: launch_jmr.sh <seed>   (run under systemd-run --user)
set -u
S=$1
R=/workspace/participant/halo-assay-investigator
cd $R/assay_lab/modal
EXTRA="assay_lab/jmr/jmr_growth.jsonl"
for f in $(cd $R && find submission/halo/competition/assay_lab submission/eval_data_dev -type f -not -path '*/__pycache__/*' -not -name '*.pyc' -not -path '*/rigor_kit/*' | sort); do
  case "$f" in *final*) echo "refusing $f"; exit 3;; esac
  EXTRA="$EXTRA,$f"
done
LOG=$R/assay_lab/jmr/logs/jmr_s$S.log
APP=assay-lab-jmr-s$S EXTRA_FILES="$EXTRA" PYTHONDONTWRITEBYTECODE=1 /workspace/participant/.local/bin/modal run --detach lab.py::job --label jmr_s$S --spec $R/assay_lab/jmr/specs/jmr_s$S.json > $LOG 2>&1
echo "EXIT $?" >> $LOG
