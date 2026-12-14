#!/bin/bash
# GH-I eval launcher: launch_v3.sh with the GH-I extra-files list. Refuses any path containing 'final' or '/sealed/'.
# Usage: launch_indep.sh   (run under systemd-run --user). Log: assay_lab/v3/train/logs/v3_indep_eval.log, ending "EXIT <rc>".
set -u
R=/workspace/participant/halo-assay-investigator
EXTRA=$(tr -d '\n' < $R/assay_lab/v3/indep/extra_files_indep.txt)
for f in ${EXTRA//,/ }; do
  case "$f" in *final*|*/sealed/*) echo "refusing $f"; exit 3;; esac
  [ -f "$R/$f" ] || { echo "missing $f"; exit 4; }
done
cd $R/assay_lab/v3/train
LOG=$R/assay_lab/v3/train/logs/v3_indep_eval.log
APP=assay-lab-v3-indep EXTRA_FILES="$EXTRA" PYTHONDONTWRITEBYTECODE=1 /workspace/participant/.local/bin/modal run --detach lab_v3.py::job --label GHI_eval --spec $R/assay_lab/v3/indep/spec_indep_eval.json > $LOG 2>&1
echo "EXIT $?" >> $LOG
