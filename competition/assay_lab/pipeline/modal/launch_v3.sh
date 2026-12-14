#!/bin/bash
# Launch one V3 container: APP=assay-lab-v3-<name>, v3/train/lab_v3.py::job with the files in v3/train/extra_files_v3.txt as EXTRA_FILES.
# Refuses any extra file whose path contains 'final' or '/sealed/'. Output: assay_lab/v3/train/logs/<label>.log, ending with "EXIT <rc>".
# Usage: launch_v3.sh <app-suffix> <label> <spec.json>   (run under systemd-run --user)
set -u
NAME=$1; LABEL=$2; SPEC=$3
R=/workspace/participant/halo-assay-investigator
EXTRA=$(tr -d '\n' < $R/assay_lab/v3/train/extra_files_v3.txt)
for f in ${EXTRA//,/ }; do
  case "$f" in *final*|*/sealed/*) echo "refusing $f"; exit 3;; esac
  [ -f "$R/$f" ] || { echo "missing $f"; exit 4; }
done
cd $R/assay_lab/v3/train
LOG=$R/assay_lab/v3/train/logs/$LABEL.log
APP=assay-lab-v3-$NAME EXTRA_FILES="$EXTRA" PYTHONDONTWRITEBYTECODE=1 /workspace/participant/.local/bin/modal run --detach lab_v3.py::job --label $LABEL --spec $SPEC > $LOG 2>&1
echo "EXIT $?" >> $LOG
