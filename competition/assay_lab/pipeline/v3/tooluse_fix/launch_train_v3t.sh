#!/bin/bash
# V3T training launcher (PREPARED, NOT RUN by the builder; the coordinator launches it). One H100 container:
# APP=assay-lab-v3-tooluse-fix-train (inside the V3 lane spend guard's assay-lab-v3-* prefix), assay_lab/v3/train/lab_v3.py::job
# (unchanged) with tooluse_fix/extra_files_train_v3t.txt as EXTRA_FILES and tooluse_fix/spec_train_v3t.json as the spec
# (train_v3t_check.py pre -> `python scripts/training/sft.py <modal yaml>` in /workspace -> train_v3t_check.py post).
# Output /vol/runs/V3T_s20261202 (checkpoints 437 ... 2622) and /vol/runs/V3T_s20261202_meta/{halo_config.yaml,train_summary.json}.
# Label v3_tooluse_fix_train_v3t: lab_v3._record writes /vol/spend/gpu_v3_tooluse_fix_train_v3t_<t>.json, which spend_v3.py counts.
# Estimate (spec_train_v3t.meta.json): about 9,085 s training, about 9,355 s container, about $11.53 at $4.395/h.
# Log: tooluse_fix/logs/v3_tooluse_fix_train_v3t.log, ending with "EXIT <rc>".
# Usage (after the coordinator's OK; restart the spend guard first):
#   systemd-run --user --unit=v3-tooluse-fix-train bash /workspace/participant/halo-assay-investigator/assay_lab/v3/tooluse_fix/launch_train_v3t.sh
# Fetch the training record after the job (small; needed by the ship rule's check (d)):
#   modal volume get assay-lab-dec04 runs/V3T_s20261202_meta /workspace/participant/halo-assay-investigator/assay_lab/v3/tooluse_fix/eval/fetched/ --force
set -u
R=/workspace/participant/halo-assay-investigator
T=$R/assay_lab/v3/tooluse_fix
EXTRA=$(tr -d '\n' < $T/extra_files_train_v3t.txt)
for f in ${EXTRA//,/ }; do
  case "$f" in *final*|*/sealed/*) echo "refusing $f"; exit 3;; esac
  [ -f "$R/$f" ] || { echo "missing $f"; exit 4; }
done
SPEC=$T/spec_train_v3t.json
[ -f "$SPEC" ] || { echo "missing $SPEC"; exit 4; }
# the pinned files and the spec must still match what mkspec_train_v3t.py recorded
/usr/bin/python3 -I -B -c "
import hashlib, json, sys
m = json.load(open('$T/spec_train_v3t.meta.json'))
bad = [f for f, h in m['files_sha256'].items() if hashlib.sha256(open('$R/' + f, 'rb').read()).hexdigest() != h]
bad += ['spec'] if hashlib.sha256(open('$SPEC', 'rb').read()).hexdigest() != m['spec_sha256'] else []
sys.exit('changed since mkspec: ' + ', '.join(bad) if bad else 0)
" || exit 5
mkdir -p $T/logs
cd $R/assay_lab/v3/train
LOG=$T/logs/v3_tooluse_fix_train_v3t.log
APP=assay-lab-v3-tooluse-fix-train EXTRA_FILES="$EXTRA" PYTHONDONTWRITEBYTECODE=1 /workspace/participant/.local/bin/modal run --detach lab_v3.py::job --label v3_tooluse_fix_train_v3t --spec $SPEC > $LOG 2>&1
echo "EXIT $?" >> $LOG
