#!/bin/bash
# V3Tc (clean V3T) training launcher (PREPARED, NOT RUN by the prep lane; the coordinator launches it). Modelled on
# tooluse_fix/launch_train_v3t.sh. One H100 container: APP=assay-lab-v3-tooluse-clean-train (inside the V3 lane spend guard's
# assay-lab-v3-* prefix), assay_lab/v3/train/lab_v3.py::job (unchanged) with tooluse_fix_clean/extra_files_train_v3tc.txt as EXTRA_FILES
# (lab_v3.py adds every listed file to the image at its own absolute path, so the new data file v3tc_sft.jsonl travels in the image,
# exactly as V3T's v3t_sft.jsonl did) and tooluse_fix_clean/spec_train_v3tc.json as the spec
# (tooluse_fix/train_v3t_check.py pre -> `python scripts/training/sft.py <v3tc modal yaml>` in /workspace -> train_v3t_check.py post).
# Data v3tc_sft.jsonl sha 05a164d8..., 13,791 rows; 2,586 steps = 3.0 passes; checkpoints every 431; seed 20261202 (as shipped V3T).
# Output /vol/runs/V3Tc_s20261202 (checkpoints 431 ... 2586) and /vol/runs/V3Tc_s20261202_meta/{halo_config.yaml,train_summary.json}.
# Label v3_tooluse_clean_train: lab_v3._record writes /vol/spend/gpu_v3_tooluse_clean_train_<t>.json, which spend_v3.py counts.
# Estimate (spec_train_v3tc.meta.json, from V3T seed 1's measured sft.py step x padded tokens): about 8,881 s, about $10.95; worst case $14.76.
# Before launching it verifies: every file in tooluse_fix/PREREG_V3T.sha256, AMENDMENT_V3T_A1.sha256 and AMENDMENT_V3T_A2.sha256, and the
# pins mkspec_train_v3tc.py recorded (data, check script, yaml, schedule, spec, extra-files list, V3T inputs).
# Log: tooluse_fix_clean/logs/v3_tooluse_clean_train.log, ending with "EXIT <rc>".
# Usage (after the coordinator's OK; restart the spend guard first):
#   systemd-run --user --unit=v3-tooluse-clean-train bash /workspace/participant/halo-assay-investigator/assay_lab/v3/tooluse_fix_clean/launch_train_v3tc.sh
# Fetch the training record after the job (the eval reads it on the volume; this local copy is for the ship-rule wrapper):
#   modal volume get assay-lab-dec04 runs/V3Tc_s20261202_meta /workspace/participant/halo-assay-investigator/assay_lab/v3/tooluse_fix_clean/eval/fetched/V3Tc_meta/ --force
set -u
R=/workspace/participant/halo-assay-investigator
T=$R/assay_lab/v3/tooluse_fix
C=$R/assay_lab/v3/tooluse_fix_clean
EXTRA=$(tr -d '\n' < $C/extra_files_train_v3tc.txt)
for f in ${EXTRA//,/ }; do
  case "$f" in *final*|*/sealed/*) echo "refusing $f"; exit 3;; esac
  [ -f "$R/$f" ] || { echo "missing $f"; exit 4; }
done
SPEC=$C/spec_train_v3tc.json
[ -f "$SPEC" ] || { echo "missing $SPEC"; exit 4; }
# the hashed V3T files and amendments, and what mkspec_train_v3tc.py recorded, must all still match
/usr/bin/python3 -I -B -c "
import hashlib, json, sys
h = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
T, C, R = '$T', '$C', '$R'
bad = []
for lst in ('PREREG_V3T.sha256', 'AMENDMENT_V3T_A1.sha256', 'AMENDMENT_V3T_A2.sha256'):
    for x in open(T + '/' + lst).read().splitlines():
        p = x.split(None, 1)
        if len(p) == 2 and len(p[0]) == 64 and not x.startswith('#'):
            bad += [lst + ':' + p[1]] if h(T + '/' + p[1].strip()) != p[0] else []
m = json.load(open(C + '/spec_train_v3tc.meta.json'))
bad += [f for f, v in list(m['files_sha256'].items()) + list(m['v3t_inputs_sha256'].items()) if h(R + '/' + f) != v]
bad += ['spec'] if h('$SPEC') != m['spec_sha256'] else []
bad += ['extra_files'] if h(C + '/extra_files_train_v3tc.txt') != m['extra_files_sha256'] else []
sys.exit('changed since mkspec / hashing: ' + ', '.join(bad) if bad else 0)
" || exit 5
mkdir -p $C/logs
cd $R/assay_lab/v3/train
LOG=$C/logs/v3_tooluse_clean_train.log
APP=assay-lab-v3-tooluse-clean-train EXTRA_FILES="$EXTRA" PYTHONDONTWRITEBYTECODE=1 /workspace/participant/.local/bin/modal run --detach lab_v3.py::job --label v3_tooluse_clean_train --spec $SPEC > $LOG 2>&1
echo "EXIT $?" >> $LOG
