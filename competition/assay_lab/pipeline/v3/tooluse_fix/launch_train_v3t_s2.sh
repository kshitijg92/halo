#!/bin/bash
# V3T seed 2 training launcher (AMENDMENT_V3T_A1 §A1.3; PREPARED, NOT RUN by the builder; the coordinator launches it). One H100
# container: APP=assay-lab-v3-tooluse-fix-train-s2 (inside the V3 lane spend guard's assay-lab-v3-* prefix), assay_lab/v3/train/lab_v3.py::job
# (unchanged) with tooluse_fix/extra_files_train_v3t_s2.txt as EXTRA_FILES and tooluse_fix/spec_train_v3t_s2.json as the spec
# (train_v3t_check.py pre -> the literal `python scripts/training/sft.py <s2 yaml>` in /workspace -> train_v3t_check.py post).
# Output /vol/runs/V3T_s20261203 (checkpoints 437 ... 2622) and /vol/runs/V3T_s20261203_meta/{halo_config.yaml,train_summary.json}.
# Label v3_tooluse_fix_train_v3t_s2: lab_v3._record writes /vol/spend/gpu_v3_tooluse_fix_train_v3t_s2_<t>.json, which spend_v3.py counts.
# Estimate (spec_train_v3t_s2.meta.json, from V3T seed 1's measured steps): about 8,987 s, about $11.08; worst case $15.13.
# Before launching it verifies: every file in PREREG_V3T.sha256 and AMENDMENT_V3T_A1.sha256, and the pins mkspec_train_v3t_s2.py recorded.
# Log: tooluse_fix/logs/v3_tooluse_fix_train_v3t_s2.log, ending with "EXIT <rc>".
# Usage: systemd-run --user --unit=v3-tooluse-fix-train-s2 bash /workspace/participant/halo-assay-investigator/assay_lab/v3/tooluse_fix/launch_train_v3t_s2.sh
# Fetch the training record after the job:
#   modal volume get assay-lab-dec04 runs/V3T_s20261203_meta /workspace/participant/halo-assay-investigator/assay_lab/v3/tooluse_fix/eval_s2/fetched/V3T_meta/ --force
set -u
R=/workspace/participant/halo-assay-investigator
T=$R/assay_lab/v3/tooluse_fix
EXTRA=$(tr -d '\n' < $T/extra_files_train_v3t_s2.txt)
for f in ${EXTRA//,/ }; do
  case "$f" in *final*|*/sealed/*) echo "refusing $f"; exit 3;; esac
  [ -f "$R/$f" ] || { echo "missing $f"; exit 4; }
done
SPEC=$T/spec_train_v3t_s2.json
[ -f "$SPEC" ] || { echo "missing $SPEC"; exit 4; }
/usr/bin/python3 -I -B -c "
import hashlib, json, sys
h = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
T = '$T'
bad = []
for lst in ('PREREG_V3T.sha256', 'AMENDMENT_V3T_A1.sha256'):
    for x in open(T + '/' + lst).read().splitlines():
        p = x.split(None, 1)
        if len(p) == 2 and len(p[0]) == 64 and not x.startswith('#'):
            bad += [lst + ':' + p[1]] if h(T + '/' + p[1].strip()) != p[0] else []
m = json.load(open(T + '/spec_train_v3t_s2.meta.json'))
bad += [f for f, v in m['files_sha256'].items() if h('$R/' + f) != v]
bad += ['spec'] if h('$SPEC') != m['spec_sha256'] else []
bad += ['extra_files'] if h(T + '/extra_files_train_v3t_s2.txt') != m['extra_files_sha256'] else []
sys.exit('changed since mkspec / hashing: ' + ', '.join(bad) if bad else 0)
" || exit 5
mkdir -p $T/logs
cd $R/assay_lab/v3/train
LOG=$T/logs/v3_tooluse_fix_train_v3t_s2.log
APP=assay-lab-v3-tooluse-fix-train-s2 EXTRA_FILES="$EXTRA" PYTHONDONTWRITEBYTECODE=1 /workspace/participant/.local/bin/modal run --detach lab_v3.py::job --label v3_tooluse_fix_train_v3t_s2 --spec $SPEC > $LOG 2>&1
echo "EXIT $?" >> $LOG
