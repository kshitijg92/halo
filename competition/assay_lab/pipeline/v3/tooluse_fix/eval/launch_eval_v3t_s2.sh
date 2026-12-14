#!/bin/bash
# V3T seed 2 eval launcher (AMENDMENT_V3T_A1 §A1.3; PREPARED, NOT RUN by the builder; the coordinator launches it after seed-2 training,
# once runs/V3T_s20261203_meta is on the volume). One H100 container: APP=assay-lab-v3-tooluse-fix-eval-s2 (inside the V3 lane spend
# guard's assay-lab-v3-* prefix), assay_lab/v3/train/lab_v3.py::job (unchanged) with tooluse_fix/eval/extra_files_eval_v3t_s2.txt as
# EXTRA_FILES and tooluse_fix/eval/spec_eval_v3t_s2.json as the spec (seed 1's 7 steps with label V3T_s20261203, adapter
# /vol/runs/V3T_s20261203/checkpoint-2622, tool use on base and V3T_s20261203 only). Outputs under /vol/out/v3/tooluse_fix/eval_s2/.
# Label v3_tooluse_fix_eval_s2: lab_v3._record writes /vol/spend/gpu_v3_tooluse_fix_eval_s2_<t>.json, which spend_v3.py counts.
# Estimate (spec_eval_v3t_s2.meta.json, from seed 1's measured steps less the V3 arm): about 1,266 s, about $1.66; worst case $9.72.
# Log: tooluse_fix/logs/v3_tooluse_fix_eval_s2.log, ending with "EXIT <rc>". After the job: spec_eval_v3t_s2.meta.json "after_the_run".
# Usage: systemd-run --user --unit=v3-tooluse-fix-eval-s2 bash /workspace/participant/halo-assay-investigator/assay_lab/v3/tooluse_fix/eval/launch_eval_v3t_s2.sh
set -u
R=/workspace/participant/halo-assay-investigator
T=$R/assay_lab/v3/tooluse_fix
EXTRA=$(tr -d '\n' < $T/eval/extra_files_eval_v3t_s2.txt)
for f in ${EXTRA//,/ }; do
  case "$f" in *final*|*/sealed/*) echo "refusing $f"; exit 3;; esac
  [ -f "$R/$f" ] || { echo "missing $f"; exit 4; }
done
SPEC=$T/eval/spec_eval_v3t_s2.json
[ -f "$SPEC" ] || { echo "missing $SPEC"; exit 4; }
# the hashed V3T files, the amendment, and what mkspec_eval_v3t_s2.py recorded must all still match
/usr/bin/python3 -I -B -c "
import hashlib, json, sys
h = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
T, R = '$T', '$R'
bad = []
for lst in ('PREREG_V3T.sha256', 'AMENDMENT_V3T_A1.sha256'):
    for x in open(T + '/' + lst).read().splitlines():
        p = x.split(None, 1)
        if len(p) == 2 and len(p[0]) == 64 and not x.startswith('#'):
            bad += [lst + ':' + p[1]] if h(T + '/' + p[1].strip()) != p[0] else []
m = json.load(open(T + '/eval/spec_eval_v3t_s2.meta.json'))
bad += [f for f, v in list(m['files_sha256'].items()) + list(m['pinned_inputs_sha256'].items()) if h(R + '/' + f) != v]
bad += ['spec'] if h('$SPEC') != m['spec_sha256'] else []
bad += ['extra_files'] if h(T + '/eval/extra_files_eval_v3t_s2.txt') != m['extra_files_sha256'] else []
sys.exit('changed since mkspec / hashing: ' + ', '.join(bad) if bad else 0)
" || exit 5
mkdir -p $T/logs
cd $R/assay_lab/v3/train
LOG=$T/logs/v3_tooluse_fix_eval_s2.log
APP=assay-lab-v3-tooluse-fix-eval-s2 EXTRA_FILES="$EXTRA" PYTHONDONTWRITEBYTECODE=1 /workspace/participant/.local/bin/modal run --detach lab_v3.py::job --label v3_tooluse_fix_eval_s2 --spec $SPEC > $LOG 2>&1
echo "EXIT $?" >> $LOG
