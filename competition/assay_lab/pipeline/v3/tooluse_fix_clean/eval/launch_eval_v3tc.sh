#!/bin/bash
# V3Tc (clean V3T) eval launcher (PREPARED, NOT RUN by the prep lane; the coordinator launches it after V3Tc training, once
# runs/V3Tc_s20261202_meta is on the volume). Modelled on tooluse_fix/eval/launch_eval_v3t_s2.sh. One H100 container:
# APP=assay-lab-v3-tooluse-clean-eval (inside the V3 lane spend guard's assay-lab-v3-* prefix), assay_lab/v3/train/lab_v3.py::job
# (unchanged) with tooluse_fix_clean/eval/extra_files_eval_v3tc.txt as EXTRA_FILES and tooluse_fix_clean/eval/spec_eval_v3tc.json as the
# spec (V3T seed 1's 7 steps with label V3Tc_s20261202, adapter /vol/runs/V3Tc_s20261202/checkpoint-2586, tool use on base and V3Tc only).
# Outputs under /vol/out/v3/tooluse_fix_clean/eval/.
# Label v3_tooluse_clean_eval: lab_v3._record writes /vol/spend/gpu_v3_tooluse_clean_eval_<t>.json, which spend_v3.py counts.
# Estimate (spec_eval_v3tc.meta.json, from V3T seed 1's measured steps less the V3 arm): about 1,266 s, about $1.66; worst case $9.72.
# Before launching it verifies: every file in tooluse_fix/PREREG_V3T.sha256, AMENDMENT_V3T_A1.sha256, AMENDMENT_V3T_A2.sha256, the
# A3 hash file if the coordinator has written it (tooluse_fix_clean/AMENDMENT_V3T_A3.sha256), and the pins mkspec_eval_v3tc.py recorded.
# Log: tooluse_fix_clean/logs/v3_tooluse_clean_eval.log, ending with "EXIT <rc>". After the job: spec_eval_v3tc.meta.json "after_the_run".
# Usage: systemd-run --user --unit=v3-tooluse-clean-eval bash /workspace/participant/halo-assay-investigator/assay_lab/v3/tooluse_fix_clean/eval/launch_eval_v3tc.sh
set -u
R=/workspace/participant/halo-assay-investigator
T=$R/assay_lab/v3/tooluse_fix
C=$R/assay_lab/v3/tooluse_fix_clean
EXTRA=$(tr -d '\n' < $C/eval/extra_files_eval_v3tc.txt)
for f in ${EXTRA//,/ }; do
  case "$f" in *final*|*/sealed/*) echo "refusing $f"; exit 3;; esac
  [ -f "$R/$f" ] || { echo "missing $f"; exit 4; }
done
SPEC=$C/eval/spec_eval_v3tc.json
[ -f "$SPEC" ] || { echo "missing $SPEC"; exit 4; }
# the hashed V3T files, the amendments, and what mkspec_eval_v3tc.py recorded must all still match
/usr/bin/python3 -I -B -c "
import hashlib, json, os, sys
h = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
T, C, R = '$T', '$C', '$R'
bad = []
lists = [T + '/' + x for x in ('PREREG_V3T.sha256', 'AMENDMENT_V3T_A1.sha256', 'AMENDMENT_V3T_A2.sha256')]
lists += [C + '/AMENDMENT_V3T_A3.sha256'] if os.path.isfile(C + '/AMENDMENT_V3T_A3.sha256') else []
for lst in lists:
    d = os.path.dirname(lst)
    for x in open(lst).read().splitlines():
        p = x.split(None, 1)
        if len(p) == 2 and len(p[0]) == 64 and not x.startswith('#'):
            bad += [lst + ':' + p[1]] if h(d + '/' + p[1].strip()) != p[0] else []
m = json.load(open(C + '/eval/spec_eval_v3tc.meta.json'))
bad += [f for f, v in list(m['files_sha256'].items()) + list(m['pinned_inputs_sha256'].items()) if h(R + '/' + f) != v]
bad += ['spec'] if h('$SPEC') != m['spec_sha256'] else []
bad += ['extra_files'] if h(C + '/eval/extra_files_eval_v3tc.txt') != m['extra_files_sha256'] else []
sys.exit('changed since mkspec / hashing: ' + ', '.join(bad) if bad else 0)
" || exit 5
mkdir -p $C/logs
cd $R/assay_lab/v3/train
LOG=$C/logs/v3_tooluse_clean_eval.log
APP=assay-lab-v3-tooluse-clean-eval EXTRA_FILES="$EXTRA" PYTHONDONTWRITEBYTECODE=1 /workspace/participant/.local/bin/modal run --detach lab_v3.py::job --label v3_tooluse_clean_eval --spec $SPEC > $LOG 2>&1
echo "EXIT $?" >> $LOG
