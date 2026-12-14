#!/bin/bash
# V3T eval launcher (PREPARED, NOT RUN by the builder; the coordinator launches it after training and after fetching
# runs/V3T_s20261202_meta). One H100 container: APP=assay-lab-v3-tooluse-fix-eval (inside the V3 lane spend guard's assay-lab-v3-*
# prefix), assay_lab/v3/train/lab_v3.py::job (unchanged) with tooluse_fix/eval/extra_files_eval_v3t.txt as EXTRA_FILES and
# tooluse_fix/eval/spec_eval_v3t.json as the spec (7 steps; see spec_eval_v3t.meta.json). Outputs under /vol/out/v3/tooluse_fix/eval/.
# Label v3_tooluse_fix_eval: lab_v3._record writes /vol/spend/gpu_v3_tooluse_fix_eval_<t>.json, which spend_v3.py counts.
# Estimate: about 1,610 s of steps, about $2.08; worst case (every step at its limit) 7,870 s, $9.72.
# Log: tooluse_fix/logs/v3_tooluse_fix_eval.log, ending with "EXIT <rc>". After the job: spec_eval_v3t.meta.json "after_the_run".
# Usage: systemd-run --user --unit=v3-tooluse-fix-eval bash /workspace/participant/halo-assay-investigator/assay_lab/v3/tooluse_fix/eval/launch_eval_v3t.sh
set -u
R=/workspace/participant/halo-assay-investigator
T=$R/assay_lab/v3/tooluse_fix
EXTRA=$(tr -d '\n' < $T/eval/extra_files_eval_v3t.txt)
for f in ${EXTRA//,/ }; do
  case "$f" in *final*|*/sealed/*) echo "refusing $f"; exit 3;; esac
  [ -f "$R/$f" ] || { echo "missing $f"; exit 4; }
done
SPEC=$T/eval/spec_eval_v3t.json
[ -f "$SPEC" ] || { echo "missing $SPEC"; exit 4; }
# the spec, the extra-files list and the pinned files must still match what mkspec_eval_v3t.py recorded
/usr/bin/python3 -I -B -c "
import hashlib, json, sys
h = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
m = json.load(open('$T/eval/spec_eval_v3t.meta.json'))
bad = [f for f, v in list(m['files_sha256'].items()) + list(m['pinned_inputs_sha256'].items()) if h('$R/' + f) != v]
bad += ['spec'] if h('$SPEC') != m['spec_sha256'] else []
bad += ['extra_files'] if h('$T/eval/extra_files_eval_v3t.txt') != m['extra_files_sha256'] else []
bad += ['not built from the frozen mix'] if not m['frozen_mix'] else []
sys.exit('changed since mkspec: ' + ', '.join(bad) if bad else 0)
" || exit 5
mkdir -p $T/logs
cd $R/assay_lab/v3/train
LOG=$T/logs/v3_tooluse_fix_eval.log
APP=assay-lab-v3-tooluse-fix-eval EXTRA_FILES="$EXTRA" PYTHONDONTWRITEBYTECODE=1 /workspace/participant/.local/bin/modal run --detach lab_v3.py::job --label v3_tooluse_fix_eval --spec $SPEC > $LOG 2>&1
echo "EXIT $?" >> $LOG
