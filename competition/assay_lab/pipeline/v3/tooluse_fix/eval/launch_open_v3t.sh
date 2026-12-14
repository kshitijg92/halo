#!/bin/bash
# Open kill, open v2 and CP-open on V3T seed 1 (AMENDMENT_V3T_A1 §A1.4; PREPARED, NOT RUN by the builder; the coordinator launches it).
# Independent of seed 2: it can run now. One H100 container: APP=assay-lab-v3-tooluse-fix-open (inside the V3 lane spend guard's
# assay-lab-v3-* prefix), assay_lab/v3/train/lab_v3.py::job (unchanged) with seed 1's eval/extra_files_eval_v3t.txt as EXTRA_FILES and
# tooluse_fix/eval/spec_open_v3t.json as the spec (step 0 checkpoint check, then V3's own cp, v2, kill open steps with label
# V3T_s20261202 and adapter /vol/runs/V3T_s20261202/checkpoint-2622; v2 stall 1,200 s). Outputs under /vol/out/v3/tooluse_fix/eval_open/.
# Label v3_tooluse_fix_open_v3t: lab_v3._record writes /vol/spend/gpu_v3_tooluse_fix_open_v3t_<t>.json, which spend_v3.py counts.
# Estimate (spec_open_v3t.meta.json, from V3's measured steps): about 2,575 s, about $3.25; worst case (every limit) $14.23.
# Log: tooluse_fix/logs/v3_tooluse_fix_open_v3t.log, ending with "EXIT <rc>". After the job: spec_open_v3t.meta.json "after_the_run".
# Usage: systemd-run --user --unit=v3-tooluse-fix-open bash /workspace/participant/halo-assay-investigator/assay_lab/v3/tooluse_fix/eval/launch_open_v3t.sh
set -u
R=/workspace/participant/halo-assay-investigator
T=$R/assay_lab/v3/tooluse_fix
EXTRA=$(tr -d '\n' < $T/eval/extra_files_eval_v3t.txt)
for f in ${EXTRA//,/ }; do
  case "$f" in *final*|*/sealed/*) echo "refusing $f"; exit 3;; esac
  [ -f "$R/$f" ] || { echo "missing $f"; exit 4; }
done
SPEC=$T/eval/spec_open_v3t.json
[ -f "$SPEC" ] || { echo "missing $SPEC"; exit 4; }
# the hashed V3T files, the amendment, and what mkspec_open_v3t.py recorded must all still match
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
m = json.load(open(T + '/eval/spec_open_v3t.meta.json'))
bad += [f for f, v in m['files_sha256'].items() if h(R + '/' + f) != v]
bad += ['spec'] if h('$SPEC') != m['spec_sha256'] else []
bad += ['extra_files'] if h(T + '/eval/extra_files_eval_v3t.txt') != m['extra_files_sha256'] else []
sys.exit('changed since mkspec / hashing: ' + ', '.join(bad) if bad else 0)
" || exit 5
mkdir -p $T/logs
cd $R/assay_lab/v3/train
LOG=$T/logs/v3_tooluse_fix_open_v3t.log
APP=assay-lab-v3-tooluse-fix-open EXTRA_FILES="$EXTRA" PYTHONDONTWRITEBYTECODE=1 /workspace/participant/.local/bin/modal run --detach lab_v3.py::job --label v3_tooluse_fix_open_v3t --spec $SPEC > $LOG 2>&1
echo "EXIT $?" >> $LOG
