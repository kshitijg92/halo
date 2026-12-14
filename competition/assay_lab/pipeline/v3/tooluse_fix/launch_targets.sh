#!/bin/bash
# V3T target generation launcher (PREPARED, NOT RUN by the builder; the coordinator launches it). One H100 container:
# APP=assay-lab-v3-tooluse-fix-targets (inside the V3 lane spend guard's assay-lab-v3-* prefix), assay_lab/v3/train/lab_v3.py::job
# (unchanged) with tooluse_fix/extra_files_targets.txt as EXTRA_FILES and tooluse_fix/spec_targets.json as the spec. Modelled on
# assay_lab/regress/tooluse/launch_tooluse.sh. lab_v3.py mounts assay-lab-dec04 READ-WRITE at /vol; gen_targets.py writes only under
# /vol/out/v3/tooluse_fix/targets/ and refuses to overwrite existing targets there (unless --resume is added to the spec).
# Label v3_tooluse_fix_targets: lab_v3._record writes /vol/spend/gpu_v3_tooluse_fix_targets_<t>.json, which spend_v3.py counts.
# Log: tooluse_fix/logs/v3_tooluse_fix_targets.log, ending with "EXIT <rc>".
# Usage (after the coordinator's OK):
#   systemd-run --user --unit=v3-tooluse-fix-targets bash /workspace/participant/halo-assay-investigator/assay_lab/v3/tooluse_fix/launch_targets.sh
# Only if a run stopped part-way (rows on the volume, job ended): same line with a trailing "resume" (pinned spec_targets_resume.json,
# gen_targets.py --resume skips the ids already written; unit name v3-tooluse-fix-targets-resume).
# Fetch after the job:
#   modal volume get assay-lab-dec04 out/v3/tooluse_fix/targets /workspace/participant/halo-assay-investigator/assay_lab/v3/tooluse_fix/targets_raw/ --force
set -u
R=/workspace/participant/halo-assay-investigator
T=$R/assay_lab/v3/tooluse_fix
EXTRA=$(tr -d '\n' < $T/extra_files_targets.txt)
for f in ${EXTRA//,/ }; do
  case "$f" in *final*|*/sealed/*) echo "refusing $f"; exit 3;; esac
  [ -f "$R/$f" ] || { echo "missing $f"; exit 4; }
done
MODE=${1:-main}
case "$MODE" in main) SPEC=$T/spec_targets.json; KEY=spec_sha256; SUF="";; resume) SPEC=$T/spec_targets_resume.json; KEY=resume_spec_sha256; SUF=_resume;;
  *) echo "mode must be main or resume"; exit 2;; esac
[ -f "$SPEC" ] || { echo "missing $SPEC"; exit 4; }
# the pinned files must still match what mkspec_targets.py recorded
/usr/bin/python3 -I -B -c "
import hashlib, json, sys
m = json.load(open('$T/spec_targets.meta.json'))
bad = [f for f, h in m['files_sha256'].items() if hashlib.sha256(open('$R/' + f, 'rb').read()).hexdigest() != h]
bad += ['spec'] if hashlib.sha256(open('$SPEC', 'rb').read()).hexdigest() != m['$KEY'] else []
sys.exit('changed since mkspec: ' + ', '.join(bad) if bad else 0)
" || exit 5
mkdir -p $T/logs
cd $R/assay_lab/v3/train
LOG=$T/logs/v3_tooluse_fix_targets$SUF.log
APP=assay-lab-v3-tooluse-fix-targets EXTRA_FILES="$EXTRA" PYTHONDONTWRITEBYTECODE=1 /workspace/participant/.local/bin/modal run --detach lab_v3.py::job --label v3_tooluse_fix_targets$SUF --spec $SPEC > $LOG 2>&1
echo "EXIT $?" >> $LOG
