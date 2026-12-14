#!/bin/bash
# V4 train-data stage (runs after the portable chain's `rehearsal` stage, i.e. after tooluse_fix/v3t_sft.jsonl exists).
# Usage: PY=<python> bash assay_lab/v4/build/stage_v4.sh <work root>     (work root = the folder holding assay_lab/ and day1_tests/)
# Steps (cwd = <work root>/assay_lab/v3, the same cwd as portable/tools/stages.sh):
#   v4_killgen   ../v4/build/gen_kill_extra.py   600 extra kill train episodes from v3/kill/code/kgen.py (unchanged), new seeds
#   v4_rerender  wording/rerender.py --mode train  (unchanged; the same flags as stages.sh rerender_kill)
#   v4_build     ../v4/build/build_v4.py --date-free   note-first v2/kill rows spliced into v3t_sft.jsonl
# Each step is timed with `date`; outputs are compared with assay_lab/v4/build/expected_v4.sha256. Exit 0 only if all match.
set -uo pipefail
: "${PY:?PY (python) not set}"
ROOT=$(cd "${1:?work root}" && pwd -P)
V4=$ROOT/assay_lab/v4
EXP=$V4/build/expected_v4.sha256
mkdir -p "$V4/data" "$V4/logs"
LOG=$V4/logs/stage_v4.log
cd "$ROOT/assay_lab/v3" || exit 2
run() {
  local st=$1; shift
  local t0 t1 rc
  t0=$(date +%s%N); echo "=== $(date) $st $*" >> "$LOG"
  "$@" >> "$LOG" 2>&1; rc=$?
  t1=$(date +%s%N)
  printf '%s\trc=%s\t%d ms\n' "$st" "$rc" $(( (t1 - t0) / 1000000 )) | tee -a "$LOG"
  return $rc
}
run v4_killgen "$PY" -I -B ../v4/build/gen_kill_extra.py --out ../v4/data/kill_extra_raw.jsonl || exit 1
run v4_rerender "$PY" -I -B wording/rerender.py --mode train --in ../v4/data/kill_extra_raw.jsonl \
    --out ../v4/data/kill_extra_train.jsonl --eval-retry wording/eval_retry.json \
    --also 'public.prompt,strings_render[].slots.claim' || exit 1
run v4_build "$PY" -I -B ../v4/build/build_v4.py --out-dir ../v4/data --date-free || exit 1
cd "$V4/data" || exit 2
bad=0
while read -r want f; do
  got=$(sha256sum "$f" 2>/dev/null | cut -c1-64)
  if [ "$got" = "$want" ]; then echo "MATCH $f $got" | tee -a "$LOG"; else echo "MISMATCH $f got=${got:-missing} want=$want" | tee -a "$LOG"; bad=1; fi
done < "$EXP"
exit $bad
