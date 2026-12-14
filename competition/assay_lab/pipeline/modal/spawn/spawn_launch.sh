#!/bin/bash
# Generic spawn-path wrapper: drop-in for a launcher's
#   APP=... EXTRA_FILES="$EXTRA" PYTHONDONTWRITEBYTECODE=1 /workspace/participant/.local/bin/modal run --detach lab_v3.py::job --label L --spec S > $LOG 2>&1
# becomes
#   APP=... EXTRA_FILES="$EXTRA" PYTHONDONTWRITEBYTECODE=1 bash /workspace/participant/halo-assay-investigator/assay_lab/modal/spawn/spawn_launch.sh $LOG L S
# (the launcher's following `echo "EXIT $?" >> $LOG` stays as it is).
#
# 1. APP / EXTRA_FILES come from the environment exactly as for lab_v3.py (lab_v3_spawn.py imports lab_v3 unchanged).
# 2. Refuses if LOG.callid names a call that is still running or whose state cannot be determined (no duplicate H100 runs into the
#    same /vol/runs); SPAWN_FORCE=1 overrides. Otherwise an existing LOG and its .callid/.waitrc/... are renamed to *.<epoch>
#    (instead of being truncated by `>`), so the new LOG holds only this run.
# 3. `modal run --detach lab_v3_spawn.py::spawn_job` -> gpu_job.spawn(label, spec); the call id lands in LOG.callid (+ .callid.json).
# 4. Starts wait_call.py as its own `systemd-run --user` unit (TZ=America/Los_Angeles, MemoryMax=1G, --collect), appending to LOG;
#    it ends LOG with `JOB_RESULT <json>` (same as lab_v3.job) and `WAIT_EXIT <rc>`, and writes LOG.waitrc.
# 5. Blocks until that unit ends and returns its rc, so the launcher's "EXIT <rc>" still means the job is over
#    (SPAWN_NO_BLOCK=1: return right after starting the waiter; then "EXIT 0" only means "spawned").
#    If this wrapper (or the launcher's unit, or the whole client) dies, the GPU call and the waiter unit are unaffected;
#    re-attach with: python -I -B wait_call.py LOG.callid --log LOG
# All output goes to LOG via O_APPEND (>>); nothing is written to this script's own stdout/stderr, which the old launcher line
# may still redirect into LOG with a non-append `>` and would otherwise overwrite the waiter's lines.
# Exit codes: waiter rc (0 ok, 3 expired, 4 function timeout, 5 remote failed/cancelled, 6 gave up); 40 usage; 41 duplicate refused;
# 42 spawn failed (no callid); 43 systemd-run failed.
set -u
LOG=${1:?usage: spawn_launch.sh LOG LABEL SPEC}
LABEL=${2:?usage: spawn_launch.sh LOG LABEL SPEC}
SPEC=${3:?usage: spawn_launch.sh LOG LABEL SPEC}
[ $# -eq 3 ] || exit 40
HERE=/workspace/participant/halo-assay-investigator/assay_lab/modal/spawn
MODAL=${SPAWN_MODAL_BIN:-/workspace/participant/.local/bin/modal}  # SPAWN_MODAL_BIN / SPAWN_PY: overrides for the CPU unit test only
PY=${SPAWN_PY:-/workspace/participant/.local/share/uv/tools/modal/bin/python}
LOG=$(realpath -m "$LOG"); SPEC=$(realpath -m "$SPEC")
CALLID=$LOG.callid
mkdir -p "$(dirname "$LOG")"
say() { echo "[spawn_launch $(TZ=America/Los_Angeles date '+%Y-%m-%d %H:%M:%S %Z')] $*" >> "$LOG"; }
[ -f "$SPEC" ] || { say "missing spec $SPEC"; exit 40; }
case "$LABEL" in *[!A-Za-z0-9_.-]*) say "bad label $LABEL"; exit 40;; esac

if [ -f "$CALLID" ]; then
  "$PY" -I -B "$HERE/wait_call.py" "$CALLID" --status --log "$LOG"
  st=$?
  if [ "$st" -eq 1 ] || [ "$st" -eq 2 ]; then
    if [ "${SPAWN_FORCE:-0}" != 1 ]; then
      say "REFUSED: $CALLID ($(head -1 "$CALLID")) is still running or unknown (status rc $st). Re-attach instead:" \
          "$PY -I -B $HERE/wait_call.py $CALLID --log $LOG   (SPAWN_FORCE=1 to launch anyway)"
      exit 41
    fi
    say "SPAWN_FORCE=1: launching although $CALLID status rc is $st"
  fi
fi
# Fresh LOG for this run (the old launcher line truncated it with `>`); keep the previous run's files under a .<epoch> suffix.
ts=$(date +%s)
for f in "$LOG" "$CALLID" "$CALLID.json" "$LOG.waitrc" "$LOG.result.json" "$LOG.waitunit"; do
  [ -e "$f" ] && mv -f "$f" "$f.$ts"
done

say "spawn APP=${APP:-<unset: lab_v3 default assay-lab-dec04>} label=$LABEL spec=$SPEC"
( cd "$HERE" && "$MODAL" run --detach lab_v3_spawn.py::spawn_job --label "$LABEL" --spec "$SPEC" --callid-file "$CALLID" ) >> "$LOG" 2>&1
mrc=$?
say "modal run exited $mrc"
if [ ! -s "$CALLID" ]; then
  say "SPAWN_FAILED: no call id in $CALLID (modal run rc $mrc); nothing to wait on"
  exit 42
fi
CID=$(head -1 "$CALLID")
[ "$mrc" -eq 0 ] || say "modal run rc $mrc but a call id was recorded ($CID): starting the waiter anyway"

UNIT="spawn-wait-${LABEL//[_.]/-}-$(date +%s)"
systemd-run --user --collect --unit="$UNIT" -p MemoryMax=1G --setenv=TZ=America/Los_Angeles \
  "$PY" -I -B "$HERE/wait_call.py" "$CALLID" --log "$LOG" --result-file "$LOG.result.json" --rc-file "$LOG.waitrc" >> "$LOG" 2>&1
src=$?
if [ "$src" -ne 0 ]; then
  say "SYSTEMD_RUN_FAILED rc $src; the call $CID is still running. Start the waiter by hand:" \
      "$PY -I -B $HERE/wait_call.py $CALLID --log $LOG --result-file $LOG.result.json --rc-file $LOG.waitrc"
  exit 43
fi
echo "$UNIT" > "$LOG.waitunit"
say "WAITER_UNIT $UNIT call $CID (journalctl --user -u $UNIT; re-attach: $PY -I -B $HERE/wait_call.py $CALLID --log $LOG)"
[ "${SPAWN_NO_BLOCK:-0}" = 1 ] && exit 0

while :; do
  state=$(systemctl --user show -p ActiveState --value "$UNIT" 2>/dev/null)
  case "$state" in active|activating|reloading|deactivating) sleep 30;; *) break;; esac
done
if [ -s "$LOG.waitrc" ]; then
  rc=$(head -1 "$LOG.waitrc")
else
  say "waiter unit $UNIT ended without $LOG.waitrc (killed?); the call may still be running: re-attach with wait_call.py"
  rc=2
fi
exit "$rc"
