#!/bin/bash
# CPU-only test of spawn_launch.sh's control flow with stubs (fake modal, fake python for --status, fake systemd-run/systemctl on PATH).
# Nothing contacts Modal or systemd. Run: bash tests/test_spawn_launch.sh   (prints PASS/FAIL per case, exits non-zero on any FAIL)
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd)
ST=$HERE/tests/stubs
W=$(mktemp -d)
export PATH="$ST:$PATH" SPAWN_MODAL_BIN=$ST/fake_modal SPAWN_PY=$ST/fake_py FAKE_RECORD=$W/systemd_run.args
echo '[{"cmd": ["bash", "-c", "sleep 240; echo spawn_survival_test_done"], "limit": 600}]' > "$W/spec.json"
fails=0
check() { if eval "$2"; then echo "PASS $1"; else echo "FAIL $1  ($2)"; fails=$((fails+1)); fi; }
run() { APP=assay-lab-v3-spawn-test EXTRA_FILES=a.txt,b.txt bash "$HERE/spawn_launch.sh" "$@" > "$W/stdout" 2>&1; }

# 1 fresh launch
L=$W/logs/one.log
run "$L" spawn_survival_test "$W/spec.json"; rc=$?
check "fresh: rc 0" '[ $rc -eq 0 ]'
check "fresh: nothing on own stdout" '[ ! -s $W/stdout ]'
check "fresh: callid recorded" 'grep -q "^fc-FAKE" $L.callid'
check "fresh: modal argv" 'grep -q "FAKE_MODAL argv: run --detach lab_v3_spawn.py::spawn_job --label spawn_survival_test --spec $W/spec.json --callid-file $L.callid" $L'
check "fresh: APP/EXTRA_FILES passed" 'grep -q "APP=assay-lab-v3-spawn-test EXTRA_FILES=a.txt,b.txt cwd=$HERE" $L'
check "fresh: systemd-run limits" 'grep -q -- "--user --collect --unit=spawn-wait-spawn-survival-test-[0-9]* -p MemoryMax=1G --setenv=TZ=America/Los_Angeles $ST/fake_py -I -B $HERE/wait_call.py $L.callid --log $L --result-file $L.result.json --rc-file $L.waitrc" $FAKE_RECORD'
check "fresh: JOB_RESULT in LOG" 'grep -q "^JOB_RESULT " $L'
check "fresh: waitunit recorded" 'grep -q "^spawn-wait-" $L.waitunit'

# 2 relaunch while the old call is still running -> refused, old files untouched
cp "$L.callid" "$W/old.callid"
FAKE_STATUS_RC=1 run "$L" spawn_survival_test "$W/spec.json"; rc=$?
check "running: refused rc 41" '[ $rc -eq 41 ]'
check "running: callid kept" 'cmp -s $L.callid $W/old.callid'
check "running: REFUSED logged" 'grep -q REFUSED $L'
FAKE_STATUS_RC=2 run "$L" spawn_survival_test "$W/spec.json"; rc=$?
check "unknown: refused rc 41" '[ $rc -eq 41 ]'

# 3 relaunch after the old call finished -> old LOG rotated, fresh LOG
FAKE_STATUS_RC=0 run "$L" spawn_survival_test "$W/spec.json"; rc=$?
check "finished: rc 0" '[ $rc -eq 0 ]'
check "finished: old files rotated" 'ls $L.[0-9]* >/dev/null 2>&1 && ls $L.callid.[0-9]* >/dev/null 2>&1'
check "finished: fresh LOG has no REFUSED" '! grep -q REFUSED $L'

# 4 SPAWN_FORCE overrides a running call
FAKE_STATUS_RC=1 SPAWN_FORCE=1 run "$L" spawn_survival_test "$W/spec.json"; rc=$?
check "force: rc 0" '[ $rc -eq 0 ]'

# 5 modal run fails before any spawn -> 42, no waiter
L5=$W/logs/five.log; rm -f "$FAKE_RECORD"
FAKE_NO_CALLID=1 FAKE_MODAL_RC=1 run "$L5" spawn_survival_test "$W/spec.json"; rc=$?
check "nospawn: rc 42" '[ $rc -eq 42 ]'
check "nospawn: no waiter" '[ ! -e $FAKE_RECORD ]'

# 6 modal run exits non-zero AFTER the spawn (callid present) -> waiter still started
L6=$W/logs/six.log
FAKE_MODAL_RC=1 run "$L6" spawn_survival_test "$W/spec.json"; rc=$?
check "late-error: waiter started, rc 0" '[ $rc -eq 0 ] && grep -q "starting the waiter anyway" $L6'

# 7 waiter rc propagates
L7=$W/logs/seven.log
FAKE_WAIT_RC=4 run "$L7" spawn_survival_test "$W/spec.json"; rc=$?
check "waiter rc 4 propagates" '[ $rc -eq 4 ]'

# 8 bad usage
bash "$HERE/spawn_launch.sh" "$W/x.log" "bad label" "$W/spec.json" >/dev/null 2>&1; rc=$?
check "bad label: rc 40" '[ $rc -eq 40 ]'

echo "tmp dir: $W"
[ $fails -eq 0 ] && echo ALL_PASS || { echo "FAILED $fails"; exit 1; }
