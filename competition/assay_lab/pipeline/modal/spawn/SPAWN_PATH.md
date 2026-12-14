# Spawn launch path for `lab_v3.py::gpu_job` (survives local client loss)

Prepared and tested on CPU only, Dec 6 2026, against modal 1.7.0 (uv tool at `/workspace/participant/.local/share/uv/tools/modal/`).
Nothing here has run on Modal yet. **Survival is inferred from the client source until the GPU survival test below passes.**

## Why the old path died
`lab_v3.job` blocks in `gpu_job.remote(...)`. When the RPC failed (`ConnectionError: Deadline exceeded`), the exception escaped the
local entrypoint. `modal/cli/run.py` wraps it in `_CliUserExecutionError`, so `runner._run_app`'s `except ConnectionError` branch (the
one that says "the detached App will keep running") never matches. The generic `except BaseException` branch then calls
`_status_based_disconnect(...)`, which sends `AppClientDisconnect` with reason `LOCAL_EXCEPTION` or `REMOTE_EXCEPTION`. The remote
app stopped 60–80 s later, so the server evidently treats that as the end of the run, even for a detached app.

## Design
| file | role |
|---|---|
| `lab_v3_spawn.py` | `sys.path.insert(.../v3/train)`, `import lab_v3`, `from lab_v3 import app, gpu_job` (unchanged). It adds `@app.local_entrypoint() spawn_job(label, spec, callid_file="")`, which reads the spec (before anything is spawned) and calls `gpu_job.spawn(label, json.loads(spec_text))`, the same positional arguments as `job`'s `.remote()`. It prints `SPAWNED_CALL_ID fc-…` and `SPAWN_META {json}`, writes `LOG.callid.json` and then `LOG.callid` (both atomic), and returns. Nothing after the spawn can raise, so the disconnect reason is always `ENTRYPOINT_COMPLETED`. `SPAWN_HOLD_S` (test only, default 0) keeps the client attached after the callid write. |
| `wait_call.py` | Given `fc-…` or a `.callid` file, it loops on `FunctionCall.from_id(id).get(timeout=60)`. Terminal: `OutputExpiredError`→3, `FunctionTimeoutError`→4 (both caught before the `TimeoutError` base class), and `RemoteError`/`FunctionCallError`/`InputCancellation`/`InternalFailure`/`DeserializationError` or any exception carrying modal's remote-traceback marker `__line_cache__`→5. A bare builtin `TimeoutError()` after the full long-poll means "still running" and is polled again with no sleep. Every other error is retried with backoff (5 s doubling up to 120 s) and a fresh handle, followed by a liveness probe on a fresh handle, `num_inputs()` (an RPC unrelated to the result). If the probe fails, it is an outage: retry without limit. If the probe works, it re-checks with `get(timeout=0)`. A bare `TimeoutError` there means the call is still running and the error was the connection's ("Deadline exceeded" on the long-poll), so it keeps waiting. The same error again 3 times means it is the call's own result: `_process_result` re-raises remote exceptions with their original type, e.g. an `OSError` from the volume commit, →5. 30 such errors →6. On success it prints `JOB_RESULT <json>` (byte-identical to `lab_v3.job`) and then `WAIT_EXIT <rc>`. Options: `--log` (append), `--result-file`, `--rc-file`, and `--status` (one non-blocking check: 0 done, 1 running, 2 unknown, 3–5 terminal). **It never calls `.cancel()`.** |
| `spawn_launch.sh LOG LABEL SPEC` | Takes `APP` and `EXTRA_FILES` from the environment. It refuses (rc 41) if `LOG.callid` is still running or its state is unknown, unless `SPAWN_FORCE=1`. Otherwise it renames the old `LOG*` files to `*.<epoch>`. It then runs `modal run --detach lab_v3_spawn.py::spawn_job …` (rc 42 if no callid), starts `wait_call.py` as `systemd-run --user --collect --unit=spawn-wait-<label>-<epoch> -p MemoryMax=1G --setenv=TZ=America/Los_Angeles`, appending to LOG, and **blocks until that unit ends, returning its rc**. So the launcher's `EXIT <rc>` still means the job is over (`SPAWN_NO_BLOCK=1` returns early). It writes only via `>>`, never to its own stdout. |

Identity with the old path:
- The image, `gpu_job` (H100, 28800 s, retries=0), the volume `assay-lab-dec04` (the function has no secrets), the module code, and the APP and EXTRA_FILES handling are all `lab_v3`'s own objects.
- `gpu_job`'s source info is FILE type with module `lab_v3`, and its only entrypoint mount is `lab_v3` (checked in `tests/test_import.py`). The container therefore imports `/root/lab_v3.py` exactly as with `modal run lab_v3.py::job`.
- The record is the same `rec` returned by `job_body`, also written to `/vol/spend/gpu_<label>_<int(t0)>.json`.

## Switching a launcher (one line)
```
- APP=X EXTRA_FILES="$EXTRA" PYTHONDONTWRITEBYTECODE=1 /workspace/participant/.local/bin/modal run --detach lab_v3.py::job --label L --spec $SPEC > $LOG 2>&1
+ APP=X EXTRA_FILES="$EXTRA" PYTHONDONTWRITEBYTECODE=1 bash /workspace/participant/halo-assay-investigator/assay_lab/modal/spawn/spawn_launch.sh $LOG L $SPEC
```
- The following `echo "EXIT $?" >> $LOG` is unchanged.
- All 18 launchers that call `lab_v3.py::job` have this exact shape (`grep -rl "lab_v3.py::job" assay_lab --include='*.sh'`).
- **Drop the `> $LOG 2>&1`.** If it is kept, nothing breaks (the wrapper never writes to stdout), but the shell truncates the previous LOG before the wrapper can rotate it.
- Editing a launcher changes its sha256, so launchers pinned in a pre-registration need an amendment.
- LOG markers, in order: `SPAWNED_CALL_ID`, `[spawn_launch] WAITER_UNIT …`, then much later `JOB_RESULT {…}`, `WAIT_EXIT <rc>`, and `EXIT <rc>`.

## Re-attaching after a client loss
Losing the WSL client, the launcher unit or the waiter unit no longer affects the GPU call. Re-attach with:
```
P=/workspace/participant/.local/share/uv/tools/modal/bin/python; S=/workspace/participant/halo-assay-investigator/assay_lab/modal/spawn
$P -I -B $S/wait_call.py $LOG.callid --status                    # 0 done (+JOB_RESULT), 1 running, 2 unknown
systemd-run --user --collect --unit=spawn-wait-reattach-$(date +%s) -p MemoryMax=1G --setenv=TZ=America/Los_Angeles \
  $P -I -B $S/wait_call.py $LOG.callid --log $LOG --result-file $LOG.result.json --rc-file $LOG.waitrc
```
- Relaunching the same launcher while the call runs is refused (rc 41), so it cannot start a duplicate H100 job.
- The app id is in `LOG.callid.json`. Stop a job with `modal app stop <app_id>`. Never cancel it from `wait_call.py`.
- If the output has expired (rc 3), fetch the record from the volume: `modal volume get assay-lab-dec04 spend/gpu_<label>_<t0>.json .`

## Spend guard (`assay_lab/modal/spend_v3.py`)
- **Running jobs.** The guard counts `modal app list --json` rows whose `description` starts with `assay-lab-v3`, have `tasks > 0`, and whose state does not contain "stopped". A spawned call in a detached app is still a task of the app named `$APP`. `modal/cli/app.py` renders both `APP_STATE_DETACHED` and `APP_STATE_DETACHED_DISCONNECTED` as "ephemeral (detached)", so the guard sees the job and can still stop it with `modal app stop <app_id>`. `wait_call` then exits 5 or 6.
- **Finished jobs.** The guard globs `spend/gpu_v3_*.json`. The production labels (`v3_…`) match. **The survival-test label `spawn_survival_test` does not** (`gpu_spawn_survival_test_*.json`), so that test counts only through billing and while its app is running (prefix `assay-lab-v3-spawn-test` matches). Its cost is about 5 minutes of H100, roughly $0.40.

## Residual risks
1. Survival rests on server behaviour that cannot be seen in the client. The client side proves that the disconnect reason is `ENTRYPOINT_COMPLETED`, and modal's own `modal run --detach app::fn` path is literally `fn.spawn(...).get()` (`cli/run.py`), as is the CLI note "detached mode only keeps the last triggered Modal function alive". The GPU survival test is the proof.
2. A network blip *during* the short spawn entrypoint (image build and upload, around 1–2 min) can still fail the launch. If it fails before the spawn, nothing runs: rc 42, relaunch. If it fails after the spawn but before the callid write, a call runs that no one tracks: `SPAWNED_CALL_ID` is in LOG if the print got out; otherwise check `modal app list`.
3. Results expire on Modal's side. A waiter that is down for a long time gets rc 3; use the volume record.
4. `gpu_job` keeps `retries=0`: a preempted or crashed container fails the call (rc 5) as before.
5. A wrapper killed mid-wait writes no launcher `EXIT` line. `WAIT_EXIT` from the waiter unit is the authoritative marker.
## GPU survival tests (coordinator only; two runs of about 5 min of H100 each, about $0.40 each)
**Both runs must pass before any launcher switches.** Run K kills a still-attached client, so no disconnect is sent (the real
crash). Run A is the production path: the entrypoint returns and sends `ENTRYPOINT_COMPLETED`. Passing K alone does not clear the switch.

Shared setup:
```
R=/workspace/participant/halo-assay-investigator; S=$R/assay_lab/modal/spawn; P=/workspace/participant/.local/share/uv/tools/modal/bin/python
PAT='^/workspace/participant/.local/share/uv/tools/modal/bin/python /workspace/participant/.local/bin/modal run --detach lab_v3_spawn.py::spawn_job --label spawn_survival_test'
#   ^-anchored: it cannot match your own shell, whose cmdline starts with zsh or bash. Never use an unanchored pkill -f here.
mkdir -p $S/survival
applist() { modal app list --json | $P -I -B -c "import json,sys; [print(a['app_id'],a['state'],'tasks=',a['tasks']) for a in json.load(sys.stdin) if a['description']=='assay-lab-v3-spawn-test']"; }
```
**Run K: kill the client 30 s after the spawn, kill the waiter, re-attach**
```
LOG=$S/survival/spawn_survival_test_K.log
systemd-run --user --collect --unit=spawn-survival-K -p MemoryMax=2G --setenv=TZ=America/Los_Angeles \
  --setenv=APP=assay-lab-v3-spawn-test --setenv=EXTRA_FILES= --setenv=SPAWN_HOLD_S=900 --setenv=PYTHONDONTWRITEBYTECODE=1 \
  /bin/bash -c "bash $S/spawn_launch.sh $LOG spawn_survival_test $S/test_spec_survival.json; echo EXIT \$? >> $LOG"
until [ -s $LOG.callid ] || grep -q '^EXIT ' $LOG 2>/dev/null; do sleep 2; done
[ -s $LOG.callid ] || { echo "ABORT: spawn failed"; tail -40 $LOG; }       # stop here if ABORT
T0=$(date +%s); date; cat $LOG.callid; grep -q SPAWN_HOLD_S $LOG && echo "client attached (hold)"
sleep 30; pgrep -af "$PAT"                                                   # must list exactly one process
pkill -KILL -f "$PAT"; date; sleep 5
pgrep -af "$PAT" || echo "client gone"
grep -q 'modal run exited 137' $LOG && echo "KILL CONFIRMED" || echo "ABORT: client was not SIGKILLed (vacuous test)"
sleep 55; U=$(cat $LOG.waitunit); systemctl --user kill -s SIGKILL $U; date  # kill the waiter (t0+~90 s)
sleep $(( T0 + 180 - $(date +%s) )); date; applist
#   PASS K1: at t0+180 s the app is 'ephemeral (detached)' with tasks >= 1, 150 s after the client died
$P -I -B $S/wait_call.py $LOG.callid --status                               # expect STATUS RUNNING (rc 1)
$P -I -B $S/wait_call.py $LOG.callid --log $LOG --result-file $LOG.result.json --rc-file $LOG.waitrc   # re-attach, ~1 min
grep -E '^(JOB_RESULT|WAIT_EXIT|EXIT)' $LOG; cat $LOG.result.json
#   PASS K2: JOB_RESULT label spawn_survival_test, steps[0].rc == 0, wall_s >= 240; WAIT_EXIT 0
#   (the launch unit's own "EXIT 2" is expected: its waiter was killed before writing .waitrc)
grep -n 'lab_v3' $LOG | head      # PASS K3: lab_v3.py appears in the upload list, lab_v3_spawn.py does not (modal wraps
                                  # paths over two lines, so grep for the fragment and read the lines around it)
modal volume ls assay-lab-dec04 spend | grep spawn_survival_test            # the same record is on the volume
```
**Run A: production path (no hold, no kills)**
```
LOG=$S/survival/spawn_survival_test_A.log
systemd-run --user --collect --unit=spawn-survival-A -p MemoryMax=2G --setenv=TZ=America/Los_Angeles \
  --setenv=APP=assay-lab-v3-spawn-test --setenv=EXTRA_FILES= --setenv=PYTHONDONTWRITEBYTECODE=1 \
  /bin/bash -c "bash $S/spawn_launch.sh $LOG spawn_survival_test $S/test_spec_survival.json; echo EXIT \$? >> $LOG"
until [ -s $LOG.callid ] || grep -q '^EXIT ' $LOG 2>/dev/null; do sleep 2; done; T0=$(date +%s); date
sleep 30; pgrep -af "$PAT" || echo "client exited by itself"; grep 'modal run exited' $LOG   # expect "exited 0"
sleep $(( T0 + 180 - $(date +%s) )); date; applist      # PASS A1: tasks >= 1 at t0+180 s, client gone since ~t0+5 s
until grep -q '^EXIT ' $LOG; do sleep 15; done; grep -E '^(JOB_RESULT|WAIT_EXIT|EXIT)' $LOG
#   PASS A2: JOB_RESULT (steps[0].rc 0), WAIT_EXIT 0, EXIT 0, all from the wrapper's own waiter unit
```
**FAIL** (either run): the app is stopped, or has 0 tasks, before 240 s. Keep the old path, and send back the LOGs and the `applist` output.
