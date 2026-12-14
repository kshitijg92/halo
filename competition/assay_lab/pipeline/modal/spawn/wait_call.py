"""Wait for a spawned lab_v3.gpu_job FunctionCall and print its record as `JOB_RESULT <json>` (same line format as lab_v3.job).

Survives network loss and NEVER calls FunctionCall.cancel(): stopping this script (or losing the machine) does not affect the call.

FunctionCall.get(timeout=POLL) outcomes (modal 1.7.0: _functions.py poll_function, _utils/function_utils.py _process_result,
_utils/grpc_utils.py retry exhaustion, exception.py):
  returns rec                                         -> print JOB_RESULT, exit 0
  OutputExpiredError (modal TimeoutError subclass)    -> exit 3   } checked before any TimeoutError
  FunctionTimeoutError (gpu_job hit 28800 s)          -> exit 4   }
  RemoteError/FunctionCallError, InputCancellation, InternalFailure, DeserializationError (failure carried by the RESULT) -> exit 5
  builtin TimeoutError after the full long-poll       -> "not finished yet": poll again, no sleep
  anything else (builtin ConnectionError/TimeoutError/OSError, modal ConnectionError/RetryTimeoutError/ServiceError,
  grpclib errors, asyncio.CancelledError, ...)        -> RETRYABLE, with backoff and a fresh handle; then a liveness probe
                                                         (fresh FunctionCall.from_id(id).num_inputs(), an RPC unrelated to the result):
      probe fails  -> the network / API is down: retry without limit (a live job is never abandoned for an outage)
      probe works  -> re-check with a non-blocking get(timeout=0) on a fresh handle: builtin TimeoutError = call still running,
                      the error was the connection's (e.g. "Deadline exceeded" on the long-poll) -> keep waiting; result/terminal
                      -> as above; the error again -> it may be the call's own result (_process_result re-raises a remote exception
                      with its ORIGINAL type, e.g. an OSError from job_body's volume commit): the same error 3 times in a row
                      -> exit 5; --max-unknown (30) such errors -> exit 6
If the result is gone, the same record is on the volume: modal volume get assay-lab-dec04 spend/gpu_<label>_<int(t0)>.json

Usage:
  python -I -B wait_call.py <call_id | path/to/LOG.callid> [--log LOG] [--result-file F] [--rc-file F] [--poll 60]
  python -I -B wait_call.py <call_id | callid file> --status   # one non-blocking check: 0 done, 1 running, 2 unknown, 3-5 as above
Run with the modal uv-tool python: /workspace/participant/.local/share/uv/tools/modal/bin/python -I -B wait_call.py ...
"""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

EXIT_OK, EXIT_RUNNING, EXIT_UNKNOWN, EXIT_EXPIRED, EXIT_FUNC_TIMEOUT, EXIT_REMOTE_FAILED, EXIT_TOO_MANY = 0, 1, 2, 3, 4, 5, 6
SAME_ERROR_TERMINAL = 3


class _Classes:
    """Exception classes, resolved from modal lazily so the unit test can pass stand-ins and no client is built."""

    def __init__(self, modal_exc=None):
        if modal_exc is None:
            import modal.exception as modal_exc  # noqa: PLW0127
        self.OutputExpired = modal_exc.OutputExpiredError
        self.FuncTimeout = modal_exc.FunctionTimeoutError
        self.result_failures = tuple(c for c in (getattr(modal_exc, n, None) for n in
                                                 ("RemoteError", "InputCancellation", "InternalFailure", "DeserializationError"))
                                     if c is not None)

    def classify(self, e: BaseException) -> str:
        if isinstance(e, self.OutputExpired):
            return "expired"
        if isinstance(e, self.FuncTimeout):
            return "func_timeout"
        if isinstance(e, self.result_failures) or hasattr(e, "__line_cache__"):
            return "remote_failed"  # __line_cache__ is set by modal._traceback.append_modal_tb only on exceptions from the container
        if type(e) is TimeoutError and not e.args:  # bare builtin, as poll_function raises for "no output yet" (`raise TimeoutError()`)
            return "pending"
        if isinstance(e, (Exception, asyncio.CancelledError)):
            return "retryable"
        return "fatal"  # KeyboardInterrupt / SystemExit: let them through


def _default_factory(call_id):
    import modal
    return modal.FunctionCall.from_id(call_id)


def read_call_id(arg: str) -> str:
    if arg.startswith("fc-"):
        return arg
    p = Path(arg)
    cid = p.read_text().split()[0].strip()
    if not cid.startswith("fc-"):
        raise SystemExit(f"not a FunctionCall id in {p}: {cid!r}")
    return cid


class Out:
    def __init__(self, log_path=None):
        self.f = open(log_path, "a", buffering=1) if log_path else sys.stdout  # noqa: SIM115

    def __call__(self, *parts):
        self.f.write(" ".join(str(p) for p in parts) + "\n")
        self.f.flush()

    def stamp(self, *parts):
        self(f"[wait_call {time.strftime('%Y-%m-%d %H:%M:%S %Z')}]", *parts)


def emit_result(out, rec, result_file=None):
    out("JOB_RESULT", json.dumps(rec))  # exactly lab_v3.job's line: print("JOB_RESULT", json.dumps(rec))
    if result_file:
        tmp = Path(result_file).with_name(Path(result_file).name + ".tmp")
        tmp.write_text(json.dumps(rec) + "\n")
        tmp.replace(result_file)


def _api_answers(factory, call_id) -> bool:
    try:
        factory(call_id).num_inputs()  # FunctionCallFromId RPC on a fresh handle; independent of the call's result
        return True
    except BaseException as e:  # noqa: BLE001
        if not isinstance(e, (Exception, asyncio.CancelledError)):
            raise
        return False


def wait(call_id, out, *, poll=60.0, factory=_default_factory, classes=None, sleep=time.sleep, result_file=None,
         max_unknown=30, backoff_max=120.0, heartbeat_every=10, clock=time.monotonic):
    """Block until the call finishes. Returns an exit code. Never cancels the call."""
    classes = classes or _Classes()
    fc = None
    outage = polls = 0
    api_ok_errors, same_count, last_sig = 0, 0, None
    out.stamp("waiting on", call_id, f"(poll {poll}s)")
    while True:
        t_start = clock()
        try:
            if fc is None:
                fc = factory(call_id)
            t_start = clock()  # time only the long-poll itself
            rec = fc.get(timeout=poll)
        except BaseException as e:  # noqa: BLE001
            kind = classes.classify(e)
            if kind == "pending" and poll > 0 and clock() - t_start < 0.5 * poll:
                kind = "retryable"  # a builtin TimeoutError well before the long-poll ended is not "still running"
            if kind == "pending":
                polls += 1
                outage = api_ok_errors = same_count = 0
                last_sig = None
                if heartbeat_every and polls % heartbeat_every == 0:
                    out.stamp("still running", call_id, f"after {polls} polls")
                continue
            if kind == "expired":
                out.stamp("OUTPUT_EXPIRED", repr(e)[:300], "-> fetch the record from the volume: spend/gpu_<label>_<t0>.json")
                return EXIT_EXPIRED
            if kind == "func_timeout":
                out.stamp("FUNCTION_TIMEOUT", repr(e)[:300])
                return EXIT_FUNC_TIMEOUT
            if kind == "remote_failed":
                out.stamp("REMOTE_FAILED", repr(e)[:500])
                return EXIT_REMOTE_FAILED
            if kind == "fatal":
                raise
            # retryable: back off, then decide "outage" vs "the API answers"
            fc = None
            outage += 1
            delay = min(backoff_max, 5.0 * 2 ** min(outage - 1, 5))
            out.stamp("error", f"#{outage}", repr(e)[:300], f"-> retry in {delay:.0f}s")
            sleep(delay)
            if not _api_answers(factory, call_id):
                api_ok_errors = same_count = 0
                last_sig = None
                out.stamp("API unreachable (outage); will keep retrying without limit")
                continue
            # The API answers. Re-check with a non-blocking get on a fresh handle: if the call is unfinished this raises the builtin
            # TimeoutError at once (so the error came from the long-poll / network, e.g. "Deadline exceeded"), while a failure carried
            # by the call's result raises again.
            try:
                rec2 = factory(call_id).get(timeout=0)
            except BaseException as e2:  # noqa: BLE001
                k2 = classes.classify(e2)
                if k2 == "fatal":
                    raise
                if k2 == "pending":
                    api_ok_errors = same_count = 0
                    last_sig = None
                    out.stamp("re-check: call still running; the error came from the connection")
                    continue
                if k2 in ("expired", "func_timeout", "remote_failed"):
                    out.stamp("re-check:", k2.upper(), repr(e2)[:500])
                    return {"expired": EXIT_EXPIRED, "func_timeout": EXIT_FUNC_TIMEOUT, "remote_failed": EXIT_REMOTE_FAILED}[k2]
                e = e2
            else:
                out.stamp("call finished (re-check)", call_id)
                emit_result(out, rec2, result_file)
                return EXIT_OK
            sig = (type(e).__name__, str(e)[:500])
            same_count = same_count + 1 if sig == last_sig else 1
            last_sig = sig
            api_ok_errors += 1
            if same_count >= SAME_ERROR_TERMINAL:
                out.stamp("REMOTE_FAILED: the same error", same_count, "times in a row while the API answers;"
                          " treating it as the call's own result:", repr(e)[:500])
                return EXIT_REMOTE_FAILED
            if api_ok_errors >= max_unknown:
                out.stamp("GIVING_UP after", api_ok_errors, "errors while the API answers; last:", repr(e)[:500])
                return EXIT_TOO_MANY
            continue
        out.stamp("call finished", call_id)
        emit_result(out, rec, result_file)
        return EXIT_OK


def status(call_id, out, *, factory=_default_factory, classes=None, tries=3, sleep=time.sleep):
    classes = classes or _Classes()
    last = None
    for i in range(tries):
        try:
            fc = factory(call_id)
            rec = fc.get(timeout=0)
        except BaseException as e:  # noqa: BLE001
            kind = classes.classify(e)
            if kind == "pending":
                out("STATUS RUNNING", call_id)
                try:  # best effort, informational only
                    for node in fc.get_call_graph() or []:
                        out("CALL_GRAPH", getattr(node, "function_name", "?"), getattr(node, "status", "?"), getattr(node, "task_id", ""))
                except Exception as ge:  # noqa: BLE001
                    out("CALL_GRAPH unavailable", repr(ge)[:200])
                return EXIT_RUNNING
            codes = {"expired": EXIT_EXPIRED, "func_timeout": EXIT_FUNC_TIMEOUT, "remote_failed": EXIT_REMOTE_FAILED}
            if kind in codes:
                out(f"STATUS {kind.upper()}", call_id, repr(e)[:300])
                return codes[kind]
            if kind == "fatal":
                raise
            last = e
            sleep(min(10.0, 2.0 * (i + 1)))
            continue
        out("STATUS DONE", call_id)
        emit_result(out, rec)
        return EXIT_OK
    out("STATUS UNKNOWN", call_id, repr(last)[:300])  # spawn_launch.sh treats UNKNOWN like RUNNING (refuses a relaunch)
    return EXIT_UNKNOWN


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("call", help="FunctionCall id (fc-...) or a .callid file")
    ap.add_argument("--status", action="store_true", help="one non-blocking check, then exit")
    ap.add_argument("--log", help="append all output to this file (the job's LOG)")
    ap.add_argument("--result-file", help="also write the record JSON here")
    ap.add_argument("--rc-file", help="write the exit code here when done")
    ap.add_argument("--poll", type=float, default=60.0, help="seconds per FunctionCall.get long-poll")
    ap.add_argument("--max-unknown", type=int, default=30)
    a = ap.parse_args(argv)
    out = Out(a.log)
    call_id = read_call_id(a.call)
    if a.status:
        return status(call_id, out)
    rc = EXIT_UNKNOWN
    try:
        rc = wait(call_id, out, poll=a.poll, result_file=a.result_file, max_unknown=a.max_unknown)
    finally:
        out("WAIT_EXIT", rc)
        if a.rc_file:
            Path(a.rc_file).write_text(f"{rc}\n")
    return rc


if __name__ == "__main__":
    sys.exit(main())
