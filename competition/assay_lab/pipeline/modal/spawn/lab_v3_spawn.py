"""Spawn-based launch path for assay_lab/v3/train/lab_v3.py::gpu_job (lab_v3.py itself is pinned and NOT edited).

lab_v3.job blocks in gpu_job.remote(...) for hours; when the local client dies (ConnectionError: Deadline exceeded) the exception
escapes the entrypoint and modal's runner disconnects the app with an exception reason, and the remote app stopped 60-80 s later.
Here the entrypoint calls gpu_job.spawn(...) with exactly the arguments job passes to .remote(), records the FunctionCall id, and
RETURNS normally (ENTRYPOINT_COMPLETED disconnect). Under `modal run --detach` the spawned call keeps running server-side; the
result is collected later with wait_call.py (which prints the same `JOB_RESULT <json>` line that lab_v3.job prints).

Same image / function / volumes / secrets (none) / code: `app` and `gpu_job` are imported from lab_v3 unchanged, so the module-level
APP and EXTRA_FILES environment handling of lab_v3 applies exactly as with `modal run lab_v3.py::job`. In the container modal
imports the function's own module `lab_v3` (FILE-type source, mounted at /root/lab_v3.py), exactly as for the original path.

Usage (from spawn_launch.sh):
  APP=assay-lab-v3-... EXTRA_FILES=... modal run --detach lab_v3_spawn.py::spawn_job --label L --spec S --callid-file LOG.callid
Optional env SPAWN_HOLD_S (default 0): seconds to keep the client attached AFTER the spawn and the callid write, so a survival test
can SIGKILL a still-attached client. Never set it in production launches.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3/train")
import lab_v3  # noqa: E402  (module-level APP / EXTRA_FILES env handling happens here, unchanged)
from lab_v3 import app, gpu_job  # noqa: E402,F401


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


@app.local_entrypoint()
def spawn_job(label: str, spec: str, callid_file: str = ""):
    # Everything that may fail runs BEFORE the spawn (a failure here leaves nothing running on Modal).
    spec_text = Path(spec).read_text()
    spec_obj = json.loads(spec_text)
    # The only Modal call: identical positional arguments to lab_v3.job's gpu_job.remote(label, json.loads(Path(spec).read_text())).
    fc = gpu_job.spawn(label, spec_obj)
    # Nothing below may raise: an exception escaping the entrypoint makes modal disconnect with an exception reason.
    call_id = None
    try:
        call_id = fc.object_id
        print("SPAWNED_CALL_ID", call_id, flush=True)
    except BaseException as e:  # noqa: BLE001
        print("SPAWN_ID_READ_FAILED", repr(e), flush=True)
    try:
        app_id = None
        try:
            app_id = app.app_id
        except Exception:  # noqa: BLE001
            pass
        meta = {"call_id": call_id, "app_id": app_id, "app_name": lab_v3.APP, "label": label, "spec": str(Path(spec).resolve()),
                "spec_sha256": hashlib.sha256(spec_text.encode()).hexdigest(), "extra_files": lab_v3.EXTRA,
                "spawned_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "spawned_epoch": time.time()}
        print("SPAWN_META", json.dumps(meta), flush=True)
        if callid_file and call_id:
            p = Path(callid_file)
            _write_atomic(p.with_name(p.name + ".json"), json.dumps(meta, indent=1) + "\n")
            _write_atomic(p, call_id + "\n")  # written last: its presence means the metadata is there too
            print("CALLID_FILE", str(p), flush=True)
    except BaseException as e:  # noqa: BLE001
        print("CALLID_WRITE_FAILED", repr(e), flush=True)
    try:
        hold = float(os.environ.get("SPAWN_HOLD_S", "0") or 0)
        if hold > 0:
            print("SPAWN_HOLD_S", hold, "(test only: client stays attached; kill it now)", flush=True)
            time.sleep(hold)
    except BaseException as e:  # noqa: BLE001
        print("SPAWN_HOLD_ENDED", repr(e), flush=True)
