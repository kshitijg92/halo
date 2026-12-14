"""CPU-only import check: resolve lab_v3_spawn.py::spawn_job through the modal CLI's own import path (modal.cli.import_refs)
and build the click command, WITHOUT running anything. Run in a fresh process per EXTRA_FILES setting:
  APP=assay-lab-v3-spawn-test EXTRA_FILES=<list> /workspace/participant/.local/share/uv/tools/modal/bin/python -I -B tests/test_import.py
Prints IMPORT_OK <json> on success."""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
os.chdir(HERE)  # spawn_launch.sh runs `modal run` from this directory

from modal.app import LocalEntrypoint  # noqa: E402
from modal.cli.import_refs import import_and_filter, parse_import_ref  # noqa: E402
from modal.cli.run import _get_click_command_for_local_entrypoint  # noqa: E402

runnable, all_cmds, _ = import_and_filter(parse_import_ref(str(HERE / "lab_v3_spawn.py") + "::spawn_job"), base_cmd="modal run")
assert isinstance(runnable, LocalEntrypoint), runnable
import lab_v3  # noqa: E402  (already imported by lab_v3_spawn; this returns the same module object)
import lab_v3_spawn  # noqa: E402

assert sys.modules["lab_v3"] is lab_v3 and lab_v3.__file__ == "/workspace/participant/halo-assay-investigator/assay_lab/v3/train/lab_v3.py"
assert runnable.app is lab_v3.app is lab_v3_spawn.app, "entrypoint must run lab_v3's own App"
assert lab_v3_spawn.gpu_job is lab_v3.gpu_job
assert lab_v3.app.name == os.environ.get("APP", "assay-lab-dec04"), lab_v3.app.name
assert lab_v3.EXTRA == [f for f in os.environ.get("EXTRA_FILES", "").split(",") if f]

si = lab_v3.gpu_job._source_info_ if hasattr(lab_v3.gpu_job, "_source_info_") else None
info = {}
if si is not None:
    info = {"module_name": si.module_name, "type": si._type.value, "file": si._file, "implementation_name": si.implementation_name}
    assert si.module_name == "lab_v3" and si._type.value == "file", info
    assert si._file == lab_v3.__file__, info
    mounts = si.get_entrypoint_mount()
    assert list(mounts) == ["lab_v3"], mounts  # only lab_v3.py is the function's own mount, as with `modal run lab_v3.py::job`
    info["entrypoint_mount"] = list(mounts)

names = sorted(n for c in all_cmds for n in c.names)
cmd = _get_click_command_for_local_entrypoint(lab_v3.app, runnable)
opts = sorted(o for p in cmd.params for o in p.opts)
assert opts == ["--callid-file", "--label", "--spec"], opts
req = sorted(p.opts[0] for p in cmd.params if p.required)
assert req == ["--label", "--spec"], req
import warnings  # noqa: E402
with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # App.registered_functions is deprecated in 1.7.0 but still the public view
    reg = dict(lab_v3.app.registered_functions)
fns = sorted(reg)
assert "gpu_job" in fns
gpu_fn = reg["gpu_job"]
assert gpu_fn is lab_v3.gpu_job
print("IMPORT_OK", json.dumps({"app": lab_v3.app.name, "extra_files": len(lab_v3.EXTRA), "functions": fns, "cli_names": names,
                               "spawn_job_opts": opts, "required": req, "gpu_job_source": info}), flush=True)
