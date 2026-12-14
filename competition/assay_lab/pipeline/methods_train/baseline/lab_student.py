"""Modal app for the student baselines and stage-2 sampling (written in this lane, never launched by it). It follows
../../think/lab_think.py's pattern: lab.py's volume and file placement, lab.job_body, and a spawn entrypoint that writes the call id.
Two differences:
  - It runs on Halo's vLLM image (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0, the engine Halo serves these families on), not
    vllm 0.11.0, which predates Nemotron 3.5, Ministral 3 and Gemma 4. The image needs the fixes from submission/modal/evalcmd.py: a
    python symlink, pip install modal, VLLM_SERVER_DEV_MODE=0.
  - The GPU comes from the GPU env var (H100, or H100:2 for Lightning and Gemma 4 at tensor parallel 2). The timeout is 4 h.
Usage: APP=assay-lab-students GPU=H100:2 EXTRA_FILES=a,b,... modal run --detach lab_student.py::spawn_job --label L --spec S --callid-file F"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/modal")
import lab  # noqa: E402  (FILES/MINE lists, job_body, volume)

APP = os.environ.get("APP", "assay-lab-students")
GPU = os.environ.get("GPU", "H100")
assert GPU in ("H100", "H100:2", "H100:4", "H100:8"), GPU
app = modal.App(APP)
vimage = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0").entrypoint([])
          .run_commands("test -e /usr/local/bin/python || ln -s \"$(command -v python3)\" /usr/local/bin/python",
                        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
          .env({"HF_HUB_OFFLINE": "1", "VLLM_ENABLE_V1_MULTIPROCESSING": "0", "VLLM_SERVER_DEV_MODE": "0"}))
vimage = vimage.add_local_python_source("lab")
for rel in lab.FILES + lab.EXTRA + lab.MINE:
    p = Path(lab.ROOT) / rel
    assert "final" not in rel and "/sealed/" not in rel and p.is_file(), rel
    vimage = vimage.add_local_file(p, str(p))


@app.function(image=vimage, gpu=GPU, cpu=8, memory=65536, timeout=14400, volumes={"/vol": lab.volume}, retries=0, scaledown_window=2)
def student_job(label, spec):
    return lab.job_body(label, spec)


@app.local_entrypoint()
def spawn_job(label: str, spec: str, callid_file: str = ""):
    spec_text = Path(spec).read_text()
    fc = student_job.spawn(label, json.loads(spec_text))
    call_id = None
    try:
        call_id = fc.object_id
        print("SPAWNED_CALL_ID", call_id, flush=True)
    except BaseException as e:  # noqa: BLE001
        print("SPAWN_ID_READ_FAILED", repr(e), flush=True)
    try:
        meta = {"call_id": call_id, "app_name": APP, "gpu": GPU, "label": label, "spec": str(Path(spec).resolve()),
                "spec_sha256": hashlib.sha256(spec_text.encode()).hexdigest(), "extra_files": lab.EXTRA,
                "spawned_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "spawned_epoch": time.time()}
        print("SPAWN_META", json.dumps(meta), flush=True)
        if callid_file and call_id:
            p = Path(callid_file)
            p.with_name(p.name + ".json").write_text(json.dumps(meta, indent=1) + "\n")
            p.write_text(call_id + "\n")
            print("CALLID_FILE", str(p), flush=True)
    except BaseException as e:  # noqa: BLE001
        print("CALLID_WRITE_FAILED", repr(e), flush=True)
