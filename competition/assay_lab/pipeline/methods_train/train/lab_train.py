"""Coordinator-written Modal app for Methods-reader SFT runs (Dec 8). Same pattern as ../baseline/lab_student.py (lab.py's volume,
file placement and job_body; a spawn entrypoint that writes the call id), but on Halo's training image
(public.ecr.aws/whitecircle/halo:hopper-1.3.0, the image V3T trained on) and with the GPU count from the GPU env var.
Usage: APP=assay-lab-train GPU=H100:8 EXTRA_FILES=a,b,... modal run --detach lab_train.py::spawn_job --label L --spec S --callid-file F"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/modal")
import lab  # noqa: E402  (FILES/MINE lists, job_body, volume; lab.image is built with EXTRA_FILES already added)

APP = os.environ.get("APP", "assay-lab-train")
GPU = os.environ.get("GPU", "H100")
assert GPU in ("H100", "H100:2", "H100:4", "H100:8"), GPU
app = modal.App(APP)
timage = lab.image.add_local_python_source("lab")
NG = int(GPU.split(":")[1]) if ":" in GPU else 1
# Hard wall-clock cap for the container, set at launch (TIMEOUT_S). A hang on 8 GPUs costs ~$36/h and the spend guard counts one GPU
# per app, so smoke runs launch with a short cap. Memory is a scheduling request, kept modest for a first 8-GPU container.
TIMEOUT_S = int(os.environ.get("TIMEOUT_S", "2700"))
assert 300 <= TIMEOUT_S <= 14400, TIMEOUT_S


@app.function(image=timage, gpu=GPU, cpu=max(8, 4 * NG), memory=min(32768 * NG, 262144), timeout=TIMEOUT_S,
              volumes={"/vol": lab.volume}, retries=0, scaledown_window=2)
def train_job(label, spec):
    return lab.job_body(label, spec)


@app.local_entrypoint()
def spawn_job(label: str, spec: str, callid_file: str = ""):
    spec_text = Path(spec).read_text()
    fc = train_job.spawn(label, json.loads(spec_text))
    call_id = None
    try:
        call_id = fc.object_id
        print("SPAWNED_CALL_ID", call_id, flush=True)
    except BaseException as e:  # noqa: BLE001
        print("SPAWN_ID_READ_FAILED", repr(e), flush=True)
    try:
        meta = {"call_id": call_id, "app_name": APP, "gpu": GPU, "label": label, "spec": str(Path(spec).resolve()),
                "spec_sha256": hashlib.sha256(spec_text.encode()).hexdigest(), "timeout_s": TIMEOUT_S, "extra_files": lab.EXTRA,
                "spawned_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "spawned_epoch": time.time()}
        print("SPAWN_META", json.dumps(meta), flush=True)
        if callid_file and call_id:
            p = Path(callid_file)
            p.with_name(p.name + ".json").write_text(json.dumps(meta, indent=1) + "\n")
            p.write_text(call_id + "\n")
            print("CALLID_FILE", str(p), flush=True)
    except BaseException as e:  # noqa: BLE001
        print("CALLID_WRITE_FAILED", repr(e), flush=True)
