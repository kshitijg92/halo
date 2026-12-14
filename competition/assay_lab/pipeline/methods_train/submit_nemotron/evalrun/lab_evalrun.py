"""Modal app for the ft-nemotron eval runs E1/E2 (lane build-nemotron-evalrun). The lane wrote it; only the coordinator launches the
GPU jobs, through launch_evalrun.sh.
It follows methods_train/baseline/lab_student.py's pattern:
  - the image: Halo's vLLM image (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0) with the same fixes and the same env layer
    (a python symlink, pip install modal==<local version>, HF_HUB_OFFLINE=1, VLLM_ENABLE_V1_MULTIPROCESSING=0,
    VLLM_SERVER_DEV_MODE=0);
  - the volume: assay-lab-dec04 at /vol on the Modal workspace;
  - file placement: each file at its same absolute path;
  - a spawn entrypoint that validates the job, spawns, prints SPAWNED_CALL_ID and writes LOG.callid / LOG.callid.json.
Differences from lab_student.py:
  - It does not import lab.py, so lab.FILES stays out of the image. The image gets only eval_pkg (minus _local_do_not_ship/),
    driver.py and, for the CPU test, the replay subset (driver.image_files; any path holding 'final' or '/sealed/' is refused).
  - The body is driver.modal_body. It serves vLLM in the background and runs server_parity.py, then run_eval.py once per seed.
  - EVALRUN_MODE (gpu | cputest) is baked into the image env, so the container defines the same single function as the client:
      gpu      app assay-lab-evalrun           evalrun_gpu  H100:2, cpu 8, 64 GiB, timeout 3 h, retries 0
      cputest  app assay-lab-evalrun-cpu-test  evalrun_cpu  CPU only (2 cores, 4 GiB), timeout 15 min, retries 0; eval_pkg's fake
               replay server stands in for vLLM; outputs go to /vol/out/submit_nemotron/_cputest/
Usage (launch_evalrun.sh does this):
  APP=assay-lab-evalrun EVALRUN_MODE=gpu modal run --detach lab_evalrun.py::spawn_job --job JOB.json --callid-file LOG.callid"""
import json
import os
import sys
import time
from pathlib import Path

import modal

EVALRUN = Path("/workspace/participant/halo-assay-investigator/assay_lab/methods_train/submit_nemotron/evalrun")
sys.path.insert(0, str(EVALRUN))
import driver  # noqa: E402  (stdlib; mounted at the same absolute path in the container)

MODE = os.environ.get("EVALRUN_MODE", "gpu")
assert MODE in ("gpu", "cputest"), MODE
APP = os.environ.get("APP", driver.APP_NAME[MODE])
assert APP == driver.APP_NAME[MODE], (APP, MODE)     # both start with assay-lab- (the spend guard's prefix)
app = modal.App(APP)
volume = modal.Volume.from_name(driver.VOLUME)      # must already exist on the Modal workspace (models in /vol, outputs to /vol/out)
image = (modal.Image.from_registry(driver.VLLM_IMAGE).entrypoint([])
         .run_commands("test -e /usr/local/bin/python || ln -s \"$(command -v python3)\" /usr/local/bin/python",
                       f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
         .env({"HF_HUB_OFFLINE": "1", "VLLM_ENABLE_V1_MULTIPROCESSING": "0", "VLLM_SERVER_DEV_MODE": "0"})   # = lab_student.py
         .env({"EVALRUN_MODE": MODE, "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1", "TOKENIZERS_PARALLELISM": "false"}))
for _p in driver.image_files(MODE):                 # refuses final / sealed paths; asserts every file exists
    image = image.add_local_file(_p, str(_p))

if MODE == "gpu":
    @app.function(image=image, gpu=driver.GPU, cpu=8, memory=65536, timeout=driver.CONTAINER_TIMEOUT_S["gpu"],
                  volumes={"/vol": volume}, retries=0, scaledown_window=2)
    def evalrun_gpu(job: dict, meta: dict):
        return driver.modal_body(job, "gpu", volume.commit, meta)
    JOB_FN = evalrun_gpu
else:
    @app.function(image=image, cpu=2, memory=4096, timeout=driver.CONTAINER_TIMEOUT_S["cputest"],
                  volumes={"/vol": volume}, retries=0, scaledown_window=2)
    def evalrun_cpu(job: dict, meta: dict):
        return driver.modal_body(job, "cputest", volume.commit, meta)
    JOB_FN = evalrun_cpu


@app.local_entrypoint()
def spawn_job(job: str, callid_file: str = ""):
    text = Path(job).read_text()
    j = driver.validate_job(json.loads(text), MODE)          # everything that can refuse runs BEFORE the spawn
    meta = driver.launch_meta(j, MODE, job, text)
    fc = JOB_FN.spawn(j, meta)
    call_id = None
    try:
        call_id = fc.object_id
        print("SPAWNED_CALL_ID", call_id, flush=True)
    except BaseException as e:  # noqa: BLE001
        print("SPAWN_ID_READ_FAILED", repr(e), flush=True)
    try:
        meta = dict(meta, call_id=call_id, app_name=APP, spawned_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    spawned_epoch=time.time())
        print("SPAWN_META", json.dumps(meta), flush=True)
        if callid_file and call_id:
            p = Path(callid_file)
            p.with_name(p.name + ".json").write_text(json.dumps(meta, indent=1) + "\n")
            p.write_text(call_id + "\n")
            print("CALLID_FILE", str(p), flush=True)
    except BaseException as e:  # noqa: BLE001
        print("CALLID_WRITE_FAILED", repr(e), flush=True)
