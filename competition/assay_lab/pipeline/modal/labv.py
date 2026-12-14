"""vLLM image + function for base B16k only (Stage 1 AMENDMENT2). Same volume, same file placement as lab.py; own app name (APP env).
Image: debian_slim + vllm 0.11.0 + transformers 4.57.3 (the version the local base measurement used)."""
import json
import os
from pathlib import Path

import modal
import lab  # noqa: F401  (FILES/MINE lists, job_body, volume)

APP = os.environ.get("APP", "assay-lab-b16k")
app = modal.App(APP)
vimage = modal.Image.debian_slim(python_version="3.12").pip_install("vllm==0.11.0", "transformers==4.57.3", "numpy").env(
    {"HF_HUB_OFFLINE": "1", "VLLM_ENABLE_V1_MULTIPROCESSING": "0"})
vimage = vimage.add_local_python_source("lab")
for rel in lab.FILES + lab.EXTRA + lab.MINE:
    p = Path(lab.ROOT) / rel
    assert "final" not in rel and p.is_file(), rel
    vimage = vimage.add_local_file(p, str(p))


@app.function(image=vimage, gpu="H100", cpu=4, memory=32768, timeout=5400, volumes={"/vol": lab.volume}, retries=0, scaledown_window=2)
def vllm_job(label, spec):
    return lab.job_body(label, spec)


@app.function(image=vimage, cpu=2, memory=4096, timeout=900)
def build_check():
    import subprocess
    return subprocess.run("pip list 2>/dev/null | grep -i -E '^(torch|transformers|vllm|triton) '", shell=True, capture_output=True, text=True).stdout


@app.local_entrypoint()
def build():
    print(build_check.remote())


@app.local_entrypoint()
def job(label: str, spec: str):
    rec = vllm_job.remote(label, json.loads(Path(spec).read_text()))
    print("JOB_RESULT", json.dumps(rec), flush=True)
