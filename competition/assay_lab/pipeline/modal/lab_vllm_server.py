"""V3 vLLM-server validation launcher (dev only; written 2026-12-05, NOT launched by its author). One H100 container in Halo's
vLLM image (halo:vllm-0.32.0-1.3.0) starts `vllm serve` in the background from the spec's "server" block, waits for /health,
records /version and /v1/models, then runs the spec's "steps" in order as lab_v3.py does (each step gets VLLM_SERVER_URL), and
stops the server. The eval command is the client, in the same container. Files enter the image at their local absolute paths
(EXTRA_FILES; any path holding 'final' or '/sealed/' is refused); volume assay-lab-dec04 is /vol, as in lab_v3.py. The image
fixes are those of submission/modal/evalcmd.py: a `python` symlink, the local modal version, VLLM_SERVER_DEV_MODE=0.
Usage: APP=assay-lab-v3-vllm-server EXTRA_FILES=<a,b,...> modal run --detach lab_vllm_server.py::job --label <l> --spec <spec.json>
"""
import json
import os
import sys
import time
from pathlib import Path

import modal

ROOT = "/workspace/participant/halo-assay-investigator"
APP = os.environ.get("APP", "assay-lab-v3-vllm-server")
app = modal.App(APP)
volume = modal.Volume.from_name("assay-lab-dec04")  # must exist: it holds /vol/qwen3-8b and the V3 checkpoints
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
ENV = dict(HF_HUB_OFFLINE="1", HF_HOME="/tmp/hf", TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
           OMP_NUM_THREADS="4", VLLM_SERVER_DEV_MODE="0")

EXTRA = [f for f in os.environ.get("EXTRA_FILES", "").split(",") if f]
image = (modal.Image.from_registry(VLLM_IMAGE).entrypoint([])
         .run_commands("test -e /usr/local/bin/python || ln -s \"$(command -v python3)\" /usr/local/bin/python",
                       f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
         .env(ENV))
for rel in EXTRA:
    assert "final" not in rel and "/sealed/" not in rel, rel
    p = Path(ROOT) / rel
    assert p.is_file() and p.stat().st_size > 0, f"required file missing or empty: {p}"
    image = image.add_local_file(p, str(p))


def _record(label, t0, extra):
    rec = {"kind": "gpu", "label": label, "gpu": "H100", "wall_s": round(time.time() - t0, 1), "start": t0, "end": time.time(),
           "task_id": os.environ.get("MODAL_TASK_ID"), **extra}
    d = Path("/vol/spend")
    d.mkdir(parents=True, exist_ok=True)
    (d / f"gpu_{label}_{int(t0)}.json").write_text(json.dumps(rec))
    volume.commit()
    return rec


def _run(cmd, limit, cwd, logf, stall, extra_env):
    """lab_v3.py's step runner: stream the step's output to stdout and the label's log; stop it past `limit` or `stall` seconds."""
    import selectors
    import signal
    import subprocess
    cmd = [sys.executable if c == "PY" else c for c in cmd]
    print("Starting", cmd, flush=True)
    logf.write(f"\n=== {time.strftime('%H:%M:%S')} {cmd}\n".encode())
    logf.flush()
    start = last = time.monotonic()
    with subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
                          env=dict(os.environ, **extra_env)) as proc:
        try:
            with selectors.DefaultSelector() as sel:
                sel.register(proc.stdout, selectors.EVENT_READ)
                while True:
                    if sel.select(timeout=5):
                        block = os.read(proc.stdout.fileno(), 65536)
                        if not block:
                            break
                        sys.stdout.buffer.write(block)
                        sys.stdout.buffer.flush()
                        logf.write(block)
                        logf.flush()
                        last = time.monotonic()
                    if time.monotonic() - start > limit or time.monotonic() - last > stall:
                        raise TimeoutError(f"Timed out ({limit}s) or stalled ({stall}s): {cmd}")
            rc = proc.wait(timeout=60)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
    return rc, round(time.monotonic() - start, 1)


def _get(url):
    import urllib.request
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.status, json.loads(r.read() or b"{}")


@app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=4200, volumes={"/vol": volume}, retries=0, scaledown_window=2)
def gpu_job(label, spec):
    """spec: {"server": {"argv", "url", "health_limit", "out"}, "steps": [lab_v3.py step entries]}."""
    import signal
    import subprocess
    import threading
    os.environ.update(ENV)
    t0 = time.time()
    srv = spec["server"]
    out = Path(srv["out"])
    out.mkdir(parents=True, exist_ok=True)
    Path("/vol/logs").mkdir(parents=True, exist_ok=True)
    stop = threading.Event()

    def committer():
        while not stop.wait(90):
            try:
                volume.commit()
            except Exception as e:  # noqa: BLE001
                print("commit failed", e, flush=True)
    threading.Thread(target=committer, daemon=True).start()
    steps, server = [], {"argv": srv["argv"]}
    # The server's output goes to a file, never to a pipe this process holds: a backgrounded server on an inherited pipe
    # keeps it open, and the reader never sees end-of-file.
    slog = open(out / "server.log", "ab")
    proc = None
    try:
        proc = subprocess.Popen(srv["argv"], stdout=slog, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
                                env=dict(os.environ, VLLM_ENABLE_V1_MULTIPROCESSING="1"))
        t = time.time()
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"vllm serve exited with {proc.returncode} before /health answered (see {out}/server.log)")
            try:
                if _get(srv["url"] + "/health")[0] == 200:
                    break
            except Exception:  # noqa: BLE001  (connection refused while the server loads)
                pass
            if time.time() - t > srv.get("health_limit", 900):
                raise TimeoutError(f"/health did not answer 200 within {srv.get('health_limit', 900)} s")
            time.sleep(5)
        server["ready_s"] = round(time.time() - t, 1)
        server["version"] = _get(srv["url"] + "/version")[1]
        server["models"] = _get(srv["url"] + "/v1/models")[1].get("data")
        (out / "server_info.json").write_text(json.dumps(server, indent=1))
        print("SERVER", json.dumps(server)[:2000], flush=True)
        with open(f"/vol/logs/{label}.log", "ab") as logf:
            for item in spec["steps"]:
                if proc.poll() is not None:
                    steps.append({"cmd": item["cmd"], "rc": f"server exited with {proc.returncode}", "seconds": None})
                    break
                env = dict(item.get("env") or {}, VLLM_SERVER_URL=srv["url"])
                try:
                    rc, secs = _run(item["cmd"], item.get("limit", 1800), item.get("cwd", "/tmp"), logf, item.get("stall", 600), env)
                except Exception as e:  # noqa: BLE001
                    rc, secs = repr(e), None
                steps.append({"cmd": item["cmd"], "rc": rc, "seconds": secs})
                print("STEP", json.dumps(steps[-1]), flush=True)
                if rc != 0 and not item.get("continue_on_error"):
                    break
    except Exception as e:  # noqa: BLE001
        server["error"] = repr(e)
    finally:
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        slog.close()
        stop.set()
        rec = _record(label, t0, {"server": {k: v for k, v in server.items() if k != "models"}, "steps": steps})
    return rec


@app.local_entrypoint()
def job(label: str, spec: str):
    rec = gpu_job.remote(label, json.loads(Path(spec).read_text()))
    print("JOB_RESULT", json.dumps(rec), flush=True)
