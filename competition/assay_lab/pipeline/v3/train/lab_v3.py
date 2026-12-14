"""V3 copy of assay_lab/modal/lab.py (W8). Changes (the V3 path guard is deliberately not installed, see below); gpu_job timeout 7200 s -> 28800 s (8 h), because V3 training alone is estimated at
~2.3 h for 3 passes (JM's ~5.5k tokens/s over ~45M tokens) and the spec adds 5 probes, dev, open held-out and G4 steps (~5 h total). V3 files
enter the image through EXTRA_FILES (train/extra_files_v3.txt, written by mkspec_v3.py). Not launched by W8.
Stage 1 Modal launcher (assay-lab-*). Own volume `assay-lab-dec04`, own app names. Never touches Codex's volume/apps.
Files are placed in the image at their SAME absolute paths as on the local machine, so the frozen runners run unchanged.
Only train/dev data is added; any path containing 'final' is refused.
Usage: APP=assay-lab-<stage> modal run lab.py::<entrypoint> ..."""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3")
# The V3 path guard is NOT installed here (driver 2026-12-04): guard.py denies ~/.modal.toml, which the Modal client must read to
# authenticate a launch. The spec itself asserts that no command names 'final' or '/sealed/' (mkspec_v3.py).
import modal

ROOT = "/workspace/participant/halo-assay-investigator"
APP = os.environ.get("APP", "assay-lab-dec04")
app = modal.App(APP)
volume = modal.Volume.from_name("assay-lab-dec04", create_if_missing=True)
REV = "b968826d9c46dd6066d109eabc6255188de91218"
MODEL = "/vol/qwen3-8b"

FILES = [
    # growth (frozen env + Codex harness + data; train and dev only)
    "overnight_assay/chat.jinja", "overnight_assay/recipe.yaml",
    "overnight_assay/growth_stage0/growth.py", "overnight_assay/growth_stage0/model_dev.py",
    "overnight_assay/growth_stage0/train/sft.jsonl", "overnight_assay/growth_stage0/train/regular.jsonl",
    "overnight_assay/growth_stage0/train/hidden.jsonl",
    "overnight_assay/growth_stage0/dev/challenge.jsonl", "overnight_assay/growth_stage0/dev/regular.jsonl",
    "overnight_assay/growth_stage0/dev/hidden.jsonl",
    "assay_lab/growth_paraphrase_dev/data/dev/paraphrase.jsonl", "assay_lab/growth_paraphrase_dev/data/dev/hidden.jsonl",
    "assay_lab/eval/growth_base/run_growth_base.py", "assay_lab/eval/growth_base/chat_think.jinja",
    # Cell Painting (frozen env, runner, dev + train data)
    "assay_lab/cellpainting/code/fp8_patch.py", "assay_lab/cellpainting/code/plog.py",
    "assay_lab/cellpainting/code/run_base.py", "assay_lab/cellpainting/code/env.py", "assay_lab/cellpainting/code/menu.py",
    "assay_lab/cellpainting/cases/dev_public.jsonl", "assay_lab/cellpainting/cases/dev_hidden.jsonl",
    "assay_lab/cellpainting/cases/dev_para_public.jsonl", "assay_lab/cellpainting/cases/dev_para_hidden.jsonl",
    "assay_lab/cellpainting/cases/train_public.jsonl", "assay_lab/cellpainting/cases/train_hidden.jsonl",
    "assay_lab/cellpainting/data/items_dev.jsonl", "assay_lab/cellpainting/data/outputs_dev.json",
    "assay_lab/cellpainting/data/items_train.jsonl", "assay_lab/cellpainting/data/outputs_train.json",
    "assay_lab/cellpainting/runs/base_dev/subset_B.json",
    # evaluation runners from RUNNER_INTERFACE.md (other agent's; used unchanged)
    "assay_lab/eval/runner/loaders.py", "assay_lab/eval/runner/run_cp_eval.py", "assay_lab/eval/runner/run_growth_eval.py",
    "assay_lab/eval/runner/score_eval.py", "assay_lab/cellpainting/code/baselines.py", "assay_lab/cellpainting/code/proofs.py",
    # Cell Painting SFT rows (train only)
    "assay_lab/cellpainting/sft/sft_singleturn.jsonl", "assay_lab/cellpainting/sft/rows_meta.jsonl",
    "assay_lab/cellpainting/sft/executor_variant/sft_singleturn.jsonl", "assay_lab/cellpainting/sft/executor_variant/rows_meta.jsonl",
]
EXTRA = [f for f in os.environ.get("EXTRA_FILES", "").split(",") if f]
MINE = ["assay_lab/modal/" + f for f in ("train_halo.py", "unmerged.py", "halo_dump_sft.py", "vllm_gen.py", "probe.py", "compat.py")
        if (Path(ROOT) / "assay_lab/modal" / f).exists()]

image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
for rel in FILES + EXTRA + MINE:
    assert "final" not in rel, rel
    p = Path(ROOT) / rel
    assert p.is_file() and p.stat().st_size > 0, f"required file missing or empty: {p}"
    image = image.add_local_file(p, str(p))

ENV = dict(HF_HUB_OFFLINE="1", WANDB_DISABLED="true", TOKENIZERS_PARALLELISM="false", HF_HOME="/tmp/hf",
           OMP_NUM_THREADS="4", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")


def _record(kind, label, t0, gpu, extra=None):
    rec = {"kind": kind, "label": label, "gpu": gpu, "wall_s": round(time.time() - t0, 1), "start": t0, "end": time.time(),
           "task_id": os.environ.get("MODAL_TASK_ID"), **(extra or {})}
    d = Path("/vol/spend"); d.mkdir(parents=True, exist_ok=True)
    (d / f"{kind}_{label}_{int(t0)}.json").write_text(json.dumps(rec))
    volume.commit()
    return rec


@app.function(image=image, cpu=2, memory=4096, timeout=600, volumes={"/vol": volume})
def inspect():
    import subprocess
    out = {}
    out["pip"] = subprocess.run("pip list 2>/dev/null | grep -i -E '^(torch|transformers|peft|trl|vllm|accelerate|flash|datasets|huggingface|liger) '",
                                shell=True, capture_output=True, text=True).stdout
    out["grep"] = subprocess.run("cd /workspace && ls && grep -rn -E 'train_on_completions_only|assistant_message_template' --include=*.py . | head -60",
                                 shell=True, capture_output=True, text=True).stdout
    return out


@app.function(image=image, cpu=2, memory=4096, timeout=600, volumes={"/vol": volume})
def dump_src(paths: list):
    import hashlib
    out = {}
    for rel in paths:
        p = Path("/workspace") / rel
        out[rel] = p.read_text() if p.is_file() else None
    for f in ("tokenizer.json", "tokenizer_config.json", "config.json", "generation_config.json"):
        out["sha:" + f] = hashlib.sha256((Path(MODEL) / f).read_bytes()).hexdigest()
    return out


@app.function(image=image, cpu=4, memory=8192, timeout=1800, volumes={"/vol": volume})
def download():
    os.environ.pop("HF_HUB_OFFLINE", None)
    from huggingface_hub import snapshot_download
    t0 = time.time()
    p = Path(MODEL)
    if not (p / "DONE").exists():
        snapshot_download("Qwen/Qwen3-8B", revision=REV, local_dir=MODEL, token=False,
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json", "tokenizer*"])
        (p / "DONE").write_text(REV)
        volume.commit()
    files = sorted((f.name, f.stat().st_size) for f in p.iterdir() if f.is_file())
    _record("download", "qwen3-8b", t0, None)
    return {"files": files, "seconds": round(time.time() - t0, 1)}


def _run(cmd, limit, cwd, logf, stall=600, extra_env=None):
    import selectors, signal, subprocess, sys
    cmd = [sys.executable if c == "PY" else c for c in cmd]
    print("Starting", cmd, flush=True)
    logf.write(f"\n=== {time.strftime('%H:%M:%S')} {cmd}\n".encode()); logf.flush()
    start = last = time.monotonic()
    env = dict(os.environ, **(extra_env or {}))
    with subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True, env=env) as proc:
        try:
            with selectors.DefaultSelector() as sel:
                sel.register(proc.stdout, selectors.EVENT_READ)
                while True:
                    if sel.select(timeout=5):
                        block = os.read(proc.stdout.fileno(), 65536)
                        if not block:
                            break
                        sys.stdout.buffer.write(block); sys.stdout.buffer.flush()
                        logf.write(block); logf.flush()
                        last = time.monotonic()
                    if time.monotonic() - start > limit or time.monotonic() - last > stall:
                        raise TimeoutError(f"Timed out ({limit}s) or stalled ({stall}s): {cmd}")
            rc = proc.wait(timeout=60)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL); proc.wait()
    return rc, round(time.monotonic() - start, 1)


@app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=28800, volumes={"/vol": volume}, retries=0,
              scaledown_window=2)
def gpu_job(label, spec):
    return job_body(label, spec)


def job_body(label, spec):
    """spec: list of {"cmd": [...], "limit": seconds, "cwd": dir, "continue_on_error": bool}. One H100, sequential commands."""
    import threading
    os.environ.update(ENV)
    t0 = time.time()
    Path("/vol/logs").mkdir(parents=True, exist_ok=True)
    stop = threading.Event()

    def committer():
        while not stop.wait(90):
            try:
                volume.commit()
            except Exception as e:  # noqa: BLE001
                print("commit failed", e, flush=True)
    threading.Thread(target=committer, daemon=True).start()
    steps = []
    try:
        with open(f"/vol/logs/{label}.log", "ab") as logf:
            for item in spec:
                try:
                    rc, secs = _run(item["cmd"], item.get("limit", 1800), item.get("cwd", "/tmp"), logf, item.get("stall", 600), item.get("env"))
                except Exception as e:  # noqa: BLE001
                    rc, secs = repr(e), None
                steps.append({"cmd": item["cmd"], "rc": rc, "seconds": secs})
                print("STEP", json.dumps(steps[-1]), flush=True)
                if rc != 0 and not item.get("continue_on_error"):
                    break
    finally:
        stop.set()
        rec = _record("gpu", label, t0, "H100", {"steps": steps})
    return rec


@app.local_entrypoint()
def job(label: str, spec: str):
    rec = gpu_job.remote(label, json.loads(Path(spec).read_text()))
    print("JOB_RESULT", json.dumps(rec), flush=True)


@app.local_entrypoint()
def src(paths: str, out: str):
    res = dump_src.remote(paths.split(","))
    Path(out).mkdir(parents=True, exist_ok=True)
    for k, v in res.items():
        if k.startswith("sha:"):
            print(k, v)
        elif v is not None:
            (Path(out) / k.replace("/", "__")).write_text(v)
        else:
            print("missing", k)


@app.local_entrypoint()
def setup():
    a = inspect.spawn()
    b = download.spawn()
    print(json.dumps(a.get(), indent=1))
    print(json.dumps(b.get(), indent=1))
