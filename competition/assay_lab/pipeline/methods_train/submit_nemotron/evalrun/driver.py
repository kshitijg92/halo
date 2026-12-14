"""In-container driver for the ft-nemotron eval runs E1/E2 (lane build-nemotron-evalrun). Stdlib only.

One job is one model and a list of seeds, all on one server:
  1. Refuse to start if <out_root>/<label>/job_summary.json or any seed_<N>/result.json already exists (no overwrite).
  2. Check eval_pkg (vendor + data pins) before paying for a model load.
  3. Start the server and send its output to <out>/server.log (a file, never a pipe). On GPU the server is vLLM 0.32's
     `vllm serve`, using the README_EVAL launch line plus --host/--port. In tests it is eval_pkg's fake replay server.
  4. Poll /v1/models until it lists the model (ready_timeout_s, default 1800 s). If the server exits first, the timeout passes,
     or the server lists a different model, write the log tail to <out>/server_log_tail.txt, record it and stop.
  5. Run eval_pkg/server_parity.py --n parity_n (default 10). The result is recorded; it stops the seeds only if the job sets
     stop_on_parity_mismatch.
  6. Per seed, run eval_pkg/run_eval.py --model M --server-url http://127.0.0.1:8000 --data <eval_pkg>/data --seed N
     --out <out>/seed_N, called as is. Keep its stdout JSON line, its exit code and its stderr (<out>/logs/). A failed seed is
     recorded and the next seed runs; there is no retry. A seed is not run if the server has died or too little time is left.
  7. Stop the server. Write <out>/job_summary.json, which is also rewritten and committed after every stage. In GPU mode, also
     write /vol/spend/gpu_evalrun_<label>_<t0>.json, which the spend guard counts.
CLI (local; no Modal):
  python3 -I -B driver.py --validate JOB.json --mode gpu|cputest   prints the label (exit 4 if the job is refused)
  python3 -I -B driver.py --list-files gpu|cputest                 the files the image gets (refuses final / sealed paths)
  python3 -I -B driver.py --check-pkg                              eval_pkg vendor/data check + hashes (exit 2 on failure)
  python3 -I -B driver.py --launch-meta JOB.json --mode M           the metadata the spawn entrypoint records"""
import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent                      # .../submit_nemotron/evalrun (same absolute path in the image)
EVAL_PKG = HERE.parent / "eval_pkg"
REPLAY = HERE / "_local_do_not_ship" / "cputest_replay"     # CPU-test replay subset (holds NC text; CPU image only)
REPLAY_FILES = {"p1_prompts": "p1_prompts.jsonl", "p1_gen": "p1_gen.jsonl", "p2_prompts": "p2_prompts.jsonl",
                "p2_gen": "p2_gen.jsonl"}
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
APP_NAME = {"gpu": "assay-lab-evalrun", "cputest": "assay-lab-evalrun-cpu-test"}   # prefix assay-lab: the spend guard sees it
GPU = "H100:2"
VOLUME = "assay-lab-dec04"
VOL_OUT = Path("/vol/out/submit_nemotron")
VOL_SPEND = Path("/vol/spend")
# the fixed E1/E2 models and seeds (DEVIATION_E2_2026-12-08.md); anything else is refused
MODELS = {"/vol/runs/METHODS_lightning_r3_s20261215/checkpoint-66": "ours",
          "/vol/nemotron-3.5-lightning-30b-a3b-bf16": "base"}
SEEDS = (20261214, 1, 2, 3)
PORT = 8000
CONTAINER_TIMEOUT_S = {"gpu": 10800, "cputest": 900}
RESERVE_S = {"gpu": 600, "cputest": 90}                     # internal deadline = start + timeout - reserve
MIN_SEED_S = {"gpu": 600, "cputest": 60, "local": 2}       # a seed is not started with less time than this left
DEFAULTS = {"ready_timeout_s": 1800, "seed_limit_s": 1800, "parity_n": 10, "stop_on_parity_mismatch": False}
# seed_limit_s 30 min: a normal seed takes <= ~20 min even with a slow Europe PMC (CPU test: NC fetch 10.7 min); a stuck seed
# (Europe PMC outage, wedged server) then costs at most 30 min of H100:2 per seed
# README_EVAL launch line = run_gen_student.py's LLM(...) engine settings in the one-time test (bf16, max length 32768, 0.90 memory,
# prefix caching, TP2, trust-remote-code, float32 Mamba SSM cache). No --reasoning-parser, no --served-model-name.
ENGINE_ARGS = (("--tensor-parallel-size", "2"), ("--trust-remote-code", None), ("--mamba-ssm-cache-dtype", "float32"),
               ("--dtype", "bfloat16"), ("--max-model-len", "32768"), ("--gpu-memory-utilization", "0.90"),
               ("--enable-prefix-caching", None))
# lab_vllm_server.py ran `vllm serve` 0.32.0 in this image with V1 multiprocessing on (the image env sets it to 0 for offline LLM)
SERVER_ENV_GPU = {"VLLM_ENABLE_V1_MULTIPROCESSING": "1"}
MODEL_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
               "chat_template.jinja")
LABEL_RE = re.compile(r"^[a-z0-9][a-z0-9_]{0,47}$")
JOB_KEYS = ("label", "role", "model", "seeds", "server_seed", "ready_timeout_s", "seed_limit_s", "parity_n",
            "stop_on_parity_mismatch", "note")
TEST_KEYS = ("run_eval_extra",)                              # CPU test / local tests only; refused for GPU jobs
EXTRA_FLAGS = {"--limit": "int", "--no-nc": None, "--nc-xml-dir": "path", "--concurrency": "int"}
KIND = "evalrun_job_summary"


class JobError(ValueError):
    pass


def bad_path(s):
    s = str(s)
    return "final" in s.lower() or "/sealed/" in s or s.startswith("sealed/") or s == "sealed"


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def now_iso(t=None):
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(t))


# ----------------------------------------------------------------------------------------------------------------- job checks
def _extra(x):
    if not isinstance(x, list) or any(not isinstance(v, str) for v in x):
        raise JobError("run_eval_extra must be a list of strings")
    i = 0
    while i < len(x):
        f = x[i]
        if f not in EXTRA_FLAGS:
            raise JobError(f"run_eval_extra: {f!r} not allowed (allowed: {sorted(EXTRA_FLAGS)})")
        kind = EXTRA_FLAGS[f]
        if kind is None:
            i += 1
            continue
        if i + 1 >= len(x):
            raise JobError(f"run_eval_extra: {f} needs a value")
        v = x[i + 1]
        if kind == "int" and not re.fullmatch(r"[1-9][0-9]{0,5}", v):
            raise JobError(f"run_eval_extra: {f} {v!r} is not a positive integer")
        if kind == "path" and bad_path(v):
            raise JobError(f"run_eval_extra: refusing path {v!r}")
        i += 2
    return list(x)


def validate_job(job, mode):
    """Return the job with defaults filled in, or raise JobError. mode: gpu (production), cputest, local (unit tests).
    Idempotent: a validated job validates again unchanged (spawn_job, modal_body and run_job each validate). In gpu mode the
    test-only key run_eval_extra is accepted only as the empty list that validation itself fills in."""
    if mode not in ("gpu", "cputest", "local"):
        raise JobError(f"bad mode {mode!r}")
    if not isinstance(job, dict):
        raise JobError("the job must be a JSON object")
    allowed = set(JOB_KEYS) | (set(TEST_KEYS) if mode != "gpu" else set())
    if mode == "gpu" and job.get("run_eval_extra", None) == []:
        allowed.add("run_eval_extra")
    unknown = sorted(set(job) - allowed)
    if unknown:
        raise JobError(f"keys not allowed in mode {mode}: {unknown}")
    blob = json.dumps(job)
    if "final" in blob.lower() or "/sealed/" in blob:
        raise JobError("the job mentions 'final' or '/sealed/': refused")
    label = job.get("label")
    if not isinstance(label, str) or not LABEL_RE.match(label):
        raise JobError(f"label {label!r} must match {LABEL_RE.pattern}")
    if mode == "cputest" and not label.startswith("cputest_"):
        raise JobError("a CPU-test label must start with cputest_")
    if mode == "gpu" and label.startswith("cputest"):
        raise JobError("a GPU job label must not start with cputest")
    model = job.get("model")
    if model not in MODELS:
        raise JobError(f"model {model!r} is not one of the fixed E1/E2 models {sorted(MODELS)}")
    if job.get("role") != MODELS[model]:
        raise JobError(f"role must be {MODELS[model]!r} for {model}")
    seeds = job.get("seeds")
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int for s in seeds):
        raise JobError("seeds must be a non-empty list of integers")
    if len(set(seeds)) != len(seeds):
        raise JobError(f"duplicate seeds {seeds}")
    off = [s for s in seeds if s not in SEEDS]
    if off:
        raise JobError(f"seeds {off} are not among the fixed seeds {list(SEEDS)}")
    out = dict(DEFAULTS)
    out.update(job)
    out.setdefault("server_seed", seeds[0])
    if type(out["server_seed"]) is not int:
        raise JobError("server_seed must be an integer")
    for k, lo, hi in (("ready_timeout_s", 1, 3600), ("seed_limit_s", 1, 10800)):
        if type(out[k]) not in (int, float) or not lo <= out[k] <= hi:
            raise JobError(f"{k} must be a number in [{lo}, {hi}]")
    if type(out["parity_n"]) is not int or not 0 <= out["parity_n"] <= 50:
        raise JobError("parity_n must be an integer in [0, 50]")
    if type(out["stop_on_parity_mismatch"]) is not bool:
        raise JobError("stop_on_parity_mismatch must be true or false")
    out["run_eval_extra"] = _extra(job.get("run_eval_extra", []))
    return out


# ---------------------------------------------------------------------------------------------------------- files and hashes
def _pkg_walk():
    """eval_pkg minus _local_do_not_ship/ and bytecode; any other path holding 'final' or a sealed part is refused."""
    files = []
    for root, dirs, names in os.walk(EVAL_PKG):
        rel_root = Path(root).relative_to(EVAL_PKG)
        dirs[:] = sorted(d for d in dirs if not (rel_root == Path(".") and d == "_local_do_not_ship") and d != "__pycache__")
        for d in dirs:
            if bad_path((rel_root / d).as_posix()) or d == "sealed":
                raise JobError(f"refusing directory {Path(root) / d}")
        for n in sorted(names):
            p = Path(root) / n
            if n.endswith(".pyc"):
                continue
            if bad_path((rel_root / n).as_posix()):
                raise JobError(f"refusing file {p}")
            files.append(p)
    return files


def image_files(mode):
    """Absolute paths the image gets, each at its same absolute path: eval_pkg (minus _local_do_not_ship/), this driver, and in
    cputest mode the replay subset."""
    if mode not in ("gpu", "cputest"):
        raise JobError(f"bad mode {mode!r}")
    files = _pkg_walk() + [HERE / "driver.py"]
    if mode == "cputest":
        files += [REPLAY / f for f in REPLAY_FILES.values()]
    for p in files:
        if bad_path(p.relative_to(HERE.parent).as_posix()):
            raise JobError(f"refusing {p}")
        if not p.is_file():
            raise JobError(f"missing file {p}")
    return files


def pkg_hashes():
    tree, n = hashlib.sha256(), 0
    for p in _pkg_walk():
        tree.update(f"{p.relative_to(EVAL_PKG).as_posix()}\0{sha_file(p)}\n".encode())
        n += 1
    return {"VENDOR.sha256": sha_file(EVAL_PKG / "methods_eval/vendor/VENDOR.sha256"),
            "DATA.sha256": sha_file(EVAL_PKG / "methods_eval/DATA.sha256"),
            "run_eval.py": sha_file(EVAL_PKG / "run_eval.py"), "server_parity.py": sha_file(EVAL_PKG / "server_parity.py"),
            "eval_pkg_tree": tree.hexdigest(), "eval_pkg_files": n, "driver.py": sha_file(HERE / "driver.py")}


def check_pkg():
    """eval_pkg's own vendor and data checks (the ones run_eval.py starts with), done once before the model load."""
    if str(EVAL_PKG) not in sys.path:
        sys.path.insert(0, str(EVAL_PKG))
    from methods_eval import data, shim  # noqa: PLC0415
    listed = shim.verify_vendor()
    d = data.load(EVAL_PKG / "data")
    return {"vendor_files": len(listed), "claims": len(d["claims"]), "open_prompts": len(d["open"]), "nc_claims": len(d["nc"]),
            "data_sha256": d["sha256"]}


def model_info(path):
    p = Path(path)
    info = {"path": str(p), "exists": p.is_dir()}
    if not p.is_dir():
        return info
    info["files"] = {f: {"sha256": sha_file(p / f), "bytes": (p / f).stat().st_size} for f in MODEL_FILES if (p / f).is_file()}
    st = sorted(p.glob("*.safetensors"))
    info["safetensors"] = {"n": len(st), "bytes": sum(x.stat().st_size for x in st)}
    info["has_resume_adapter_dir"] = (p / "resume_adapter").is_dir()
    return info


def launch_meta(job, mode, job_path=None, job_text=None):
    return {"app_name": APP_NAME[mode], "mode": mode, "gpu": GPU if mode == "gpu" else None, "label": job["label"],
            "role": job["role"], "model": job["model"], "seeds": job["seeds"],
            "job_path": str(Path(job_path).resolve()) if job_path else None,
            "job_sha256": hashlib.sha256(job_text.encode()).hexdigest() if job_text is not None else None,
            "pkg_hashes": pkg_hashes(), "image_files": len(image_files(mode))}


def _pkg_version(name):
    try:
        import importlib.metadata as md  # noqa: PLC0415
        return md.version(name)
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------------------------------------------------------- server control
def vllm_argv(job, port):
    a = ["vllm", "serve", job["model"]]
    for k, v in ENGINE_ARGS:
        a += [k] if v is None else [k, v]
    return a + ["--seed", str(job["server_seed"]), "--host", "127.0.0.1", "--port", str(port)]


def fake_argv(python, replay=REPLAY, mode="raw", log_name="fake_server_requests.jsonl", out_dir=None, startup_delay_s=0):
    """eval_pkg's fake replay server in place of vLLM (CPU test and local tests). mode raw = vLLM with no reasoning parser."""
    def build(job, port):
        a = [python, "-I", "-B", str(EVAL_PKG / "tests/fake_vllm_server.py"), "--port", str(port), "--model", job["model"],
             "--seed", str(job["seeds"][0]), "--mode", mode, "--log", str(Path(out_dir or "/tmp") / log_name)]
        for k, f in REPLAY_FILES.items():
            a += [f"--{k.replace('_', '-')}", str(Path(replay) / f)]
        if startup_delay_s:
            a = ["/bin/sh", "-c", f'sleep {float(startup_delay_s)}; exec "$@"', "fake"] + a
        return a
    return build


def _get_json(url, timeout=10):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "batch-client/1.0"}), timeout=timeout) as r:
        return r.status, json.loads(r.read() or b"{}")


def wait_ready(base, model, proc, timeout_s, poll_s):
    t = time.monotonic()
    last = None
    while True:
        rc = proc.poll()
        if rc is not None:
            return {"state": "died", "exit_code": rc, "waited_s": round(time.monotonic() - t, 1), "last_error": last}
        try:
            code, body = _get_json(base + "/v1/models")
            ids = [m.get("id") for m in body.get("data", [])]
            if code == 200 and model in ids:
                return {"state": "ready", "waited_s": round(time.monotonic() - t, 1), "models": ids}
            if code == 200:
                return {"state": "wrong_model", "waited_s": round(time.monotonic() - t, 1), "models": ids}
            last = f"HTTP {code}"
        except Exception as e:  # noqa: BLE001  (connection refused while the model loads)
            last = f"{type(e).__name__}: {e}"[:300]
        if time.monotonic() - t > timeout_s:
            return {"state": "timeout", "waited_s": round(time.monotonic() - t, 1), "last_error": last}
        time.sleep(poll_s)


def _killpg(proc, sig):
    try:
        os.killpg(proc.pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def stop_server(proc, grace_s=60):
    """SIGTERM the server's process group, SIGKILL after grace_s; also sweeps leftover workers of a server that already exited."""
    if proc is None:
        return None
    if proc.poll() is None:
        _killpg(proc, signal.SIGTERM)
        try:
            proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            _killpg(proc, signal.SIGKILL)
            proc.wait()
    _killpg(proc, signal.SIGKILL)
    return proc.returncode


def tail_lines(path, n=200, max_bytes=262144):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            return f.read().decode("utf-8", "replace").splitlines()[-n:]
    except OSError as e:
        return [f"<cannot read {path}: {e}>"]


def scan_server_log(path):
    """Counts the coordinator needs on the first live run: request fields vLLM ignored, errors, the non-default engine args line."""
    res = {"ignored_field_lines": 0, "ignored_field_samples": [], "traceback_lines": 0, "error_lines": 0,
           "non_default_args_line": None, "lines": 0}
    try:
        with open(path, "rb") as f:
            for raw in f:
                s = raw.decode("utf-8", "replace").rstrip("\n")
                res["lines"] += 1
                if "but ignored" in s:
                    res["ignored_field_lines"] += 1
                    if len(res["ignored_field_samples"]) < 3 and s[-400:] not in res["ignored_field_samples"]:
                        res["ignored_field_samples"].append(s[-400:])
                if "Traceback (most recent call last)" in s:
                    res["traceback_lines"] += 1
                if " ERROR " in s or s.startswith("ERROR"):
                    res["error_lines"] += 1
                if res["non_default_args_line"] is None and "non-default args" in s:
                    res["non_default_args_line"] = s[-2000:]
    except OSError as e:
        res["error"] = str(e)
    return res


# ------------------------------------------------------------------------------------------------------------------ the steps
def run_proc(argv, stdout_path, stderr_path, limit_s, cwd, env=None):
    t = time.monotonic()
    timed_out = False
    with open(stdout_path, "wb") as fo, open(stderr_path, "wb") as fe:
        p = subprocess.Popen(argv, stdout=fo, stderr=fe, stdin=subprocess.DEVNULL, cwd=cwd, start_new_session=True, env=env)
        try:
            p.wait(timeout=limit_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            _killpg(p, signal.SIGTERM)
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                _killpg(p, signal.SIGKILL)
                p.wait()
    return p.returncode, timed_out, round(time.monotonic() - t, 1)


def _one_json_line(path):
    try:
        lines = [x for x in Path(path).read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()]
    except OSError:
        return None, 0
    if len(lines) != 1:
        return None, len(lines)
    try:
        v = json.loads(lines[0])
        return (v if isinstance(v, dict) else None), 1
    except ValueError:
        return None, 1


def _stderr_tail(path, n=40, cap=4000):
    s = "\n".join(tail_lines(path, n))
    return s[-cap:]


def run_parity(job, cfg, out, base):
    d = out / "parity"
    d.mkdir(parents=True, exist_ok=True)
    argv = [cfg.python, "-I", "-B", str(cfg.eval_pkg / "server_parity.py"), "--server-url", base, "--model", job["model"],
            "--tokenizer", job["model"], "--trust-remote-code", "--n", str(job["parity_n"]), "--data", str(cfg.eval_pkg / "data"),
            "--report", str(d / "server_parity_report.json")]
    rc, timed_out, wall = run_proc(argv, d / "stdout.txt", d / "stderr.txt", cfg.parity_timeout_s, str(d))
    line, nlines = _one_json_line(d / "stdout.txt")
    rec = {"argv": argv, "exit_code": rc, "timed_out": timed_out, "wall_s": wall, "match": rc == 0 and not timed_out,
           "summary": line}
    if not rec["match"]:
        rec["stderr_tail"] = _stderr_tail(d / "stderr.txt", 25, 3000)
    return rec


SEED_FIELDS = ("f1", "f1_ci95", "tp", "fp", "fn", "invalid", "n", "n_papers", "n_out_of_scope", "precision", "recall",
               "accuracy", "mean_new_tokens", "n_with_tokens", "retries", "partial", "server_reply_mode", "elapsed_s", "open", "nc")


def seed_record(seed, rc, timed_out, wall, so, se, seed_out, argv):
    rec = {"seed": seed, "exit_code": rc, "timed_out": timed_out, "wall_s": wall, "out_dir": str(seed_out), "argv": argv}
    line, nlines = _one_json_line(so)
    rec["stdout_lines"] = nlines
    if rc == 0 and not timed_out and line is not None:
        rec["status"] = "ok"
        for k in SEED_FIELDS:
            rec[k] = line.get(k)
        nc = line.get("nc") or {}
        rs = nc.get("rebuild_status")
        rec["nc_rebuilt"] = rs.get("ok", 0) if isinstance(rs, dict) else None
        rec["nc_expected"] = nc.get("n_expected")
        rec["nc_excluded_claim_ids"] = nc.get("excluded_claim_ids")
        rec["stdout_line"] = line
    else:
        rec["status"] = "failed"
        rec["reason"] = f"timed out after {wall} s (seed limit)" if timed_out else (
            f"exit {rc}" + ("" if line is not None or rc != 0 else " but no single JSON line on stdout"))
        rec["stderr_tail"] = _stderr_tail(se)
    try:                                                     # details the coordinator checks on the first live run
        r = json.loads((Path(seed_out) / "result.json").read_text())
        rec["prompt_opens_think"] = r.get("prompt_opens_think")
        rec["served_models"] = r.get("served_models")
    except (OSError, ValueError):
        pass
    try:
        err = Path(se).read_text(encoding="utf-8", errors="replace")
        rec["stderr_counts"] = {"context_cap": err.count("[client] context cap"), "client_http_retry": err.count("[client] HTTP"),
                                "model_not_listed_warning": err.count("not in the server's /v1/models"),
                                "server_failure": err.count("SERVER FAILURE")}
    except OSError:
        pass
    try:
        preds = [json.loads(x) for x in (Path(seed_out) / "preds_extract.jsonl").read_text().split("\n") if x.strip()]
        rec["preds_counts"] = {"finish": dict(Counter(str(p.get("finish")) for p in preds)),
                               "attempt_used": dict(Counter(str(p.get("attempt_used")) for p in preds)),
                               "pred": dict(Counter(str(p.get("pred")) for p in preds))}
    except (OSError, ValueError):
        pass
    return rec


def run_seed(job, seed, cfg, out, base, limit_s):
    d = out / f"seed_{seed}"
    argv = [cfg.python, "-I", "-B", str(cfg.eval_pkg / "run_eval.py"), "--model", job["model"], "--server-url", base,
            "--data", str(cfg.eval_pkg / "data"), "--seed", str(seed), "--out", str(d)] + list(job["run_eval_extra"])
    so, se = out / "logs" / f"seed_{seed}.stdout.txt", out / "logs" / f"seed_{seed}.stderr.txt"
    rc, timed_out, wall = run_proc(argv, so, se, limit_s, str(out))
    return seed_record(seed, rc, timed_out, wall, so, se, d, argv)


def not_run(seed, reason):
    return {"seed": seed, "status": "not_run", "exit_code": None, "reason": reason}


# ------------------------------------------------------------------------------------------------------------------- the job
class Cfg:
    def __init__(self, mode, out_root, python=None, eval_pkg=EVAL_PKG, spend_dir=None, commit=None, deadline=None,
                 server_argv=None, server_env=None, port=PORT, ready_poll_s=5.0, commit_every_s=90.0, min_seed_s=None,
                 parity_timeout_s=300, server_stop_grace_s=60, hooks=None, meta=None, t0=None, server_cwd="/tmp"):
        self.mode, self.out_root, self.python = mode, Path(out_root), python or sys.executable
        self.eval_pkg, self.spend_dir, self.commit = Path(eval_pkg), (Path(spend_dir) if spend_dir else None), commit
        self.t0 = t0 or time.time()
        self.deadline = deadline if deadline is not None else self.t0 + 10 ** 7
        self.server_argv = server_argv or vllm_argv
        self.server_env = dict(server_env or {})
        self.port, self.ready_poll_s, self.commit_every_s = port, ready_poll_s, commit_every_s
        self.min_seed_s = MIN_SEED_S.get(mode, 2) if min_seed_s is None else min_seed_s
        self.parity_timeout_s, self.server_stop_grace_s = parity_timeout_s, server_stop_grace_s
        self.hooks, self.meta, self.server_cwd = hooks or {}, meta, server_cwd


def run_job(job, cfg):
    """Run one job; always returns the summary dict (status ok / partial / failed / server_died / ready_timeout /
    server_wrong_model / pkg_check_failed / error / refused)."""
    t0 = cfg.t0
    job = validate_job(job, cfg.mode)
    label = job["label"]
    out = cfg.out_root / label
    if bad_path(out):
        raise JobError(f"refusing output path {out}")
    existing = (["job_summary.json"] if (out / "job_summary.json").exists() else []) + [
        f"seed_{s}/result.json" for s in job["seeds"] if (out / f"seed_{s}" / "result.json").exists()]
    if existing:     # never overwrite: a re-run uses a new label
        return {"kind": KIND, "label": label, "mode": cfg.mode, "status": "refused",
                "reason": f"outputs already exist under {out}: {existing}; use a new label for a re-run"}
    (out / "logs").mkdir(parents=True, exist_ok=True)
    base = f"http://127.0.0.1:{cfg.port}"
    S = {"kind": KIND, "label": label, "role": job["role"], "mode": cfg.mode, "model": job["model"],
         "served_model_name": job["model"], "seeds_requested": job["seeds"], "status": "running", "out_dir": str(out),
         "started_at": now_iso(t0), "started_epoch": t0, "task_id": os.environ.get("MODAL_TASK_ID"), "job": job,
         "launch_meta": cfg.meta, "server_url": base, "server": {}, "parity": None, "seeds": []}
    lock = threading.Lock()

    def commit():
        if cfg.commit is None:
            return
        with lock:
            try:
                cfg.commit()
            except Exception as e:  # noqa: BLE001
                print("volume commit failed:", repr(e), flush=True)

    def save():
        S["updated_at"] = now_iso()
        text = json.dumps(S, indent=1, default=str) + "\n"
        tmp = out / "job_summary.json.tmp"
        try:
            tmp.write_text(text)
            os.replace(tmp, out / "job_summary.json")
        except OSError:
            (out / "job_summary.json").write_text(text)
        commit()

    stop = threading.Event()

    def committer():
        while not stop.wait(cfg.commit_every_s):
            commit()
    threading.Thread(target=committer, daemon=True).start()
    st = {"proc": None, "slog": None, "tail_done": False}

    def capture_tail(why):
        if st["tail_done"]:
            return
        st["tail_done"] = True
        if st["slog"] is not None:
            st["slog"].flush()
        lines = tail_lines(out / "server.log", 200)
        (out / "server_log_tail.txt").write_text(f"# {why}\n" + "\n".join(lines) + "\n")
        S["server"]["log_tail_reason"] = why
        S["server"]["log_tail"] = lines[-80:]

    def rest_not_run(reason):
        done = {r["seed"] for r in S["seeds"]}
        S["seeds"] += [not_run(s, reason) for s in job["seeds"] if s not in done]

    try:
        try:
            S["pkg_check"] = check_pkg()
        except Exception as e:  # noqa: BLE001
            S["pkg_check"] = {"error": f"{type(e).__name__}: {e}"[:1000]}
            S["status"] = "pkg_check_failed"
            rest_not_run("eval_pkg vendor/data check failed before the server start")
            return S
        S["hashes"] = pkg_hashes()
        if cfg.meta and cfg.meta.get("pkg_hashes"):
            S["hashes_equal_launch"] = cfg.meta["pkg_hashes"] == S["hashes"]
        S["model_files"] = model_info(job["model"])
        S["vllm_package_version"] = _pkg_version("vllm")
        argv = cfg.server_argv(job, cfg.port)
        S["server"].update(argv=argv, env_overrides=cfg.server_env, engine_args={k.lstrip("-"): v for k, v in ENGINE_ARGS},
                           server_seed=job["server_seed"], log=str(out / "server.log"))
        save()
        st["slog"] = open(out / "server.log", "ab")  # noqa: SIM115
        t_srv = time.time()
        st["proc"] = subprocess.Popen(argv, stdout=st["slog"], stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                      start_new_session=True, cwd=cfg.server_cwd, env=dict(os.environ, **cfg.server_env))
        S["server"]["started_at"] = now_iso(t_srv)
        rd = wait_ready(base, job["model"], st["proc"], job["ready_timeout_s"], cfg.ready_poll_s)
        S["server"]["ready"] = rd
        if rd["state"] != "ready":
            S["status"] = {"died": "server_died", "timeout": "ready_timeout", "wrong_model": "server_wrong_model"}[rd["state"]]
            capture_tail(f"server not ready: {rd['state']} after {rd['waited_s']} s"
                         + (f" (exit {rd.get('exit_code')})" if rd["state"] == "died" else ""))
            rest_not_run(f"server not ready ({rd['state']})")
            return S
        try:
            S["server"]["version_endpoint"] = _get_json(base + "/version")[1].get("version")
        except Exception as e:  # noqa: BLE001
            S["server"]["version_endpoint"] = None
            S["server"]["version_endpoint_error"] = f"{type(e).__name__}: {e}"[:200]
        if "after_ready" in cfg.hooks:
            cfg.hooks["after_ready"](st["proc"])
        save()
        gate = False
        if job["parity_n"] > 0:
            S["parity"] = run_parity(job, cfg, out, base)
            gate = job["stop_on_parity_mismatch"] and not S["parity"]["match"]
            save()
        for seed in job["seeds"]:
            if gate:
                rec = not_run(seed, "server_parity mismatch and stop_on_parity_mismatch is set")
            elif st["proc"].poll() is not None:
                capture_tail(f"server exited with {st['proc'].returncode} during the job")
                rec = not_run(seed, f"server exited with {st['proc'].returncode} before this seed")
            else:
                left = cfg.deadline - time.time()
                if left < cfg.min_seed_s:
                    rec = not_run(seed, f"only {left:.0f} s left before the internal deadline (minimum {cfg.min_seed_s} s)")
                else:
                    rec = run_seed(job, seed, cfg, out, base, min(job["seed_limit_s"], left))
                    if rec["status"] != "ok" and st["proc"].poll() is not None:
                        capture_tail(f"server exited with {st['proc'].returncode} during seed {seed}")
                        rec["server_exited"] = st["proc"].returncode
            S["seeds"].append(rec)
            save()
            if "after_seed" in cfg.hooks:
                cfg.hooks["after_seed"](seed, st["proc"])
        n_ok = sum(r["status"] == "ok" for r in S["seeds"])
        S["status"] = "ok" if n_ok == len(job["seeds"]) else ("partial" if n_ok else "failed")
        return S
    except Exception as e:  # noqa: BLE001
        S["status"] = "error"
        S["error"] = f"{type(e).__name__}: {e}"[:2000]
        rest_not_run(f"job error: {type(e).__name__}")
        return S
    finally:
        proc = st["proc"]
        if proc is not None:
            alive = proc.poll() is None
            S["server"]["alive_at_end"] = alive
            S["server"]["exit_code"] = stop_server(proc, cfg.server_stop_grace_s)
            S["server"]["stopped_by_driver"] = alive
        if st["slog"] is not None:
            st["slog"].close()
            S["server"]["log_scan"] = scan_server_log(out / "server.log")
        S["f1_by_seed"] = {str(r["seed"]): r.get("f1") for r in S["seeds"]}
        t1 = time.time()
        S["ended_at"], S["wall_s"] = now_iso(t1), round(t1 - t0, 1)
        if cfg.spend_dir is not None:          # GPU jobs only: the spend guard globs spend/gpu_*.json
            try:
                cfg.spend_dir.mkdir(parents=True, exist_ok=True)
                rec = {"kind": "gpu", "label": f"evalrun_{label}", "gpu": GPU, "gpu_count": 2, "wall_s": S["wall_s"],
                       "start": t0, "end": t1, "task_id": os.environ.get("MODAL_TASK_ID"), "status": S["status"]}
                (cfg.spend_dir / f"gpu_evalrun_{label}_{int(t0)}.json").write_text(json.dumps(rec))
                S["spend_record"] = str(cfg.spend_dir / f"gpu_evalrun_{label}_{int(t0)}.json")
            except Exception as e:  # noqa: BLE001
                S["spend_record_error"] = repr(e)
        stop.set()
        save()


def modal_body(job, mode, commit, meta=None):
    """Body of both Modal functions (lab_evalrun.py). gpu: vLLM on H100:2; cputest: the fake replay server in place of vLLM."""
    t0 = time.time()
    job = validate_job(job, mode)
    if mode == "gpu":
        cfg = Cfg(mode, VOL_OUT, spend_dir=VOL_SPEND, commit=commit, t0=t0,
                  deadline=t0 + CONTAINER_TIMEOUT_S[mode] - RESERVE_S[mode], server_argv=vllm_argv, server_env=SERVER_ENV_GPU,
                  meta=meta)
    elif mode == "cputest":
        out_dir = VOL_OUT / "_cputest" / job["label"]
        cfg = Cfg(mode, VOL_OUT / "_cputest", spend_dir=None, commit=commit, t0=t0,
                  deadline=t0 + CONTAINER_TIMEOUT_S[mode] - RESERVE_S[mode],
                  server_argv=fake_argv(sys.executable, REPLAY, "raw", out_dir=out_dir), meta=meta, parity_timeout_s=300,
                  server_stop_grace_s=10)
    else:
        raise JobError(f"bad mode {mode!r}")
    S = run_job(job, cfg)
    print("EVALRUN_SUMMARY", json.dumps({k: S.get(k) for k in ("label", "status", "f1_by_seed", "wall_s")}), flush=True)
    return S


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--validate", metavar="JOB")
    ap.add_argument("--launch-meta", metavar="JOB")
    ap.add_argument("--mode", default="gpu", choices=["gpu", "cputest"])
    ap.add_argument("--list-files", metavar="MODE", choices=["gpu", "cputest"])
    ap.add_argument("--check-pkg", action="store_true")
    a = ap.parse_args(argv)
    try:
        if a.validate or a.launch_meta:
            path = a.validate or a.launch_meta
            if bad_path(Path(path).resolve()):
                raise JobError(f"refusing job path {path}")
            text = Path(path).read_text()
            job = validate_job(json.loads(text), a.mode)
            print(job["label"] if a.validate else json.dumps(launch_meta(job, a.mode, path, text)))
            return 0
        if a.list_files:
            print("\n".join(str(p) for p in image_files(a.list_files)))
            return 0
        if a.check_pkg:
            try:
                res = check_pkg()
            except Exception as e:  # noqa: BLE001
                print(f"eval_pkg check failed: {type(e).__name__}: {e}", file=sys.stderr)
                return 2
            print(json.dumps({"check": res, "hashes": pkg_hashes()}))
            return 0
    except (JobError, ValueError, OSError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 4
    ap.print_help()
    return 4


if __name__ == "__main__":
    sys.exit(main())
