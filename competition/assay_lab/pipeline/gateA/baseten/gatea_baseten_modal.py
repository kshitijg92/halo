"""Gate A frontier arm: Modal transport + local entrypoint (adapted copy of assay_lab/eval/references/baseten/panel_modal.py; that file
is not modified). Modal app `assay-lab-gatea-baseten`, CPU only. FOR THE COORDINATOR: not run by the build lane.

The driver, the sqlite ledger and every output run LOCALLY; the Modal function performs one HTTPS request per call with the provider
key and returns the scrubbed response. Nothing from the repo is uploaded except providers_gatea.py (the endpoint table). The key lives
only in the Modal secret `baseten-api-key`, is read inside the container, never printed, logged or returned; returned strings are
scrubbed for it. Generic User-Agent (batch-client/1.0). Only non-streaming POST /chat/completions with the allowed body keys.

Entrypoint (from this folder, with the Modal CLI's interpreter, isolated, no bytecode):
  PY=/workspace/participant/.local/share/uv/tools/modal/bin/python
  $PY -I -B -m modal run gatea_baseten_modal.py::gen --model deepseek-v4-pro --prompts ../prompts/phase1.jsonl --label fr_p1 \
      --out ../fetched_frontier --stop-usd 40 --run-id gatea1 [--limit 9]
Re-running the same command after an infrastructure failure replays settled requests from the ledger cache (not paid twice)."""
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
if modal.is_local():
    sys.path.insert(0, str(HERE))
from providers_gatea import PROVIDERS  # noqa: E402

APP_NAME = "assay-lab-gatea-baseten"
app = modal.App(APP_NAME)
image = modal.Image.debian_slim(python_version="3.11").add_local_python_source("providers_gatea")
BODY_KEYS = {"model", "messages", "max_tokens", "max_completion_tokens", "temperature", "seed", "reasoning_effort", "stream"}


def _scrub(text, token):
    if not isinstance(text, str) or not token:
        return text
    for frag in {token, token[:24], token[-24:], token[:16], token[-16:], token[:12], token[-12:]}:
        if len(frag) >= 10:
            text = text.replace(frag, "[REDACTED]")
    return text


def _http(provider, method, path, body, timeout_s):
    P = PROVIDERS[provider]
    token = os.environ.get(P["env_var"], "").strip()
    if not token:
        return {"status": None, "error": f"no {P['env_var']} in container"}
    if method != "POST" or path != "/chat/completions" or not isinstance(body, dict) or set(body) - BODY_KEYS or body.get("stream"):
        return {"status": None, "error": "refused: only non-streaming POST /chat/completions with the allowed body keys"}
    req = urllib.request.Request(P["base_url"] + path, method="POST", data=json.dumps(body).encode(),
                                 headers={P["auth_header"]: P["auth_prefix"] + token, "Content-Type": "application/json",
                                          "Accept": "application/json", "User-Agent": "batch-client/1.0"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            status, raw, hdrs = r.status, r.read(), r.headers
    except urllib.error.HTTPError as e:
        status, raw, hdrs = e.code, e.read(), e.headers
    except Exception as e:  # network / timeout: outcome unknown
        return {"status": None, "secs": round(time.time() - t0, 3), "error": _scrub(f"{type(e).__name__}: {e}"[:400], token)}
    keep = {}
    for k, v in (hdrs.items() if hdrs is not None else []):
        kl = k.lower()
        if kl.startswith("x-ratelimit") or kl in ("retry-after", "content-type"):
            keep[kl] = _scrub(v, token)
    return {"status": status, "secs": round(time.time() - t0, 3), "headers": keep, "text": _scrub(raw.decode("utf-8", "replace"), token)[:4_000_000]}


@app.function(image=image, secrets=[modal.Secret.from_name(PROVIDERS["baseten"]["modal_secret"])], cpu=1.0, memory=1024,
              timeout=1800, max_containers=1, retries=0)
@modal.concurrent(max_inputs=64)
def chat_baseten(method: str, path: str, body: dict | None = None, timeout_s: float = 900.0) -> dict:
    return _http("baseten", method, path, body, timeout_s)


def remote_transport():
    def call(method, path, body=None, timeout_s=900.0):
        return chat_baseten.remote(method, path, body, timeout_s)
    return call


@app.local_entrypoint()
def gen(model: str = "deepseek-v4-pro", prompts: str = "../prompts/phase1.jsonl", label: str = "fr_p1", out: str = "../fetched_frontier",
        stop_usd: float = 40.0, run_id: str = "gatea1", max_inflight: int = 16, limit: int = 0):
    import gatea_baseten as GB
    GB.run(remote_transport(), str((HERE / prompts).resolve()) if not prompts.startswith("/") else prompts, label,
           str((HERE / out).resolve()) if not out.startswith("/") else out, model, stop_usd, run_id, max_inflight, limit or None)
