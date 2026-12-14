"""Open-weight reference panel: Modal transport + local entrypoints (Claude, 2026-12-05). Modal app `assay-lab-baseten-panel`, CPU only.

Pattern of assay_lab/v3/wording/nebius_modal.py: the episode loops, the sqlite ledger and every output run LOCALLY (driver); the Modal
function only performs one HTTPS request per call with the provider key and returns the scrubbed response. Nothing from the repo is
uploaded except providers.py (the endpoint table). The key lives only in the Modal secret, is read inside the container, and is never
printed, logged or returned; every returned string is scrubbed for it. Each provider has its own function, which binds only that
provider's secret (chat_nebius is defined for a later, separately approved arm and is never called by this lane).

Entrypoints (run from this folder with the Modal CLI's interpreter, isolated, no bytecode):
  PY=/workspace/participant/.local/share/uv/tools/modal/bin/python
  $PY -I -B -m modal run panel_modal.py::limits                    # free: GET /models and /models/<id> (rate limits), no completion
  $PY -I -B -m modal run panel_modal.py::smoke --run-id smoke1     # TRAINING items only (probe400), $3.00 stop; see smoke.py
  $PY -I -B -m modal run panel_modal.py::panel --run-id panel1     # full panel; refuses unless the coordinator's hash file matches
"""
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
from providers import PROVIDERS  # noqa: E402

APP_NAME = "assay-lab-baseten-panel"
app = modal.App(APP_NAME)
image = modal.Image.debian_slim(python_version="3.11").add_local_python_source("providers")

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
    if method == "POST":
        if path != "/chat/completions" or not isinstance(body, dict) or set(body) - BODY_KEYS or body.get("stream"):
            return {"status": None, "error": "refused: only non-streaming /chat/completions with the allowed body keys"}
        data = json.dumps(body).encode()
    elif method == "GET" and (path == "/models" or path.startswith("/models/")):
        data = None
    else:
        return {"status": None, "error": "refused: method/path"}
    req = urllib.request.Request(P["base_url"] + path, method=method, data=data,
                                 headers={P["auth_header"]: P["auth_prefix"] + token, "Content-Type": "application/json",
                                          "Accept": "application/json", "User-Agent": "assay-lab-reference-panel/1.0"})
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
    text = _scrub(raw.decode("utf-8", "replace"), token)
    return {"status": status, "secs": round(time.time() - t0, 3), "headers": keep, "text": text[:4_000_000]}


@app.function(image=image, secrets=[modal.Secret.from_name(PROVIDERS["baseten"]["modal_secret"])], cpu=1.0, memory=1024,
              timeout=1800, max_containers=1, retries=0)
@modal.concurrent(max_inputs=128)
def chat_baseten(method: str, path: str, body: dict | None = None, timeout_s: float = 900.0) -> dict:
    return _http("baseten", method, path, body, timeout_s)


@app.function(image=image, secrets=[modal.Secret.from_name(PROVIDERS["nebius"]["modal_secret"])], cpu=0.25, memory=256,
              timeout=1800, max_containers=1, retries=0)
@modal.concurrent(max_inputs=32)
def chat_nebius(method: str, path: str, body: dict | None = None, timeout_s: float = 900.0) -> dict:
    return _http("nebius", method, path, body, timeout_s)


TRANSPORTS = {"baseten": chat_baseten, "nebius": chat_nebius}


def remote_transport(provider):
    fn = TRANSPORTS[provider]

    def call(method, path, body=None, timeout_s=900.0):
        return fn.remote(method, path, body, timeout_s)
    return call


def _stamp():
    import subprocess
    return subprocess.run(["date"], capture_output=True, text=True).stdout.strip()


@app.local_entrypoint()
def limits(provider: str = "baseten"):
    """Free metadata calls only: the model list and each panel model's details (rate limits if the API reports them)."""
    from providers import PANEL, MODELS
    call = remote_transport(provider)
    out = {"date": _stamp(), "models": call("GET", "/models")}
    for k in PANEL:
        out[k] = call("GET", "/models/" + MODELS[k]["id"])
    d = HERE / "smoke"
    d.mkdir(exist_ok=True)
    (d / f"limits_{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: (v.get("status"), (v.get("text") or v.get("error") or "")[:600]) for k, v in out.items() if k != "date"}, indent=1))


@app.local_entrypoint()
def smoke(run_id: str = "smoke1", models: str = "gpt-oss-120b,deepseek-v4-pro,nemotron-3-ultra", per_family: int = 5,
          cp_pairs: int = 3, params: bool = True, episodes: bool = True, max_inflight: int = 16):
    import smoke as S
    S.main(remote_transport("baseten"), run_id, models.split(","), per_family, cp_pairs, params, episodes, max_inflight)


@app.local_entrypoint()
def panel(run_id: str = "panel1", models: str = "gpt-oss-120b,deepseek-v4-pro,nemotron-3-ultra", sets: str = "",
          max_inflight: int = 48, prereg_hash_file: str = "PREREG_BASETEN_PANEL.sha256"):
    import panel as PN
    PN.main(remote_transport("baseten"), run_id, models.split(","), sets, max_inflight, prereg_hash_file)


@app.local_entrypoint()
def recheck(run_id: str = "smoke1", model: str = "deepseek-v4-pro", family: str = "kill", ids: str = "", cap: int = 16384):
    import smoke as S
    S.recheck(remote_transport("baseten"), run_id, model, family, [x for x in ids.split(",") if x], cap)
