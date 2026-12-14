"""SCALE-1 teacher: Nebius Token Factory transport + local entrypoints (adapted copy of ../../gateA/baseten/gatea_baseten_modal.py;
that file is not modified). Modal app `assay-lab-scale1-nebius`, CPU only, on the owner's default Modal profile.

The driver, the sqlite ledger and every output run LOCALLY; the Modal function performs one HTTPS request per call with the provider
key and returns the scrubbed response. Nothing from the repo is uploaded except providers_scale1.py. The key lives only in the Modal
secret `nebius-assay` (env NEBIUS_API_KEY), is read inside the container, never printed, logged or returned; returned strings are
scrubbed for it. Generic User-Agent (batch-client/1.0). Allowed: non-streaming POST /chat/completions with the allowed body keys,
and GET /models (S0 only).

Changes from the Gate A copy: provider nebius; BODY_KEYS adds chat_template_kwargs (a reasoning switch some OpenAI-compatible hosts
use; S0 decides which one is sent); a probe entrypoint (S0); gen calls teacher_scale1.run (PREREG_SCALE1 hash check, reasoning guard).

  PY=/workspace/participant/.local/share/uv/tools/modal/bin/python
  $PY -I -B -m modal run scale1_nebius_modal.py::probe
  $PY -I -B -m modal run scale1_nebius_modal.py::gen --prompts ../work_s1/prompts_nem_p1.jsonl --label s1_nem_p1 --out ../work_s1/fetched_nem \
      --stop-usd 6 --run-id scale1_s1
Re-running the same gen command after an infrastructure failure replays settled requests from the ledger cache (not paid twice)."""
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
from providers_scale1 import PROVIDERS  # noqa: E402

APP_NAME = "assay-lab-scale1-nebius"
app = modal.App(APP_NAME)
image = modal.Image.debian_slim(python_version="3.11").add_local_python_source("providers_scale1")
BODY_KEYS = {"model", "messages", "max_tokens", "max_completion_tokens", "temperature", "seed", "reasoning_effort",
             "chat_template_kwargs", "stream"}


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
    if method == "GET" and path == "/models" and body is None:
        data = None
    elif method == "POST" and path == "/chat/completions" and isinstance(body, dict) and not (set(body) - BODY_KEYS) \
            and not body.get("stream"):
        data = json.dumps(body).encode()
    else:
        return {"status": None, "error": "refused: only GET /models or non-streaming POST /chat/completions with the allowed keys"}
    hdr = {P["auth_header"]: P["auth_prefix"] + token, "Accept": "application/json", "User-Agent": "batch-client/1.0"}
    if data is not None:
        hdr["Content-Type"] = "application/json"
    req = urllib.request.Request(P["base_url"] + path, method=method, data=data, headers=hdr)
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


@app.function(image=image, secrets=[modal.Secret.from_name(PROVIDERS["nebius"]["modal_secret"])], cpu=1.0, memory=1024,
              timeout=1800, max_containers=1, retries=0)
@modal.concurrent(max_inputs=64)
def chat_nebius(method: str, path: str, body: dict | None = None, timeout_s: float = 900.0) -> dict:
    return _http("nebius", method, path, body, timeout_s)


def remote_transport():
    def call(method, path, body=None, timeout_s=900.0):
        return chat_nebius.remote(method, path, body, timeout_s)
    return call


@app.local_entrypoint()
def probe(out: str = "../S0_PROBE.json"):
    """S0: list the models; then up to two short calls to the Ultra id, (a) reasoning_effort high, (b) only if (a) returns no
    reasoning: chat_template_kwargs enable_thinking. Short prompt, max_tokens 2,048, temperature 0, seed 1. Writes S0_PROBE.json."""
    rep = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    m = chat_nebius.remote("GET", "/models", None, 120.0)
    ids = []
    if m.get("status") == 200:
        try:
            ids = sorted(x.get("id") for x in json.loads(m["text"]).get("data", []))
        except Exception as e:  # noqa: BLE001
            rep["models_parse_error"] = str(e)[:200]
    rep["models_status"] = m.get("status")
    rep["nemotron_ids"] = [i for i in ids if i and "nemotron" in i.lower()]
    rep["n_models"] = len(ids)
    ultra = [i for i in rep["nemotron_ids"] if "ultra" in i.lower()]
    rep["ultra_ids"] = ultra
    calls = []
    if len(ultra) == 1:
        msgs = [{"role": "user", "content": "A plate assay incubates cells with a drug for 72 hours. Is 72 hours equal to 48 hours? "
                                            "Reply with JSON {\"equal\": true|false}."}]
        for extra in ({"reasoning_effort": "high"}, {"chat_template_kwargs": {"enable_thinking": True}}):
            body = {"model": ultra[0], "messages": msgs, "max_tokens": 2048, "temperature": 0, "seed": 1, **extra}
            r = chat_nebius.remote("POST", "/chat/completions", body, 300.0)
            c = {"request_extra": extra, "status": r.get("status"), "secs": r.get("secs"), "error": r.get("error"),
                 "headers": r.get("headers")}
            if r.get("status") == 200:
                d = json.loads(r["text"])
                msg = (d.get("choices") or [{}])[0].get("message") or {}
                rc = msg.get("reasoning_content") if isinstance(msg.get("reasoning_content"), str) else msg.get("reasoning")
                c.update(served_model=d.get("model"), message_keys=sorted(msg), usage=d.get("usage"),
                         reasoning_chars=len(rc or ""), content=(msg.get("content") or "")[:400],
                         content_has_think_tag=("<think>" in (msg.get("content") or "")),
                         finish=(d.get("choices") or [{}])[0].get("finish_reason"))
            else:
                c["text"] = (r.get("text") or "")[:600]
            calls.append(c)
            if c.get("reasoning_chars"):
                break
    rep["calls"] = calls
    Path((HERE / out).resolve()).write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))


@app.local_entrypoint()
def gen(prompts: str = "../work_s1/prompts_nem_p1.jsonl", label: str = "s1_nem_p1", out: str = "../work_s1/fetched_nem",
        stop_usd: float = 6.0, run_id: str = "scale1_s1", max_inflight: int = 48, limit: int = 0, rpm: int = 600,
        tpm: int = 1_500_000):
    import teacher_scale1 as TS
    TS.run(remote_transport(), str((HERE / prompts).resolve()) if not prompts.startswith("/") else prompts, label,
           str((HERE / out).resolve()) if not out.startswith("/") else out, "nemotron-3-ultra-nebius", stop_usd, run_id,
           max_inflight, limit or None, rpm=rpm, tpm=tpm)
