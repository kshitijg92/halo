"""corpus2 claim extraction: Nebius Token Factory transport (Modal app `assay-lab-corpus2-nebius`, CPU only).
FOR THE COORDINATOR TO LAUNCH (via extract/run_extract.sh). The building lane never ran this file.

Adapted copy of assay_lab/casestudy/code/nebius_cs_modal.py (not modified). Changes: own app name; own ledger
(corpus2/extract/nebius_ledger.jsonl); HARD STOP $25.00 over that ledger (smoke + full; env STOP_USD can only lower it); the run
loop lives in extract_loop.py (imported inside the local entrypoint only, so the container never needs it) and accepts
--done-from (responses already answered in another file, e.g. the smoke run); default chunk 64, workers 16; only
openai/gpt-oss-120b; generic User-Agent batch-client/1.0. Every response is MODEL OUTPUT and is labelled as such downstream.

The key lives only in the Modal secret `nebius-assay`, read inside the container; it is never printed, logged or returned, and
every returned string is scrubbed for it.

Run (from assay_lab/corpus2):
  modal run code/nebius_corpus2_modal.py --req extract/smoke.req.jsonl --out extract/smoke.resp.jsonl --run-id c2_smoke
"""
import json
import time
from pathlib import Path

import modal

APP_NAME = "assay-lab-corpus2-nebius"
app = modal.App(APP_NAME)
image = modal.Image.debian_slim(python_version="3.11")
SECRET = modal.Secret.from_name("nebius-assay")
TF = "https://api.tokenfactory.nebius.com/v1/chat/completions"

HERE = Path(__file__).resolve().parent
LEDGER = HERE.parent / "extract/nebius_ledger.jsonl"


def _scrub(text, token):
    if not isinstance(text, str) or not token:
        return text
    for frag in {token, token[:24], token[-24:], token[:16], token[-16:]}:
        if len(frag) >= 12:
            text = text.replace(frag, "[REDACTED]")
    return text


def _post(token, body, timeout=180):
    import urllib.error
    import urllib.request

    headers = {"Authorization": "Bearer " + token, "Accept": "application/json",
               "Content-Type": "application/json", "User-Agent": "batch-client/1.0"}
    req = urllib.request.Request(TF, method="POST", headers=headers, data=json.dumps(body).encode())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:4000]
    except Exception as e:  # network errors
        return None, f"{type(e).__name__}: {e}"[:400].encode()


def _one(token, r):
    body = {k: r[k] for k in ("model", "messages", "max_tokens", "temperature", "top_p", "seed",
                               "response_format", "reasoning_effort") if k in r}
    t0, attempts = time.time(), 0
    while True:
        attempts += 1
        status, raw = _post(token, body)
        if status in (429, 500, 502, 503, 504, 529, None) and attempts < 4:
            time.sleep(min(30, 2 ** attempts))
            continue
        break
    text = _scrub(raw.decode("utf-8", "replace"), token)
    try:
        j = json.loads(text)
    except Exception:
        j = None
    out = {"req_id": r["req_id"], "status": status, "attempts": attempts, "elapsed_s": round(time.time() - t0, 3)}
    if status == 200 and isinstance(j, dict):
        ch = (j.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        reasoning = msg.get("reasoning_content") or msg.get("reasoning")
        out.update(model=j.get("model"), usage=j.get("usage"), finish_reason=ch.get("finish_reason"),
                   content=_scrub(msg.get("content"), token),
                   reasoning=_scrub(reasoning, token) if isinstance(reasoning, str) else None)
    else:
        out.update(model=r["model"], usage=(j or {}).get("usage") if isinstance(j, dict) else None,
                   error=(j if isinstance(j, dict) else text[:1500]))
    return out


@app.function(image=image, secrets=[SECRET], cpu=0.25, memory=256, timeout=1500, max_containers=1, retries=0)
def chat_batch(reqs: list, workers: int = 16) -> list:
    import os
    from concurrent.futures import ThreadPoolExecutor

    token = os.environ.get("NEBIUS_API_KEY", "").strip()
    if not token:
        return [{"req_id": r["req_id"], "status": None, "error": "no NEBIUS_API_KEY in container"} for r in reqs]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(lambda r: _one(token, r), reqs))
    return json.loads(_scrub(json.dumps(res), token))


@app.local_entrypoint()
def main(req: str, out: str, run_id: str, chunk: int = 64, workers: int = 16, done_from: str = ""):
    import sys

    sys.path.insert(0, str(HERE))
    import extract_loop as L

    summary = L.run_loop(req, out, run_id, LEDGER, lambda part, w: chat_batch.remote(part, w), chunk=chunk, workers=workers,
                         done_from=done_from, log=lambda s: print(s, flush=True))
    if summary.get("stopped"):
        raise SystemExit(3)
