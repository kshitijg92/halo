"""W2 wording pipeline: Nebius Token Factory transport (Modal app `assay-lab-v3-wording`).

A dumb transport. It reads a requests JSONL that pipeline.py wrote, sends the chat completions from inside a
Modal container that mounts the `nebius-assay` secret, and writes scrubbed responses plus a per-call ledger line
(model, tokens, cost) to wording/nebius_ledger.jsonl. The key never leaves the container: it is not printed,
logged or returned, and every returned string is scrubbed for it. CPU only, no GPU, max_containers=2.

Run (from assay_lab/v3):
  /workspace/participant/.local/share/uv/tools/modal/bin/python -I -B -m modal run wording/nebius_modal.py \
      --req wording/runs/<run>.req.jsonl --out wording/runs/<run>.resp.jsonl --run-id <run>

Budget: before every chunk the ledger total plus the chunk's worst-case cost must stay under STOP_USD ($9 of the
$10 V3 cap); otherwise the entrypoint stops. Requests already answered in --out are skipped (resume).
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import modal

if modal.is_local():
    # modal.config reads its own client config at `import modal`, before the guard is installed.
    sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3")
    import guard  # noqa: E402

    guard.install()

APP_NAME = "assay-lab-v3-wording"
app = modal.App(APP_NAME)
image = modal.Image.debian_slim(python_version="3.11")
SECRET = modal.Secret.from_name("nebius-assay")
TF = "https://api.tokenfactory.nebius.com/v1/chat/completions"

HERE = Path(__file__).resolve().parent
LEDGER = HERE / "nebius_ledger.jsonl"
STOP_USD = 9.0
# $ per token, from the Token Factory catalog (partners/nebius/probe_results/probe.json, 2026-12-04).
PRICES = {"Qwen/Qwen3-30B-A3B-Instruct-2507": (0.10e-6, 0.30e-6),
          "openai/gpt-oss-120b": (0.15e-6, 0.60e-6)}
ROLES = {"Qwen/Qwen3-30B-A3B-Instruct-2507": "generator (bulk text) or checker",
         "openai/gpt-oss-120b": "checker only (outputs never enter prompts or training text)"}


def _scrub(text, token):
    if not isinstance(text, str) or not token:
        return text
    for frag in {token, token[:24], token[-24:], token[:16], token[-16:]}:
        if len(frag) >= 12:
            text = text.replace(frag, "[REDACTED]")
    return text


def _post(token, body, timeout=120):
    import urllib.error
    import urllib.request

    headers = {"Authorization": "Bearer " + token, "Accept": "application/json",
               "Content-Type": "application/json", "User-Agent": "assay-lab-v3-wording/1.0"}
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
        if status in (429, 500, 502, 503, 504, 529, None) and attempts < 5:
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


@app.function(image=image, secrets=[SECRET], cpu=0.25, memory=256, timeout=1500, max_containers=2, retries=0)
def chat_batch(reqs: list, workers: int = 8) -> list:
    import os
    from concurrent.futures import ThreadPoolExecutor

    token = os.environ.get("NEBIUS_API_KEY", "").strip()
    if not token:
        return [{"req_id": r["req_id"], "status": None, "error": "no NEBIUS_API_KEY in container"} for r in reqs]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(lambda r: _one(token, r), reqs))
    # final belt-and-braces scrub of everything returned
    return json.loads(_scrub(json.dumps(res), token))


def _date():
    return subprocess.run(["date", "+%Y-%m-%dT%H:%M:%S%z"], capture_output=True, text=True).stdout.strip()


def _cost(model, usage):
    p_in, p_out = PRICES[model]
    u = usage or {}
    return (u.get("prompt_tokens") or 0) * p_in + (u.get("completion_tokens") or 0) * p_out


def ledger_total():
    if not LEDGER.exists():
        return 0.0
    return sum(json.loads(l)["cost_usd"] for l in LEDGER.read_text().splitlines() if l.strip())


def _worst_case(reqs):
    tot = 0.0
    for r in reqs:
        p_in, p_out = PRICES[r["model"]]
        tot += len(json.dumps(r["messages"])) / 2.5 * p_in + r.get("max_tokens", 2048) * p_out
    return tot


@app.local_entrypoint()
def main(req: str, out: str, run_id: str, chunk: int = 50, workers: int = 8):
    reqs = [json.loads(l) for l in Path(req).read_text().splitlines() if l.strip()]
    for r in reqs:
        if r["model"] not in PRICES:
            raise SystemExit(f"model {r['model']} not cleared for W2")
    outp = Path(out)
    done = set()
    if outp.exists():
        done = {json.loads(l)["req_id"] for l in outp.read_text().splitlines() if l.strip()
                and json.loads(l).get("status") == 200}
    todo = [r for r in reqs if r["req_id"] not in done]
    print(json.dumps({"run_id": run_id, "requests": len(reqs), "already_done": len(done), "todo": len(todo),
                      "ledger_usd_before": round(ledger_total(), 6)}))
    n_ok = n_bad = 0
    for i in range(0, len(todo), chunk):
        part = todo[i:i + chunk]
        spent, worst = ledger_total(), _worst_case(part)
        if spent + worst >= STOP_USD:
            print(json.dumps({"STOPPED": "budget", "ledger_usd": round(spent, 6), "chunk_worst_case_usd": round(worst, 6)}))
            break
        res = chat_batch.remote(part, workers)
        stamp = _date()
        by_id = {r["req_id"]: r for r in part}
        with outp.open("a") as f_out, LEDGER.open("a") as f_led:
            for r in res:
                f_out.write(json.dumps({**r, "run_id": run_id, "at": stamp}, ensure_ascii=False) + "\n")
                model = by_id[r["req_id"]]["model"]
                f_led.write(json.dumps({"at": stamp, "run_id": run_id, "req_id": r["req_id"], "model": model,
                                        "role": ROLES[model], "endpoint": "POST /v1/chat/completions",
                                        "status": r.get("status"), "attempts": r.get("attempts"),
                                        "prompt_tokens": (r.get("usage") or {}).get("prompt_tokens"),
                                        "completion_tokens": (r.get("usage") or {}).get("completion_tokens"),
                                        "cost_usd": _cost(model, r.get("usage"))}) + "\n")
                if r.get("status") == 200:
                    n_ok += 1
                else:
                    n_bad += 1
        print(json.dumps({"chunk": i // chunk, "ok": n_ok, "bad": n_bad, "ledger_usd": round(ledger_total(), 6)}),
              flush=True)
    print(json.dumps({"run_id": run_id, "ok": n_ok, "bad": n_bad, "ledger_usd_after": round(ledger_total(), 6)}))
