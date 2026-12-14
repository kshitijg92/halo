"""GH-I wording lane: Nebius Token Factory transport (Modal app `assay-lab-v3-indep-wording`, CPU only).

Adapted copy of assay_lab/v3/wording/nebius_modal.py (W2's transport; that file is not modified). Changes: own app name, own
ledger (indep/nebius_ledger.jsonl), HARD CAP: before every chunk, ledger total + the chunk's worst-case cost must stay below
STOP_USD = 0.90 (the user's cap is $1.00), the model list below, and max_tokens is required on every request.

The key lives only in the Modal secret `nebius-assay`, read inside the container; it is never printed, logged or returned, and
every returned string is scrubbed for it.

Run (from assay_lab/v3/indep):
  /workspace/participant/.local/share/uv/tools/modal/bin/python -I -B -m modal run nebius_indep_modal.py \
      --req work/nebius/<run>.req.jsonl --out work/nebius/<run>.resp.jsonl --run-id <run>
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import modal

if modal.is_local():
    sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3")
    import guard  # noqa: E402

    guard.install()

APP_NAME = "assay-lab-v3-indep-wording"
app = modal.App(APP_NAME)
image = modal.Image.debian_slim(python_version="3.11")
SECRET = modal.Secret.from_name("nebius-assay")
TF = "https://api.tokenfactory.nebius.com/v1/chat/completions"

HERE = Path(__file__).resolve().parent
LEDGER = HERE / "nebius_ledger.jsonl"
STOP_USD = 0.90
# $ per token, Token Factory catalog (assay_lab/partners/nebius/probe_results/probe.json, 2026-12-04).
PRICES = {"openai/gpt-oss-120b": (0.15e-6, 0.60e-6),
          "Qwen/Qwen3-30B-A3B-Instruct-2507": (0.10e-6, 0.30e-6),
          "deepseek-ai/DeepSeek-V4.1-Flash-1017": (0.30e-6, 1.20e-6)}
ROLES = {"openai/gpt-oss-120b": "GH-I generator (claim sentences)",
         "Qwen/Qwen3-30B-A3B-Instruct-2507": "GH-I checker only (blind formal translation; no output enters data)",
         "deepseek-ai/DeepSeek-V4.1-Flash-1017": "GH-I checker only (blind formal translation; no output enters data)"}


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
               "Content-Type": "application/json", "User-Agent": "assay-lab-v3-indep/1.0"}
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
def chat_batch(reqs: list, workers: int = 8) -> list:
    import os
    from concurrent.futures import ThreadPoolExecutor

    token = os.environ.get("NEBIUS_API_KEY", "").strip()
    if not token:
        return [{"req_id": r["req_id"], "status": None, "error": "no NEBIUS_API_KEY in container"} for r in reqs]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(lambda r: _one(token, r), reqs))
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
    return sum(json.loads(x)["cost_usd"] for x in LEDGER.read_text().splitlines() if x.strip())


def _worst_case(reqs):
    tot = 0.0
    for r in reqs:
        p_in, p_out = PRICES[r["model"]]
        tot += len(json.dumps(r["messages"])) / 2.0 * p_in + r["max_tokens"] * p_out
    return tot


@app.local_entrypoint()
def main(req: str, out: str, run_id: str, chunk: int = 24, workers: int = 8):
    reqs = [json.loads(x) for x in Path(req).read_text().splitlines() if x.strip()]
    for r in reqs:
        if r["model"] not in PRICES:
            raise SystemExit(f"model {r['model']} not in the GH-I model list")
        if not isinstance(r.get("max_tokens"), int) or r["max_tokens"] > 8000:
            raise SystemExit("every request needs max_tokens <= 8000")
    outp = Path(out)
    done = set()
    if outp.exists():
        done = {json.loads(x)["req_id"] for x in outp.read_text().splitlines() if x.strip()
                and json.loads(x).get("status") == 200}
    todo = [r for r in reqs if r["req_id"] not in done]
    print(json.dumps({"run_id": run_id, "requests": len(reqs), "already_done": len(done), "todo": len(todo),
                      "ledger_usd_before": round(ledger_total(), 6), "stop_usd": STOP_USD}))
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
