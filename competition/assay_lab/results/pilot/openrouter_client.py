"""Historical OpenRouter transport used for the December 1 feasibility checks.

The public copy takes the key and ledger path as explicit inputs. The original
machine-specific lookup and default path are omitted. Error messages omit
response bodies. No request runs on import or in the release evaluation.
The original cap check runs before a request and cannot reserve concurrent
spend. The reported amounts are measured from response usage.
"""
from __future__ import annotations
import json, threading, time, urllib.request, urllib.error
from pathlib import Path

CAP_USD = 4.5
_lock = threading.Lock()

def spent(ledger: Path) -> float:
    if not ledger.exists():
        return 0.0
    return sum(json.loads(l).get("cost", 0.0) or 0.0 for l in ledger.read_text().splitlines() if l.strip())

def chat(model: str, messages: list, tag: str, max_tokens: int = 8000, temperature: float = 0.7,
         extra: dict | None = None, timeout: int = 600, retries: int = 2, *,
         api_key: str, ledger: Path) -> dict:
    with _lock:
        s = spent(ledger)
        if s >= CAP_USD:
            raise RuntimeError(f"spend cap reached: {s:.3f}")
    body = {"model": model, "messages": messages, "max_tokens": max_tokens,
            "temperature": temperature, "usage": {"include": True}}
    if extra:
        body.update(extra)
    data = json.dumps(body).encode()
    last = None
    for attempt in range(retries + 1):
        req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=data,
            headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                resp = json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
            time.sleep(3 * (attempt + 1)); continue
        except Exception as e:  # timeouts etc
            last = type(e).__name__
            time.sleep(3 * (attempt + 1)); continue
        usage = resp.get("usage") or {}
        cost = usage.get("cost") or 0.0
        with _lock:
            ledger.parent.mkdir(parents=True, exist_ok=True)
            with ledger.open("a") as f:
                f.write(json.dumps({"tag": tag, "model": model, "cost": cost,
                    "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                    "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                    "t": round(time.time() - t0, 1)}) + "\n")
        if "choices" not in resp:
            last = "no choices"
            continue
        ch = resp["choices"][0]
        msg = ch.get("message") or {}
        # visible reply only; hidden reasoning deliberately discarded
        return {"content": msg.get("content") or "", "finish_reason": ch.get("finish_reason"),
                "provider": resp.get("provider"), "model": resp.get("model"), "usage": {
                    "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                    "cost": cost}, "latency_s": round(time.time() - t0, 1)}
    return {"content": "", "error": last, "finish_reason": "error"}
