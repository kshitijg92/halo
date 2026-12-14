"""corpus2 extraction run loop (pure Python, no Modal import): request validation, resume, per-chunk budget stop, ledger.
Used by nebius_corpus2_modal.py's local entrypoint with the real transport (chat_batch.remote), and by selftest_runner.py with a
fake transport. The hard stop is STOP_USD = 25.00 over THIS lane's ledger (extract/nebius_ledger.jsonl, smoke + full runs);
an env STOP_USD can only lower it. Before each chunk: if ledger total + the chunk's worst case (prompt chars / 2 tokens at the
input price + max_tokens at the output price, per request) >= stop, the run stops."""
import json
import os
import subprocess
from pathlib import Path

HARD_STOP_USD = 25.00
PRICES = {"openai/gpt-oss-120b": (0.15e-6, 0.60e-6)}  # $/token, Token Factory catalog (as casestudy/code/nebius_cs_modal.py)
ROLES = {"openai/gpt-oss-120b": "corpus2 claim extraction (model output)"}


def stop_usd():
    env = os.environ.get("STOP_USD")
    try:
        v = float(env) if env else HARD_STOP_USD
    except ValueError:
        v = HARD_STOP_USD
    return min(HARD_STOP_USD, v)


def date_now():
    return subprocess.run(["date", "+%Y-%m-%dT%H:%M:%S%z"], capture_output=True, text=True).stdout.strip()


def cost(model, usage):
    p_in, p_out = PRICES[model]
    u = usage or {}
    return (u.get("prompt_tokens") or 0) * p_in + (u.get("completion_tokens") or 0) * p_out


def ledger_total(ledger):
    p = Path(ledger)
    if not p.exists():
        return 0.0
    return sum(json.loads(x)["cost_usd"] for x in p.read_text().splitlines() if x.strip())


def worst_case(reqs):
    tot = 0.0
    for r in reqs:
        p_in, p_out = PRICES[r["model"]]
        tot += len(json.dumps(r["messages"])) / 2.0 * p_in + r["max_tokens"] * p_out
    return tot


def done_ids(*paths):
    out = set()
    for p in paths:
        if p and Path(p).exists():
            for x in Path(p).read_text().splitlines():
                if x.strip():
                    r = json.loads(x)
                    if r.get("status") == 200:
                        out.add(r["req_id"])
    return out


def run_loop(req, out, run_id, ledger, call_batch, chunk=64, workers=16, done_from="", log=print):
    reqs = [json.loads(x) for x in Path(req).read_text().splitlines() if x.strip()]
    for r in reqs:
        if r["model"] not in PRICES:
            raise SystemExit(f"model {r['model']} not allowed")
        if not isinstance(r.get("max_tokens"), int) or r["max_tokens"] > 8000:
            raise SystemExit("every request needs max_tokens <= 8000")
    stop = stop_usd()
    done = done_ids(out, *(done_from.split(",") if done_from else []))
    todo = [r for r in reqs if r["req_id"] not in done]
    log(json.dumps({"run_id": run_id, "requests": len(reqs), "already_done": len(reqs) - len(todo), "todo": len(todo),
                    "ledger_usd_before": round(ledger_total(ledger), 6), "stop_usd": stop}))
    n_ok = n_bad = 0
    stopped = None
    outp = Path(out)
    for i in range(0, len(todo), chunk):
        part = todo[i:i + chunk]
        spent, worst = ledger_total(ledger), worst_case(part)
        if spent + worst >= stop:
            stopped = {"STOPPED": "budget", "ledger_usd": round(spent, 6), "chunk_worst_case_usd": round(worst, 6), "stop_usd": stop}
            log(json.dumps(stopped))
            break
        res = call_batch(part, workers)
        stamp = date_now()
        by_id = {r["req_id"]: r for r in part}
        with outp.open("a") as f_out, Path(ledger).open("a") as f_led:
            for r in res:
                f_out.write(json.dumps({**r, "run_id": run_id, "at": stamp}, ensure_ascii=False) + "\n")
                model = by_id[r["req_id"]]["model"]
                f_led.write(json.dumps({"at": stamp, "run_id": run_id, "req_id": r["req_id"], "model": model,
                                        "role": ROLES[model], "endpoint": "POST /v1/chat/completions",
                                        "status": r.get("status"), "attempts": r.get("attempts"),
                                        "prompt_tokens": (r.get("usage") or {}).get("prompt_tokens"),
                                        "completion_tokens": (r.get("usage") or {}).get("completion_tokens"),
                                        "cost_usd": cost(model, r.get("usage"))}) + "\n")
                if r.get("status") == 200:
                    n_ok += 1
                else:
                    n_bad += 1
        log(json.dumps({"chunk": i // chunk, "ok": n_ok, "bad": n_bad, "ledger_usd": round(ledger_total(ledger), 6)}))
    summary = {"run_id": run_id, "ok": n_ok, "bad": n_bad, "ledger_usd_after": round(ledger_total(ledger), 6), "stopped": stopped}
    log(json.dumps(summary))
    return summary
