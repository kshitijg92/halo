"""Case-study copy of assay_lab/sources/fc_code/fc_run.py (that file is not modified). Changes: outputs go to
casestudy/raw/firecrawl/<run_id>/ and casestudy/work/fc_ledger.jsonl; generic User-Agent batch-client/1.0 on API calls and
on scraped-page fetches; new op kind batch_scrape (POST /v2/batch/scrape, then poll); Modal timeout 3600 s.

Firecrawl calls from inside Modal (secret `firecrawl-api`), for literature scouting.

- The API key is read inside the container from the secret's env var and never returned, printed or logged.
- One job file (JSON list of ops) per `modal run`; the app is ephemeral (name from $APP, must start with assay-lab-fc-),
  so it stops when the run ends.
- Op kinds: {"id","kind":"search","query","limit"}, {"id","kind":"scrape","url"}, {"id","kind":"raw","method","path","body"}
  (raw = any other documented Firecrawl v2 endpoint, e.g. Alexandria calls), {"id","kind":"credits"} (team credit balance).
- Results (untrusted web content) are written to ../fc_raw/<run_id>/<op_id>.json; one ledger line per op to ../fc_ledger.jsonl.
- Before and after each run the team credit balance is read, so every run has a measured credit delta.
Usage: APP=assay-lab-fc-scout modal run fc_run.py --job jobs/<name>.json
"""
import json
import os
import subprocess
from pathlib import Path

import modal

APP = os.environ.get("APP", "assay-lab-fc-casestudy")
assert APP.startswith("assay-lab-fc-"), APP
HERE = Path(__file__).resolve().parent
RAW = HERE.parent / "raw/firecrawl"
LEDGER = HERE.parent / "work/fc_ledger.jsonl"
UA = "batch-client/1.0"

app = modal.App(APP)
image = modal.Image.debian_slim(python_version="3.11")
BASE = "https://api.firecrawl.dev"


def _key_and_name():
    names = sorted(k for k in os.environ if "FIRECRAWL" in k.upper())
    for n in names:
        if os.environ.get(n, "").startswith("fc-") or "KEY" in n.upper():
            return os.environ[n], n, names
    return (os.environ[names[0]] if names else None), (names[0] if names else None), names


def _call(method, path, body, key, timeout=120):
    import time
    import urllib.error
    import urllib.request
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method,
                                 headers={"Authorization": "Bearer " + key, "Content-Type": "application/json",
                                          "User-Agent": "batch-client/1.0"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status, txt = r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        status, txt = e.code, e.read().decode("utf-8", "replace")
    except Exception as e:  # network/timeout
        status, txt = -1, json.dumps({"client_error": repr(e)[:500]})
    try:
        js = json.loads(txt)
    except Exception:
        js = {"non_json": txt[:4000]}
    if key and isinstance(js, (dict, list)):
        js = json.loads(json.dumps(js).replace(key, "[REDACTED]"))
    return status, js, round(time.time() - t, 2)


@app.function(image=image, secrets=[modal.Secret.from_name("firecrawl-api")], cpu=0.25, memory=512,
              timeout=3600, retries=0, scaledown_window=2)
def run_ops(ops: list, gap: float = 6.5, workers: int = 4) -> dict:
    from concurrent.futures import ThreadPoolExecutor
    key, keyname, names = _key_and_name()
    if not key:
        return {"error": "no FIRECRAWL env var in secret", "env_names": names}

    def credits():
        s, js, _ = _call("GET", "/v2/team/credit-usage", None, key, timeout=30)
        d = js.get("data", {}) if isinstance(js, dict) else {}
        return {"status": s, "remainingCredits": d.get("remainingCredits"), "planCredits": d.get("planCredits"),
                "billingPeriodStart": d.get("billingPeriodStart"), "billingPeriodEnd": d.get("billingPeriodEnd"),
                "raw_if_error": None if s == 200 else js}

    import threading
    import time as _t
    locks = {"search": threading.Lock(), "scrape": threading.Lock(), "other": threading.Lock()}
    last = {"search": 0.0, "scrape": 0.0, "other": 0.0}
    MIN_GAP = gap  # seconds between calls per endpoint (sources/ observed ~10-11 req/min on Dec 4; 429s are retried)

    def _pace(ep):
        with locks[ep]:
            wait = last[ep] + MIN_GAP - _t.time()
            if wait > 0:
                _t.sleep(wait)
            last[ep] = _t.time()

    def one(op):
        for attempt in range(5):
            ep = "search" if op["kind"] == "search" else ("scrape" if op["kind"] in ("scrape", "batch_scrape") or
                                                         (op["kind"] == "raw" and op.get("path") == "/v2/scrape") else "other")
            if op["kind"] != "credits":
                _pace(ep)
            r = one_try(op)
            if r["status"] != 429:
                r["attempts"] = attempt + 1
                return r
            ra = r["result"].get("retry_after_seconds", 30) if isinstance(r["result"], dict) else 30
            _t.sleep(min(float(ra) + 2, 70))
        r["attempts"] = 5
        return r

    def one_try(op):
        k = op["kind"]
        if k == "search":
            body = {"query": op["query"], "limit": op.get("limit", 10)}
            for f in ("sources", "categories", "tbs", "scrapeOptions"):
                if f in op:
                    body[f] = op[f]
            body.update(op.get("extra", {}))
            s, js, dt = _call("POST", "/v2/search", body, key)
        elif k == "scrape":
            body = {"url": op["url"], "formats": op.get("formats", ["markdown"]),
                    "onlyMainContent": op.get("onlyMainContent", True), "timeout": op.get("timeout_ms", 60000)}
            if "maxAge" in op:
                body["maxAge"] = op["maxAge"]
            body["headers"] = {"User-Agent": "batch-client/1.0"}
            s, js, dt = _call("POST", "/v2/scrape", body, key)
        elif k == "batch_scrape":
            import time as _tt
            body = {"urls": op["urls"], "formats": op.get("formats", ["markdown"]),
                    "onlyMainContent": op.get("onlyMainContent", True), "headers": {"User-Agent": "batch-client/1.0"},
                    "ignoreInvalidURLs": True}
            if "maxAge" in op:
                body["maxAge"] = op["maxAge"]
            s, js, dt = _call("POST", "/v2/batch/scrape", body, key)
            if s != 200 or not isinstance(js, dict) or not js.get("id"):
                return {"op": op, "status": s, "seconds": dt, "result": js}
            bid, t0, pages, last_js = js["id"], _tt.time(), [], None
            while _tt.time() - t0 < op.get("max_wait_s", 2400):
                _tt.sleep(10)
                s2, js2, _ = _call("GET", "/v2/batch/scrape/" + bid, None, key)
                last_js = js2
                if isinstance(js2, dict) and js2.get("status") in ("completed", "failed", "cancelled"):
                    pages = list(js2.get("data") or [])
                    nxt = js2.get("next")
                    while nxt:
                        s3, js3, _ = _call("GET", nxt.replace(BASE, ""), None, key)
                        pages += list((js3 or {}).get("data") or []) if isinstance(js3, dict) else []
                        nxt = js3.get("next") if isinstance(js3, dict) else None
                    break
            meta = {k2: v for k2, v in (last_js or {}).items() if k2 != "data"} if isinstance(last_js, dict) else {}
            return {"op": op, "status": s, "seconds": round(_tt.time() - t0, 1),
                    "result": {"batch_id": bid, "meta": meta, "data": pages}}
        elif k == "raw":
            s, js, dt = _call(op.get("method", "POST"), op["path"], op.get("body"), key)
        elif k == "credits":
            return {"op": op, "status": 200, "seconds": 0, "result": credits()}
        else:
            return {"op": op, "status": -2, "seconds": 0, "result": {"error": "unknown kind"}}
        return {"op": op, "status": s, "seconds": dt, "result": js}

    before = credits()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(one, ops))
    after = credits()
    return {"env_var_names": names, "key_env_name": keyname, "before": before, "after": after, "results": res}


def _date(fmt="+%Y-%m-%d %H:%M:%S %Z"):
    return subprocess.check_output(["date", fmt], text=True).strip()


def _reported_credits(r):
    js = r.get("result")
    if not isinstance(js, dict):
        return None
    for path in (("creditsUsed",), ("meta", "creditsUsed"), ("data", "metadata", "creditsUsed"), ("metadata", "creditsUsed"),
                 ("data", "creditsCost")):
        cur = js
        for p in path:
            cur = cur.get(p) if isinstance(cur, dict) else None
        if isinstance(cur, (int, float)):
            return cur
    return None


@app.local_entrypoint()
def main(job: str, gap: float = 6.5, workers: int = 4):
    ops = json.loads(Path(job).read_text())
    ids = [o["id"] for o in ops]
    assert len(ids) == len(set(ids)), "duplicate op ids"
    run_id = _date("+%Y%m%d_%H%M%S") + "_" + Path(job).stem
    t0 = _date()
    out = run_ops.remote(ops, gap, workers)
    t1 = _date()
    d = RAW / run_id
    d.mkdir(parents=True, exist_ok=False)
    if "error" in out:
        (d / "_error.json").write_text(json.dumps(out, indent=1))
        print("ERROR", out)
        return
    b, a = out["before"].get("remainingCredits"), out["after"].get("remainingCredits")
    delta = (b - a) if isinstance(b, (int, float)) and isinstance(a, (int, float)) else None
    meta = {"run_id": run_id, "job": str(job), "app": APP, "start": t0, "end": t1, "n_ops": len(ops),
            "env_var_names": out["env_var_names"], "key_env_name": out["key_env_name"],
            "credits_before": out["before"], "credits_after": out["after"], "measured_delta": delta}
    (d / "_run.json").write_text(json.dumps(meta, indent=1))
    rep_total = 0
    with LEDGER.open("a") as lg:
        for r in out["results"]:
            op = r["op"]
            (d / f"{op['id']}.json").write_text(json.dumps(r, indent=1))
            rc = _reported_credits(r)
            rep_total += rc or 0
            res = r.get("result") if isinstance(r.get("result"), dict) else {}
            n_hits = None
            if op["kind"] == "search" and isinstance(res.get("data"), dict):
                n_hits = sum(len(v) for v in res["data"].values() if isinstance(v, list))
            md_len = None
            if op["kind"] == "scrape" and isinstance(res.get("data"), dict):
                md_len = len(res["data"].get("markdown") or "")
            lg.write(json.dumps({"run_id": run_id, "time": t1, "op_id": op["id"], "kind": op["kind"],
                                 "query_or_url": op.get("query") or op.get("url") or op.get("path"),
                                 "status": r["status"], "success": res.get("success"),
                                 "credits_reported": rc, "n_hits": n_hits, "markdown_chars": md_len,
                                 "seconds": r["seconds"]}) + "\n")
    lg_run = {"run_id": run_id, "time": t1, "op_id": "_run", "kind": "run_total", "n_ops": len(ops),
              "credits_reported_sum": rep_total, "credits_measured_delta": delta,
              "remaining_after": a}
    with LEDGER.open("a") as lg:
        lg.write(json.dumps(lg_run) + "\n")
    print(json.dumps({"run_id": run_id, "env_var_names": out["env_var_names"], "before": b, "after": a,
                      "delta": delta, "reported_sum": rep_total,
                      "statuses": [(r["op"]["id"], r["status"], _reported_credits(r)) for r in out["results"]]}, indent=0))
