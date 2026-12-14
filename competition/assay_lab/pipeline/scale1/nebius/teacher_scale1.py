"""SCALE-1 teacher driver (adapted copy of ../../gateA/baseten/gatea_baseten.py; that file is not modified). Sends a prompts JSONL
(corpus2_pool build_prompts2 records) to the Nebius-served teacher through Gate A's client (../../gateA/baseten/apigen.Client and
ledger.Ledger, imported UNCHANGED: ledger reserve/settle, pacing, retries on 429/5xx only, never on content; the per-prompt seed is
the same function of the messages as on Baseten) and writes <out>/<label>__gen.jsonl in run_gen.py's schema, which
corpus2_pool/exec_c2.py reads unchanged.

Changes from the Gate A copy:
- refuses to start unless ../PREREG_SCALE1.sha256 verifies, and unless the model id and reasoning request (set from S0) are filled;
- own ledger file (this folder) and the $90 provider hard stop;
- a fresh Client (pacer) per chunk (added Dec 8 after S1 showed the pacer never recovers from an early 529 burst; pacing only);
- REASONING GUARD (PLAN_SCALE1.md section 3): records go out in chunks (default 600). After each chunk, every non-budget-stop
  reply must carry reasoning (reasoning text or reported reasoning tokens > 0). One reply without it stops the run: the rows so
  far are written, the summary says GUARD_STOP, and no .done marker is written."""
import sys
sys.dont_write_bytecode = True
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
S1DIR = HERE.parent
GAB = Path("/workspace/participant/halo-assay-investigator/assay_lab/gateA/baseten")
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(GAB))
from apigen import Client  # noqa: E402  (unchanged)
from ledger import Ledger  # noqa: E402  (unchanged)
from providers_scale1 import DECODING, MODELS, PROVIDERS  # noqa: E402

LEDGER = HERE / "ledger_scale1_nebius.sqlite"


def verify_prereg():
    hf = S1DIR / "PREREG_SCALE1.sha256"
    if not hf.is_file():
        raise SystemExit("PREREG_SCALE1.sha256 missing: hash the plan first")
    r = subprocess.run(["sha256sum", "-c", "--quiet", str(hf)], cwd=str(S1DIR), capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("PREREG_SCALE1.sha256 does not verify:\n" + r.stdout[-800:] + r.stderr[-400:])


def has_reasoning(x):
    return bool(x.get("reasoning_chars")) or bool(x.get("reasoning_tokens_reported"))


def row(r, x):
    return {"id": r["id"], "task": r["task"], "episode_id": r["episode_id"], "attempt": r["attempt"],
            "visible": (x.get("content") or "").strip(), "raw": x.get("reasoning") or "", "think_closed": None,
            "think_tokens": x.get("reasoning_tokens_reported"), "think_empty": None,
            "new_tokens": x.get("completion_tokens"), "finish": x.get("finish_reason"),
            "prompt_tokens": x.get("prompt_tokens"), "cost_nd": x.get("cost_nd"), "cache_hit": x.get("cache_hit"),
            "budget_stop": bool(x.get("budget_stop")), "served_model": x.get("served_model"),
            "reasoning_chars": x.get("reasoning_chars"), "reasoning_field": x.get("reasoning_field")}


def run(transport, prompts, label, out, model_key, stop_usd, run_id, max_inflight=48, limit=None, check_hash=True,
        rpm=600, tpm=1_500_000, chunk=600, ledger_path=None):
    if check_hash:
        verify_prereg()
    assert "final" not in str(prompts) and "/sealed/" not in str(prompts)
    m = MODELS[model_key]
    if not m.get("id") or not m.get("request"):
        raise SystemExit("model id / reasoning request not set: fill them from S0 (S0_PROBE.json) first")
    P = PROVIDERS[m["provider"]]
    recs = [json.loads(x) for x in Path(prompts).read_text().splitlines() if x.strip()]
    recs = recs[:limit] if limit else recs
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    led = Ledger(m["provider"], P, stop_usd, path=ledger_path or LEDGER)
    def client():  # a fresh client (and pacer) per chunk: apigen's pacer only ever slows down after a 429/529, never recovers
        return Client(model_key, m, P, transport, led, run_id, DECODING, max_inflight=max_inflight, rpm=rpm, tpm=tpm)
    cl = client()
    stats = []
    meta = {"label": label, "model": m["id"], "provider": m["provider"], "n": len(recs), "run_id": run_id, "stop_usd": stop_usd,
            "decoding": DECODING, "request": m.get("request"), "chunk": chunk,
            "prompts_sha256": hashlib.sha256(Path(prompts).read_bytes()).hexdigest(),
            "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "providers_sha256": hashlib.sha256((HERE / "providers_scale1.py").read_bytes()).hexdigest(),
            "ledger_before": led.spent(), "time": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
    (out / f"{label}__meta.json").write_text(json.dumps(meta, indent=1))
    t0 = time.time()
    res, guard = [], None
    for i in range(0, len(recs), chunk):
        part = recs[i:i + chunk]
        cl = client()
        got = cl.complete_many([(r["messages"], f"scale1|{label}|{r['id']}") for r in part])
        stats.append(cl.stats)
        res.extend(got)
        bad = [r["id"] for r, x in zip(part, got) if not x.get("budget_stop") and not has_reasoning(x)]
        print(f"chunk {i // chunk + 1}: {len(part)} records, no-reasoning {len(bad)}, ledger {led.spent()}", flush=True)
        if bad:
            guard = {"chunk": i // chunk + 1, "no_reasoning": len(bad), "first_ids": bad[:5]}
            break
    with open(out / f"{label}__gen.jsonl", "w") as f:
        for r, x in zip(recs, res):
            f.write(json.dumps(row(r, x), ensure_ascii=False) + "\n")
    summ = {"label": label, "n": len(recs), "written": len(res), "seconds": round(time.time() - t0, 1),
            "finish_length": sum(x.get("finish_reason") == "length" for x in res),
            "budget_stops": sum(bool(x.get("budget_stop")) for x in res), "client_stats": stats,
            "with_reasoning": sum(has_reasoning(x) for x in res),
            "cost_usd_this_label": round(sum((x.get("cost_nd") or 0) for x in res if not x.get("cache_hit")) / 1e9, 4),
            "ledger_after": led.spent(), "GUARD_STOP": guard,
            "time": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
    (out / f"{label}__gen.summary.json").write_text(json.dumps(summ, indent=1, default=str))
    if guard is None and len(res) == len(recs):
        (out / f"{label}__gen.done").write_text("ok\n")
    print("SUMMARY", json.dumps(summ, default=str), flush=True)
    if guard is not None:
        raise SystemExit(f"REASONING GUARD STOP: {guard}")
    return summ
