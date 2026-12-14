"""Gate A frontier arm: send a prompts JSONL (the SAME records run_gen_a.py sends to Qwen3-8B) to one Baseten model through the copied
reference-panel client (apigen.Client: ledger reserve/settle, pacing, retries on 429/5xx only, never on content) and write
<out>/<label>__gen.jsonl in run_gen.py's schema, so gatea.py exec / build2 / analysis treat both arms identically:
  visible = message.content (the only text that is executed or parsed); raw = message.reasoning_content (stored, never parsed);
  think_closed = None (no think tags on this path); think_tokens = reported reasoning tokens; new_tokens = completion tokens.
Request body: model, messages, max_tokens 16,384, temperature 0, reasoning_effort "high", seed (per prompt). One sample per record.
A BudgetStop gives budget_stop=True rows (empty visible); gatea.py exec marks them 'budget_stop' and the analysis flags the arm partial.
run() refuses to start unless ../PREREG_GATEA.sha256 verifies (check_hash=False only in the CPU test, with a fake transport)."""
import sys
sys.dont_write_bytecode = True
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from apigen import Client  # noqa: E402
from ledger import Ledger  # noqa: E402
from providers_gatea import DECODING, MODELS, PROVIDERS  # noqa: E402

GA = HERE.parent


def verify_prereg():
    hf = GA / "PREREG_GATEA.sha256"
    if not hf.is_file():
        raise SystemExit("PREREG_GATEA.sha256 missing: the coordinator hashes the prereg first")
    r = subprocess.run(["sha256sum", "-c", "--quiet", str(hf)], cwd=str(GA), capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("PREREG_GATEA.sha256 does not verify:\n" + r.stdout[-800:] + r.stderr[-400:])


def run(transport, prompts, label, out, model_key, stop_usd, run_id, max_inflight=16, limit=None, ledger_path=None, check_hash=True,
        rpm=120, tpm=500_000):
    if check_hash:
        verify_prereg()
    assert "final" not in str(prompts) and "/sealed/" not in str(prompts)
    m = MODELS[model_key]
    P = PROVIDERS[m["provider"]]
    recs = [json.loads(x) for x in Path(prompts).read_text().splitlines() if x.strip()]
    recs = recs[:limit] if limit else recs
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    led = Ledger(m["provider"], P, stop_usd, path=ledger_path)
    cl = Client(model_key, m, P, transport, led, run_id, DECODING, max_inflight=max_inflight, rpm=rpm, tpm=tpm)
    meta = {"label": label, "model": m["id"], "n": len(recs), "run_id": run_id, "stop_usd": stop_usd, "decoding": DECODING,
            "request": m.get("request"), "prompts_sha256": hashlib.sha256(Path(prompts).read_bytes()).hexdigest(),
            "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "ledger_before": led.spent(),
            "time": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
    (out / f"{label}__meta.json").write_text(json.dumps(meta, indent=1))
    t0 = time.time()
    res = cl.complete_many([(r["messages"], f"gateA|{label}|{r['id']}") for r in recs])
    n_len = 0
    with open(out / f"{label}__gen.jsonl", "w") as f:
        for r, x in zip(recs, res):
            n_len += x.get("finish_reason") == "length"
            f.write(json.dumps({"id": r["id"], "task": r["task"], "episode_id": r["episode_id"], "attempt": r["attempt"],
                                "visible": (x.get("content") or "").strip(), "raw": x.get("reasoning") or "", "think_closed": None,
                                "think_tokens": x.get("reasoning_tokens_reported"), "think_empty": None,
                                "new_tokens": x.get("completion_tokens"), "finish": x.get("finish_reason"),
                                "prompt_tokens": x.get("prompt_tokens"), "cost_nd": x.get("cost_nd"), "cache_hit": x.get("cache_hit"),
                                "budget_stop": bool(x.get("budget_stop")), "served_model": x.get("served_model")}, ensure_ascii=False) + "\n")
    summ = {"label": label, "n": len(recs), "seconds": round(time.time() - t0, 1), "finish_length": n_len,
            "budget_stops": sum(bool(x.get("budget_stop")) for x in res), "client_stats": cl.stats,
            "cost_usd_this_label": round(sum((x.get("cost_nd") or 0) for x in res if not x.get("cache_hit")) / 1e9, 4),
            "ledger_after": led.spent(), "time": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
    (out / f"{label}__gen.summary.json").write_text(json.dumps(summ, indent=1, default=str))
    (out / f"{label}__gen.done").write_text("ok\n")
    print("SUMMARY", json.dumps(summ, default=str), flush=True)
    return summ
