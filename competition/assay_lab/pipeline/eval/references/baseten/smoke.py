"""Smoke for the reference panel, on TRAINING items only (assay_lab/v3/train/probe400.jsonl, split "train"). Claude, 2026-12-05.

Selection (fixed): per family growth / v2 / kill, the `per_family` probe400 episodes with the lowest
sha256("baseten-smoke-2026-12-05|" + episode_id); CP: the `cp_pairs` probe400 pairs (both members present) with the lowest
sha256("baseten-smoke-2026-12-05|" + pair_id). Every path the panel uses is exercised:
  growth  -> run_v3_api (growth_adapter.rollout = model_dev.run_batch)            [GH-I's path]
  growth  -> run_dev_api.run_growth_layout (submission growth_runner) on the SAME episodes, written as a training layout file; its
             requests are byte-identical to the V3 path's, so they must all be cache hits (a free prompt-identity check)  [growth dev]
  v2/kill -> run_v3_api (_engine.Fam.rollout)                                    [open v2 / open kill]
  CP      -> run_dev_api.run_cp_set (submission cp_runner) on a training data root: probe400's v3tr cases + v3/cp/work/data  [CP dev]
Parameter probes per model, on the first growth prompt of the first smoke episode: cap honoured (max_tokens 64; max_completion_tokens
64), seed / temperature 0 accepted, reasoning_effort omitted vs "none" vs "high", and a repeat of the "high" request with the cache
bypassed (determinism). Ledger: the Baseten ledger with a $3.00 stop (providers.SMOKE_STOP_USD).
Outputs: smoke/<run_id>/ (per model per path outputs, params.json, SMOKE_SUMMARY.json).
"""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_v3_api as R  # noqa: E402  (installs the V3 path guard)
import run_dev_api as D  # noqa: E402
import apigen  # noqa: E402
import providers as PV  # noqa: E402
from ledger import Ledger, dump, sha  # noqa: E402

PROBE = Path("/workspace/participant/halo-assay-investigator/assay_lab/v3/train/probe400.jsonl")
PROBE_SHA = "see PROBE400_MANIFEST.json"
CP_WORK_DATA = Path("/workspace/participant/halo-assay-investigator/assay_lab/v3/cp/work/data")
SALT = "baseten-smoke-2026-12-05|"


def date():
    return subprocess.run(["date"], capture_output=True, text=True).stdout.strip()


def h(s):
    return hashlib.sha256((SALT + s).encode()).hexdigest()


def load_probe():
    p = R.check_path(PROBE)
    eps = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    assert all(e["split"] == "train" for e in eps), "probe400 must be training items only"
    return eps


def select(eps, per_family, cp_pairs):
    sel = {}
    for fam in ("growth", "v2", "kill"):
        fe = sorted((e for e in eps if e["family"] == fam), key=lambda e: h(e["episode_id"]))
        sel[fam] = fe[:per_family]
    pairs = {}
    for e in eps:
        if e["family"] == "cp":
            pairs.setdefault(e["hidden"]["pair_id"], []).append(e)
    full = sorted((p for p, v in pairs.items() if len(v) == 2), key=h)
    sel["cp"] = [e for p in full[:cp_pairs] for e in sorted(pairs[p], key=lambda e: e["public"]["case_id"])]
    return sel


def build_root(root, growth_eps, cp_eps):
    """A training data root in the eval-data layout the submission runners read."""
    root = R.check_path(root)
    g = root / "growth/train"
    g.mkdir(parents=True, exist_ok=True)
    (g / "probe_growth.jsonl").write_text("".join(json.dumps(e["public"], ensure_ascii=False) + "\n" for e in growth_eps))
    (g / "hidden.jsonl").write_text("".join(json.dumps(e["hidden"], ensure_ascii=False) + "\n" for e in growth_eps))
    c = root / "cellpainting/cases"
    c.mkdir(parents=True, exist_ok=True)
    split = {e["public"]["case_id"].split("_")[0] for e in cp_eps}
    assert split == {"v3tr"}, split
    (c / "v3tr_public.jsonl").write_text("".join(json.dumps(e["public"], ensure_ascii=False) + "\n" for e in cp_eps))
    (c / "v3tr_hidden.jsonl").write_text("".join(json.dumps(e["hidden"], ensure_ascii=False) + "\n" for e in cp_eps))
    d = root / "cellpainting/data"
    d.mkdir(parents=True, exist_ok=True)
    for f in ("items_v3tr.jsonl", "outputs_v3tr.json"):
        if not (d / f).exists():
            os.symlink(CP_WORK_DATA / f, d / f)
    return root, g / "probe_growth.jsonl", c / "v3tr_public.jsonl", c / "v3tr_hidden.jsonl"


def make_client(key, transport, ledger, run, max_inflight, overrides=None):
    m = PV.model(key)
    return apigen.Client(key, m, PV.PROVIDERS[m["provider"]], transport, ledger, run, PV.DECODING, max_inflight=max_inflight,
                         overrides=overrides)


def run_paths(client, sel, root_files, outdir, label):
    root, gpath, cpub, chid = root_files
    out = {}
    out["growth_v3path"] = R.run_set("smoke_growth", PROBE, "growth", client, outdir, label, ids=[e["episode_id"] for e in sel["growth"]],
                                     split="train", chunk=96)
    out["growth_devpath"] = D.run_growth_layout(client, gpath, outdir, label, set_name="smoke_growth_dev", expect_n=len(sel["growth"]))
    for fam in ("v2", "kill"):
        out[fam] = R.run_set(f"smoke_{fam}", PROBE, fam, client, outdir, label, ids=[e["episode_id"] for e in sel[fam]], split="train", chunk=96)
    out["cp"] = D.run_cp_set(client, root, cpub, chid, "v3tr", outdir, label, set_name="smoke_cp", expect_pairs=len(sel["cp"]) // 2)
    return out


# ---------------- parameter probes ----------------
def raw_probe(client, body, tag, hold_tokens=32768):
    """One request outside the episode loops, with a hold large enough even if the cap were ignored; no cap / served-model assertion."""
    hold = (len(dump(body["messages"]).encode()) + 1024) * client.pin + hold_tokens * client.pout
    key = sha(dump({"provider": client.ledger.provider, "probe": tag, "body": body}))
    state, rid = client.ledger.reserve(key, client.key, client.run, "probe|" + tag, hold, use_cache=False)
    t0 = time.time()
    r = client.transport("POST", "/chat/completions", body)
    st = r.get("status")
    if st == 200:
        data = json.loads(r["text"])
        u = data.get("usage") or {}
        p, c = int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))
        cost = p * client.pin + c * client.pout
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        res = {"status": st, "served_model": data.get("model"), "finish_reason": data["choices"][0].get("finish_reason"), "usage": u,
               "content": msg.get("content"), "reasoning": msg.get("reasoning_content") or msg.get("reasoning"),
               "message_keys": sorted(msg), "latency_s": round(time.time() - t0, 2), "rl_headers": r.get("headers"),
               "cost_nd": cost, "body_params": {k: v for k, v in body.items() if k != "messages"}}
        res["hold_exceeded"] = cost > hold
        client.ledger.settle(rid, cost, cost, st, res)
        return res
    release = st in (400, 401, 403, 404, 422, 429, 529)
    client.ledger.fail(rid, st, str(st), release=release)
    return {"status": st, "error": (r.get("text") or r.get("error") or "")[:800], "rl_headers": r.get("headers"),
            "body_params": {k: v for k, v in body.items() if k != "messages"}}


def params_probe(client, msgs):
    out = {"model": client.m["id"]}
    base = client.body(msgs)
    # 1. cap / seed / temperature acceptance, with a tiny cap
    b = dict(base, max_tokens=64)
    r = raw_probe(client, b, "cap_max_tokens_64")
    out["cap_max_tokens_64"] = r
    overrides = {}
    if r["status"] == 400:
        for drop in ("seed", "temperature"):
            b2 = {k: v for k, v in b.items() if k != drop and k not in overrides}
            r2 = raw_probe(client, b2, f"cap_max_tokens_64_without_{drop}")
            out[f"cap_max_tokens_64_without_{drop}"] = r2
            if r2["status"] == 200:
                overrides[drop] = None
                break
    client.overrides.update(overrides)
    out["overrides_applied"] = overrides
    b = client.body(msgs)
    b.pop("max_tokens", None)
    b["max_completion_tokens"] = 64
    out["cap_max_completion_tokens_64"] = raw_probe(client, b, "cap_max_completion_tokens_64")
    # 2. reasoning effort: omitted / none (full cap), and the panel's "high" request through the normal client (cached for the episodes)
    out["effort_omitted"] = raw_probe(client, client.body(msgs, reasoning_effort=None), "effort_omitted")
    out["effort_none"] = raw_probe(client, client.body(msgs, reasoning_effort="none"), "effort_none")
    hi = client.complete(msgs, "probe|effort_high")
    out["effort_high"] = {k: hi.get(k) for k in ("finish_reason", "prompt_tokens", "completion_tokens", "reasoning_chars", "content_chars",
                                                  "reasoning_tokens_reported", "latency_s", "rl_headers", "content", "body_params", "cache_hit")}
    # 3. determinism: the same "high" request again, cache bypassed
    again = client.complete(msgs, "probe|effort_high_repeat", use_cache=False)
    out["repeat_high_identical_content"] = again["content"] == hi["content"]
    out["repeat_high_identical_reasoning"] = again.get("reasoning") == hi.get("reasoning")
    out["repeat_high"] = {k: again.get(k) for k in ("completion_tokens", "reasoning_chars", "content")}
    return out


def _effective_rpm(ledger, run, model):
    rows = [r for r in ledger.rows(run) if r[1] == model and not str(r[3]).startswith("probe|")]
    ts = sorted(r[9] for r in rows if r[9])
    lat = [r[10] - r[9] for r in rows if r[9] and r[10] and r[7] == "ok"]
    if len(ts) < 2:
        return {"requests": len(ts)}
    span = (max(r[10] or r[9] for r in rows) - ts[0]) / 60
    return {"requests": len(rows), "ok": sum(r[7] == "ok" for r in rows), "span_min": round(span, 2), "effective_rpm": round(len(rows) / span, 2),
            "latency_s_median": round(statistics.median(lat), 1) if lat else None, "latency_s_max": round(max(lat), 1) if lat else None,
            "status_counts": {s: sum(r[7] == s for r in rows) for s in sorted({r[7] for r in rows})}}


def main(transport, run_id, models, per_family=5, cp_pairs=3, params=True, episodes=True, max_inflight=16, ledger_path=None,
         stop_usd=PV.SMOKE_STOP_USD, provider_cfg=None):
    t0 = time.time()
    out_root = R.check_path(HERE / "smoke" / run_id)
    out_root.mkdir(parents=True, exist_ok=True)
    eps = load_probe()
    sel = select(eps, per_family, cp_pairs)
    root_files = build_root(out_root / "data", sel["growth"], sel["cp"])
    (out_root / "selection.json").write_text(json.dumps({f: [e["episode_id"] for e in v] for f, v in sel.items()}, indent=1))
    cfg = provider_cfg or PV.PROVIDERS["baseten"]
    ledger = Ledger("baseten", cfg, stop_usd, ledger_path)
    clients = {k: make_client(k, transport, ledger, run_id, max_inflight) for k in models}
    first_growth = sel["growth"][0]
    import growth_adapter as GA
    p_msgs = GA.decision_states(first_growth)[0][0]["eval_messages"]
    results, errors = {k: {} for k in models}, {}

    def work(k):
        c = clients[k]
        try:
            if params:
                results[k]["params"] = params_probe(c, p_msgs)
                (out_root / f"params_{k}.json").write_text(json.dumps(results[k]["params"], indent=1, ensure_ascii=False))
            if episodes:
                results[k]["paths"] = run_paths(c, sel, root_files, out_root / k, k)
        except Exception as e:  # noqa: BLE001
            errors[k] = f"{type(e).__name__}: {str(e)[:800]}"
        results[k]["client_stats"] = c.stats
        results[k]["pacer"] = {"rpm": c.pacer.rpm, "tpm": c.pacer.tpm, "limits_seen": c.pacer.limits_seen, "penalties": c.pacer.penalties}
        results[k]["rpm"] = _effective_rpm(ledger, run_id, k)

    th = [threading.Thread(target=work, args=(k,)) for k in models]
    for t in th:
        t.start()
    for t in th:
        t.join()
    summ = {"run_id": run_id, "date": date(), "wall_min": round((time.time() - t0) / 60, 2), "probe400": str(PROBE),
            "probe400_sha256": D.sha(PROBE), "selection": {f: len(v) for f, v in sel.items()}, "ledger": ledger.spent(),
            "errors": errors, "results": results}
    (out_root / "SMOKE_SUMMARY.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False, default=str))
    print(json.dumps({"errors": errors, "ledger": summ["ledger"], "wall_min": summ["wall_min"]}, indent=1), flush=True)
    return summ


def recheck(transport, run_id, model, family, ids, cap, max_inflight=8):
    """Re-run named probe400 TRAINING episodes of one family for one model with a different completion cap (same $3 smoke stop).
    Used to test whether turns that hit the 8,192 cap in the smoke finish under a larger cap."""
    eps = load_probe()
    assert set(ids) <= {e["episode_id"] for e in eps if e["family"] == family}, "ids must be probe400 training episodes of this family"
    ledger = Ledger("baseten", PV.PROVIDERS["baseten"], PV.SMOKE_STOP_USD)
    m = PV.model(model)
    c = apigen.Client(model, m, PV.PROVIDERS[m["provider"]], transport, ledger, run_id, dict(PV.DECODING, cap=cap), max_inflight=max_inflight)
    out = R.check_path(HERE / "smoke" / run_id / f"recheck_{model}_cap{cap}")
    s = R.run_set(f"recheck_{family}", PROBE, family, c, out, model, ids=ids, split="train")
    rows = [json.loads(x) for x in next(out.glob("*.chunk000.gens.jsonl")).read_text().splitlines() if x.strip()]
    res = {"model": model, "cap": cap, "strict": s["strict"], "n": s["n"], "ledger": ledger.spent(),
           "turns": [{k: g.get(k) for k in ("tag", "completion_tokens", "finish_reason", "content_chars", "reasoning_chars", "cost_nd")}
                     for g in rows]}
    (out / "RECHECK.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res
