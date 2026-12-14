"""V3-format sets through the API generator: adapted copy of assay_lab/v3/eval/run_v3_eval.py (that file is not modified).

What is the same as run_v3_eval.py: the V3 family adapters (v3/envs/, sha-pinned frozen code), the per-episode record schema
(episode_id, case_id, pair_key, family, split, render, heldout_set, cluster, claim_type, gold_verdict, pred_verdict, strict,
verdict_accuracy, invalid_actions, n_turns, score, turns), waves() for repeated case ids, summarize() / cluster_boot() (copied
verbatim: B = 2,000, random.Random(20261204), descriptive only), and the "never final or sealed" assertions (V3 path guard installed).
Cost fields: "usd" is the cost of every response the episodes used, at the ledger's price (a response reused from the request cache
counts at its original cost, so usd / episode is what a fresh run costs); "usd_new_spend" excludes cache hits.
What differs (the generator only):
  growth  : growth_adapter.rollout = the frozen overnight_assay/growth_stage0/model_dev.run_batch itself, with apigen.growth_generate as
            its generate(); run_v3_eval's hf mode passes run_growth_base.make_generate there instead (chat.jinja, 128 new tokens).
  v2/kill : the adapters' rollout (_engine.Fam.rollout), the torch-free mirror of assay_lab/modal/eval_v2sft.run_split that the V3
            adapters ship for CPU scoring: same msgs, same engine.Env / kengine.KEnv, engine.parse_action on visible.strip(), same
            scorer. run_v3_eval's hf mode calls run_split itself (which needs torch and token ids, which an API does not return).
  cp      : not used by the panel (CP dev runs through the submission runner, run_dev_api.py).
Episodes may be filtered by render (the open sets hold each case twice; the panel runs the eval_wording render, the unit of PREREG_V3
section 4) and are run in fixed chunks (order: sha256("baseten-panel-order|" + episode_id)), each chunk written when done, so a rerun
resumes and a budget stop leaves whole chunks. Per turn, each record carries the API usage ("api") from the generation log.
"""
import sys
sys.dont_write_bytecode = True
V3 = "/workspace/participant/halo-assay-investigator/assay_lab/v3"
sys.path.insert(0, V3)
import guard  # noqa: E402
guard.install()
sys.path.insert(0, V3 + "/envs")
import _common as C  # noqa: E402

import hashlib  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import random  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import apigen  # noqa: E402

FAMILIES = ("growth", "v2", "kill")
BOOT_B, BOOT_SEED = 2000, 20261204
ORDER_SALT = "baseten-panel-order|"
SLIM = ("completion_tokens", "prompt_tokens", "cached_tokens", "reasoning_chars", "content_chars", "finish_reason", "cost_nd", "cache_hit",
        "budget_stop", "content_null", "content_has_think_tag", "seed", "request_id")


def date():
    return subprocess.run(["date"], capture_output=True, text=True).stdout.strip()


def check_path(p):
    p = Path(p).resolve()
    assert "final" not in str(p) and "/sealed/" not in str(p), f"refusing a final or sealed path: {p}"
    return p


def waves(eps):  # verbatim from run_v3_eval.py
    out, seen = [], {}
    for ep in eps:
        cid = ep["public"]["case_id"]
        k = seen.get(cid, 0)
        seen[cid] = k + 1
        if k == len(out):
            out.append([])
        out[k].append(ep)
    return out


def cluster_boot(recs, B=BOOT_B, seed=BOOT_SEED):  # verbatim from run_v3_eval.py
    by = defaultdict(lambda: [0, 0])
    for r in recs:
        by[r["cluster"]][0] += r["strict"]
        by[r["cluster"]][1] += 1
    keys = sorted(by)
    rng = random.Random(seed)
    vals = []
    for _ in range(B):
        s = n = 0
        for _k in keys:
            c = by[keys[rng.randrange(len(keys))]]
            s += c[0]
            n += c[1]
        vals.append(s / n)
    vals.sort()
    return {"clusters": len(keys), "B": B, "seed": seed, "lo": round(vals[int(0.025 * B)], 4), "hi": round(vals[int(0.975 * B) - 1], 4)}


def summarize(recs):  # verbatim from run_v3_eval.py
    n = len(recs)
    c = Counter()
    per_class = defaultdict(lambda: [0, 0])
    per_type = defaultdict(lambda: [0, 0])
    per_render = defaultdict(lambda: [0, 0])
    per_set = defaultdict(lambda: [0, 0])
    for r in recs:
        per_render[str(r.get("render"))][0] += r["strict"]
        per_render[str(r.get("render"))][1] += 1
        per_set[str(r.get("heldout_set"))][0] += r["strict"]
        per_set[str(r.get("heldout_set"))][1] += 1
        c["strict"] += r["strict"]
        c["verdict_accuracy"] += r["verdict_accuracy"]
        c["episodes_with_invalid"] += bool(r["invalid_actions"])
        per_class[r["gold_verdict"]][0] += r["verdict_accuracy"]
        per_class[r["gold_verdict"]][1] += 1
        per_type[str(r["claim_type"])][0] += r["strict"]
        per_type[str(r["claim_type"])][1] += 1
    return {"n": n, "strict": c["strict"], "strict_rate": round(c["strict"] / n, 4) if n else None, "verdict_accuracy": c["verdict_accuracy"],
            "episodes_with_invalid_action": c["episodes_with_invalid"],
            "recall_per_class": {k: f"{v[0]}/{v[1]}" for k, v in sorted(per_class.items())},
            "strict_per_claim_type": {k: f"{v[0]}/{v[1]}" for k, v in sorted(per_type.items())},
            "strict_per_render": {k: f"{v[0]}/{v[1]}" for k, v in sorted(per_render.items())},
            "strict_per_heldout_set": {k: f"{v[0]}/{v[1]}" for k, v in sorted(per_set.items())},
            "cluster_bootstrap_strict_rate_95": cluster_boot(recs) if n else None}


def load_eps(path, family, render=None, ids=None, split=None):
    path = check_path(path)
    eps = [e for e in C.load_jsonl(path) if e["family"] == family]
    if render:
        eps = [e for e in eps if e.get("render") == render]
    if split:
        assert all(e.get("split") == split for e in eps), f"{path}: an episode is not split {split!r}"
    if ids is not None:
        want = set(ids)
        eps = [e for e in eps if e["episode_id"] in want]
        assert len(eps) == len(want), "episode ids missing"
    for e in eps:
        assert not str(e["public"]["case_id"]).startswith("final") and "final" not in str(e.get("split", "")), e["episode_id"]
    return path, eps


# ---------------- per-family rollout -> {case_id: (score dict, turns)} ----------------
def roll(fam, eps, client, set_tag, glog):
    A = importlib.import_module(f"{fam}_adapter")
    if fam == "growth":
        recs = A.rollout(eps, apigen.growth_generate(client, glog, set_tag))
        out = {}
        for r in recs:  # = run_v3_eval.run_growth's post-processing
            last = r["turns"][-1]["raw"] if r["turns"] else ""
            try:
                pv = json.loads(last).get("verdict")
            except (ValueError, AttributeError):
                pv = None
            out[r["case_id"]] = ({"strict": bool(r["strict"]), "verdict_accuracy": bool(r["verdict_accuracy"]), "verdict": pv,
                                  "invalid_actions": r["invalid_actions"], "cost": r["cost"]}, r["turns"])
        return out
    case_of = {}
    for ep in eps:
        case_of.setdefault(ep["public"]["prompt"], ep["public"]["case_id"])
    if len(case_of) != len(eps):
        print(f"note: {len(eps) - len(case_of)} {fam} episodes share a first prompt with another (requests identical; tags use the first)",
              flush=True)
    res = A.rollout(eps, apigen.msgs_generate(client, glog, set_tag, case_of))
    out = {}
    for r in res:  # = run_v3_eval.run_engine's post-processing
        sc = r["score"]
        out[r["case_id"]] = ({"strict": sc["strict"] == 1, "verdict_accuracy": sc["verdict_accuracy"] == 1, "verdict": sc.get("verdict"),
                              "invalid_actions": sum(t["invalid"] for t in r["turns"]), "no_verdict": sc.get("no_verdict"),
                              "rule_observed": sc.get("rule_observed")}, r["turns"])
    return out


def parse_failed(fam, turn):
    if fam == "growth":
        try:
            json.loads(turn.get("raw") or "")
            return False
        except ValueError:
            return True
    return turn.get("action") is None


def records(fam, eps, client, set_tag, glog):
    results = {}
    for w, wave in enumerate(waves(eps)):
        results.update({(w, c): v for c, v in roll(fam, wave, client, set_tag, glog).items()})
    api = {(g["case_id"], g["turn"]): g for g in glog}
    recs = []
    for w, wave in enumerate(waves(eps)):
        for ep in wave:
            cid = ep["public"]["case_id"]
            sc, turns = results[(w, cid)]
            for k, t in enumerate(turns):
                g = api.get((cid, k)) or {}
                t["api"] = {x: g.get(x) for x in SLIM}
                t["parse_failed"] = parse_failed(fam, t)
            recs.append({"episode_id": ep["episode_id"], "case_id": cid, "pair_key": ep.get("pair_key"), "family": fam,
                         "split": ep.get("split"), "render": ep.get("render"), "heldout_set": (ep.get("axes") or {}).get("heldout_set"),
                         "cluster": C.cluster_id(ep), "claim_type": (ep.get("axes") or {}).get("claim_type"),
                         "gold_verdict": ep["hidden"]["verdict"], "pred_verdict": sc.get("verdict"), "strict": bool(sc["strict"]),
                         "verdict_accuracy": bool(sc["verdict_accuracy"]), "invalid_actions": sc.get("invalid_actions") or 0,
                         "n_turns": len(turns), "score": sc, "turns": turns,
                         "budget_stopped": any((t["api"] or {}).get("budget_stop") for t in turns)})
    return recs


def api_stats(recs):
    turns = [t for r in recs for t in r["turns"]]
    n, nt = len(recs), len(turns)
    s = lambda f: sum((t["api"] or {}).get(f) or 0 for t in turns)  # noqa: E731
    return {"episodes": n, "turns": nt, "turns_per_episode": round(nt / n, 3) if n else None,
            "prompt_tokens_per_turn": round(s("prompt_tokens") / nt, 1) if nt else None,
            "completion_tokens_per_turn": round(s("completion_tokens") / nt, 1) if nt else None,
            "completion_tokens_per_episode": round(s("completion_tokens") / n, 1) if n else None,
            "reasoning_chars_per_turn": round(s("reasoning_chars") / nt, 1) if nt else None,
            "visible_chars_per_turn": round(s("content_chars") / nt, 1) if nt else None,
            "usd": s("cost_nd") / 1e9, "usd_per_episode": round(s("cost_nd") / 1e9 / n, 6) if n else None,
            "usd_new_spend": sum(((t["api"] or {}).get("cost_nd") or 0) for t in turns if not (t["api"] or {}).get("cache_hit")) / 1e9,
            "parse_failed_turns": sum(bool(t.get("parse_failed")) for t in turns),
            "finish_length_turns": sum((t["api"] or {}).get("finish_reason") == "length" for t in turns),
            "empty_visible_turns": sum(not (t["api"] or {}).get("content_chars") for t in turns),
            "think_tag_in_visible_turns": sum(bool((t["api"] or {}).get("content_has_think_tag")) for t in turns),
            "cache_hit_turns": sum(bool((t["api"] or {}).get("cache_hit")) for t in turns)}


def run_set(set_name, path, fam, client, outdir, label, render=None, expect_n=None, chunk=96, ids=None, split=None):
    """Run one V3-format set for one model. Writes <label>__<fam>__<stem>.jsonl / .summary.json / .gens.jsonl in outdir."""
    path, eps = load_eps(path, fam, render, ids, split)
    if expect_n is not None:
        assert len(eps) == expect_n, f"{set_name}: {len(eps)} episodes, expected {expect_n}"
    outdir = check_path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stem = f"{label}__{fam}__{path.stem}" + (f"__{render}" if render else "")
    order = sorted(eps, key=lambda e: hashlib.sha256((ORDER_SALT + e["episode_id"]).encode()).hexdigest())
    chunks = [order[i:i + chunk] for i in range(0, len(order), chunk)]
    t0 = time.time()
    done_recs, excluded = {}, []
    for ci, ch in enumerate(chunks):
        cf = outdir / f"{stem}.chunk{ci:03d}.jsonl"
        gf = outdir / f"{stem}.chunk{ci:03d}.gens.jsonl"
        if cf.exists():
            recs = [json.loads(x) for x in cf.read_text().splitlines() if x.strip()]
        else:
            if client.stopped:
                break
            glog = []
            recs = records(fam, ch, client, f"{set_name}|{label}", glog)
            with open(gf, "w") as f:
                for g in sorted(glog, key=lambda g: (g["case_id"], g["turn"])):
                    f.write(json.dumps(g, ensure_ascii=False) + "\n")
            if any(r["budget_stopped"] for r in recs):  # quarantined, never merged; the set is reported partial
                (outdir / f"{stem}.chunk{ci:03d}.BUDGET_STOPPED.jsonl").write_text(
                    "".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in recs))
                excluded += [r["episode_id"] for r in recs]
                break
            tmp = cf.with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in recs))
            os.replace(tmp, cf)
        for r in recs:
            done_recs[r["episode_id"]] = r
        sp = client.ledger.spent()
        print(f"[{date()}] {label} {set_name}: chunk {ci + 1}/{len(chunks)} ({len(done_recs)}/{len(eps)} episodes) "
              f"{(time.time() - t0) / 60:.1f} min; ledger committed ${sp['committed_usd']:.4f}", flush=True)
    recs = [done_recs[e["episode_id"]] for e in eps if e["episode_id"] in done_recs]  # file order, as run_v3_eval
    partial = len(recs) < len(eps)
    with open(outdir / f"{stem}.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    summ = {"label": label, "set": set_name, "family": fam, "episodes_file": str(path), "episodes_sha256": C.file_sha(path),
            "render_filter": render, "n_planned": len(eps), "partial": partial, "excluded_budget_stopped": excluded,
            "generator": "api", "model": client.m["id"], "provider": client.ledger.provider,
            "request_params": {k: v for k, v in client.body([{"role": "user", "content": "x"}]).items() if k not in ("messages", "seed")},
            "seed_rule": "int(sha256('baseten-panel-2026-12-05|' + canonical JSON of the messages)[:8], 16) % 1,000,000 + 1",
            "eval_loop": {"growth": "growth_adapter.rollout = model_dev.run_batch (frozen)",
                          "v2": "_engine.Fam.rollout (torch-free mirror of eval_v2sft.run_split; engine.Env)",
                          "kill": "_engine.Fam.rollout (torch-free mirror of eval_v2sft.run_split; kengine.KEnv)"}[fam],
            **summarize(recs), "api": api_stats(recs), "eval_s": round(time.time() - t0, 1),
            "adapters_sha256": {p.name: C.file_sha(p) for p in sorted(Path(V3, "envs").glob("*.py"))},
            "runner_sha256": C.file_sha(__file__), "apigen_sha256": C.file_sha(apigen.__file__), "date": date()}
    (outdir / f"{stem}.summary.json").write_text(json.dumps(summ, indent=1))
    print("PANEL_SET_SUMMARY", json.dumps({k: summ[k] for k in ("label", "set", "n", "n_planned", "partial", "strict", "strict_rate",
                                                                 "verdict_accuracy")} | {"usd": summ["api"]["usd"]}), flush=True)
    return summ
