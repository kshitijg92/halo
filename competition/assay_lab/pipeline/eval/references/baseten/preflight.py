"""No-network preflights for the reference panel (Claude, 2026-12-05). Never calls a model; uses a throwaway ledger in --work.

  oracle   : every probe400 TRAINING episode (CP: complete pairs) through every panel path, with a fake transport that answers each
             request with the oracle target for exactly that message list (looked up by sha256 of the canonical JSON of the messages;
             targets from the V3 adapters' decision_states). Pass = every episode strict, 0 lookup misses, and the growth dev path's
             requests are all cache hits of the V3 path's (identical messages). This checks the plug-in, not any model.
  dry-eval : the panel's eval sets through the same paths with a canned EMPTY reply (no model, no network), to confirm the set sizes
             (288 / 56 / 320 members = 160 pairs / 525 / 100) and that every loop runs to the end. All episodes score 0 by construction.
             Outputs go to --work (scratch) and are deleted at the end; only counts are printed.
Usage: python -I -B preflight.py oracle --work DIR      python -I -B preflight.py dry-eval --work DIR
"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_v3_api as R  # noqa: E402
import run_dev_api as D  # noqa: E402
import smoke as S  # noqa: E402
import apigen  # noqa: E402
import providers as PV  # noqa: E402
from ledger import Ledger, dump, sha  # noqa: E402

FAKE_CFG = dict(PV.PROVIDERS["baseten"], hard_stop_usd=1e6)


def oracle(work):
    import importlib
    eps = S.load_probe()
    targets, n_states = {}, 0
    sel = {f: [e for e in eps if e["family"] == f] for f in ("growth", "v2", "kill")}
    pairs = {}
    for e in eps:
        if e["family"] == "cp":
            pairs.setdefault(e["hidden"]["pair_id"], []).append(e)
    sel["cp"] = [e for p in sorted(pairs) if len(pairs[p]) == 2 for e in sorted(pairs[p], key=lambda e: e["public"]["case_id"])]
    for fam, fe in sel.items():
        A = importlib.import_module(f"{fam}_adapter")
        for ep in fe:
            for s in A.decision_states(ep)[0]:
                targets[sha(dump(s["eval_messages"]))] = s["target"]
                n_states += 1
    misses = []

    def reply(msgs):
        t = targets.get(sha(dump(msgs)))
        if t is None:
            misses.append(sha(dump(msgs))[:12])
        return t or ""
    model = PV.MODELS["gpt-oss-120b"]
    ledger = Ledger("baseten", FAKE_CFG, 1e5, Path(work) / "preflight_ledger.sqlite")
    client = apigen.Client("gpt-oss-120b", model, FAKE_CFG, apigen.fake_transport(model["id"], reply), ledger, "preflight", PV.DECODING,
                           max_inflight=8, rpm=1e9, tpm=1e12)
    root_files = S.build_root(Path(work) / "data", sel["growth"], sel["cp"])
    out = Path(work) / "out"
    res = {"states": n_states, "episodes": {f: len(v) for f, v in sel.items()}}
    res["growth_v3path"] = R.run_set("pf_growth", S.PROBE, "growth", client, out, "oracle", ids=[e["episode_id"] for e in sel["growth"]],
                                     split="train")
    res["growth_devpath"] = D.run_growth_layout(client, root_files[1], out, "oracle", set_name="pf_growth_dev", expect_n=len(sel["growth"]))
    for fam in ("v2", "kill"):
        res[fam] = R.run_set(f"pf_{fam}", S.PROBE, fam, client, out, "oracle", ids=[e["episode_id"] for e in sel[fam]], split="train")
    res["cp"] = D.run_cp_set(client, root_files[0], root_files[2], root_files[3], "v3tr", out, "oracle", set_name="pf_cp",
                             expect_pairs=len(sel["cp"]) // 2)
    short = {"misses": len(misses), "states": n_states, "client_stats": client.stats,
             "growth_v3path": (res["growth_v3path"]["strict"], res["growth_v3path"]["n"]),
             "growth_devpath": (res["growth_devpath"]["strict"], res["growth_devpath"]["n"], "cache_hit_turns",
                                res["growth_devpath"]["api"]["cache_hit_turns"], "turns", res["growth_devpath"]["api"]["turns"]),
             "v2": (res["v2"]["strict"], res["v2"]["n"]), "kill": (res["kill"]["strict"], res["kill"]["n"]),
             "cp_pairs": (res["cp"]["strict"], res["cp"]["n"], "members", res["cp"]["member_strict"], res["cp"]["members"]),
             "template_kwargs_seen": {"growth_dev": res["growth_devpath"]["template_kwargs_seen"], "cp": res["cp"]["template_kwargs_seen"]}}
    ok = (not misses and all(res[k]["strict"] == res[k]["n"] for k in ("growth_v3path", "growth_devpath", "v2", "kill", "cp"))
          and res["growth_devpath"]["api"]["cache_hit_turns"] == res["growth_devpath"]["api"]["turns"])
    short["PASS"] = ok
    return short


def dry_eval(work):
    import panel as PN
    model = PV.MODELS["gpt-oss-120b"]
    ledger = Ledger("baseten", FAKE_CFG, 1e5, Path(work) / "dry_ledger.sqlite")
    client = apigen.Client("gpt-oss-120b", model, FAKE_CFG, apigen.fake_transport(model["id"], lambda m: ""), ledger, "dry", PV.DECODING,
                           max_inflight=8, rpm=1e9, tpm=1e12)
    out = Path(work) / "dry_out"
    counts = {}
    for name in PN.ORDER:
        s = PN.run_one(name, client, out, "dry")
        counts[name] = {"n": s.get("n"), "n_planned": s.get("n_planned", s.get("n_planned_units")), "strict": s.get("strict"),
                        "members": s.get("members"), "turns": s["api"]["turns"]}
    shutil.rmtree(out, ignore_errors=True)
    return {"counts": counts, "expected": {k: v["expect"] for k, v in PN.SETS.items()}, "client_stats": client.stats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["oracle", "dry-eval"])
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    work = R.check_path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    res = oracle(work) if a.mode == "oracle" else dry_eval(work)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
