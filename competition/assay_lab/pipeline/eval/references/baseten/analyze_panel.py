"""Analysis for the open-weight reference panel (PREREG_BASETEN_PANEL_DRAFT.md section 6). Descriptive only. Claude, 2026-12-05.
Written before any panel output existed and tested only on no-network dry-run files; the comparator files below were NOT opened by
the lane that wrote this (they are named, and read only when this script runs after the panel).

Per set and per model: strict / n, strict rate with a 95% interval, verdict accuracy, invalid-action share, and the cost profile
(turns, billed completion tokens, reasoning and visible characters, $ per episode). Comparisons, paired on identical episodes:
panel model - V3 s20261202 and panel model - base. Each set keeps the interval convention of its existing V3 report:
  ghi        : analyze_indep.py's statistic (copied here, generalised to any arm set): B = 10,000 resamples of the 52 cell-line clusters
               (hidden.cluster), random.Random(20261204), the SAME draws for every arm, rate = strict / episodes in the draw.
  growth_dev : ship_rule_v3.paired_cluster_bootstrap (imported unchanged): fresh numpy default_rng(20261204) per comparison,
               B = 10,000, the 8 growth dev hidden.cluster units (eval_data_dev/growth/dev/hidden.jsonl, sha 0dd26b44...).
  cp_dev     : the same function with each of the 160 pairs as its own cluster (a pair is strict iff both members are).
  open_v2 / open_kill : the same function over hidden.cluster (= run_v3_eval's cluster ids), eval_wording render; reported for the
               whole set and per held-out cell (axes.heldout_set); a cell with one cluster gets a point estimate only.
  Per-model intervals use the same function against an all-zero arm (the interval of the rate itself).
Partial sets (budget stop) are compared on the episodes both arms have; n is always printed.
Usage: <numpy python> -I -B analyze_panel.py --panel out/<run_id> --out analysis_<run_id>.json [--models a,b,c] [comparator overrides]
"""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3/eval")
import ship_rule_v3 as SR  # noqa: E402  (installs the V3 path guard; numpy)

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path("/workspace/participant/halo-assay-investigator")
HERE = Path(__file__).resolve().parent
DEV = ROOT / "submission/eval_data_dev"
V3E = ROOT / "assay_lab/v3"
B, SEED = 10_000, 20261204
COMPARATORS = {  # named, not opened, by the lane that wrote this file
    "V3": {"growth_dev": ROOT / "assay_lab/v3/results/dev/growth/V3_s20261202_A_challenge.jsonl",
           "cp_dev": ROOT / "assay_lab/v3/results/dev/V3_s20261202_A_dev",
           "ghi": ROOT / "assay_lab/v3/results/indep/V3_s20261202/V3_s20261202__growth__growth_indep.jsonl",
           "open_kill": ROOT / "assay_lab/v3/results/open/V3_s20261202/V3_s20261202_sel__kill__kill.jsonl",
           "open_v2": ROOT / "assay_lab/v3/results/open/V3_s20261202/V3_s20261202_sel__v2__v2.jsonl"},
    "base": {"growth_dev": ROOT / "assay_lab/modal/results/growth/base_A_challenge.jsonl",
             "cp_dev": ROOT / "assay_lab/modal/results/cp/base_A_dev",
             "ghi": ROOT / "assay_lab/v3/results/indep/base/base__growth__growth_indep.jsonl",
             "open_kill": ROOT / "assay_lab/v3/results/open/base/base__kill__kill.jsonl",
             "open_v2": ROOT / "assay_lab/v3/results/open/base/base__v2__v2.jsonl"},
}
EPISODES = {"ghi": (V3E / "indep/growth_indep.jsonl", "growth", "indep_wording"), "open_kill": (V3E / "eval/open/kill.jsonl", "kill", "eval_wording"),
            "open_v2": (V3E / "eval/open/v2.jsonl", "v2", "eval_wording")}


def check(p):
    p = Path(p)
    assert "final" not in str(p.resolve()) and "/sealed/" not in str(p.resolve()), p
    return p


def jl(p):
    return [json.loads(x) for x in check(p).read_text().split("\n") if x.strip()]


def sha(p):
    return hashlib.sha256(check(p).read_bytes()).hexdigest()


# ---------------- loaders: -> {unit id: 0/1 strict}, plus cost rows ----------------
def load_growth_dev(p):
    return {r["case_id"]: int(bool(r["strict"])) for r in jl(p)}


def cp_pairs_of():
    return {h["case_id"]: h["pair_id"] for h in jl(DEV / "cellpainting/cases/dev_hidden.jsonl")}


def load_cp(p, pair_of):
    p = check(p)
    if p.is_dir():
        recs = [json.loads(f.read_text()) for f in sorted(p.glob("dev_*.json"))]
    else:
        recs = jl(p)
    by = defaultdict(list)
    for r in recs:
        by[pair_of[r["case_id"]]].append(int(r["score"]["strict"] == 1 or r["score"]["strict"] is True))
    return {k: int(all(v)) for k, v in by.items() if len(v) == 2}


def load_v3(p, render):
    return {r["episode_id"]: int(bool(r["strict"])) for r in jl(p) if r.get("render") == render}


def visible_profile(p, render=None):
    """Tokenizer-free length profile of any arm's saved replies: visible characters per episode (raw for growth, visible otherwise) and,
    where the file records them, generated tokens per episode (Qwen arms: visible tokens, thinking off; panel: billed completion
    tokens, reasoning included)."""
    p = check(p)
    recs = [json.loads(f.read_text()) for f in sorted(p.glob("dev_*.json"))] if p.is_dir() else jl(p)
    if render:
        recs = [r for r in recs if r.get("render") == render]
    if not recs:
        return None
    vis = [sum(len(t.get("visible") or t.get("raw") or "") for t in r["turns"]) for r in recs]
    tok = [sum((t.get("new_tokens") or (t.get("api") or {}).get("completion_tokens") or 0) for t in r["turns"]) for r in recs]
    return {"episodes": len(recs), "visible_chars_per_episode": round(sum(vis) / len(recs), 1),
            "turns_per_episode": round(sum(len(r["turns"]) for r in recs) / len(recs), 2),
            "tokens_per_episode_if_recorded": round(sum(tok) / len(recs), 1) if any(tok) else None}


# ---------------- statistics ----------------
def ghi_stats(eps, arms):
    """analyze_indep.analyse generalised: arms = {name: {episode_id: 0/1}} on identical episodes."""
    ids = [e["episode_id"] for e in eps if all(e["episode_id"] in a for a in arms.values())]
    cl = defaultdict(list)
    for e in eps:
        if e["episode_id"] in set(ids):
            cl[e["hidden"]["cluster"]].append(e["episode_id"])
    keys = sorted(cl)
    sums = {m: {k: (sum(arms[m][i] for i in cl[k]), len(cl[k])) for k in keys} for m in arms}
    point = {m: sum(s for s, _ in sums[m].values()) / len(ids) for m in arms}
    rng = random.Random(SEED)
    boots = {m: [] for m in arms}
    for _ in range(B):
        draw = [keys[rng.randrange(len(keys))] for _ in keys]
        n = sum(cl_n for cl_n in (len(cl[k]) for k in draw))
        for m in arms:
            boots[m].append(sum(sums[m][k][0] for k in draw) / n)

    def ci(v):
        v = sorted(v)
        return [round(v[int(0.025 * B)], 4), round(v[int(0.975 * B) - 1], 4)]
    out = {"n": len(ids), "clusters": len(keys), "rng": f"random.Random({SEED}), B={B}, shared draws",
           "strict_count": {m: sum(arms[m][i] for i in ids) for m in arms}, "strict_rate": {m: round(point[m], 4) for m in arms},
           "strict_rate_ci95": {m: ci(boots[m]) for m in arms}, "diffs": {}}
    for a in arms:
        for b in ("V3", "base"):
            if a not in ("V3", "base") and b in arms:
                d = [x - y for x, y in zip(boots[a], boots[b])]
                out["diffs"][f"{a}-{b}"] = {"diff": round(point[a] - point[b], 4), "ci95_paired_cluster": ci(d),
                                            "discordant": {f"{a}_only": sum(arms[a][i] and not arms[b][i] for i in ids),
                                                           f"{b}_only": sum(arms[b][i] and not arms[a][i] for i in ids)}}
    return out


def np_stats(cluster_of, arms):
    """ship_rule_v3.paired_cluster_bootstrap for every panel arm against V3 / base, and each arm's own rate interval."""
    out = {"rates": {}, "diffs": {}}
    for m, a in arms.items():
        ids = sorted(c for c in a if c in cluster_of)
        if not ids:
            continue
        r = SR.paired_cluster_bootstrap(ids, cluster_of, a, {c: 0 for c in ids})
        out["rates"][m] = {"strict": r["V3"]["strict"], "n": r["n_cases"], "rate": round(r["V3"]["rate"], 4), "clusters": r["n_clusters"],
                           "ci95_rate": [round(x, 4) for x in r["ci95_rate"]] if r["n_clusters"] > 1 else "point estimate (1 cluster)"}
    for m in arms:
        if m in ("V3", "base"):
            continue
        for ref in ("V3", "base"):
            if ref not in arms:
                continue
            ids = sorted(c for c in arms[m] if c in arms[ref] and c in cluster_of)
            if not ids:
                continue
            r = SR.paired_cluster_bootstrap(ids, cluster_of, arms[m], arms[ref])
            out["diffs"][f"{m}-{ref}"] = {"n": r["n_cases"], "clusters": r["n_clusters"], "point_diff_rate": round(r["point_diff_rate"], 4),
                                          "ci95_rate": ([round(x, 4) for x in r["ci95_rate"]] if r["n_clusters"] > 1 else "point estimate"),
                                          "discordant": {f"{m}_only": sum(arms[m][c] and not arms[ref][c] for c in ids),
                                                         f"{ref}_only": sum(arms[ref][c] and not arms[m][c] for c in ids)}}
    return out


def cost_profile(summary_file):
    s = json.loads(check(summary_file).read_text())
    a = s.get("api") or {}
    keep = ("episodes", "turns", "turns_per_episode", "prompt_tokens_per_turn", "completion_tokens_per_turn", "completion_tokens_per_episode",
            "reasoning_chars_per_turn", "visible_chars_per_turn", "usd", "usd_per_episode", "parse_failed_turns", "finish_length_turns",
            "empty_visible_turns")
    return {k: a.get(k) for k in keep} | {"partial": s.get("partial"), "n_planned": s.get("n_planned", s.get("n_planned_units"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="gpt-oss-120b,deepseek-v4-pro,nemotron-3-ultra")
    ap.add_argument("--comparator", action="append", default=[], help="ARM:SET=PATH override (tests only)")
    a = ap.parse_args()
    comp = {k: dict(v) for k, v in COMPARATORS.items()}
    for o in a.comparator:
        arm_set, path = o.split("=", 1)
        arm, st = arm_set.split(":")
        comp[arm][st] = Path(path)
    panel = check(a.panel)
    models = a.models.split(",")
    files = {}
    res = {"B": B, "seed": SEED, "inputs": files, "sets": {}}

    def pfile(m, pattern):
        got = sorted((panel / m).glob(pattern))
        got = [g for g in got if ".chunk" not in g.name and not g.name.endswith((".summary.json", ".gens.jsonl", ".generations.jsonl"))]
        return got[0] if got else None

    # growth dev
    hid = jl(DEV / "growth/dev/hidden.jsonl")
    assert sha(DEV / "growth/dev/hidden.jsonl") == "0dd26b448bcd161aeaf7062eb3a49102ca03356907738ea1f648a57437c090ea"
    cl = {h["case_id"]: h["cluster"] for h in hid}
    arms, costs = {}, {}
    for m in models:
        f = pfile(m, f"{m}__growth_dev__challenge*.jsonl")
        if f:
            arms[m], files[f"{m}:growth_dev"] = load_growth_dev(f), str(f)
            costs[m] = cost_profile(f.with_name(f.name.replace(".jsonl", ".summary.json")))
    for arm in ("V3", "base"):
        if check(comp[arm]["growth_dev"]).exists():
            arms[arm], files[f"{arm}:growth_dev"] = load_growth_dev(comp[arm]["growth_dev"]), str(comp[arm]["growth_dev"])
    res["sets"]["growth_dev"] = np_stats(cl, arms) | {"cost": costs, "length_profile": {k: visible_profile(v) for k, v in files.items()
                                                                                         if k.endswith(":growth_dev")}}
    # CP dev pairs
    pair_of = cp_pairs_of()
    arms, costs = {}, {}
    for m in models:
        f = pfile(m, f"{m}__cp_dev__dev_public*.jsonl")
        if f:
            arms[m], files[f"{m}:cp_dev"] = load_cp(f, pair_of), str(f)
            costs[m] = cost_profile(f.with_name(f.name.replace(".jsonl", ".summary.json")))
    for arm in ("V3", "base"):
        if check(comp[arm]["cp_dev"]).exists():
            arms[arm], files[f"{arm}:cp_dev"] = load_cp(comp[arm]["cp_dev"], pair_of), str(comp[arm]["cp_dev"])
    res["sets"]["cp_dev"] = np_stats({p: p for p in set(pair_of.values())}, arms) | {"cost": costs, "length_profile": {
        k: visible_profile(v) for k, v in files.items() if k.endswith(":cp_dev")}}
    # V3-format sets
    for st, (epf, fam, render) in EPISODES.items():
        eps = [e for e in jl(epf) if e["family"] == fam and e.get("render") == render]
        arms, costs = {}, {}
        for m in models:
            f = pfile(m, f"{m}__{fam}__*__{render}.jsonl")
            if f:
                arms[m], files[f"{m}:{st}"] = load_v3(f, render), str(f)
                costs[m] = cost_profile(f.with_name(f.name.replace(".jsonl", ".summary.json")))
        for arm in ("V3", "base"):
            if check(comp[arm][st]).exists():
                arms[arm], files[f"{arm}:{st}"] = load_v3(comp[arm][st], render), str(comp[arm][st])
        prof = {k: visible_profile(v, render) for k, v in files.items() if k.endswith(":" + st)}
        if st == "ghi":
            res["sets"][st] = ghi_stats(eps, arms) | {"cost": costs, "length_profile": prof}
            continue
        import importlib
        sys.path.insert(0, str(V3E / "envs"))
        Cm = importlib.import_module("_common")
        cluster_of = {e["episode_id"]: Cm.cluster_id(e) for e in eps}
        block = {"all": np_stats(cluster_of, arms), "per_heldout_cell": {}, "cost": costs, "length_profile": prof}
        cells = defaultdict(list)
        for e in eps:
            cells[(e.get("axes") or {}).get("heldout_set")].append(e["episode_id"])
        for cell, ids in sorted(cells.items(), key=lambda x: str(x[0])):
            sub = {m: {i: v[i] for i in ids if i in v} for m, v in arms.items()}
            block["per_heldout_cell"][str(cell)] = np_stats({i: cluster_of[i] for i in ids}, sub)
        res["sets"][st] = block
    res["input_sha256"] = {k: (sha(v) if Path(v).is_file() else "dir") for k, v in files.items()}
    Path(a.out).write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps({s: (b.get("strict_rate") or b.get("rates") or b.get("all", {}).get("rates")) for s, b in res["sets"].items()}, indent=1))


if __name__ == "__main__":
    main()
