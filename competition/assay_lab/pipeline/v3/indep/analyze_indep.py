"""GH-I analysis (PREREG_INDEP_DRAFT.md): strict rate per model and paired cluster-bootstrap differences.

Inputs: the per-episode files run_v3_eval.py writes (<label>__growth__growth_indep.jsonl) for base, JM_s20261202 and
V3_s20261202. Episodes are joined on episode_id and checked against growth_indep.jsonl (same 288 ids, same clusters).
Bootstrap: B = 10,000 resamples of the cell-line clusters with replacement (random.Random(20261204)); each resample takes the
SAME clusters for every model (paired); a rate is (strict episodes) / (episodes) over the resampled clusters; the interval is
the 2.5th-97.5th percentile. Reported descriptively (no ship rule). Strata: all 288; the 184 episodes whose target controls
are all real (axes.synthetic_null false); per intent; per verdict.
This lane wrote and tested the script on the scripted oracle replay only; it never read a model's output.
Usage: python3 -I -B analyze_indep.py --base F --jm F --v3 F --out work/analysis.json
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
B, SEED = 10_000, 20261204
PAIRS = (("V3", "base"), ("V3", "JM"), ("JM", "base"))


def jl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def analyse(eps, res, keep):
    ids = [e["episode_id"] for e in eps if keep(e)]
    if not ids:
        return None
    cl = defaultdict(list)
    for e in eps:
        if keep(e):
            cl[e["hidden"]["cluster"]].append(e["episode_id"])
    keys = sorted(cl)
    sums = {m: {k: (sum(res[m][i] for i in cl[k]), len(cl[k])) for k in keys} for m in res}
    point = {m: sum(s for s, _ in sums[m].values()) / len(ids) for m in res}
    rng = random.Random(SEED)
    boots = {m: [] for m in res}
    for _ in range(B):
        draw = [keys[rng.randrange(len(keys))] for _ in keys]
        n = sum(sums["base"][k][1] for k in draw)
        for m in res:
            boots[m].append(sum(sums[m][k][0] for k in draw) / n)

    def ci(v):
        v = sorted(v)
        return [round(v[int(0.025 * B)], 4), round(v[int(0.975 * B) - 1], 4)]
    out = {"n": len(ids), "clusters": len(keys),
           "strict_rate": {m: round(point[m], 4) for m in res}, "strict_count": {m: sum(res[m][i] for i in ids) for m in res},
           "strict_rate_ci95": {m: ci(boots[m]) for m in res}}
    for a, b in PAIRS:
        diffs = [x - y for x, y in zip(boots[a], boots[b])]
        out[f"{a}-{b}"] = {"diff": round(point[a] - point[b], 4), "ci95_paired_cluster": ci(diffs),
                           "discordant": {f"{a}_only": sum(res[a][i] and not res[b][i] for i in ids),
                                          f"{b}_only": sum(res[b][i] and not res[a][i] for i in ids)}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--jm", required=True)
    ap.add_argument("--v3", required=True)
    ap.add_argument("--episodes", default=str(HERE / "growth_indep.jsonl"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    eps = jl(a.episodes)
    ids = {e["episode_id"] for e in eps}
    res = {}
    for m, f in (("base", a.base), ("JM", a.jm), ("V3", a.v3)):
        recs = jl(f)
        got = {r["episode_id"]: bool(r["strict"]) for r in recs}
        assert set(got) == ids, (m, len(set(got) ^ ids))
        cl = {r["episode_id"]: r["cluster"] for r in recs}
        assert all(cl[e["episode_id"]] == "growth:" + e["hidden"]["cluster"] for e in eps), m
        res[m] = got
    strata = {"all": lambda e: True, "real_controls_only": lambda e: not e["axes"]["synthetic_null"]}
    for i in ("loss", "half", "both", "either"):
        strata[f"intent={i}"] = (lambda i: lambda e: e["axes"]["claim_type"] == i)(i)
    for v in ("supported", "refuted", "unresolved"):
        strata[f"verdict={v}"] = (lambda v: lambda e: e["axes"]["verdict"] == v)(v)
    out = {"B": B, "rng_seed": SEED, "inputs": {"base": a.base, "JM": a.jm, "V3": a.v3},
           "strata": {k: analyse(eps, res, f) for k, f in strata.items()}}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["strata"]["all"], indent=1))


if __name__ == "__main__":
    main()
