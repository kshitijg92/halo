"""Spec-parameter shortcut check (complements the rigor kit, which tests public field values/tokens): for every top-level claim's
structured parameters (cmp direction, stat, term, min_n, min_groups, eps, k, n, net-loss side), per split x source x claim type,
accuracy of predicting the verdict from the parameter value's (in-sample) majority verdict, against the same statistic under 500 label
permutations (lift = acc - permutation mean; p = share of permutations >= acc). LOO-majority baselines are degenerate on balanced verdicts.
Usage: python3 -I -B v2/build/param_crosstab.py OUT.json EPISODES.jsonl ..."""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3")
import guard  # noqa: E402

guard.install()


def params(spec):
    out = {}
    for f in ("stat", "min_n", "min_groups", "eps", "k"):
        if f in spec:
            out[f] = str(spec[f])
    if "cmp" in spec:
        out["direction"] = "below" if spec["cmp"] in ("<", "<=") else "above"
        out["cmp"] = spec["cmp"]
    if "term" in spec:
        out["term"] = spec["term"]["word"]
    if "groups" in spec:
        out["n_groups_named"] = str(len(spec["groups"]))
    return out


def maj_acc(pairs):
    by = defaultdict(Counter)
    for x, v in pairs:
        by[x][v] += 1
    return sum(max(c.values()) for c in by.values()) / len(pairs)


def perm_test(pairs, n_perm=500, seed=7):
    rng = random.Random(seed)
    acc = maj_acc(pairs)
    xs, vs = [x for x, _ in pairs], [v for _, v in pairs]
    null = []
    for _ in range(n_perm):
        rng.shuffle(vs)
        null.append(maj_acc(list(zip(xs, vs))))
    return acc, sum(null) / n_perm, (1 + sum(1 for z in null if z >= acc - 1e-12)) / (n_perm + 1)


def main(out, paths):
    rows = defaultdict(list)
    for path in paths:
        for line in open(path):
            e = json.loads(line)
            sp = e["hidden"]["spec"]
            if sp["op"] in ("AND", "OR"):   # composites: each part's direction, their pair, and the pair of part claim types
                dirs = [(("below" if q["cmp"] in ("<", "<=") else "above") if "cmp" in q else "-") for q in sp["parts"]]
                key = (e["split"], e["axes"]["source"], sp["op"])
                v = e["axes"]["verdict"]
                rows[key + ("part_dirs",)].append(("|".join(sorted(f"{q['op']}:{d}" for q, d in zip(sp["parts"], dirs))), v))
                rows[key + ("first_part_dir",)].append((dirs[0], v))
                rows[key + ("part_types",)].append(("|".join(sorted(e["axes"]["part_claim_types"])), v))
                continue
            for f, x in params(sp).items():
                rows[(e["split"], e["axes"]["source"], e["axes"]["claim_type"], f)].append((x, e["axes"]["verdict"]))
    res = []
    for key in sorted(rows):
        pairs = rows[key]
        if len({x for x, _ in pairs}) < 2 or len(pairs) < 12:
            continue
        acc, null, pv = perm_test(pairs)
        res.append({"split": key[0], "source": key[1], "claim_type": key[2], "param": key[3], "n": len(pairs), "acc": round(acc, 3),
                    "perm_mean": round(null, 3), "lift": round(acc - null, 3), "p_perm": round(pv, 4),
                    "table": {x: dict(sorted(Counter(v for xx, v in pairs if xx == x).items())) for x in sorted({x for x, _ in pairs})}})
    worst = sorted(res, key=lambda r: (r["p_perm"], -r["lift"]))[:10]
    Path(out).write_text(json.dumps({"how": __doc__.splitlines()[0], "slices": len(res), "max_lift": max(r["lift"] for r in res), "n_p_below_0.01": sum(r["p_perm"] < 0.01 for r in res),
                                     "n_p_below_0.05": sum(r["p_perm"] < 0.05 for r in res),
                                     "top": worst, "all": res}, indent=1) + "\n")
    print(json.dumps([{k: r[k] for k in ("split", "source", "claim_type", "param", "n", "acc", "perm_mean", "lift", "p_perm")} for r in worst], indent=0))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
