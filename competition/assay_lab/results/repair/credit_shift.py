"""Recount strict gains and losses from aggregate transition tables. No model replies or case IDs.

Rows index the first reader. Columns index the second. The three states are
zero verdict credit, verdict credit only, and strict credit. This accounting
is descriptive and makes no assumption about why an outcome changed.
"""
from itertools import combinations
from fractions import Fraction
import argparse
import json
from pathlib import Path


def require(value, message):
    if not value:
        raise ValueError(message)


def counts(n, m):
    require(len(m) == 3 and all(len(row) == 3 for row in m), "matrix shape")
    require(type(n) is int and n > 0 and all(type(x) is int and x >= 0 for row in m for x in row)
            and sum(map(sum, m)) == n, "counts")
    a, b, c = m
    return dict(n=n, gained_from_no_verdict=a[2], gained_from_verdict_only=b[2],
                kept_strict=c[2], lost_to_verdict_only=c[1], lost_to_no_verdict=c[0],
                gained=a[2] + b[2], lost=c[1] + c[0],
                strict_before=sum(c), strict_after=a[2] + b[2] + c[2],
                correct_before=n - sum(a), correct_after=n - a[0] - b[0] - c[0])


def cell(row, left, right):
    require(row["n"] == left["n"] == right["n"], "different cases")
    z = counts(row["n"], row["state_transition"])
    for suffix, r in (("before", left), ("after", right)):
        require(z["strict_" + suffix] == r["strict"] and z["correct_" + suffix] == r["verdict"], "margins")
    t = row["binary"]["strict"]
    require([t[k] for k in ("left_only", "right_only", "both", "neither")] ==
            [z["lost"], z["gained"], z["kept_strict"], z["n"]-z["strict_before"]-z["gained"]],
            "binary strict credit")
    require(z["strict_before"] + z["gained"] - z["lost"] == z["strict_after"], "accounting")
    return z


def average(ch,g,pa,n):
    return (Fraction(ch,g) + Fraction(pa,n)) / 2


def evidence_free(arm):
    g,p = arm["challenge"],arm["pairs"]
    for t in (g,p):
        require(0 <= t["strict"] <= t["verdict"] <= t["n"], "verdict counts")
    actual = average(g["strict"],g["n"],p["strict"],p["n"])
    given = average(g["verdict"],g["n"],p["verdict"],p["n"])
    core = dict(challenge_n=g["n"], pairs_n=p["n"], verdicts=g["verdict"],
                two_correct=p["verdict"], actual=str(actual), with_free_evidence=str(given),
                scope_for_gain=str(given-actual))
    if "available" in g:
        require(g["n"] >= g["available"] >= g["cited"] >= g["strict"] >= 0, "nested evidence")
        require(g["wrong_with_proof"] == g["cited"]-g["strict"], "strict accounting")
        core.update(challenge=dict(rule_matches_opened=g["available"], cited_sufficient=g["cited"],
                            strict=g["strict"], enough_without_citation=g["available"]-g["cited"],
                            cited_without_credit=g["cited"]-g["strict"], attempted=g["answered"]))
    return core


def floor_after(row, z):
    result = {}
    for item in ("available", "cited", "answered"):
        b = row["binary"].get(item)
        if b is None:
            continue
        floor = max(0, z["gained"] - b["right_only"])
        require(floor <= b["both"]-z["kept_strict"], "subset credit bound")
        if item == "cited":
            require(floor <= z["gained_from_no_verdict"], "earlier citations and no verdict credit")
        result[item] = floor
    return result


def derive(source):
    dev = source["split"] == "dev"
    require(dev or source["split"] == "final", "split")
    names = ["base", "V3C", "V3D"] if dev else ["base", "V3D"]
    seeds = ["1"] if dev else ["1", "2", "3"]
    requested = source["aggregate_cases"]
    require(set(requested) <= set(seeds), "unknown seed")
    result = {"split": source["split"], "missing": [s for s in seeds if s not in requested], "seeds": {}}
    for s, pair in sorted(requested.items()):
        arms = pair["arms"]
        require(set(arms) == set(names), "models")
        scores = {row["arm"]: row for row in source["runs"] if str(row["seed"]) == s}
        require(set(scores) == set(names), "score rows")
        for a in names:
            for family in ("challenge", "regular", "pairs", "members"):
                key = "pairs" if family == "members" else family
                t = scores[a][key]
                u = arms[a][family]
                quantity, strict = ("members", "member_strict") if family == "members" else ("n", "strict")
                require((u["n"], u["strict"]) == (t[quantity], t[strict]), "strict margins")
                if family != "pairs":
                    v = "member_verdict_accuracy" if family == "members" else "verdict_accuracy"
                    require(u["verdict"] == t[v], "verdict margin")
        shifts = {}
        for a,b in combinations(names,2):
            key = a + "_to_" + b
            shifts[key] = {k: cell(pair["matched"][key][k], arms[a][k], arms[b][k])
                           for k in ("challenge", "regular", "pairs", "members")}
            u = shifts[key]["challenge"]
            u["min_gains_even_though_first_already_had"] = floor_after(pair["matched"][key]["challenge"],u)
        shifts["evidence_free"] = {a: evidence_free(arms[a]) for a in names}
        shifts["regular_to_challenge"] = {a: cell(pair["layout"][a], arms[a]["regular"], arms[a]["challenge"])
                                           for a in names}
        result["seeds"][s] = shifts
    return result


def describe(root):
    d = {}
    for file in ("development.json", "paired_final.json"):
        src = root / file
        if src.is_file():
            block = derive(json.loads(src.read_bytes()))
            d[block["split"]] = block
    require("dev" in d, "missing development comparison")
    return d


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    report = describe(folder)
    if args.verify:
        require(json.loads((folder / "shifts.json").read_bytes()) == report, "saved table")
        print("Strict credit transitions checked for", ", ".join(sorted(report)))
    else:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
