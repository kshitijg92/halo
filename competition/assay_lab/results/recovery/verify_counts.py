"""Recompute the Methods Reader comparison using counts.json only."""
from fractions import Fraction
from itertools import product
from pathlib import Path
from statistics import mean
import json


def check(condition):
    if not condition:
        raise ValueError("Inconsistent aggregate counts")


def f1(tp, errors):
    return Fraction(2 * tp, 2 * tp + errors)


def score(row):
    return f1(row["tp"], row["fp"] + row["fn"])


def best_repair(row):
    """Credit every final invalid base reply in the most favorable truth split."""
    invalid = row["invalid"]
    max_tp_gain = min(invalid, row["fn"])
    return f1(row["tp"] + max_tp_gain, row["fp"] + row["fn"] - invalid)


def retained(n, correct_a, correct_b, invalid_a, invalid_b):
    """Feasible totals for one truth class after dropping either reader's invalids."""
    for overlap in range(max(0, invalid_a + invalid_b - n), min(invalid_a, invalid_b) + 1):
        keep = n - invalid_a - invalid_b + overlap
        lower_a = max(0, correct_a - invalid_b + overlap)
        lower_b = max(0, correct_b - invalid_a + overlap)
        for a, b in product(range(lower_a, min(keep, correct_a) + 1),
                            range(lower_b, min(keep, correct_b) + 1)):
            yield keep, a, b


def common_valid_bounds(n, positive, base, tuned):
    """Optimize differences jointly over all possible margins, seed by seed."""
    def invalid_positives(row):
        low = max(0, row["invalid"] - row["fp"])
        high = min(row["invalid"], row["fn"])
        return range(low, high + 1)

    negative = n - positive
    gaps = []
    for x, y in product(invalid_positives(base), invalid_positives(tuned)):
        pos = retained(positive, base["tp"], tuned["tp"], x, y)
        neg = retained(negative, negative - base["fp"], negative - tuned["fp"],
                       base["invalid"] - x, tuned["invalid"] - y)
        for (p, atp, btp), (q, atn, btn) in product(pos, neg):
            a = f1(atp, (p - atp) + (q - atn))
            b = f1(btp, (p - btp) + (q - btn))
            gaps.append(b - a)
    return min(gaps), max(gaps)


def first_attempt_bounds(n, base, tuned):
    # Intentionally relax the known class count. Give every missing base
    # answer a true positive, and every missing tuned answer a mistake.
    missing = n - base["n"]
    errors = base["fp"] + base["fn"]
    high = f1(base["tp"] + missing, errors)
    extra = base["invalid"]
    higher = f1(base["tp"] + missing + extra, errors - extra)
    low = f1(tuned["tp"], tuned["fp"] + tuned["fn"] + n - tuned["n"])
    return low - high, low - higher


def decimal(value):
    return round(float(value), 10)


def summarize(data):
    cohort = data["cohort"]
    n, positive = cohort["claims"], cohort["reference_exclusions"]
    check((n, positive, cohort["papers"]) == (163, 28, 95))
    full, first = {}, {}
    for row in data["runs"]:
        check(row["n"] == cohort["supplied"] + row["reconstructed"])
        check(row["n"] <= n and row["tp"] + row["fn"] + row["fp"] <= row["n"])
        check(0 <= row["invalid"] <= row["retries"] <= row["n"])
        check(row["invalid"] <= row["fp"] + row["fn"])
        key = row["reader"], row["seed"]
        if row["attempt"] == 1:
            check(key not in first)
            first[key] = row
        if row["n"] == n:
            check(key not in full and row["tp"] + row["fn"] == positive)
            full[key] = row
    seeds = (1, 2, 3)
    check(set(full) == set(product(("base", "r3"), seeds)))
    pairs = [(full["base", i], full["r3", i]) for i in seeds]
    old = [(first["base", i], first["r3", i]) for i in seeds]
    a = mean(score(base) for base, _ in pairs)
    b = mean(score(tuned) for _, tuned in pairs)
    shared = [common_valid_bounds(n, positive, *p) for p in pairs]
    initial = [first_attempt_bounds(n, *p) for p in old]
    return {
        "complete_runs": len(full),
        "omitted_runs": len(data["runs"]) - len(full),
        "mean_f1": {"base": decimal(a), "r3": decimal(b), "gain": decimal(b - a)},
        "net_fewer_fp_across_repeats": sum(r["fp"] - t["fp"] for r, t in pairs),
        "net_fewer_fn_across_repeats": sum(r["fn"] - t["fn"] for r, t in pairs),
        "post_hoc_f1_gain": {
            "valid_for_both_range": [decimal(mean(part)) for part in zip(*shared)],
            "all_base_invalids_repaired_min": decimal(mean(
                score(t) - best_repair(r) for r, t in pairs)),
            "first_attempt_missing_min": decimal(mean(x for x, _ in initial)),
            "first_attempt_missing_and_invalid_min": decimal(mean(y for _, y in initial)),
        },
    }


if __name__ == "__main__":
    counts = json.loads(Path(__file__).with_name("counts.json").read_text(encoding="utf-8"))
    print(json.dumps(summarize(counts), indent=2))
