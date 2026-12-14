"""Multi-seed arm comparison.

For each pair of arms (A versus B):
- per-seed totals and the seed range of each arm;
- paired per-case differences (each case averaged over an arm's seeds);
- bootstrap intervals for the total difference, resampling cases (or clusters of cases) and,
  separately, cases plus seeds;
- if a decision threshold T is given (the rule "A - B >= T"), the decision at each seed pairing.

Flags:
(a) an underpowered decision rule: the margin |T| is smaller than the seed spread observed,
    so the decision can flip with the seed; plus flips that did happen, an arm with one seed
    (spread unknown), and a threshold that sits inside the interval;
(b) a training-budget confound: the arms differ in optimizer updates, training examples or
    training tokens, read from Halo run logs and trainer state, so "A beats B" may be
    "more training beats less".
"""
from __future__ import annotations

from ..core import Result
from ..halo import BUDGET_FIELDS
from ..stats import mean, percentile, rng, sd

CONFOUND_FIELDS = ("optimizer_updates", "train_examples", "unmasked_tokens", "attended_tokens", "total_flos")


def _seed_pairs(a: list, b: list) -> list:
    if len(b) == 1:
        return [(i, 0) for i in range(len(a))]
    if len(a) == 1:
        return [(0, j) for j in range(len(b))]
    return [(i, i) for i in range(min(len(a), len(b)))]


def _bootstrap(A: list, B: list, units: list, clusters: dict | None, n_boot: int, seed: int) -> dict:
    """A, B: lists of per-seed dicts unit -> score. Returns percentile intervals of sum(mean_A - mean_B)."""
    cl_of = {u: (clusters.get(u, u) if clusters else u) for u in units}
    cl_ids = sorted(set(cl_of.values()), key=str)
    idx = {c: i for i, c in enumerate(cl_ids)}
    SA = [[0.0] * len(cl_ids) for _ in A]
    SB = [[0.0] * len(cl_ids) for _ in B]
    for u in units:
        k = idx[cl_of[u]]
        for s, run in enumerate(A):
            SA[s][k] += run[u]
        for s, run in enumerate(B):
            SB[s][k] += run[u]
    r = rng(seed)
    nC = len(cl_ids)
    cases_only, both = [], []
    for _ in range(n_boot):
        counts = [0] * nC
        for _ in range(nC):
            counts[r.randrange(nC)] += 1
        ta = [sum(c * x for c, x in zip(counts, row)) for row in SA]
        tb = [sum(c * x for c, x in zip(counts, row)) for row in SB]
        cases_only.append(mean(ta) - mean(tb))
        sa = [ta[r.randrange(len(ta))] for _ in ta]
        sb = [tb[r.randrange(len(tb))] for _ in tb]
        both.append(mean(sa) - mean(sb))
    return {
        "n_clusters": nC,
        "cases_only": [round(percentile(cases_only, 2.5), 2), round(percentile(cases_only, 97.5), 2)],
        "cases_and_seeds": [round(percentile(both, 2.5), 2), round(percentile(both, 97.5), 2)],
    }


def _fmt_ratio(x: float, y: float) -> str:
    lo, hi = min(x, y), max(x, y)
    return f"{hi / lo:.2f}x" if lo else "inf"


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{int(v)}" if v.is_integer() and abs(v) < 1e12 else f"{v:.4g}"
    return str(v)


def _consistent(vals: list, rel: float = 0.01) -> bool:
    """Same value at every seed (numbers within 1%: FLOP counts move slightly with padding)."""
    nums = [v for v in vals if isinstance(v, (int, float))]
    if len(nums) == len(vals) and nums:
        lo, hi = min(nums), max(nums)
        return hi - lo <= rel * max(abs(hi), 1e-12)
    return len({str(v) for v in vals}) == 1


def budget_confound(res: Result, a: str, b: str, budgets: dict, tol: float) -> None:
    ba, bb = budgets.get(a), budgets.get(b)
    if not ba or not bb:
        return
    rows, differ = [], []
    for f in BUDGET_FIELDS:
        va = [x.get(f) for x in ba]
        vb = [x.get(f) for x in bb]
        if all(v is None for v in va) and all(v is None for v in vb):
            continue
        x, y = va[0], vb[0]
        consistent = _consistent(va) and _consistent(vb)
        ratio = "-"
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            ratio = _fmt_ratio(x, y)
            if f in CONFOUND_FIELDS and min(x, y) > 0 and max(x, y) / min(x, y) > 1 + tol:
                differ.append((f, x, y, max(x, y) / min(x, y)))
        rows.append([f, " / ".join(_fmt(v) for v in va), " / ".join(_fmt(v) for v in vb), ratio, "yes" if consistent else "NO"])
    res.table(f"Training budget, {a} versus {b} (per seed; from Halo logs and trainer state)", ["field", a, b, "ratio", "same across seeds"], rows)
    if differ:
        parts = [f"{f} {_fmt(x)} vs {_fmt(y)} ({r:.2f}x)" for f, x, y, r in differ]
        ea, eb = ba[0].get("epochs"), bb[0].get("epochs")
        same_epochs = f" Epochs are equal ({ea:g} and {eb:g}), so equal epochs do not mean equal training." if ea is not None and ea == eb else ""
        res.add("TRAINING_BUDGET_CONFOUND", "high",
                f"`{a}` and `{b}` were trained with different budgets: {'; '.join(parts)}.{same_epochs} "
                f"A difference between them may be a training-amount effect; compare at matched updates or tokens before attributing it to the data.",
                arms=[a, b], differences={f: [x, y] for f, x, y, _ in differ},
                provenance={a: ba[0].get("_provenance", {}), b: bb[0].get("_provenance", {})})


def compare(arms: dict, pairs: list, budgets: dict | None = None, clusters: dict | None = None, n_boot: int = 2000,
            seed: int = 0, budget_tol: float = 0.10, label: str = "") -> Result:
    """arms: name -> list of Run (one per seed). pairs: list of (A, B, threshold or None). budgets: name -> list of budget dicts."""
    res = Result("compare", f"Arm comparison{(': ' + label) if label else ''}")
    res.metrics = {"pairs": []}
    budgets = budgets or {}
    seed_rows = []
    for name, runs in arms.items():
        tots = [r.total for r in runs]
        seed_rows.append([name, len(runs), " / ".join(f"{t:g}" for t in tots), f"{mean(tots):.2f}",
                          f"{max(tots) - min(tots):g}" if len(tots) > 1 else "unknown (1 seed)", f"{sd(tots):.2f}" if len(tots) > 1 else "-"])
    if seed_rows:
        res.table("Seeds per arm", ["arm", "seeds", "totals", "mean", "range", "sd"], seed_rows)
    for name, runs in arms.items():
        if len(runs) < 2:
            res.add("SEED_SPREAD_UNKNOWN", "medium", f"arm `{name}` has one seed, so its seed-to-seed spread is unknown (not zero). Comparisons against it understate the noise.",
                    arm=name)
    for a, b, thr in pairs:
        rec: dict = {"a": a, "b": b, "threshold": thr}
        if a in arms and b in arms:
            A, B = arms[a], arms[b]
            units = sorted(set.intersection(*[set(r.units) for r in A + B]))
            Au = [{u: r.units[u] for u in units} for r in A]
            Bu = [{u: r.units[u] for u in units} for r in B]
            diff = sum(mean([x[u] for x in Au]) - mean([x[u] for x in Bu]) for u in units)
            wins = sum(1 for u in units if mean([x[u] for x in Au]) > mean([x[u] for x in Bu]))
            losses = sum(1 for u in units if mean([x[u] for x in Au]) < mean([x[u] for x in Bu]))
            boot = _bootstrap(Au, Bu, units, clusters, n_boot, seed)
            ta = [sum(x.values()) for x in Au]
            tb = [sum(x.values()) for x in Bu]
            spread = {a: (max(ta) - min(ta)) if len(ta) > 1 else None, b: (max(tb) - min(tb)) if len(tb) > 1 else None}
            rec.update({"units": len(units), "mean_total_diff": round(diff, 3), "unit_wins": wins, "unit_losses": losses,
                        "bootstrap": boot, "seed_totals": {a: ta, b: tb}, "seed_range": spread})
            sp = [v for v in spread.values() if v is not None]
            if thr is not None:
                margin = abs(thr)
                per_seed = []
                for i, j in _seed_pairs(A, B):
                    d = ta[i] - tb[j]
                    per_seed.append({"a_seed": A[i].label, "b_seed": B[j].label, "diff": d, "meets_rule": d >= thr})
                rec["per_seed"] = per_seed
                res.table(f"{a} - {b} per seed pairing (rule: {a} - {b} >= {thr:g})", ["A run", "B run", "difference", "meets rule"],
                          [[p["a_seed"], p["b_seed"], f"{p['diff']:+g}", "yes" if p["meets_rule"] else "no"] for p in per_seed])
                spread_txt = ", ".join("%s %g" % (k, v) for k, v in spread.items() if v is not None)
                if sp and margin < max(sp):
                    res.add("UNDERPOWERED_DECISION_RULE", "high",
                            f"the decision margin ({margin:g}) is smaller than the seed range observed ({spread_txt}). "
                            "A one-seed decision under this rule can flip with the seed.",
                            pair=[a, b], margin=margin, seed_range=spread)
                elif sp and margin == max(sp):
                    res.add("UNDERPOWERED_DECISION_RULE", "low", f"the decision margin ({margin:g}) equals the largest seed range observed ({max(sp):g}).",
                            pair=[a, b], margin=margin, seed_range=spread)
                outcomes = {p["meets_rule"] for p in per_seed}
                if len(outcomes) > 1:
                    diffs = ", ".join("%+g" % p["diff"] for p in per_seed)
                    res.add("DECISION_FLIPS_ACROSS_SEEDS", "high",
                            f"the rule `{a} - {b} >= {thr:g}` passes at some seed pairings and fails at others ({diffs}).",
                            pair=[a, b], per_seed=per_seed)
                lo, hi = boot["cases_and_seeds"]
                if lo < thr <= hi:
                    res.add("DECISION_INDETERMINATE", "medium",
                            f"the threshold {thr:g} lies inside the 95% interval of `{a} - {b}` ({lo:g} to {hi:g}; mean {diff:+.2f}); "
                            "this sample cannot tell which side of the rule the arms are on.", pair=[a, b], interval=[lo, hi], threshold=thr)
            res.table(f"{a} versus {b}: paired per-case difference",
                      ["units", "mean total difference", "case wins / losses", "95% CI (cases)", "95% CI (cases + seeds)", "clusters"],
                      [[len(units), f"{diff:+.2f}", f"{wins} / {losses}", f"{boot['cases_only'][0]:g} to {boot['cases_only'][1]:g}",
                        f"{boot['cases_and_seeds'][0]:g} to {boot['cases_and_seeds'][1]:g}", boot["n_clusters"]]])
        budget_confound(res, a, b, budgets, budget_tol)
        res.metrics["pairs"].append(rec)
    res.metrics["n_boot"] = n_boot
    res.metrics["clustered"] = bool(clusters)
    if not clusters:
        res.notes.append("Cases were resampled independently. If cases share a template, source or cell line, pass a cluster map so the interval is not too narrow.")
    return res
