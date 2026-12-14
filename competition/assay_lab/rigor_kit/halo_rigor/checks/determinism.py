"""Determinism: do two (or more) runs of the same evaluation produce the same trajectories and scores?

Greedy decoding on one stack should reproduce exactly. If it does not, a single run's score
carries run-to-run noise, and any comparison or gate built on single runs inherits it.
"""
from __future__ import annotations

import itertools

from ..core import Result
from ..runs import Run


def determinism(runs: list, min_identical: float = 1.0, label: str = "") -> Result:
    if len(runs) < 2:
        raise ValueError("need at least two runs")
    res = Result("determinism", f"Evaluation determinism{(': ' + label) if label else ''}")
    rows, pairs = [], []
    for a, b in itertools.combinations(runs, 2):
        common = sorted(set(a.members) & set(b.members))
        have_traj = all(a.members[c]["traj"] is not None and b.members[c]["traj"] is not None for c in common)
        ident = sum(1 for c in common if a.members[c]["traj"] == b.members[c]["traj"]) if have_traj else None
        units = sorted(set(a.units) & set(b.units))
        agree = sum(1 for u in units if a.units[u] == b.units[u])
        ta = sum(a.units[u] for u in units)
        tb = sum(b.units[u] for u in units)
        rec = {"a": a.label, "b": b.label, "cases": len(common), "identical_trajectories": ident,
               "units": len(units), "score_agreement": agree, "total_a": ta, "total_b": tb,
               "only_in_a": len(set(a.members) - set(b.members)), "only_in_b": len(set(b.members) - set(a.members))}
        pairs.append(rec)
        rows.append([a.label, b.label, f"{ident}/{len(common)}" if ident is not None else "n/a", f"{agree}/{len(units)}", f"{ta:g}", f"{tb:g}"])
    res.table("Pairwise agreement", ["run A", "run B", "identical trajectories", "unit score agreement", "total A", "total B"], rows)
    totals = [r.total for r in runs]
    res.metrics = {"runs": [r.label for r in runs], "totals": totals, "pairs": pairs, "total_range": max(totals) - min(totals)}
    worst_ident = [p for p in pairs if p["identical_trajectories"] is not None and p["identical_trajectories"] < min_identical * p["cases"]]
    if max(totals) != min(totals):
        res.add("EVAL_NONDETERMINISTIC_SCORES", "high",
                f"identical reruns give different totals ({', '.join(f'{t:g}' for t in totals)}; range {max(totals) - min(totals):g}). "
                "A single run's score is not reproducible; report the spread or fix the stack before gating on it.",
                totals=totals)
    if worst_ident:
        p = min(worst_ident, key=lambda p: p["identical_trajectories"])
        res.add("EVAL_NONDETERMINISTIC_TRAJECTORIES", "medium" if max(totals) == min(totals) else "high",
                f"only {p['identical_trajectories']}/{p['cases']} trajectories are identical between {p['a']} and {p['b']} (expected all for greedy decoding).",
                pairs=[[q["a"], q["b"], q["identical_trajectories"], q["cases"]] for q in worst_ident])
    if any(p["identical_trajectories"] is None for p in pairs):
        res.notes.append("Trajectories were not available for every case, so only scores were compared.")
    if any(p["only_in_a"] or p["only_in_b"] for p in pairs):
        res.add("EVAL_CASE_SETS_DIFFER", "medium", "the runs do not cover the same cases.", pairs=[[p["a"], p["b"], p["only_in_a"], p["only_in_b"]] for p in pairs])
    return res
