"""Baseline ceiling: does a cheap, non-learned script already match the tuned model or solve the task?

If it does, the honest claim is not "the model learned the task" but something narrower
(for example "the model learned to do in one network what a hand-written router plus
executor already does", or a cost or robustness claim measured on its own).
"""
from __future__ import annotations

from ..core import Result
from ..runs import Run
from ..stats import mean


def baseline_ceiling(tuned: dict, baselines: dict, ceiling: float | None = None, label: str = "") -> Result:
    """tuned: name -> list of Run (seeds). baselines: name -> Run (per case, or aggregate k/n)."""
    res = Result("baseline_ceiling", f"Baseline ceiling{(': ' + label) if label else ''}")
    rows = []
    best_tuned = None
    tuned_units = {}
    for name, runs in tuned.items():
        totals = [r.total for r in runs]
        n = runs[0].n
        rows.append([name, "tuned", len(runs), " / ".join(f"{t:g}" for t in totals), n, f"{max(totals) / n:.1%}"])
        if best_tuned is None or max(totals) > best_tuned[1]:
            best_tuned = (name, max(totals), n, totals)
        units = sorted(set.intersection(*[set(r.units) for r in runs]))
        tuned_units[name] = {u: mean([r.units[u] for r in runs]) for u in units}
    if best_tuned is None:
        raise ValueError("need at least one tuned run")
    bt_name, bt_total, bt_n, bt_totals = best_tuned
    ceil = ceiling if ceiling is not None else bt_n
    res.metrics = {"ceiling": ceil, "best_tuned": {"arm": bt_name, "best_seed_total": bt_total, "seed_totals": bt_totals, "n": bt_n}, "baselines": {}}
    for name, b in baselines.items():
        total, n = b.total, b.n
        if n != bt_n:
            res.notes.append(f"{name}: scored on {n} units, the tuned arm on {bt_n}; totals are compared as given.")
        per_case_note = "aggregate only"
        learned_only = script_only = None
        if not b.aggregate_only:
            per_case_note = "per case"
            tu = tuned_units[bt_name]
            common = set(tu) & set(b.units)
            learned_only = sum(1 for u in common if tu[u] >= 0.5 and b.units[u] < 1)
            script_only = sum(1 for u in common if b.units[u] >= 1 and tu[u] < 0.5)
        elif total >= n:
            per_case_note = "aggregate k = n, so every case passes (exact per case)"
            tu = tuned_units[bt_name]
            learned_only = 0
            script_only = sum(1 for v in tu.values() if v < 0.5)
        rows.append([name, "script", "-", f"{total:g}", n, f"{total / n:.1%}"])
        res.metrics["baselines"][name] = {"total": total, "n": n, "per_case": per_case_note,
                                          "cases_only_tuned_solves": learned_only, "cases_only_script_solves": script_only}
        at_ceiling = total >= ceil
        if at_ceiling:
            res.add("BASELINE_AT_CEILING", "high",
                    f"script `{name}` scores {total:g}/{n}, the ceiling. A non-learned script already solves this set, so a tuned score here cannot show the task needed learning.",
                    baseline=name, total=total, n=n)
        if total >= bt_total:
            res.add("BASELINE_MATCHES_OR_BEATS_TUNED", "high",
                    f"script `{name}` ({total:g}/{n}) matches or beats the best tuned seed (`{bt_name}`, {bt_total:g}/{bt_n}; seeds {', '.join(f'{t:g}' for t in bt_totals)}).",
                    baseline=name, baseline_total=total, tuned_arm=bt_name, tuned_best=bt_total, tuned_seeds=bt_totals,
                    cases_only_tuned_solves=learned_only, cases_only_script_solves=script_only)
    res.table("Totals", ["system", "kind", "seeds", "total (per seed)", "n", "best rate"], rows)
    flagged = [f for f in res.findings if f.code == "BASELINE_MATCHES_OR_BEATS_TUNED"]
    if flagged:
        f = max(flagged, key=lambda f: f.evidence["baseline_total"])
        b = f.evidence
        res.metrics["statement"] = (f"On this set a non-learned script (`{b['baseline']}`) scores {b['baseline_total']:g}/{bt_n} and the best tuned seed "
                                    f"{bt_total:g}/{bt_n}. The tuned model does not beat a script here; report it as matching (or approaching) a scripted "
                                    "pipeline, and make any learned-model claim on a set where the script fails.")
    if "statement" in res.metrics:
        res.notes.append("Suggested honest wording: " + res.metrics["statement"])
    return res
