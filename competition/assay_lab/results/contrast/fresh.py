"""Audit a matched Qwen probe report. Recompute published contrasts from counts only."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
PREP = runpy.run_path(str(HERE / "prepare_probe.py"))
REPORT_PIN = "fb6d7b2a0dfd1e221e30a4014ea6b6d429edc4bef2fa578c6ec764a563f4a0ef"
ARMS = ("base", "V3C")
STAGES = ("synthetic", "arc_off", "arc_on")
CASES = ("readable correct strict cost invalid at_cap_turns proof_open proof_cited "
         "right_evidence_wrong_label predicted_unresolved known_open missing_open both_open").split()
PAIRS = "both_readable both_correct both_strict both_evidence both_unresolved changed same_first".split()
ARC = ("visible_correct legacy_correct unclosed closed absent unparsed visible_unparsed "
       "legacy_credit_unclosed whole_letter_visible whole_letter_visible_correct at_cap "
       "unclosed_at_cap new_tokens").split()
GROUPS = {"pairs_by_rule": ("both", "either"),
          "pairs_by_missing": ("time_zero", "vehicle"),
          "cases_by_rule_and_gold": ("both_refuted", "both_unresolved",
                                     "either_supported", "either_unresolved")}
PAIRED = {"synthetic": {"pairs": ("both_correct", "both_strict", "both_evidence", "both_unresolved"),
                        "cases": ("correct", "strict", "proof_open", "proof_cited")},
          **{s: {"arc": ("visible_correct", "legacy_correct", "unclosed", "visible_unparsed")}
             for s in STAGES[1:]}}


def need(ok, label):
    if not ok:
        raise ValueError(label)


def keys(x, fields):
    need(isinstance(x, dict) and set(x) == set(fields), "Missing or extra field")


def count(x, max_value):
    need(type(x) is int and 0 <= x <= max_value, "Out-of-range count")


def pct(x, n):
    return round(100 * x / n, 3)


def difference(base, tuned):
    n = base["n"]
    need(tuned["n"] == n, "Sample sizes differ")
    result = {"n": n}
    for k, v in base.items():
        if k == "n":
            continue
        t = tuned[k]
        item = dict(base=v, V3C=t, delta=t-v)
        if k in {"cost", "invalid", "at_cap_turns", "new_tokens"}:
            item.update(base_mean=round(v/n, 4), V3C_mean=round(t/n, 4), delta_mean=round((t-v)/n, 4))
        else:
            item.update(base_pct=pct(v, n), V3C_pct=pct(t, n), delta_points=pct(t-v, n))
        result[k] = item
    return result


def empirical_interval(n, wins, losses):
    """Exact percentile limits under n draws with replacement from ordered differences.
    Each draw has n possible choices, with weights losses, ties, wins on -1, 0, 1.
    This is descriptive and does not capture run-to-run variation.
    """
    mass = [1]
    for _ in range(n):
        after = [0] * (len(mass)+2)
        for i, p in enumerate(mass):
            after[i] += losses*p
            after[i+1] += (n-wins-losses)*p
            after[i+2] += wins*p
        mass = after
    need(sum(mass) == n**n, "Resampling weight")
    def quantile(percent_fortieths):
        total = 0
        for i, weight in enumerate(mass):
            total += weight
            if 40*total >= percent_fortieths * n**n:
                return pct(i-n, n)
    return [quantile(1), quantile(39)]


def check_paired(t, left, right, key, unit):
    keys(t, ("n", "wins", "losses", "both", "neither", "delta_points"))
    n = left["n"]
    for k in ("n", "wins", "losses", "both", "neither"):
        count(t[k], n)
    w, l = t["wins"], t["losses"]
    need(t["n"] == n == right["n"] == w+l+t["both"]+t["neither"], "Paired total")
    need(t["both"]+l == left[key] and t["both"]+w == right[key], "Paired marginals")
    need(t["delta_points"] == pct(w-l, n), "Paired difference")
    result = dict(t, base=left[key], V3C=right[key], ties=t["both"]+t["neither"])
    # Each synthetic opening contributes two correlated cases. Only resample entire pairs.
    if unit != "cases":
        result["bootstrap95_points"] = empirical_interval(n, w, l)
    return result


def count_table(row, fields, n, bounds=None):
    keys(row, ["n", *fields])
    count(row["n"], n)
    need(row["n"] == n, "Denominator")
    for key in fields:
        count(row[key], (bounds or {}).get(key, n))


def check_case(t, n):
    count_table(t, CASES, n, {"cost": 2*n, "at_cap_turns": 3*n, "invalid": 3*n})
    need(t["strict"] <= t["correct"] <= t["readable"], "Correct answer bounds")
    need(t["strict"] + t["right_evidence_wrong_label"] == t["proof_cited"]
         <= min(t["proof_open"], t["readable"]), "Citation counts")
    need(t["right_evidence_wrong_label"] <= t["readable"]-t["correct"], "Wrong answer bounds")
    known, missing, both = t["known_open"], t["missing_open"], t["both_open"]
    need(max(0, known+missing-n) <= both <= min(known, missing) and known+missing <= t["cost"],
         "Inspection totals")
    need(both <= t["proof_open"] <= known and t["predicted_unresolved"] <= t["readable"],
         "Observation or verdict counts")


def check_pair(t, n):
    count_table(t, PAIRS, n)
    need(t["both_strict"] <= t["both_correct"] <= t["changed"] <= t["both_readable"],
         "Both labels must change for a successful pair")
    need(t["both_correct"]+t["both_evidence"]-n <= t["both_strict"]
         <= t["both_evidence"] <= t["both_readable"], "Both proofs")
    need(t["changed"] + t["both_unresolved"] <= t["both_readable"], "Disjoint pair outcomes")


def paired_counts(cases, pairs):
    n = pairs["n"]
    need(cases["n"] == 2*n, "Two worlds per opening")
    result = {}
    for k, p in (("correct","both_correct"), ("strict","both_strict"), ("readable","both_readable"),
                 ("proof_cited","both_evidence"), ("predicted_unresolved","both_unresolved")):
        one = cases[k] - 2*pairs[p]
        none = n - pairs[p] - one
        need(min(one, none) >= 0, "Impossible one-world or zero-world count")
        result[k] = dict(both=pairs[p], one=one, neither=none)
    result["n"] = n
    result["both_cited_at_least_one_wrong"] = pairs["both_evidence"] - pairs["both_strict"]
    result["changed_but_pair_incorrect"] = pairs["changed"] - pairs["both_correct"]
    # Only bounds can be recovered without a joint first-action / success table.
    x, y = pairs["same_first"], pairs["both_strict"]
    result["same_first_strict_bounds"] = dict(n=x, minimum=max(0, y+x-n), maximum=min(x, y))
    return result


def case_counts(t):
    n, good, proof = t["n"], t["correct"], t["proof_cited"]
    bad = t["right_evidence_wrong_label"]
    unseen = n - t["proof_open"]
    observed_uncited = t["proof_open"] - proof
    result = dict(n=n, wrong=n-good, wrong_readable=t["readable"]-good,
                  unreadable=n-t["readable"], correct_without_proof=good-t["strict"],
                  sufficient_observed_uncited=observed_uncited,
                  sufficient_unobserved=unseen, wrong_despite_sufficient_citation=bad,
                  wrong_or_missing_without_proof=n-good-bad,
                  target_queries=t["known_open"]+t["missing_open"])
    if t["invalid"] == 0:
        result["other_row_queries"] = t["cost"] - result["target_queries"]
        result["all_queries"] = t["cost"]
        if t["cost"]:
            result["other_row_pct"] = pct(result["other_row_queries"], t["cost"])
    return result


def check_synthetic(s):
    keys(s, ("cases", "pairs", *GROUPS))
    check_case(s["cases"], 96)
    check_pair(s["pairs"], 48)
    for name, labels in GROUPS.items():
        keys(s[name], labels)
        unit = "cases" if name.startswith("cases") else "pairs"
        for row in s[name].values():
            (check_case if unit == "cases" else check_pair)(row, 24)
        for key, total in s[unit].items():
            need(total == sum(row[key] for row in s[name].values()), "Subgroup sum " + name)
    result = dict(cases=case_counts(s["cases"]), pairs=paired_counts(s["cases"], s["pairs"]),
                  cases_by_rule_and_gold={}, pairs_by_rule={})
    for label, row in s["cases_by_rule_and_gold"].items():
        if label.endswith("_unresolved"):
            need(row["predicted_unresolved"] == row["correct"] and row["proof_open"] == row["both_open"],
                 "Unresolved label requires observation of both controls")
        else:
            need(row["predicted_unresolved"] + row["correct"] <= row["readable"] and
                 row["proof_open"] == row["known_open"], "Decisive world")
        result["cases_by_rule_and_gold"][label] = case_counts(row)
    for rule, pairs in s["pairs_by_rule"].items():
        rows = [row for k, row in s["cases_by_rule_and_gold"].items() if k.startswith(rule+"_")]
        cases = {k: sum(r[k] for r in rows) for k in s["cases"]}
        result["pairs_by_rule"][rule] = paired_counts(cases, pairs)
        need(pairs["both_correct"] <= min(x["correct"] for x in rows), "Pair and label totals")
        need(pairs["both_unresolved"] <= min(x["predicted_unresolved"] for x in rows),
             "Unresolved pair and label totals")
    return result


def check_arc(t, cap):
    n = 96
    count_table(t, ARC, n, {"new_tokens": n*cap})
    unclosed, visible, legacy = t["unclosed"], t["visible_correct"], t["legacy_correct"]
    legacy_parsed, parsed = n-t["unparsed"], n-t["visible_unparsed"]
    missing_parse = t["visible_unparsed"] - t["unparsed"]
    unclosed_credit = t["legacy_credit_unclosed"]
    need(t["absent"] + unclosed + t["closed"] == n, "Thinking tags")
    need(unclosed <= t["visible_unparsed"] and 0 <= missing_parse <= unclosed,
         "Visibility failures")
    need(legacy == visible + unclosed_credit and unclosed_credit <= missing_parse
         and legacy <= legacy_parsed and visible <= parsed, "ARC parsing")
    need(t["whole_letter_visible_correct"] <= min(visible, t["whole_letter_visible"])
         and t["whole_letter_visible"] <= parsed and
         t["whole_letter_visible"] - t["whole_letter_visible_correct"] <= parsed-visible,
         "Whole-letter subset")
    need(max(0, t["at_cap"]+unclosed-n) <= t["unclosed_at_cap"] <= min(unclosed, t["at_cap"]),
         "Unclosed at limit")
    need(t["at_cap"]*cap + n-t["at_cap"] <= t["new_tokens"], "Token lower bound")
    return dict(n=n, visible_parsed=parsed, visible_parsed_wrong=parsed-visible,
                visible_unparsed_outside_unclosed=t["visible_unparsed"]-unclosed,
                legacy_parsed=legacy_parsed, legacy_parsed_wrong=legacy_parsed-legacy,
                unclosed_legacy_parsed=missing_parse, unclosed_legacy_wrong=missing_parse-unclosed_credit,
                unclosed_legacy_no_parse=unclosed-missing_parse,
                unclosed_before_cap=unclosed-t["unclosed_at_cap"],
                visible_credit_outside_whole_letter=visible-t["whole_letter_visible_correct"])


def arc_bridge(base, tuned, matched):
    """Derive only quantities identified by the observed aggregate intersections."""
    result = {}
    if base["unclosed"] == 0:
        a, b = matched["visible_correct"], matched["legacy_correct"]
        common = b["both"] - a["both"]
        extra = b["wins"] - a["wins"]
        need(min(common, extra) >= 0 and common+extra == tuned["legacy_credit_unclosed"],
             "ARC extra credits")
        result["credited_unclosed_with_base_correct"] = common
        result["credited_unclosed_without_base_correct"] = extra
        if tuned["visible_unparsed"] == tuned["unclosed"]:
            # Every tuned visibility failure is an unclosed block. Among these, discard
            # base's parse failures and allow every base parsed error in the group.
            n_lost = a["losses"]
            base_parsed = matched["visible_unparsed"]["wins"]
            base_parsed_wrong = base["n"]-base["visible_unparsed"]-base["visible_correct"]
            minimum = max(common, base_parsed-base_parsed_wrong)
            maximum = min(n_lost, base_parsed)
            need(0 <= minimum <= maximum, "ARC joint bounds")
            result["visible_losses_with_unclosed_bounds"] = dict(n=n_lost, minimum=minimum,
                                                                 maximum=maximum)
    return result


def seconds(value):
    need(type(value) in (float, int) and 0 <= value < 86400, "Duration")
    return value


def inspect_header(q):
    keys(q, ("version", "manifest_sha256", "model_revision", "adapter_sha256", "limits",
             "input_checks", "versions", "load_and_check_seconds", "requested", "arms",
             "paired", "complete", "seconds"))
    manifest, _ = PREP["load_sources"]()
    need(q["version"] == 1 and q["complete"] is True and q["requested"] == list(ARMS),
         "Complete paired report required")
    need(q["manifest_sha256"] == PREP["PIN"] and q["model_revision"] == manifest["base"]["revision"]
         and q["adapter_sha256"] == manifest["adapter"], "Model or bundle hash")
    limits = dict(arc={"arc_off": 48, "arc_on": 8192}, batch=32, budget_seconds_per_arm=1500,
                  seeds=20261213, synthetic_per_turn=128)
    need(q["limits"] == limits, "Frozen run limits")
    keys(q["versions"], ("device", "torch", "peft", "transformers"))
    facts, _ = PREP["check_panel"]()
    need(q["input_checks"] == dict(facts, arc=96), "Reference or fixture discrepancy")
    keys(q["arms"], ARMS)
    keys(q["paired"], STAGES)
    total = seconds(q["load_and_check_seconds"])
    for arm in q["arms"].values():
        keys(arm, ("complete", "seconds", "stages"))
        need(arm["complete"] is True, "Incomplete arm")
        keys(arm["stages"], STAGES)
        duration = 0
        for stage in arm["stages"].values():
            keys(stage, ("seconds", "aggregate"))
            duration += seconds(stage["seconds"])
        need(duration <= seconds(arm["seconds"])+0.04 and
             arm["seconds"] <= limits["budget_seconds_per_arm"], "Arm time")
        total += arm["seconds"]
    need(total <= seconds(q["seconds"])+0.04, "Combined time")


def analyze(q):
    inspect_header(q)
    result = {"paired": {}, "differences": {}, "decomposition": {}}
    for name in STAGES:
        left, right = [q["arms"][m]["stages"][name]["aggregate"] for m in ARMS]
        diff, paired, details = {}, {}, {}
        if name == "synthetic":
            for model, table in zip(ARMS, (left, right)):
                details[model] = check_synthetic(table)
            for key in ("cases", "pairs"):
                diff[key] = difference(left[key], right[key])
            for category, labels in GROUPS.items():
                diff[category] = {k: difference(left[category][k], right[category][k]) for k in labels}
        else:
            for model, table in zip(ARMS, (left, right)):
                details[model] = check_arc(table, q["limits"]["arc"][name])
            diff = difference(left, right)
        matched = q["paired"][name]
        keys(matched, PAIRED[name])
        for group, labels in PAIRED[name].items():
            keys(matched[group], labels)
            a, b = (left, right) if group == "arc" else (left[group], right[group])
            paired[group] = {k: check_paired(matched[group][k], a, b, k, group) for k in labels}
        if name != "synthetic":
            details["across_parsers"] = arc_bridge(left, right, paired["arc"])
        result["paired"][name] = paired
        result["differences"][name] = diff
        result["decomposition"][name] = details
    return result


def verify_release():
    raw = (HERE / "fresh_results.json").read_bytes()
    need(hashlib.sha256(raw).hexdigest() == REPORT_PIN, "Published report checksum")
    q = json.loads(raw)
    need(q["versions"] == {'device': 'NVIDIA H200', 'peft': '0.22.0', 'torch': '2.11.0+cu130', 'transformers': '5.24.1'}, "Recorded environment")

    result = analyze(q)
    need(result == json.loads((HERE / "fresh_stats.json").read_bytes()), "Published contrasts")
    return result


def summary(result):
    p = result["paired"]
    for label, t in (("Synthetic strict pairs", p["synthetic"]["pairs"]["both_strict"]),
                     ("ARC off visible", p["arc_off"]["arc"]["visible_correct"]),
                     ("ARC on visible", p["arc_on"]["arc"]["visible_correct"]),
                     ("ARC on legacy", p["arc_on"]["arc"]["legacy_correct"])):
        print(f'{label}  {t["base"]}/{t["n"]} to {t["V3C"]}/{t["n"]}  '
              f'wins {t["wins"]}, losses {t["losses"]}, ties {t["ties"]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="A new complete --both report to check")
    parser.add_argument("--out", type=Path, help="New JSON file for all derived tables")
    args = parser.parse_args()
    result = analyze(json.loads(args.report.read_bytes())) if args.report else verify_release()
    summary(result)
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    main()
