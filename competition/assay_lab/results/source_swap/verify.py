"""Offline arithmetic and overlap checks for source-swap-1 seed 1. No model or evaluator needed."""
import argparse
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from math import comb
from pathlib import Path

PIN = "9126b4cd097585ffd050a0a97d319023fa74be156c893ae5105803efae1b1f41"
ORIGINS = ("measured_here", "cited")
TERMINAL = {"not_stopped", "delimiters", "malformed"}
PHASES = ("first", "final")
MODES = ("off", "on")


def need(ok, detail):
    if not ok:
        raise ValueError(detail)


def unique(items):
    need(len(items) == len(dict(items)), "duplicate object key")
    return dict(items)


def count(x, n=64):
    need(type(x) is int and 0 <= x <= n, "invalid count")
    return x


def distribution(values, labels, total):
    need(type(values) is dict and set(values) <= set(labels), "unexpected category")
    need(sum(count(n, total) for n in values.values()) == total, "category totals")
    return Counter(values)


def usage(x, n, cap):
    need(count(x["n"]) == n and count(x["length"]) <= count(x["non_stop"], n), "response count")
    count(x["new_tokens"], n*cap)
    count(x["prompt_tokens"], n*32768)


def pair_bounds(singles, pairs, panel=32):
    need(max(0, singles-panel) <= pairs <= singles//2, "pair bound")


def rectangle(singles, flips, controls, blocks):
    # A complete 2x2 contributes 4 singles and two successes in each direction.
    # A triple contributes one in each direction. A double can contribute at most one.
    s, f, c = singles-4*blocks, flips-2*blocks, controls-2*blocks
    for triples in range(min(f, c)+1):
        doubles = (f-triples)+(c-triples)
        free = 16-blocks-triples-doubles
        if 0 <= s-3*triples-2*doubles <= 2*free:
            return
    raise ValueError("incompatible counts across the two contrasts and all four versions")


def orientations(h, c, f, u, complete, blocks=16):
    """Can the three states correct, reversed and non-explicit explain both sets of pairs?"""
    # Each column is one attribution contrast. Its two answers concern current and quoted values.
    states = list(product(range(3), repeat=2))
    contributions = {}
    for i, a in enumerate(states):
        for j, b in enumerate(states):
            contributions[i, j] = tuple(sum(x != 2 and y != 2 and x+y == score for x, y in zip(a, b))
                                         for score in (0, 1, 2))

    @lru_cache(maxsize=50000)
    def arrange(counts, solved, switched, reversed_both):
        n = sum(counts)
        if min(solved, switched, reversed_both) < 0 or counts[0] > n//2:
            return False
        if not n:
            return solved == switched == reversed_both == 0
        # The marginal capacity of each side bounds the number of matched controls.
        t = (sum(counts[:3]), sum(counts[::3]))
        w = (sum(counts[3:6]), sum(counts[1::3]))
        if (2*solved + switched > sum(t) or 2*reversed_both + switched > sum(w)
                or switched > sum(min(a, b) for a, b in zip(t, w))):
            return False
        for sides, demand in ((t, solved), (w, reversed_both), (tuple(a+b for a, b in zip(t, w)),
                                                               solved+switched+reversed_both)):
            if not sum(max(0, m-n//2) for m in sides) <= demand <= sum(m//2 for m in sides):
                return False
        # Already removed the all-correct blocks. A remaining fully correct column needs a different partner.
        i = 0 if counts[0] else min((j for j, m in enumerate(counts) if m), key=counts.__getitem__)
        rest = list(counts)
        rest[i] -= 1
        for j, available in enumerate(rest):
            if not available or i == j == 0:
                continue
            a, b, d = contributions[i, j]
            rest[j] -= 1
            if arrange(tuple(rest), solved-a, switched-b, reversed_both-d):
                return True
            rest[j] += 1
        return False

    # The only unknown in the 3x3 column frequencies is which side got the mixed explicit answers right.
    tt, ww = f["source"], f["reversed"]
    mixed = f["both_explicit"] - tt - ww
    for tw in range(mixed+1):
        wt = mixed-tw
        tn, wn = h["measured_here"]-tt-tw, h["cited"]-ww-wt
        nt, nw = c["cited"]-tt-wt, c["measured_here"]-ww-tw
        eight = (tt, tw, tn, wt, ww, wn, nt, nw)
        counts = (tt-2*complete,) + eight[1:] + (2*blocks-sum(eight),)
        if min(counts) >= 0 and arrange(counts, u["source"]-2*complete, u["changed"],
                                        u["both_explicit"]-u["source"]-u["changed"]):
            return True
    return False


def method(x):
    need(count(x["n"]) == 64, "Methods denominator")
    for k in ("invalid", "readable", "explicit", "source", "correct", "strict_source",
              "literal_source", "with_fence", "wrong_reason", "non_origin_value"):
        count(x[k])
    tp, fp, fn = (count(x[k], 32) for k in ("tp", "fp", "fn"))
    need(tp+fn == 32 and x["correct"] == 64-fp-fn, "exclusion totals")
    need(type(x["f1"]) in (float, int) and x["f1"] == round(2*tp/(2*tp+fp+fn), 4), "exclusion F1")
    need(set(x["origins"]) == set(ORIGINS), "origin matrix")
    labels = set(ORIGINS) | {"not stated", "public_database", "invalid"}
    h, c = [distribution(x["origins"][name], labels, 32) for name in ORIGINS]
    need(h["invalid"] + c["invalid"] == x["invalid"] == 64-x["readable"], "unreadable totals")
    need(x["source"] == h["measured_here"]+c["cited"] and
         x["explicit"] == sum(h[k]+c[k] for k in ORIGINS), "source totals")
    forced_tp = c["cited"] + c["public_database"]
    forced_fp = h["cited"] + h["public_database"] + h["invalid"]
    need(forced_tp <= tp <= 32-c["invalid"] and forced_fp <= fp, "origin implications")
    need(tp + fp - forced_tp - forced_fp <= x["wrong_reason"] <= min(x["non_origin_value"], tp+fp-h["invalid"])
         and x["non_origin_value"] <= x["readable"], "secondary reasons")
    d = distribution(x["delivery"], TERMINAL | {"plain", "fence"}, 64)
    need(x["literal_source"] <= x["strict_source"] <= x["with_fence"] <= x["source"], "delivered source")
    need(x["strict_source"] <= d["plain"] and x["with_fence"]-x["strict_source"] <= d["fence"], "wrapper totals")
    f, u, b = [x[k] for k in ("flips", "controls", "blocks")]
    for group, n in ((f, 32), (u, 32), (b, 16)):
        need(count(group["n"]) == n, "group denominator")
        for v in group.values():
            count(v, n)
    for key, group in (("readable", "both_readable"), ("correct", "correct"), ("strict_source", "strict_source")):
        pair_bounds(x[key], f[group])
    need(f["strict_source"] <= f["source"] and
         max(f["both_explicit"], f["correct"]) <= f["both_readable"], "flip containment")
    need(f["changed"] == f["source"] + f["reversed"] <= f["both_explicit"], "flip orientation")
    need(u["changed"] + u["source"] <= u["both_explicit"], "control orientation")
    for group, mixed in ((f, f["both_explicit"]-f["changed"]), (u, u["changed"])):
        pair_bounds(x["explicit"], group["both_explicit"])
        one_explicit = x["explicit"]-2*group["both_explicit"]
        need(0 <= x["source"] - 2*group["source"] - mixed <= one_explicit, "explicit origin partition")
    rectangle(x["source"], f["source"], u["source"], b["source"])
    pair_bounds(f["correct"], b["correct"], 16)
    need(orientations(h, c, f, u, b["source"]), "impossible source orientations across the two contrasts")


def arm(record):
    m = record["methods"]
    a, b = m["first"], m["final"]
    method(a)
    method(b)
    retries = count(m["retries"])
    need(retries == a["invalid"] >= b["invalid"], "eligibility for retry")
    resolved = retries-b["invalid"]
    usage(m["usage"]["first"], 64, 16384)
    usage(m["usage"]["retry"], retries, 16384)
    stops = m["usage"]["first"]["non_stop"]
    retry_stops = m["usage"]["retry"]["non_stop"]
    need(a["delivery"].get("not_stopped", 0) == stops and
         0 <= b["delivery"].get("not_stopped", 0)-retry_stops <= min(64-retries, stops), "Methods stop accounting")
    for k in ("source", "correct", "explicit", "strict_source", "with_fence", "literal_source",
              "wrong_reason", "non_origin_value", "tp"):
        need(0 <= b[k]-a[k] <= resolved, "impossible retry transition")
    need(0 <= a["fp"]-b["fp"] <= resolved, "false alarms after retry")
    for key in ("flips", "controls", "blocks"):
        for k in a[key]:
            need(0 <= b[key][k]-a[key][k] <= resolved, "group transition after retry")
    for origin in ORIGINS:
        before, after = [Counter(z["origins"][origin]) for z in (a, b)]
        need(after["invalid"] <= before["invalid"] and
             all(after[k] >= before[k] for k in before if k != "invalid"), "retry origin transition")
    for mode, cap in (("off", 192), ("on", 4096)):
        x = record["ordinary"][mode]
        need(count(x["n"]) == 16, "ordinary denominator")
        kinds = TERMINAL | {"plain_correct", "plain_other", "fence_correct", "fence_other"}
        c = distribution(x["categories"], kinds, 16)
        need(count(x["exact"]) == c["plain_correct"] and
             count(x["with_fence"]) == x["exact"]+c["fence_correct"], "ordinary JSON success")
        usage(x["usage"], 16, cap)
        need(x["usage"]["non_stop"] == c["not_stopped"], "ordinary stop accounting")


def table(t, n, base=None, tuned=None):
    need(count(t["n"]) == n and sum(count(t[k], n) for k in ("both", "gain", "loss", "neither")) == n,
         "paired cell sum")
    if base is not None:
        need(t["both"]+t["loss"] == base and t["both"]+t["gain"] == tuned, "paired margins")


def common(t, all_items, n, a_read, b_read):
    table(t, n)
    need(max(0, a_read+b_read-all_items["n"]) <= n <= min(a_read, b_read), "shared readability")
    need(t["both"] == all_items["both"] and t["neither"] <= all_items["neither"], "shared successes")
    need(0 <= all_items["loss"]-t["loss"] <= a_read-n and
         0 <= all_items["gain"]-t["gain"] <= b_read-n, "readability intersection")


def verify(report):
    plan = Path(__file__).with_name("plan.json").read_bytes()
    need(sha256(plan).hexdigest() == PIN, "plan mismatch")
    expected = json.loads(plan, object_pairs_hook=unique)
    runs = {r["arm"]: r for r in report["runs"]}
    need(len(report["runs"]) == 2 and set(runs) == {"base", "r3"}, "missing arm")
    for record in [*runs.values(), report["paired"]]:
        need(record["complete"] is True and count(record["seed"]) == 1, "run coverage")
        need(record["plan_sha256"] == PIN and record["inputs"] == expected["inputs"] and
             record["protocol"] == expected["protocol"], "wrong inputs")
        need([record[k] for k in ("blocks", "methods_inputs", "json_per_mode", "verified_vendor_files")] ==
             [16, 64, 16, 14], "manifest counts")
    for run in runs.values():
        arm(run)
    paired = report["paired"]["joint"]
    for phase in PHASES:
        t = paired[phase]
        a, b = [runs[name]["methods"][phase] for name in ("base", "r3")]
        for k in ("readable", "source", "correct", "strict_source"):
            table(t[k], 64, a[k], b[k])
        for k in ("flips", "controls", "blocks"):
            table(t[k], a[k]["n"], a[k]["source"], b[k]["source"])
        rectangle(*[t[k]["both"] for k in ("source", "flips", "controls", "blocks")])
        for k in ("source", "correct"):
            common(t[k+"_when_both_readable"], t[k], t["readable"]["both"], a["readable"], b["readable"])
        shared = t["flips_when_both_readable"]
        common(shared, t["flips"], shared["n"], a["flips"]["both_readable"], b["flips"]["both_readable"])
        pair_bounds(t["readable"]["both"], shared["n"])
        need(t["strict_source"]["both"] <= t["source"]["both"], "plain vs readable successes")
    for mode in MODES:
        for k in ("exact", "with_fence"):
            table(paired[mode][k], 16, *[runs[name]["ordinary"][mode][k] for name in ("base", "r3")])
        need(paired[mode]["exact"]["both"] <= paired[mode]["with_fence"]["both"], "wrapper containment")
    primary = paired["final"]["flips"]
    return dict(verified=True, seed=1, contrasts=32, distinct_excerpts=16,
                base=primary["both"]+primary["loss"], r3=primary["both"]+primary["gain"],
                gain=primary["gain"], loss=primary["loss"],
                difference_pp=100*(primary["gain"]-primary["loss"])/32)


def chance():
    # One excerpt has two flipped assignments under each of two unrelated credits.
    key = (0, 1, 0, 1)
    fair = list(product((0, 1), repeat=4))
    paired = [(a, 1-a, b, 1-b) for a, b in product((0, 1), repeat=2)]
    repeated = [tuple((a, 1-a)*2) for a in (0, 1)]
    rows = {}
    for name, guesses in (("always_here", [(0,)*4]), ("always_cited", [(1,)*4]),
                          ("independent_fair", fair), ("orientation_per_pair", paired),
                          ("orientation_per_excerpt", repeated)):
        successes = [tuple(x == y for x, y in zip(g, key)) for g in guesses]
        f = Fraction(16, len(guesses))
        rows[name] = dict(expected_items=int(f*sum(sum(x) for x in successes)),
                          expected_flips=int(f*sum(all(x[:2])+all(x[2:]) for x in successes)),
                          expected_blocks=int(f*sum(all(x) for x in successes)))
    # For independent fair answers with only the origin field determining the decision,
    # TP and FP have independent Binomial(32, 1/2) distributions. Average F1 itself.
    fair_f1 = sum(Fraction(2*tp*comb(32, tp)*comb(32, fp), 32+tp+fp) for tp in range(33)
                  for fp in range(33)) / (2**64)
    for name, score in zip(rows, (0, Fraction(2, 3), fair_f1, Fraction(1, 2), Fraction(1, 2)), strict=True):
        rows[name]["expected_exclusion_f1"] = round(float(score), 6)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("aggregate", nargs="?", type=Path)
    p.add_argument("--chance", action="store_true")
    args = p.parse_args()
    need(args.chance == (args.aggregate is None), "specify either --chance or an aggregate")
    result = chance() if args.chance else verify(json.loads(args.aggregate.read_bytes(), object_pairs_hook=unique))
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))
