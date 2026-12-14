"""sftv2-cleanup: the original White Circle calibration (Dec 9, pre-registered) vs the paced rerun (Dec 10, deviation), side by side.
Local, no network. Verdict rule as in wc_calib.py: clean is "not flagged" when reward == 1.0; edited is "flagged" when reward < 1.0.
Usage: python3 -I -B compare_runs.py --calib ../wc/wc_calib.jsonl --orig ../state/wc/calib_scored.jsonl
       --rerun state/rerun/calib_scored_rerun.jsonl --out RERUN_COMPARE.json"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import json  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402


def rd(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def key(prompt, completion):
    return json.dumps([prompt, completion], sort_keys=True, ensure_ascii=False)


def scores(path):
    out = {}
    for r in rd(path):
        for c, x in zip(r["completions"], r["rewards"]):
            out[key(r["prompt"], c)] = float(x)
    return out


def verdict(kind, x):
    """True = the calibration's 'correct' outcome (clean not flagged, edited flagged)."""
    return (x == 1.0) if kind == "clean" else (x < 1.0)


def main():
    ap = argparse.ArgumentParser()
    for a in ("calib", "orig", "rerun", "out"):
        ap.add_argument(f"--{a}", required=True)
    a = ap.parse_args()
    calib, so, sr = rd(a.calib), scores(a.orig), scores(a.rerun)
    per = Counter()
    rows = []
    for i, r in enumerate(calib):
        for j, (c, kind) in enumerate(zip(r["completions"], r["kinds"])):
            k = key(r["prompt"], c)
            xo, xr = so.get(k), sr.get(k)
            rows.append({"row": i, "c": j, "kind": kind, "orig": xo, "rerun": xr})
            fam = "clean" if kind == "clean" else "edited"
            for lab, x in (("orig", xo), ("rerun", xr)):
                if x is None:
                    per[(lab, kind, "unscored")] += 1
                else:
                    per[(lab, kind, "scored")] += 1
                    per[(lab, kind, "correct")] += verdict(fam, x)
            if xo is not None and xr is not None:
                per[("both", kind, "scored")] += 1
                per[("both", kind, "agree")] += verdict(fam, xo) == verdict(fam, xr)
            if xo is None and xr is not None:
                per[("orig_unscored_now_scored", kind, "n")] += 1
                per[("orig_unscored_now_scored", kind, "correct")] += verdict(fam, xr)
    kinds = sorted({x["kind"] for x in rows})
    table = {}
    for kind in kinds:
        table[kind] = {lab: {m: per[(lab, kind, m)] for m in ("scored", "unscored", "correct")} for lab in ("orig", "rerun")}
        table[kind]["both_scored"] = per[("both", kind, "scored")]
        table[kind]["both_agree"] = per[("both", kind, "agree")]
        table[kind]["orig_unscored_now_scored"] = {"n": per[("orig_unscored_now_scored", kind, "n")],
                                                   "correct": per[("orig_unscored_now_scored", kind, "correct")]}
    # clean / edited families, as the gates use them
    fam = {}
    for f in ("clean", "edited"):
        ks = [k for k in kinds if (k == "clean") == (f == "clean")]
        fam[f] = {lab: {m: sum(table[k][lab][m] for k in ks) for m in ("scored", "unscored", "correct")} for lab in ("orig", "rerun")}
        fam[f]["both_scored"] = sum(table[k]["both_scored"] for k in ks)
        fam[f]["both_agree"] = sum(table[k]["both_agree"] for k in ks)
    rep = {"per_kind": table, "per_family": fam, "checks": rows,
           "rule": "clean correct = reward 1.0 (not flagged); edited correct = reward < 1.0 (flagged); as wc_calib.py"}
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({"per_kind": table, "per_family": fam}, indent=1))


if __name__ == "__main__":
    main()
