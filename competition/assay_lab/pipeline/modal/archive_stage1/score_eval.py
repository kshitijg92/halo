"""Score runner outputs (see ../RUNNER_INTERFACE.md). DEV only; hidden labels read-only.
cp:     python -I -B score_eval.py cp --set dev|dev_para|B48 --runs DIR [DIR ...] [--base DIR [DIR ...]] [--json OUT]
        Episodes = every <case_id>.json under the run dirs (shards may be separate dirs). Metrics: baselines.summarize (matched pairs, or
        pair x paraphrase-style units for dev_para; template-clustered bootstrap CIs; per FM), member mechanics, new / thinking tokens per
        case, turns stopped at the token cap, thinking never closed; with --base, paired wins/losses per pair (unit) and per FM.
growth: python -I -B score_eval.py growth --rows FILE [FILE ...] [--base FILE [FILE ...]] [--json OUT]
        rows = <tag>.jsonl from run_growth_eval.py (gens_<tag>.jsonl beside it); strict / verdict accuracy / per intent / invalid rate /
        tokens per case / generations at the cap; with --base, paired wins/losses per case and per intent.
Needs numpy (baselines.py)."""
import sys
sys.dont_write_bytecode = True
import argparse, json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CP = HERE.parents[1] / "cellpainting"
G = Path("/workspace/participant/halo-assay-investigator/overnight_assay/growth_stage0")
GP = HERE.parents[1] / "growth_paraphrase_dev/data/dev"


def _cp_load(dirs):
    recs = {}
    for d in dirs:
        for f in Path(d).rglob("*.json"):
            if not f.name.startswith("_"):
                r = json.loads(f.read_text())
                if "turns" in r and "score" in r:
                    assert r["case_id"] not in recs, f"duplicate episode {r['case_id']}"
                    recs[r["case_id"]] = r
    return recs


def _cp_units(hid, res, key):
    U = defaultdict(dict)
    for c, s in res.items():
        h = hid[c]
        U[(h["pair_id"], h.get("paraphrase_style") or "")][c] = s[key]
    return {u: int(all(v.values())) for u, v in U.items() if len(v) == 2}, {u: hid[next(iter(U[u]))]["fm"] for u in U}


def score_cp(a):
    sys.path.insert(0, str(CP / "code"))
    from baselines import summarize
    split = "dev_para" if a.set == "dev_para" else "dev"
    hid = {json.loads(l)["case_id"]: json.loads(l) for l in open(CP / f"cases/{split}_hidden.jsonl")}
    recs = _cp_load(a.runs)
    assert all(c in hid for c in recs)
    res = {c: r["score"] for c, r in recs.items()}
    turns = [t for r in recs.values() for t in r["turns"]]
    out = {"set": a.set, "episodes": len(recs), "summary": summarize(hid, res),
           "units_complete": len(_cp_units(hid, res, "strict")[0]),
           "mean_new_tokens_per_case": round(sum(r["new_tokens"] for r in recs.values()) / len(recs), 1),
           "mean_think_tokens_per_case": round(sum(r["think_tokens"] for r in recs.values()) / len(recs), 1),
           "turns": len(turns), "turns_stopped_at_cap": sum(t["stop"] == "length" for t in turns),
           "turns_think_unclosed": sum(t.get("think_closed") is False for t in turns), "turns_unparsed": sum(not t["parsed"] for t in turns)}
    su, fm = _cp_units(hid, res, "strict")
    out["strict_units"] = f"{sum(su.values())}/{len(su)}"
    if a.base:
        b = {c: r["score"] for c, r in _cp_load(a.base).items() if c in hid}
        bu, _ = _cp_units(hid, b, "strict")
        both = sorted(set(su) & set(bu))
        wl = Counter(); per = defaultdict(Counter)
        for u in both:
            k = "win" if su[u] > bu[u] else "loss" if su[u] < bu[u] else "tie"
            wl[k] += 1; per[fm[u]][k] += 1
        out["paired_vs_base_strict"] = {"units": len(both), **wl, "base_strict": sum(bu[u] for u in both), "this_strict": sum(su[u] for u in both),
                                        "per_fm": {k: dict(v) for k, v in sorted(per.items())}}
    return out


def _g_hidden():
    hid = {}
    for p in (G / "dev/hidden.jsonl", GP / "hidden.jsonl"):
        for l in open(p):
            h = json.loads(l)
            assert hid.get(h["case_id"], h)["rule"] == h["rule"]
            hid[h["case_id"]] = h
    return hid


def _g_rows(files):
    rows, gens = {}, []
    for f in files:
        f = Path(f)
        for l in open(f):
            r = json.loads(l); assert r["case_id"] not in rows; rows[r["case_id"]] = r
        g = f.with_name("gens_" + f.name)
        if g.exists():
            gens += [json.loads(l) for l in open(g)]
    return rows, gens


def score_growth(a):
    hid = _g_hidden()
    rows, gens = _g_rows(a.rows)
    per = defaultdict(lambda: [0, 0])
    for c, r in rows.items():
        per[hid[c]["rule"]][0] += int(r["strict"]); per[hid[c]["rule"]][1] += 1
    tok = Counter()
    for g in gens:
        tok[g["case_id"]] += g["new_tokens"]
    n = len(rows); s = sum(int(r["strict"]) for r in rows.values())
    out = {"cases": n, "strict": s, "r": round(s / n, 3), "verdict_accuracy": sum(int(r["verdict_accuracy"]) for r in rows.values()),
           "per_intent_strict": {k: f"{x}/{y}" for k, (x, y) in sorted(per.items())},
           "invalid_action_rate": round(sum(r["invalid_actions"] for r in rows.values()) / max(1, sum(r["actions"] for r in rows.values())), 3),
           "mean_new_tokens_per_case": round(sum(tok.values()) / n, 1) if gens else None, "generations": len(gens),
           "generations_at_cap": sum(g["finish"] == "length" for g in gens), "think_unclosed": sum(g.get("think_closed") is False for g in gens)}
    if a.base:
        b, _ = _g_rows(a.base)
        both = sorted(set(rows) & set(b)); wl = Counter(); pi = defaultdict(Counter)
        for c in both:
            k = "win" if rows[c]["strict"] > b[c]["strict"] else "loss" if rows[c]["strict"] < b[c]["strict"] else "tie"
            wl[k] += 1; pi[hid[c]["rule"]][k] += 1
        out["paired_vs_base_strict"] = {"cases": len(both), **wl, "per_intent": {k: dict(v) for k, v in sorted(pi.items())}}
    return out


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="fam", required=True)
    c = sp.add_parser("cp"); c.add_argument("--set", choices=["dev", "dev_para", "B48"], required=True); c.add_argument("--runs", nargs="+", required=True)
    c.add_argument("--base", nargs="+"); c.add_argument("--json")
    g = sp.add_parser("growth"); g.add_argument("--rows", nargs="+", required=True); g.add_argument("--base", nargs="+"); g.add_argument("--json")
    a = ap.parse_args()
    out = score_cp(a) if a.fam == "cp" else score_growth(a)
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
