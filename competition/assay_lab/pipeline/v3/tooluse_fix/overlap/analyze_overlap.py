"""V3T amendment A2.3 rows 1-3 and the A2.4 reading (CPU; numpy from the agentenv venv).

Scoring: eval/analyze_tooluse_v3t.py imported unchanged; per set its load_items + load_model (bfcl_ast.score_item) on the FULL item
list with the real validity.json, run tag "v3t" (all three models must be "ok", else stop). Only the per-item `correct` vectors are kept;
no model text is read or printed here.
Bootstrap: analyze_set's inline statistic, mirrored line for line on restricted positions (analyze_set itself asserts the full
category sizes, so it cannot take a subset): a fresh numpy.random.default_rng(20261204) per set and subset; index matrices drawn in
ROWS order (overall_ast, simple, multiple, parallel, parallel_multiple, irrelevance), each sized to the subset's row; diff =
100*mean(a[p][idx]) - 100*mean(b[p][idx]); numpy percentile 2.5/97.5. A row with 0 items gets no draw (n = 0, null).
Interaction (A2.3 row 3): per set ONE default_rng(20261204); O_name's six matrices in ROWS order, then C's six; per replicate
(V3T-V3 on O_name) - (V3T-V3 on C); point = difference of observed differences; percentile interval.
Positive control (first): the mirrored statistic on all items must equal eval/analysis/analysis_v3t_{main,holdout}.json exactly (diff,
lo, hi of V3T-base and V3-base on overall_ast and irrelevance), and analyze_set (in memory) must equal those files too. Else stop.
Reported: overall AST and irrelevance only, plus item counts per category (A2.3: no other statistics count as results).
Item ids come only from overlap/OVERLAP_SETS.json; its sha256 is recorded.
Usage: <agentenv python> -I -B analyze_overlap.py   (writes overlap/OVERLAP_A2.json and overlap/OVERLAP_A2.md)"""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent / "eval"
sys.path.insert(0, str(EVAL))
import analyze_tooluse_v3t as A  # noqa: E402
import numpy as np  # noqa: E402

RAW = EVAL / "fetched/tooluse"
REF = {s: EVAL / f"analysis/analysis_v3t_{s}.json" for s in ("main", "holdout")}
SETS_FILE = HERE / "OVERLAP_SETS.json"
REPORT_ROWS = ["overall_ast", "irrelevance"]
SUBSETS = ["C", "O_name", "O_desc"]


def score(s):
    assert hashlib.sha256((A.TU / "bfcl_ast.py").read_bytes()).hexdigest() == A.BFCL_AST_SHA, "bfcl_ast.py sha256"
    items = A.load_items(s)
    val = json.loads((RAW / "validity.json").read_text())
    vec = {}
    for m in A.MODELS:
        sc, st = A.load_model(RAW, s, m, items, val, False, None)
        if st != "ok":
            raise SystemExit(f"STOP: {s}/{m} status {st!r}")
        vec[m] = np.array([x["correct"] for x in sc], float)
        del sc
    return items, vec


def positions(items, ids):
    ids = set(ids)
    pos = {c: [i for i, it in enumerate(items) if it["category"] == c and it["id"] in ids] for c in A.AST_CATS + ["irrelevance"]}
    pos["overall_ast"] = [i for c in A.AST_CATS for i in pos[c]]
    return pos


def draw(rng, pos):
    return {r: (rng.integers(0, len(pos[r]), size=(A.B, len(pos[r]))) if pos[r] else None) for r in A.ROWS}


def stat(vec, pos, idx):
    rows = {}
    for r in A.ROWS:
        p = np.array(pos[r], int)
        row = {"n": len(p)}
        if r not in REPORT_ROWS:
            rows[r] = row
            continue
        row["accuracy"] = {m: (float(100 * vec[m][p].mean()) if len(p) else None) for m in A.MODELS}
        row["correct"] = {m: int(vec[m][p].sum()) for m in A.MODELS}
        for name, a, b, kind in A.COMPARISONS:
            if not len(p):
                row[name] = None
                continue
            sub = idx[r]
            d = 100 * vec[a][p][sub].mean(-1) - 100 * vec[b][p][sub].mean(-1)
            lo, hi = np.percentile(d, [2.5, 97.5])
            row[name] = {"diff": row["accuracy"][a] - row["accuracy"][b], "lo": float(lo), "hi": float(hi), "reading": A.reading(lo, hi)}
        rows[r] = row
    return rows


def positive_control(s, items, vec):
    ref = json.loads(REF[s].read_text())
    mine = stat(vec, positions(items, [it["id"] for it in items]), draw(np.random.default_rng(A.BOOT_SEED), positions(items, [it["id"] for it in items])))
    live = A.analyze_set(RAW, s, "v3t")
    res = {}
    for r in REPORT_ROWS:
        for c in ("V3T_minus_base", "V3_minus_base", "V3T_minus_V3"):
            for k in ("diff", "lo", "hi"):
                key = f"{r}.{c}.{k}"
                res[key] = {"ref": ref["rows"][r][c][k], "mirrored": mine[r][c][k], "analyze_set": live["rows"][r][c][k],
                            "equal": ref["rows"][r][c][k] == mine[r][c][k] == live["rows"][r][c][k]}
    ok = all(v["equal"] for v in res.values())
    return ok, res


def interaction(vec, pos_o, pos_c):
    rng = np.random.default_rng(A.BOOT_SEED)
    io, ic = draw(rng, pos_o), draw(rng, pos_c)   # O_name first, then C
    out = {}
    for r in REPORT_ROWS:
        po, pc = np.array(pos_o[r], int), np.array(pos_c[r], int)
        if not len(po) or not len(pc):
            out[r] = None
            continue
        dobs = lambda p: 100 * vec[A.V3T][p].mean() - 100 * vec[A.V3][p].mean()  # noqa: E731
        do = 100 * vec[A.V3T][po][io[r]].mean(-1) - 100 * vec[A.V3][po][io[r]].mean(-1)
        dc = 100 * vec[A.V3T][pc][ic[r]].mean(-1) - 100 * vec[A.V3][pc][ic[r]].mean(-1)
        lo, hi = np.percentile(do - dc, [2.5, 97.5])
        out[r] = {"n_O_name": len(po), "n_C": len(pc), "V3T_minus_V3_O_name": float(dobs(po)), "V3T_minus_V3_C": float(dobs(pc)),
                  "diff": float(dobs(po) - dobs(pc)), "lo": float(lo), "hi": float(hi)}
    return out


def f(c):
    return "—" if c is None else f"{c['diff']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}]"


def main():
    sets_bytes = SETS_FILE.read_bytes()
    S = json.loads(sets_bytes)
    out = {"amendment": "AMENDMENT_V3T_A2.md A2.3/A2.4", "overlap_sets_sha256": hashlib.sha256(sets_bytes).hexdigest(),
           "raw": str(RAW), "B": A.B, "boot_seed": A.BOOT_SEED, "draw_order": A.ROWS,
           "analyze_tooluse_v3t_sha256": hashlib.sha256((EVAL / "analyze_tooluse_v3t.py").read_bytes()).hexdigest(),
           "positive_control": {}, "sets": {}, "interaction": {}}
    data = {}
    for s in ("main", "holdout"):
        items, vec = score(s)
        data[s] = (items, vec)
        ok, res = positive_control(s, items, vec)
        out["positive_control"][s] = {"pass": ok, "reference": str(REF[s]), "checks": res}
        if not ok:
            (HERE / "OVERLAP_A2.json").write_text(json.dumps(out, indent=1) + "\n")
            raise SystemExit(f"STOP: positive control failed on {s}")
    print("positive control: pass on main and holdout")
    for s, (items, vec) in data.items():
        ids_all = {it["id"] for it in items}
        out["sets"][s] = {}
        for sub in SUBSETS:
            ids = S["sets"][s][sub]["ids"]
            assert set(ids) <= ids_all
            pos = positions(items, ids)
            rows = stat(vec, pos, draw(np.random.default_rng(A.BOOT_SEED), pos))
            out["sets"][s][sub] = {"n": len(ids), "category_counts": S["sets"][s][sub]["counts"], "rows": rows}
        out["interaction"][s] = interaction(vec, positions(items, S["sets"][s]["O_name"]["ids"]), positions(items, S["sets"][s]["C"]["ids"]))
    rd = {}
    for s in ("main", "holdout"):
        for r in REPORT_ROWS:
            c = out["sets"][s]["C"]["rows"][r]["V3T_minus_base"]
            rd[f"{s}.{r}"] = bool(c is not None and c["hi"] >= 0)
    out["A2_4"] = {"rule": "on C, both sets: 95% upper bound of V3T - base >= 0 on overall AST and on irrelevance",
                   "checks": rd, "all_yes": all(rd.values())}
    (HERE / "OVERLAP_A2.json").write_text(json.dumps(out, indent=1) + "\n")
    L = ["# V3T amendment A2.3: overlap sensitivity (gate (a) statistic on subsets)", "",
         f"Paired item bootstrap, B = {A.B:,}, fresh default_rng({A.BOOT_SEED}) per set and subset, percentile 95%. "
         f"Sets from OVERLAP_SETS.json (sha {out['overlap_sets_sha256'][:12]}…). Positive control: pass on main and holdout.", "",
         "| Set | Subset | Row | n | Base | V3 | V3T | V3T − base | V3 − base | V3T − V3 |", "|---|---|---|---:|---:|---:|---:|---|---|---|"]
    for s in ("main", "holdout"):
        for sub in SUBSETS:
            for r in REPORT_ROWS:
                row = out["sets"][s][sub]["rows"][r]
                acc = " | ".join("—" if row["accuracy"][m] is None else f"{row['accuracy'][m]:.1f}" for m in A.MODELS)
                L.append(f"| {s} | {sub} | {r} | {row['n']} | {acc} | {f(row['V3T_minus_base'])} | {f(row['V3_minus_base'])} | "
                         f"{f(row['V3T_minus_V3'])} |")
    L += ["", "Category counts:", ""]
    for s in ("main", "holdout"):
        for sub in SUBSETS:
            L.append(f"- {s} {sub}: " + ", ".join(f"{k} {v}" for k, v in out["sets"][s][sub]["category_counts"].items()))
    L += ["", "Interaction (V3T − V3 on O_name) − (V3T − V3 on C); one rng per set, O_name drawn first, then C:", "",
          "| Set | Row | n O_name | n C | estimate [95%] |", "|---|---|---:|---:|---|"]
    for s in ("main", "holdout"):
        for r in REPORT_ROWS:
            x = out["interaction"][s][r]
            L.append(f"| {s} | {r} | {x['n_O_name']} | {x['n_C']} | {f(x)} |")
    L += ["", "A2.4 (on C, V3T − base upper bound ≥ 0): " + ", ".join(f"{k}: {'yes' if v else 'no'}" for k, v in rd.items()), ""]
    (HERE / "OVERLAP_A2.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
