"""V3T tool-use analysis (CPU, local; numpy: the agentenv venv). A copy of assay_lab/regress/tooluse/analyze_tooluse.py (sha c43dc9aa...)
with the item set and the model list as parameters. Reads <raw>/<set>/<model>/bfcl.jsonl and <raw>/validity.json (what
eval/gen_tooluse_v3t.py writes; one validity file for both sets) and the frozen items; scores every item with bfcl_ast.score_item.

Sets: main = the A5 600 (4 x 125 AST + 100 irrelevance, sha 2f2abf27...); holdout = the 380 (4 x 70 AST + 100 irrelevance, sha a8c2f11e...).
Models: base, V3_s20261202 (checkpoint-2250), V3T_s20261202 (the last checkpoint). A model is MISSING (fail closed) if validity.json is
absent (runs named _synthetic* skip this), its file is absent, its id set differs from the set's items, validity.json's record of the
set's items sha differs, or validity.json marks its adapter invalid / not bit-identical to base after unload; with --v3t-adapter, also
if the V3T adapter path in validity.json is not that path. A checker exception on a model output scores the item wrong.
Metrics (percent), as analyze_tooluse.py:
  PRIMARY  overall AST accuracy = mean over the AST items (equal category sizes, so it equals the unweighted category mean).
  GATED    irrelevance (no-call) accuracy: correct = no decodable function call (BFCL relevance_file_runner), 100 items per set.
  per category: the four AST categories (descriptive).
Comparisons: V3T - base (pre-registered: ship rule (a)); V3 - base (descriptive: the same-container rerun of A5's V3 - base);
V3T - V3 (descriptive). Paired item bootstrap, percentile 95% interval, B = 10,000, a FRESH numpy.random.default_rng(20261204) per set;
index matrices drawn in the order overall AST, simple, multiple, parallel, parallel_multiple, irrelevance and shared by every comparison
of a row (for the main set this is exactly analyze_tooluse.py's draw, so V3 - base reproduces its statistic).
Reading: upper < 0 -> "distinguishable drop"; lower > 0 -> "gain"; otherwise "no distinguishable change".
Gate (ship rule (a), per set): pass iff the V3T - base 95% upper bound is >= 0 on overall AST AND on irrelevance (the irrelevance row
of the same index matrices); base or V3T missing fails closed.
Usage: <agentenv python> -I -B analyze_tooluse_v3t.py --raw DIR --run TAG [--set main|holdout|both] [--v3t-adapter PATH] [--out-dir DIR]"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
TU = Path("/workspace/participant/halo-assay-investigator/assay_lab/regress/tooluse")
sys.path.insert(0, str(TU))
import bfcl_ast  # noqa: E402

BFCL_AST_SHA = "5f4f6a7c24ca6d3bdc5bafc26e70b5a871e698ac9712aa9ceaa44bf4b168251d"
V3, V3T = "V3_s20261202", "V3T_s20261202"
MODELS = ["base", V3, V3T]
AST_CATS = ["simple", "multiple", "parallel", "parallel_multiple"]
ROWS = ["overall_ast"] + AST_CATS + ["irrelevance"]
B, BOOT_SEED = 10_000, 20261204
SETS = {"main": (TU / "items/bfcl_tooluse.jsonl", "2f2abf27abd52b9465375c7f52c03ed1647d8785ad22176d71300277d1389f68", 125, 100),
        "holdout": (TU / "holdout/bfcl_tooluse_holdout.jsonl", "a8c2f11eb7e42e5a9807511c8d75bc3d3e9e8087927a6f505a7b40013e9f1ae5", 70, 100)}
COMPARISONS = [("V3T_minus_base", V3T, "base", "pre-registered (ship rule (a))"), ("V3_minus_base", V3, "base", "descriptive"),
               ("V3T_minus_V3", V3T, V3, "descriptive")]


def reading(lo, hi):
    return "distinguishable drop" if hi < 0 else ("gain" if lo > 0 else "no distinguishable change")


def load_items(s):
    path, sha, _, _ = SETS[s]
    b = path.read_bytes()
    assert hashlib.sha256(b).hexdigest() == sha, f"{s} items sha256"
    return [json.loads(x) for x in b.decode().splitlines() if x.strip()]


def load_model(raw, s, model, items, val, synthetic, v3t_adapter):
    if val is None and not synthetic:
        return None, "validity.json absent"
    if val is not None and (val.get("sets") or {}).get(s, {}).get("items_sha256") != SETS[s][1]:
        return None, f"validity.json has no record of the {s} items (sha)"
    f = raw / s / model / "bfcl.jsonl"
    if not f.is_file():
        return None, "file missing"
    rows = {}
    for x in f.read_text().splitlines():
        if x.strip():
            r = json.loads(x)
            if r["id"] in rows:
                return None, f"duplicate id {r['id']}"
            rows[r["id"]] = r
    if set(rows) != {it["id"] for it in items}:
        return None, f"id set mismatch ({len(rows)} rows)"
    if model != "base" and val is not None:
        ad = val.get("adapters", {}).get(model, {})
        if not (ad.get("valid") and ad.get("after_unload_probe_equal_base")):
            return None, "adapter not valid in validity.json"
        if model == V3T and v3t_adapter is not None and ad.get("path") != v3t_adapter:
            return None, f"V3T adapter path {ad.get('path')!r} != {v3t_adapter!r}"
    scored = []
    for it in items:
        r = rows[it["id"]]
        sc = bfcl_ast.score_item(it, r["raw"])
        sc.update(finish=r.get("finish"), new_tokens=r.get("new_tokens"))
        scored.append(sc)
    return scored, "ok"


def diagnostics(items, scored):
    d = {"n": len(scored), "error_types": {}, "finish_length": 0, "think_tag": 0, "mean_new_tokens": None,
         "ast_items_with_tool_call_tag": 0, "ast_items_bare_json_no_tag": 0, "ast_decoder_failures": 0,
         "irrelevance_items_with_tool_call_tag": 0, "irrelevance_items_bare_json_no_tag": 0, "checker_exceptions": 0}
    nt = [x["new_tokens"] for x in scored if x.get("new_tokens") is not None]
    d["mean_new_tokens"] = round(sum(nt) / len(nt), 1) if nt else None
    for it, x in zip(items, scored):
        et = x["error_type"] or "correct"
        d["error_types"][et] = d["error_types"].get(et, 0) + 1
        d["finish_length"] += x.get("finish") == "length"
        d["think_tag"] += bool(x["think_tag"])
        d["checker_exceptions"] += (x["error_type"] or "").startswith("checker_exception")
        if it["category"] == "irrelevance":
            d["irrelevance_items_with_tool_call_tag"] += x["has_tool_call_tag"]
            d["irrelevance_items_bare_json_no_tag"] += x["bare_json_no_tag"]
        else:
            d["ast_items_with_tool_call_tag"] += x["has_tool_call_tag"]
            d["ast_items_bare_json_no_tag"] += x["bare_json_no_tag"]
            d["ast_decoder_failures"] += (x["error_type"] or "").startswith("ast_decoder")
    d["error_types"] = dict(sorted(d["error_types"].items()))
    return d


def analyze_set(raw, s, run, v3t_adapter=None):
    """The statistic for one set; returns the result dict and writes nothing."""
    import numpy as np
    assert hashlib.sha256((TU / "bfcl_ast.py").read_bytes()).hexdigest() == BFCL_AST_SHA, "bfcl_ast.py sha256"
    items = load_items(s)
    _, sha, n_cat, n_irr = SETS[s]
    raw = Path(raw)
    vf = raw / "validity.json"
    val = json.loads(vf.read_text()) if vf.is_file() else None
    pos = {c: [i for i, it in enumerate(items) if it["category"] == c] for c in AST_CATS + ["irrelevance"]}
    pos["overall_ast"] = [i for c in AST_CATS for i in pos[c]]
    assert len(pos["overall_ast"]) == 4 * n_cat and all(len(pos[c]) == n_cat for c in AST_CATS) and len(pos["irrelevance"]) == n_irr, s
    assert len(items) == 4 * n_cat + n_irr
    status, vec, diag = {}, {}, {}
    for m in MODELS:
        sc, st = load_model(raw, s, m, items, val, run.startswith("_synthetic"), v3t_adapter)
        status[m] = st
        if sc is not None:
            vec[m] = np.array([x["correct"] for x in sc], float)
            diag[m] = diagnostics(items, sc)
    rng = np.random.default_rng(BOOT_SEED)
    idx = {r: rng.integers(0, len(pos[r]), size=(B, len(pos[r]))) for r in ROWS}   # draw order = ROWS order
    out = {"run": run, "set": s, "raw": str(raw), "B": B, "boot_seed": BOOT_SEED, "rng": "fresh numpy default_rng per set",
           "draw_order": ROWS, "items_sha256": sha, "n_items": len(items), "bfcl_ast_sha256": BFCL_AST_SHA,
           "v3t_adapter_required": v3t_adapter, "validity_json": "present" if val is not None else "absent", "model_status": status,
           "rows": {}, "diagnostics": diag}
    if val is not None:
        out["validity_summary"] = {"set": (val.get("sets") or {}).get(s), "v3t_last_checkpoint_check": val.get("v3t_last_checkpoint_check"),
                                   **{k: val.get(k) for k in ("versions", "tool_call_roundtrip", "skipped", "model_seconds", "total_s")}}
    for r in ROWS:
        p = np.array(pos[r])
        row = {"n": len(p), "role": {"overall_ast": "PRIMARY (gate a)", "irrelevance": "GATE (a), no-call"}.get(r, "descriptive"),
               "accuracy": {m: (float(100 * vec[m][p].mean()) if m in vec else None) for m in MODELS},
               "correct": {m: (int(vec[m][p].sum()) if m in vec else None) for m in MODELS}}
        for name, a, b, kind in COMPARISONS:
            if a not in vec or b not in vec:
                row[name] = {"kind": kind, "missing": [x for x in (a, b) if x not in vec]}
                continue
            sub = idx[r]
            d = 100 * vec[a][p][sub].mean(-1) - 100 * vec[b][p][sub].mean(-1)
            lo, hi = np.percentile(d, [2.5, 97.5])
            row[name] = {"kind": kind, "diff": row["accuracy"][a] - row["accuracy"][b], "lo": float(lo), "hi": float(hi), "reading": reading(lo, hi)}
        out["rows"][r] = row
    prim = out["rows"]["overall_ast"]["V3T_minus_base"]
    irr = out["rows"]["irrelevance"]["V3T_minus_base"]
    out["gate_a_overall_ast_pass"] = ("missing" not in prim) and prim["hi"] >= 0
    out["gate_a_irrelevance_pass"] = ("missing" not in irr) and irr["hi"] >= 0
    out["gate_a_pass"] = out["gate_a_overall_ast_pass"] and out["gate_a_irrelevance_pass"]
    out["gate_a_rule"] = ("pass iff the 95% paired item-bootstrap upper bound of V3T - base is >= 0 on overall AST accuracy and on "
                          "irrelevance accuracy; base or V3T missing fails closed")
    return out


def fmt(c):
    if c is None:
        return "—"
    if "missing" in c:
        return "missing: " + ", ".join(c["missing"])
    return f"{c['diff']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}] {c['reading']}"


def markdown(o):
    syn = o["run"].startswith("_synthetic")
    L = [f"# V3T tool-use analysis: {o['run']} / {o['set']}" + (" (SYNTHETIC: plumbing only, not model outputs)" if syn else ""), "",
         f"{o['set']}: {o['n_items']} items. Paired item bootstrap, B = {o['B']:,}, default_rng({o['boot_seed']}) fresh per set. "
         "Model status: " + ", ".join(f"{k} {v}" for k, v in o["model_status"].items()) + ".", "",
         "| Row (n) | Role | Base | V3 | V3T | V3T − base [95%] (gate) | V3 − base [95%] | V3T − V3 [95%] |", "|---|---|---:|---:|---:|---|---|---|"]
    for r, row in o["rows"].items():
        acc = [("—" if row["accuracy"][m] is None else f"{row['accuracy'][m]:.1f}") for m in MODELS]
        L.append(f"| {r} ({row['n']}) | {row['role']} | " + " | ".join(acc) + " | "
                 + " | ".join(fmt(row.get(k)) for k in ("V3T_minus_base", "V3_minus_base", "V3T_minus_V3")) + " |")
    L += ["", f"**Gate (a) on {o['set']} (V3T − base upper bound >= 0 on overall AST: {o['gate_a_overall_ast_pass']}; on irrelevance: "
          f"{o['gate_a_irrelevance_pass']}): {o['gate_a_pass']}**", "", "Diagnostics (counts):", ""]
    for m, d in o["diagnostics"].items():
        L.append(f"- {m}: AST with <tool_call> {d['ast_items_with_tool_call_tag']}, AST bare JSON no tag {d['ast_items_bare_json_no_tag']}, "
                 f"AST decoder failures {d['ast_decoder_failures']}, irrelevance with <tool_call> {d['irrelevance_items_with_tool_call_tag']}, "
                 f"finish=length {d['finish_length']}, think tags {d['think_tag']}, mean new tokens {d['mean_new_tokens']}")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--set", default="both", choices=["main", "holdout", "both"])
    ap.add_argument("--v3t-adapter")
    ap.add_argument("--out-dir", default=str(HERE / "analysis"))
    a = ap.parse_args()
    assert "final" not in " ".join(sys.argv) and "/sealed/" not in " ".join(sys.argv)
    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    for s in (["main", "holdout"] if a.set == "both" else [a.set]):
        o = analyze_set(a.raw, s, a.run, a.v3t_adapter)
        (od / f"analysis_{a.run}_{s}.json").write_text(json.dumps(o, indent=1) + "\n")
        (od / f"analysis_{a.run}_{s}.md").write_text(markdown(o))
        print(markdown(o))
