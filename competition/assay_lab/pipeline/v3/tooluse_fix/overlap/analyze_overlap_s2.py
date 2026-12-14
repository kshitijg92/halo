"""AMENDMENT_V3T_A2 §A2.4 "Seed 2": A2.3 rows 1-3 and the A2.4 reading on V3T_s20261203 (descriptive, A1.3). CPU only.

Imports overlap/analyze_overlap.py and eval/analyze_tooluse_v3t.py UNCHANGED (sha256 asserted before import) and reuses their
score / positions / draw / stat / interaction functions; only module constants are set, the way eval/relabel_v3t.py does it
(A.V3T, A.MODELS, A.COMPARISONS; O.RAW, O.REF, O.HERE). O.positive_control and O.main are NOT called: the seed-2 reference
holds {"missing": ...} for the V3 comparisons (A1.3 evaluated seed 2 against base only) and O.main writes seed 1's files.

Seed-2 raw has no V3 arm. V3_s20261202's per-item vectors are scored from seed 1's raw (eval/fetched/tooluse, seed-1 validity.json)
through the same scoring code, and used only if the base `correct` vectors scored from seed-2 raw and from seed-1 raw are equal item
for item on both sets (same pinned item files, so same ids in the same order) AND V3 - base on all items equals seed 1's reference
eval/analysis/analysis_v3t_{set}.json exactly. Else the V3 rows are "not computed".
Positive control (stop on failure): V3T - base on all items, mirrored stat == live A.analyze_set(seed-2 raw) == seed-2 reference
eval_s2/analysis/analysis_v3t_s2_{set}.json, on diff/lo/hi of overall_ast and irrelevance.
Outputs: overlap/seed2/OVERLAP_A2_S2.json, overlap/seed2/OVERLAP_A2_S2.md. No model text is read or printed (only `correct`).
Usage: <agentenv python> -I -B analyze_overlap_s2.py"""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
TF = HERE.parent
EVAL = TF / "eval"
PINS = {HERE / "analyze_overlap.py": "2898a12d4f67f61e8e6dded4c338ddd1b3065212c8f8cd7db9fad3c17b41be0b",
        EVAL / "analyze_tooluse_v3t.py": "cade01b108991f1d0a48488244f25d4ee6e82f3e866174b482b351090020f8be",
        HERE / "OVERLAP_SETS.json": "37a7997e85540c1d2e0f2658bf6000812b75e75f96d98bd067e2c1c1557d5726"}
for _p, _h in PINS.items():
    assert hashlib.sha256(_p.read_bytes()).hexdigest() == _h, f"{_p.name} sha256 changed"

_spec = importlib.util.spec_from_file_location("analyze_overlap", str(HERE / "analyze_overlap.py"))
O = importlib.util.module_from_spec(_spec)
sys.modules["analyze_overlap"] = O
_spec.loader.exec_module(O)        # inserts EVAL on sys.path and imports analyze_tooluse_v3t as O.A
A = O.A
import numpy as np  # noqa: E402

S1_LABEL, S2_LABEL = "V3T_s20261202", "V3T_s20261203"
S1_RAW, S2_RAW = EVAL / "fetched/tooluse", TF / "eval_s2/fetched/tooluse"
S1_REF = {s: EVAL / f"analysis/analysis_v3t_{s}.json" for s in ("main", "holdout")}
S2_REF = {s: TF / f"eval_s2/analysis/analysis_v3t_s2_{s}.json" for s in ("main", "holdout")}
OUT = HERE / "seed2"
S1_OVERLAP = HERE / "OVERLAP_A2.json"
V3 = A.V3

# relabel exactly as eval/relabel_v3t.py relabel_analyze does
assert A.V3T == S1_LABEL
A.V3T = S2_LABEL
A.MODELS = ["base", A.V3, S2_LABEL]
A.COMPARISONS = [(n, S2_LABEL if a == S1_LABEL else a, S2_LABEL if b == S1_LABEL else b, k) for n, a, b, k in A.COMPARISONS]
FULL_COMPARISONS = list(A.COMPARISONS)
O.REF = S2_REF
O.HERE = OUT                        # nothing may land in overlap/ (seed 1's files)


def set_models(models):
    A.MODELS = list(models)
    A.COMPARISONS = [c for c in FULL_COMPARISONS if c[1] in models and c[2] in models]


def score_from(raw, s, models):
    O.RAW = raw
    set_models(models)
    return O.score(s)


def all_pos(items):
    return O.positions(items, [it["id"] for it in items])


def full_stat(items, vec):
    p = all_pos(items)
    return O.stat(vec, p, O.draw(np.random.default_rng(A.BOOT_SEED), p))


def main():
    assert "final" not in str(S1_RAW) + str(S2_RAW) and "/sealed/" not in str(S1_RAW) + str(S2_RAW)
    S = json.loads((HERE / "OVERLAP_SETS.json").read_bytes())
    s1o = json.loads(S1_OVERLAP.read_text())
    v1, v2 = (json.loads((r / "validity.json").read_text()) for r in (S1_RAW, S2_RAW))
    out = {"amendment": "AMENDMENT_V3T_A2.md A2.3/A2.4, seed 2 (descriptive per A1.3)", "v3t_label": S2_LABEL,
           "pinned_sha256": {p.name: h for p, h in PINS.items()},
           "wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "raw_seed2": str(S2_RAW), "raw_seed1_for_V3": str(S1_RAW), "B": A.B, "boot_seed": A.BOOT_SEED, "draw_order": A.ROWS,
           "validity_cross_check": {s: {"prompts_sha256_equal": v1["sets"][s]["prompts_sha256"] == v2["sets"][s]["prompts_sha256"],
                                        "items_sha256_equal": v1["sets"][s]["items_sha256"] == v2["sets"][s]["items_sha256"]}
                                    for s in ("main", "holdout")},
           "versions_equal": v1.get("versions") == v2.get("versions"), "decoding_equal": v1.get("decoding") == v2.get("decoding"),
           "positive_control": {}, "v3_rows": {}, "sets": {}, "interaction": {}}
    data, v3_ok, why = {}, True, []
    for s in ("main", "holdout"):
        items, vec2 = score_from(S2_RAW, s, ["base", S2_LABEL])
        items1, vec1 = score_from(S1_RAW, s, ["base", V3])
        assert [it["id"] for it in items] == [it["id"] for it in items1]
        mism = int((vec2["base"] != vec1["base"]).sum())
        mism_ids = [items[i]["id"] for i in np.nonzero(vec2["base"] != vec1["base"])[0]]
        out["v3_rows"][s] = {"base_vector_mismatches": mism, "mismatch_ids": mism_ids, "n_items": len(items)}
        if mism:
            v3_ok = False
            why.append(f"{s}: {mism} base-vector mismatches between seed-2 and seed-1 raw")
        # positive control, V3T - base (mirrored stat on the two-model vec, live analyze_set, seed-2 reference)
        set_models(["base", S2_LABEL])
        mine = full_stat(items, vec2)
        set_models(["base", V3, S2_LABEL])     # analyze_set with relabeled MODELS, as relabel_v3t.py ran it
        live = A.analyze_set(S2_RAW, s, "v3t_s2")
        ref = json.loads(S2_REF[s].read_text())
        res = {}
        for r in O.REPORT_ROWS:
            for k in ("diff", "lo", "hi"):
                a, b, c = ref["rows"][r]["V3T_minus_base"][k], mine[r]["V3T_minus_base"][k], live["rows"][r]["V3T_minus_base"][k]
                res[f"{r}.V3T_minus_base.{k}"] = {"ref": a, "mirrored": b, "analyze_set": c, "equal": a == b == c}
        ok = all(v["equal"] for v in res.values())
        out["positive_control"][s] = {"pass": ok, "reference": str(S2_REF[s]), "checks": res}
        if not ok:
            OUT.mkdir(exist_ok=True)
            (OUT / "OVERLAP_A2_S2.json").write_text(json.dumps(out, indent=1) + "\n")
            raise SystemExit(f"STOP: positive control failed on {s}")
        # V3 - base on all items vs seed-1 reference (only exact reference for V3; seed-2 reference has none)
        vec = {"base": vec2["base"], V3: vec1[V3], S2_LABEL: vec2[S2_LABEL]}
        set_models(["base", V3])
        m3 = full_stat(items, {"base": vec2["base"], V3: vec1[V3]})
        r1 = json.loads(S1_REF[s].read_text())
        res3 = {}
        for r in O.REPORT_ROWS:
            for k in ("diff", "lo", "hi"):
                a, b = r1["rows"][r]["V3_minus_base"][k], m3[r]["V3_minus_base"][k]
                res3[f"{r}.V3_minus_base.{k}"] = {"ref_seed1": a, "mirrored": b, "equal": a == b}
        ok3 = all(v["equal"] for v in res3.values())
        out["positive_control"][s]["V3_minus_base_vs_seed1_reference"] = {"pass": ok3, "reference": str(S1_REF[s]), "checks": res3}
        if not ok3:
            v3_ok = False
            why.append(f"{s}: V3 - base on all items != seed-1 reference")
        data[s] = (items, vec)
    out["v3_rows"]["computed"] = v3_ok
    out["v3_rows"]["reason_not_computed"] = why or None
    print("positive control (V3T - base vs seed-2 reference): pass on main and holdout; V3 rows computed:", v3_ok, why)
    models = ["base", V3, S2_LABEL] if v3_ok else ["base", S2_LABEL]
    for s, (items, vec) in data.items():
        if not v3_ok:
            vec = {m: vec[m] for m in models}
        set_models(models)
        ids_all = {it["id"] for it in items}
        out["sets"][s] = {}
        for sub in O.SUBSETS:
            ids = S["sets"][s][sub]["ids"]
            assert set(ids) <= ids_all
            pos = O.positions(items, ids)
            rows = O.stat(vec, pos, O.draw(np.random.default_rng(A.BOOT_SEED), pos))
            out["sets"][s][sub] = {"n": len(ids), "category_counts": S["sets"][s][sub]["counts"], "rows": rows}
        out["interaction"][s] = (O.interaction(vec, O.positions(items, S["sets"][s]["O_name"]["ids"]),
                                               O.positions(items, S["sets"][s]["C"]["ids"])) if v3_ok else "not computed")
    # cross-check: V3 - base per subset must equal seed 1's OVERLAP_A2.json (same base and V3 vectors, same draws)
    if v3_ok:
        xc = {f"{s}.{sub}.{r}": out["sets"][s][sub]["rows"][r]["V3_minus_base"] == s1o["sets"][s][sub]["rows"][r]["V3_minus_base"]
              for s in ("main", "holdout") for sub in O.SUBSETS for r in O.REPORT_ROWS}
        out["v3_rows"]["V3_minus_base_subsets_equal_seed1_OVERLAP_A2"] = xc
        assert all(xc.values()), xc
    rd = {}
    for s in ("main", "holdout"):
        for r in O.REPORT_ROWS:
            c = out["sets"][s]["C"]["rows"][r]["V3T_minus_base"]
            rd[f"{s}.{r}"] = bool(c is not None and c["hi"] >= 0)
    out["A2_4"] = {"rule": "on C, both sets: 95% upper bound of V3T - base >= 0 on overall AST and on irrelevance",
                   "checks": rd, "all_yes": all(rd.values()), "note": "seed 2 is descriptive (A1.3); no decision changes"}
    OUT.mkdir(exist_ok=True)
    (OUT / "OVERLAP_A2_S2.json").write_text(json.dumps(out, indent=1) + "\n")
    f = O.f
    nc = "not computed"
    L = ["# V3T amendment A2.3 on seed 2 (V3T_s20261203): overlap sensitivity, descriptive (A1.3)", "",
         f"Paired item bootstrap, B = {A.B:,}, fresh default_rng({A.BOOT_SEED}) per set and subset, percentile 95%. Sets from "
         f"OVERLAP_SETS.json (sha {PINS[HERE / 'OVERLAP_SETS.json'][:12]}…), unchanged. Positive control (V3T − base, all items, vs "
         "eval_s2 reference): pass on main and holdout. "
         + ("V3 = V3_s20261202 scored from seed-1 raw (seed-2 eval has no V3 arm); base vectors seed-2 vs seed-1: "
            + ", ".join(f"{s} {out['v3_rows'][s]['base_vector_mismatches']} mismatches" for s in ("main", "holdout")) + "."
            if v3_ok else "V3 rows not computed: " + "; ".join(why) + "."),
         "Seed-1 columns copied from overlap/OVERLAP_A2.json.", "",
         "| Set | Subset | Row | n | Base | V3 (s1 raw) | V3T s2 | V3T − base (s2) | V3T − base (s1) | V3 − base | V3T − V3 (s2) |",
         "|---|---|---|---:|---:|---:|---:|---|---|---|---|"]
    for s in ("main", "holdout"):
        for sub in O.SUBSETS:
            for r in O.REPORT_ROWS:
                row = out["sets"][s][sub]["rows"][r]
                acc = row["accuracy"]
                a = lambda m: "—" if acc.get(m) is None else f"{acc[m]:.1f}"  # noqa: E731
                s1c = s1o["sets"][s][sub]["rows"][r]["V3T_minus_base"]
                L.append(f"| {s} | {sub} | {r} | {row['n']} | {a('base')} | {a(V3) if v3_ok else nc} | {a(S2_LABEL)} | "
                         f"{f(row['V3T_minus_base'])} | {f(s1c)} | {f(row['V3_minus_base']) if v3_ok else nc} | "
                         f"{f(row['V3T_minus_V3']) if v3_ok else nc} |")
    L += ["", "Category counts (identical to seed 1; same item ids):", ""]
    for s in ("main", "holdout"):
        for sub in O.SUBSETS:
            L.append(f"- {s} {sub}: " + ", ".join(f"{k} {v}" for k, v in out["sets"][s][sub]["category_counts"].items()))
    L += ["", "Interaction (V3T − V3 on O_name) − (V3T − V3 on C); one rng per set, O_name drawn first, then C:", "",
          "| Set | Row | n O_name | n C | seed 2 estimate [95%] | seed 1 estimate [95%] |", "|---|---|---:|---:|---|---|"]
    for s in ("main", "holdout"):
        for r in O.REPORT_ROWS:
            x1 = s1o["interaction"][s][r]
            x = out["interaction"][s][r] if v3_ok else None
            L.append(f"| {s} | {r} | {x1['n_O_name']} | {x1['n_C']} | {f(x) if x else nc} | {f(x1)} |")
    L += ["", "A2.4 (on C, V3T − base upper bound ≥ 0), seed 2: " + ", ".join(f"{k}: {'yes' if v else 'no'}" for k, v in rd.items())
          + ". Descriptive (A1.3); changes no decision.", ""]
    (OUT / "OVERLAP_A2_S2.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
