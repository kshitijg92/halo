"""A2.3's overlap analysis on V3Tc's tool-use results (CPU; numpy from the agentenv venv). Descriptive.
tooluse_fix/overlap/analyze_overlap.py (sha-pinned) is imported UNCHANGED and its functions score / positions / draw / stat are reused
as they are; its main() cannot be run unchanged on V3Tc because (1) RAW, REF and the output directory are module constants naming V3T's
files and tooluse_fix/overlap/ (where this lane must not write), and (2) it requires the V3 arm and computes the V3T - V3 interaction,
while the V3Tc eval runs base and V3Tc only. So this script:
  - sets analyze_tooluse_v3t's V3T label to --label (via the pinned relabel_v3t.relabel_analyze), then MODELS = [base, label] and
    COMPARISONS = [V3T_minus_base] only (the bootstrap index matrices do not depend on the model list, so V3Tc - base is the same
    number analyze_set gives with the full list);
  - sets analyze_overlap.RAW = --raw;
  - positive control (first, as analyze_overlap.py): the mirrored statistic on all items must equal the step-4 analysis file
    (--ref-dir/analysis_<run>_<set>.json) and analyze_set in memory, on V3T_minus_base diff/lo/hi for overall AST and irrelevance;
  - per set, C / O_name / O_desc from tooluse_fix/overlap/OVERLAP_SETS.json (defined on the ORIGINAL 1,993 rows; used as is, its sha
    recorded): V3Tc - base, overall AST and irrelevance, fresh default_rng(20261204) per set and subset (analyze_overlap.stat/draw);
  - no interaction row (it needs V3); no other statistics.
Self-test (plumbing, done at prep time): --label V3T_s20261202 --raw tooluse_fix/eval/fetched/tooluse --ref-dir tooluse_fix/eval/analysis
--run v3t reproduces OVERLAP_A2.json's V3T_minus_base rows exactly.
Usage: python -I -B overlap_v3tc.py --label V3Tc_s20261202 --raw <fetched/tooluse> --ref-dir <analysis dir> --run v3tc --out-dir DIR"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

TF = Path("/workspace/participant/halo-assay-investigator/assay_lab/v3/tooluse_fix")
PINS = {TF / "overlap/analyze_overlap.py": "2898a12d4f67f61e8e6dded4c338ddd1b3065212c8f8cd7db9fad3c17b41be0b",
        TF / "overlap/OVERLAP_SETS.json": "37a7997e85540c1d2e0f2658bf6000812b75e75f96d98bd067e2c1c1557d5726",
        TF / "eval/relabel_v3t.py": "e90b49db89aeae4de86f84239171099fa2de7bc15f85aa46c3ce9c8aeb5b6979",
        TF / "eval/analyze_tooluse_v3t.py": "cade01b108991f1d0a48488244f25d4ee6e82f3e866174b482b351090020f8be"}
REPORT_ROWS = ["overall_ast", "irrelevance"]
SUBSETS = ["C", "O_name", "O_desc"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--ref-dir", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    assert "final" not in " ".join(sys.argv) and "/sealed/" not in " ".join(sys.argv)
    bad = [str(p) for p, h in PINS.items() if sha(p) != h]
    assert not bad, f"pinned files changed: {bad}"
    od = Path(a.out_dir).resolve()
    assert TF not in od.parents and od != TF, "refusing to write under tooluse_fix/"
    sys.path.insert(0, str(TF / "eval"))
    AO = load(TF / "overlap/analyze_overlap.py", "analyze_overlap")      # imports analyze_tooluse_v3t as AO.A
    RL = load(TF / "eval/relabel_v3t.py", "relabel_v3t")
    A = AO.A
    assert A is sys.modules["analyze_tooluse_v3t"]
    if a.label != A.V3T:
        RL.relabel_analyze(A, a.label)
    full_cmp = [c for c in A.COMPARISONS if c[0] == "V3T_minus_base"]
    assert len(full_cmp) == 1 and full_cmp[0][1] == a.label
    A.MODELS = ["base", a.label]
    A.COMPARISONS = full_cmp
    AO.RAW = Path(a.raw)
    np = AO.np
    sets_bytes = AO.SETS_FILE.read_bytes()
    S = json.loads(sets_bytes)
    out = {"what": "A2.3 overlap analysis (rows 1-2; V3Tc - base only) on V3Tc tool-use results; descriptive",
           "label": a.label, "raw": str(AO.RAW), "overlap_sets_sha256": hashlib.sha256(sets_bytes).hexdigest(),
           "pinned_sha256": {str(p): h for p, h in PINS.items()}, "wrapper_sha256": sha(__file__), "B": A.B, "boot_seed": A.BOOT_SEED,
           "draw_order": A.ROWS, "positive_control": {}, "sets": {}}
    data = {}
    for s in ("main", "holdout"):
        items, vec = AO.score(s)
        data[s] = (items, vec)
        ref = json.loads((Path(a.ref_dir) / f"analysis_{a.run}_{s}.json").read_text())
        allpos = AO.positions(items, [it["id"] for it in items])
        mine = AO.stat(vec, allpos, AO.draw(np.random.default_rng(A.BOOT_SEED), allpos))
        live = A.analyze_set(AO.RAW, s, a.run)
        res = {}
        for r in REPORT_ROWS:
            for k in ("diff", "lo", "hi"):
                x = (ref["rows"][r]["V3T_minus_base"][k], mine[r]["V3T_minus_base"][k], live["rows"][r]["V3T_minus_base"][k])
                res[f"{r}.V3T_minus_base.{k}"] = {"ref": x[0], "mirrored": x[1], "analyze_set": x[2], "equal": x[0] == x[1] == x[2]}
        ok = all(v["equal"] for v in res.values())
        out["positive_control"][s] = {"pass": ok, "checks": res}
        if not ok:
            od.mkdir(parents=True, exist_ok=True)
            (od / f"OVERLAP_{a.run}.json").write_text(json.dumps(out, indent=1) + "\n")
            raise SystemExit(f"STOP: positive control failed on {s}")
    for s, (items, vec) in data.items():
        ids_all = {it["id"] for it in items}
        out["sets"][s] = {}
        for sub in SUBSETS:
            ids = S["sets"][s][sub]["ids"]
            assert set(ids) <= ids_all
            pos = AO.positions(items, ids)
            rows = AO.stat(vec, pos, AO.draw(np.random.default_rng(A.BOOT_SEED), pos))
            out["sets"][s][sub] = {"n": len(ids), "category_counts": S["sets"][s][sub]["counts"],
                                   "rows": {r: rows[r] for r in REPORT_ROWS}}
    out["C_upper_bound_ge_0"] = {f"{s}.{r}": bool(out["sets"][s]["C"]["rows"][r]["V3T_minus_base"] is not None
                                                  and out["sets"][s]["C"]["rows"][r]["V3T_minus_base"]["hi"] >= 0)
                                 for s in ("main", "holdout") for r in REPORT_ROWS}
    od.mkdir(parents=True, exist_ok=True)
    (od / f"OVERLAP_{a.run}.json").write_text(json.dumps(out, indent=1) + "\n")
    L = [f"# A2.3 overlap analysis on {a.label} (descriptive): {a.label} - base", "",
         f"Sets from OVERLAP_SETS.json (sha {out['overlap_sets_sha256'][:12]}…), defined on the original rehearsal rows. Positive control: pass.", "",
         "| Set | Subset (n) | Row (n) | base | model | model − base [95%] |", "|---|---|---|---:|---:|---|"]
    for s in ("main", "holdout"):
        for sub in SUBSETS:
            for r in REPORT_ROWS:
                row = out["sets"][s][sub]["rows"][r]
                acc = row.get("accuracy") or {}
                L.append(f"| {s} | {sub} ({out['sets'][s][sub]['n']}) | {r} ({row['n']}) | "
                         + " | ".join("—" if acc.get(m) is None else f"{acc[m]:.1f}" for m in A.MODELS) + f" | {AO.f(row.get('V3T_minus_base'))} |")
    (od / f"OVERLAP_{a.run}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
