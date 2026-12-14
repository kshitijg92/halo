"""Stage 1 analysis: scores every downloaded run with the runner's score_eval.py (local CPU), computes determinism, FP8-vs-bf16
agreement, the J-vs-routed gate (prereg integers), readings, and writes results/analysis.json.
Usage: <venv python with numpy> -I -B analyze.py"""
import json, subprocess, sys, glob
from collections import defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent
RES = HERE / "results"
RD = "/workspace/participant/halo-assay-investigator/assay_lab/eval/runner"
PY = sys.executable
CP = Path("/workspace/participant/halo-assay-investigator/assay_lab/cellpainting")
FP8_G = Path("/workspace/participant/halo-assay-investigator/assay_lab/eval/growth_base/out")
FP8_CP = CP / "runs/base_dev"


def se(args):
    r = subprocess.run([PY, "-I", "-B", f"{RD}/score_eval.py"] + args, capture_output=True, text=True)
    if r.returncode:
        return {"error": r.stderr[-800:]}
    return json.loads(r.stdout)


A = {"growth": {}, "cp": {}, "determinism": {}, "fp8_vs_bf16": {}}
G = RES / "growth"
for f in sorted(G.glob("*.jsonl")):
    if f.name.startswith("gens_"):
        continue
    tag = f.stem
    layout = next(l for l in ("challenge", "regular", "paraphrase") if tag.endswith(l))
    base = G / f"base_A_{layout}.jsonl"
    args = ["growth", "--rows", str(f)] + (["--base", str(base)] if base.exists() and tag != f"base_A_{layout}" else [])
    A["growth"][tag] = se(args)
C = RES / "cp"
for d in sorted(p for p in C.glob("*") if p.is_dir()):
    name = d.name
    s = "dev_para" if name.endswith("_para") else "B48" if "B48" in name else "dev"
    base = C / ("base_A_para" if s == "dev_para" else "base_A_dev")
    args = ["cp", "--set", s, "--runs", str(d)] + (["--base", str(base)] if base.exists() and base != d else [])
    A["cp"][name] = se(args)


def g_rows(p):
    return {json.loads(l)["case_id"]: json.loads(l) for l in open(p)}


def cp_recs(d, pat="dev_p*.json"):
    return {json.loads(f.read_text())["case_id"]: json.loads(f.read_text()) for f in Path(d).glob(pat)}


def cp_pairs(recs):
    P = defaultdict(list)
    for c, r in recs.items():
        P[c.rsplit("_", 1)[0]].append(bool(r["score"]["strict"]))
    return {p: int(len(v) == 2 and all(v)) for p, v in P.items()}


def g_compare(a, b):
    both = sorted(set(a) & set(b))
    ident = sum([t["raw"] for t in a[c]["turns"]] == [t["raw"] for t in b[c]["turns"]] for c in both)
    agree = sum(bool(a[c]["strict"]) == bool(b[c]["strict"]) for c in both)
    return {"cases": len(both), "identical_trajectories": ident, "strict_agree": agree,
            "strict_a": sum(bool(a[c]["strict"]) for c in both), "strict_b": sum(bool(b[c]["strict"]) for c in both),
            "verdict_agree": sum(bool(a[c]["verdict_accuracy"]) == bool(b[c]["verdict_accuracy"]) for c in both)}


def cp_compare(a, b):
    both = sorted(set(a) & set(b))
    ident = sum([t["visible"] for t in a[c]["turns"]] == [t["visible"] for t in b[c]["turns"]] for c in both)
    pa, pb = cp_pairs({c: a[c] for c in both}), cp_pairs({c: b[c] for c in both})
    pp = sorted(set(pa) & set(pb))
    return {"members": len(both), "identical_member_trajectories": ident,
            "member_strict_agree": sum(bool(a[c]["score"]["strict"]) == bool(b[c]["score"]["strict"]) for c in both),
            "pairs": len(pp), "pair_strict_agree": sum(pa[p] == pb[p] for p in pp), "pair_strict_a": sum(pa[p] for p in pp),
            "pair_strict_b": sum(pb[p] for p in pp)}


if (G / "base_A_rep2_challenge.jsonl").exists():
    A["determinism"]["growth_challenge"] = g_compare(g_rows(G / "base_A_challenge.jsonl"), g_rows(G / "base_A_rep2_challenge.jsonl"))
if (C / "base_A_rep2_dev").exists() and (C / "base_A_dev").exists():
    A["determinism"]["cp_dev"] = cp_compare(cp_recs(C / "base_A_dev"), cp_recs(C / "base_A_rep2_dev"))
for lay in ("challenge", "regular"):
    if (G / f"base_A_{lay}.jsonl").exists():
        A["fp8_vs_bf16"][f"growth_{lay}"] = g_compare(g_rows(FP8_G / f"A_{lay}.jsonl"), g_rows(G / f"base_A_{lay}.jsonl"))
if (C / "base_A_dev").exists():
    A["fp8_vs_bf16"]["cp_dev"] = cp_compare(cp_recs(FP8_CP / "A"), cp_recs(C / "base_A_dev"))
# base A on the 48 B pairs (paired with B16k)
sub = json.loads((CP / "runs/base_dev/subset_B.json").read_text())["order"]
if (C / "base_A_dev").exists():
    pa = cp_pairs(cp_recs(C / "base_A_dev"))
    A["base_A_on_B48"] = {"strict_pairs": sum(pa.get(p, 0) for p in sub), "of": len(sub)}
    b16 = cp_recs(C / "base_B16k_B48") if (C / "base_B16k_B48").exists() else {}
    if b16:
        pb = cp_pairs(b16)
        A["base_A_on_B48"]["b16k_strict_pairs"] = sum(pb.get(p, 0) for p in sub)
        A["base_A_on_B48"]["paired"] = {"win": sum(pb.get(p, 0) > pa.get(p, 0) for p in sub), "loss": sum(pb.get(p, 0) < pa.get(p, 0) for p in sub)}
(RES / "analysis.json").write_text(json.dumps(A, indent=1))
print(json.dumps({"determinism": A["determinism"], "fp8_vs_bf16": A["fp8_vs_bf16"], "base_A_on_B48": A.get("base_A_on_B48")}, indent=1))
