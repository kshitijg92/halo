"""G4 regression guard for V3 (W8): the REGRESS suite (assay_lab/regress/ITEMS_MANIFEST.json items: MMLU, ARC-Challenge, GSM8K, IFEval;
400 each) on the selected V3 checkpoint, generated and scored by the frozen REGRESS code, imported read-only.

gen   (GPU, inside the Halo image via lab.py::job): assay_lab/modal/gen_regress.main("main", regress/items, OUT, deadline, [LABEL]) with its
      module dicts extended by one entry: ADAPTER[LABEL] = the checkpoint (--adapter DIR | LATEST:DIR | SELECTED:json) and
      EXPECT[LABEL] = (n_tensors, lora_B_norm_sum) of that checkpoint from train_halo_v3.py's train_summary.json 'checkpoints' (the analogue
      of JM's EXPECT from its train_summary.json). Everything else is gen_regress's: base loaded once, adapter attached UNMERGED, chat.jinja
      budget A, fixed batches, validity checks (file/model norms, probe logits differ from base; after unload, bit-identical to base).
      Base and JM outputs are NOT regenerated: they exist from the REGRESS main run (assay_lab/regress/raw/main/{base,JM_s*}).
score (local, numpy venv): per-item scores with regress/parse_regress.py and analyze_regress.py's load/stat/reading (imported; its main()
      writes into regress/, so it is not called). Paired item bootstrap B = 10,000, numpy default_rng(20261204), as analyze_regress.
      V3 − base and JM mean − base per benchmark. RULE (coordinator 2026-12-04 ~15:00, the REGRESS pre-stated reading): on each
      benchmark's primary metric, a distinguishable drop of V3 vs base (95% paired item bootstrap upper bound < 0) blocks the ship; a
      missing benchmark fails closed. The DESIGN_V3 JM-relative band rule is kept as a SECONDARY report only (jm_relative_secondary). Base/JM raw files are COPIED (never linked) from regress/raw/main into <g4-dir>/raw/<run>/.
      IFEval needs lm_eval (assay_lab/modal/lab_regress.py::score_ifeval, a Modal CPU image) to write <model>/ifeval_scores.json; without
      it the IFEval row is reported as missing.
Usage: python -I -B g4_regress_v3.py gen --label V3_s20261202 --adapter SELECTED:/vol/out/v3/selected_s20261202.json --out /vol/out/v3/regress
                                      [--run-dir /vol/runs/V3_s20261202] [--deadline-s 2400]
       <numpy python> -I -B g4_regress_v3.py score --label V3_s20261202 --raw <dir holding <label>/<bench>.jsonl> [--g4-dir v3/eval/g4]"""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3")
import guard  # noqa: E402  (V3 path guard: first action)
guard.install()
import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path("/workspace/participant/halo-assay-investigator")
REG = ROOT / "assay_lab/regress"
MODAL = ROOT / "assay_lab/modal"
V3 = ROOT / "assay_lab/v3"
SHA = {"assay_lab/modal/gen_regress.py": "30e3f485bf553a6ecb23a107031f22214285183c1478b761c3fac9986642fcb3"}


def resolve(arg):
    if arg.startswith("SELECTED:"):
        return json.loads(Path(arg[9:]).read_text())["checkpoint"]
    if arg.startswith("LATEST:"):
        root = Path(arg[7:])
        cks = sorted((p for p in root.glob("checkpoint-*") if (p / "adapter_model.safetensors").is_file()), key=lambda p: int(p.name.split("-")[-1]))
        return str(cks[-1])
    return arg


def gen(a):
    import hashlib
    for rel, h in SHA.items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == h, rel
    sys.path.insert(0, str(MODAL))
    import gen_regress as GR
    ck = resolve(a.adapter)
    run_dir = Path(a.run_dir or str(Path(ck).parent))
    summ = json.loads((Path(str(run_dir) + "_meta") / "train_summary.json").read_text())
    step = Path(ck).name.split("-")[-1]
    exp = summ["checkpoints"][step]
    GR.ADAPTER[a.label] = ck
    GR.EXPECT[a.label] = (exp["n_tensors"], exp["lora_B_norm_sum"])
    print("G4_GEN", a.label, ck, GR.EXPECT[a.label], flush=True)
    val = GR.main("main", str(REG / "items"), a.out, a.deadline_s, [a.label])
    print("G4_GEN_DONE", json.dumps({k: val.get(k) for k in ("runs", "skipped", "model_seconds", "total_s")}, default=str), flush=True)


def score(a):
    import numpy as np
    g4 = Path(a.g4_dir)
    run = a.run
    dst = g4 / "raw" / run
    for m in ["base", "JM_s20261202", "JM_s20261203", "JM_s20261204"]:
        src = REG / "raw/main" / m
        if src.is_dir():
            (dst / m).mkdir(parents=True, exist_ok=True)
            for f in src.iterdir():
                if f.is_file():
                    shutil.copyfile(f, dst / m / f.name)
    (dst / a.label).mkdir(parents=True, exist_ok=True)
    for f in Path(a.raw, a.label).iterdir():
        if f.is_file():
            shutil.copyfile(f, dst / a.label / f.name)
    sys.path.insert(0, str(REG))
    import analyze_regress as AR
    AR.HERE = g4                     # load() reads HERE/raw/<run>/<model>/<bench>.jsonl
    rng = np.random.default_rng(AR.BOOT_SEED)
    out = {"run": run, "label": a.label, "B": AR.B, "boot_seed": AR.BOOT_SEED, "benchmarks": {}}
    for bench in AR.BENCHES:
        items = {json.loads(x)["id"]: json.loads(x) for x in (REG / "items" / f"{bench}.jsonl").read_text().splitlines() if x.strip()}
        n = len(items)
        idx = rng.integers(0, n, size=(AR.B, n))
        allidx = np.arange(n)[None, :]
        base, v3 = AR.load(run, "base", bench, items), AR.load(run, a.label, bench, items)
        jm = {s: AR.load(run, s, bench, items) for s in AR.SEEDS}
        jm = {s: v for s, v in jm.items() if v is not None}
        if base is None or v3 is None:
            out["benchmarks"][bench] = {"error": "missing " + ("base" if base is None else a.label) + (" (IFEval needs ifeval_scores.json)" if bench == "ifeval" else "")}
            continue
        key = "primary"
        pt = {"base": float(AR.stat(base[0], allidx, key)[0]), "V3": float(AR.stat(v3[0], allidx, key)[0])}
        d = AR.stat(v3[0], idx, key) - AR.stat(base[0], idx, key)
        lo, hi = np.percentile(d, [2.5, 97.5])
        res = {"n": n, "point": pt, "V3_minus_base": {"diff": pt["V3"] - pt["base"], "lo": float(lo), "hi": float(hi), "reading": AR.reading(lo, hi)}}
        if jm:
            jd = {s: float(AR.stat(v[0], allidx, key)[0]) - pt["base"] for s, v in jm.items()}
            band = max(jd.values()) - min(jd.values()) if len(jd) > 1 else 0.0
            jm_mean = sum(jd.values()) / len(jd)
            res["JM_minus_base"] = jd
            res["noise_band_jm_seed_range"] = band
            res["jm_relative_secondary"] = {"pass": (pt["V3"] - pt["base"]) >= jm_mean - band, "jm_mean_minus_base": jm_mean}
        res["G4_block"] = AR.reading(lo, hi) == "distinguishable drop"
        out["benchmarks"][bench] = res
    bm = out["benchmarks"]
    out["G4_pass"] = all("error" not in v and not v.get("G4_block", True) for v in bm.values()) and len(bm) == len(AR.BENCHES)
    out["G4_rule"] = "block iff any benchmark's primary V3-base 95% upper bound < 0 (REGRESS pre-stated reading) or any benchmark missing"
    (g4 / f"g4_{a.label}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gen", "score"])
    ap.add_argument("--label", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--out")
    ap.add_argument("--run-dir")
    ap.add_argument("--deadline-s", type=int, default=2400)
    ap.add_argument("--raw")
    ap.add_argument("--run", default="main_v3")
    ap.add_argument("--g4-dir", default=str(V3 / "eval/g4"))
    a = ap.parse_args()
    assert "final" not in " ".join(sys.argv)
    gen(a) if a.mode == "gen" else score(a)


if __name__ == "__main__":
    main()
