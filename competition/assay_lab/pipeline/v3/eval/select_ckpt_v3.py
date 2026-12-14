"""V3 checkpoint selection by train fit (W8; DESIGN_V3 section 5; PROVISIONAL until PREREG_V3 fixes the rule and thresholds).
Reads the train-fit probe summaries run_v3_eval.py wrote for each saved checkpoint (<probe_root>/ckpt-<step>/*.summary.json, one per family)
and picks the EARLIEST checkpoint whose probe strict rate is >= 0.95 for growth and CP and >= 0.90 for v2 and kill (families absent from
the probe FAIL the step: every family in --families must have a summary with n > 0 at every required checkpoint, else
exit nonzero naming what is missing); if none qualifies, the last (3.0-pass) checkpoint. Uses training data only. Writes <out> = {"step", "checkpoint",
"passes", "rule", "table", "reason", "families_under_0.85_at_last"}; run_v3_eval.py and g4_regress_v3.py accept --adapter SELECTED:<out>.
--materialize DIR copies the chosen checkpoint's adapter files (not optimizer/scheduler/RNG state) to DIR/checkpoint-<step>, so the frozen
dev-eval commands (modal/unmerged.py, which only understands LATEST:<dir>) run on the selected checkpoint via LATEST:DIR, unchanged.
Usage: python -I -B select_ckpt_v3.py --probe-root /vol/out/v3/probe/V3_s<seed> --run-dir /vol/runs/V3_s<seed> --out <json> [--materialize DIR]"""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3")
import guard  # noqa: E402  (V3 path guard: first action)
guard.install()
import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

THRESH = {"growth": 0.95, "cp": 0.95, "v2": 0.90, "kill": 0.90}
FLOOR = 0.85


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-root", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--materialize")
    ap.add_argument("--families", default="growth,cp,v2,kill")
    a = ap.parse_args()
    summ = json.loads((Path(a.run_dir + "_meta") / "train_summary.json").read_text())
    sched = summ["v3_schedule"]
    table = {}
    for step in sched["required_checkpoints"]:
        d = Path(a.probe_root) / f"ckpt-{step}"
        fams = {}
        for f in sorted(d.glob("*.summary.json")):
            s = json.loads(f.read_text())
            fams[s["family"]] = {"strict": s["strict"], "n": s["n"], "strict_rate": s["strict_rate"]}
        table[step] = fams
    want = a.families.split(",")
    missing = [f"ckpt-{st}:{f}" for st in sched["required_checkpoints"] for f in want
               if f not in table[st] or not table[st][f]["n"] or table[st][f]["strict_rate"] is None]
    if missing:
        raise SystemExit(f"SELECT_FAILED: probe summaries missing or empty: {missing}")
    chosen, reason = None, None
    for step in sched["required_checkpoints"]:
        fams = table[step]
        if fams and all(v["strict_rate"] is not None and v["strict_rate"] >= THRESH[k] for k, v in fams.items()):
            chosen, reason = step, "earliest checkpoint meeting every family threshold"
            break
    if chosen is None:
        chosen, reason = sched["required_checkpoints"][-1], "no checkpoint met every threshold: last (3.0-pass) checkpoint"
    last = table[sched["required_checkpoints"][-1]]
    res = {"step": chosen, "checkpoint": f"{a.run_dir}/checkpoint-{chosen}", "passes": round(chosen / sched["updates_per_pass"], 4),
           "rule": {"thresholds": THRESH, "else": "last", "provisional": "until PREREG_V3"}, "reason": reason,
           "table": {str(k): v for k, v in table.items()},
           "families_under_0.85_at_last": sorted(k for k, v in last.items() if v["strict_rate"] is not None and v["strict_rate"] < FLOOR),
           "adapter_expect": summ.get("checkpoints", {}).get(str(chosen)) or summ.get("checkpoints", {}).get(chosen)}
    assert (Path(res["checkpoint"]) / "adapter_model.safetensors").is_file(), res["checkpoint"]
    if a.materialize:
        dst = Path(a.materialize) / f"checkpoint-{chosen}"
        assert not Path(a.materialize).exists() or not any(Path(a.materialize).iterdir()), f"{a.materialize} not empty"
        dst.mkdir(parents=True)
        for f in Path(res["checkpoint"]).iterdir():
            if f.is_file() and not f.name.startswith(("optimizer", "scheduler", "rng_state")):
                shutil.copyfile(f, dst / f.name)
        res["materialized"] = str(dst)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("V3_SELECTED", json.dumps({k: res[k] for k in ("step", "passes", "reason", "families_under_0.85_at_last")}), flush=True)


if __name__ == "__main__":
    main()
