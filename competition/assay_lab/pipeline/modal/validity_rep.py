"""Validity checks for the Dec-4 daytime batch (growth repair + C seeds), per the two preregs. Prints markdown, writes results_repair/validity.json.
Sources: local job logs (logs/<job>.log stream the container's stdout), training meta (results_repair/runs/*_meta, results/runs/C_s*_meta),
output files. Collator dumps are checked with check_dump.py (local tokenizer, chat.jinja). Usage: <venv python> -I -B validity_rep.py"""
import json, re, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
R = "/workspace/participant/halo-assay-investigator"
GROWTH = f"{R}/overnight_assay/growth_stage0/train/sft.jsonl"
CPEX = f"{R}/assay_lab/cellpainting/sft/executor_variant/sft_singleturn.jsonl"
JOBS = {"rep_s20261202": ["G198_s20261202", "GB198_s20261202"], "rep_s20261203": ["G198_s20261203", "GB198_s20261203"],
        "rep_s20261204": ["G198_s20261204", "GB198_s20261204"], "jc_C_s20261203": ["C_s20261203"], "jc_C_s20261204": ["C_s20261204"]}
EXPECT = {"G198": (492, 198), "GB198": (681, 198), "C": (1080, 136)}
rows, out = [], {}
for job, arms in JOBS.items():
    log = (HERE / "logs" / f"{job}.log").read_text(errors="replace") if (HERE / "logs" / f"{job}.log").exists() else ""
    nex = re.findall(r"Num examples = ([0-9,]+)", log)
    tos = re.findall(r"Total optimization steps = ([0-9,]+)", log)
    filt = re.findall(r"Filtered out ([0-9]+)/[0-9]+ examples", log)
    loaded = re.findall(r"LOADED[^\n]*?adapter (/vol/runs/\S+)", log)
    for i, arm in enumerate(arms):
        kind = arm.split("_")[0]
        meta = (HERE / ("results/runs" if kind == "C" else "results_repair/runs") / f"{arm}_meta")
        ts = json.loads((meta / "train_summary.json").read_text()) if (meta / "train_summary.json").exists() else {}
        dump = {}
        if (meta / "collator_dump.jsonl").exists():
            ref = [CPEX] if kind == "C" else [GROWTH]
            r = subprocess.run([sys.executable, "-I", "-B", str(HERE / "check_dump.py"), str(meta / "collator_dump.jsonl")] + ref + ([GROWTH] if kind == "C" else []),
                               capture_output=True, text=True)
            try:
                dump = json.loads(r.stdout)
            except ValueError:
                dump = {"error": r.stdout[-300:] + r.stderr[-300:]}
        ok_ex, ok_steps = EXPECT[kind]
        n_ex = int(nex[i].replace(",", "")) if i < len(nex) else None
        n_st = int(tos[i].replace(",", "")) if i < len(tos) else None
        lo = [p for p in loaded if p.startswith(f"/vol/runs/{arm}/")]
        rec = {"job": job, "num_examples": n_ex, "total_optimization_steps": n_st, "filtered_out": filt[i] if i < len(filt) else None,
               "global_step": ts.get("global_step"), "max_steps": ts.get("max_steps"), "loss_last": ts.get("loss_last"),
               "dump_examples": dump.get("examples"), "dump_input_ids_match": dump.get("input_ids_match_row"),
               "dump_header_target_imend": dump.get("labels_exactly_header_plus_target_plus_im_end"),
               "loaded": sorted(set(lo)), "n_evals_loaded": len(lo)}
        rec["valid"] = bool(n_ex == ok_ex and n_st == ok_steps and ts.get("global_step") == ok_steps and dump.get("examples") == 32
                            and dump.get("input_ids_match_row") == 32 and dump.get("labels_exactly_header_plus_target_plus_im_end") == 32
                            and lo and all(p.endswith(f"checkpoint-{ok_steps}") for p in lo))
        out[arm] = rec
# train-fit G (existing checkpoint-62) load line
log = (HERE / "logs/rep_s20261202.log").read_text(errors="replace") if (HERE / "logs/rep_s20261202.log").exists() else ""
out["G_s20261202_trainfit_loaded"] = sorted(set(p for p in re.findall(r"LOADED[^\n]*?adapter (/vol/runs/\S+)", log) if p.startswith("/vol/runs/G_s20261202/")))
# row/episode counts
counts = {}
for f in sorted((HERE / "results_repair/growth").glob("*.jsonl")):
    if not f.name.startswith(("gens_", "meta_")):
        counts[f.stem] = len(f.read_text().splitlines())
for sd in (20261203, 20261204):
    for s, n in (("dev", 320), ("para", 906)):
        d = HERE / f"results/cp/C_s{sd}_A_{s}"
        counts[d.name] = len([p for p in d.glob("*.json") if not p.name.startswith("_")]) if d.is_dir() else 0
out["file_counts"] = counts
(HERE / "results_repair").mkdir(exist_ok=True)
(HERE / "results_repair/validity.json").write_text(json.dumps(out, indent=1))
print("| Run | Num examples | Total optimization steps | Filtered out | global_step | Collator dump (input_ids / header+target+im_end) | Evaluations loading checkpoint | Valid |")
print("|---|---:|---:|---:|---:|---|---|---|")
for arm, r in out.items():
    if not isinstance(r, dict) or "job" not in r:
        continue
    print(f"| {arm} | {r['num_examples']} | {r['total_optimization_steps']} | {r['filtered_out']} | {r['global_step']} | "
          f"{r['dump_input_ids_match']}/{r['dump_examples']} / {r['dump_header_target_imend']}/{r['dump_examples']} | "
          f"{r['n_evals_loaded']} × {', '.join(p.split('/')[-1] for p in r['loaded'])} | {'yes' if r['valid'] else '**no**'} |")
print(f"\nTrain-fit G s20261202 evaluation loaded: {', '.join(out['G_s20261202_trainfit_loaded']) or '—'}")
print("\nFile counts: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
