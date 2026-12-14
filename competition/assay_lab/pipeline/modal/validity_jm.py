"""Validity checks for the JM batch (PREREG_JM_2026-12-04). Expected per seed: Halo Num examples = 2,664 (1,584 growth + 1,080 CP),
Total optimization steps = 334, global_step 334, collator dump 32/32 (input_ids match a chat.jinja rendering of a growth or CP training row;
labels = assistant header + target + <|im_end|>), all 5 evaluations LOADED /vol/runs/JM_s<seed>/checkpoint-334, 56 rows per growth file,
320 / 906 episodes for CP dev / dev paraphrase. Usage: <venv python> -I -B validity_jm.py"""
import json, re, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
R = "/workspace/participant/halo-assay-investigator"
REFS = [f"{R}/overnight_assay/growth_stage0/train/sft.jsonl", f"{R}/assay_lab/cellpainting/sft/executor_variant/sft_singleturn.jsonl"]
out = {}
print("| Run | Num examples | Total optimization steps | Filtered out | global_step | Collator dump (input_ids / header+target+im_end) | Evaluations loading checkpoint-334 | Files (growth rows; CP dev / para episodes) | Valid |")
print("|---|---:|---:|---:|---:|---|---|---|---|")
for sd in (20261202, 20261203, 20261204):
    arm = f"JM_s{sd}"
    lp = HERE / "logs" / f"jm_s{sd}.log"
    log = lp.read_text(errors="replace") if lp.exists() else ""
    nex = re.findall(r"Num examples = ([0-9,]+)", log); tos = re.findall(r"Total optimization steps = ([0-9,]+)", log)
    filt = re.findall(r"Filtered out ([0-9]+)/[0-9]+ examples", log)
    loaded = [p for p in re.findall(r"LOADED[^\n]*?adapter (/vol/runs/\S+)", log) if p.startswith(f"/vol/runs/{arm}/")]
    meta = HERE / "results_jm/runs" / f"{arm}_meta"
    ts = json.loads((meta / "train_summary.json").read_text()) if (meta / "train_summary.json").exists() else {}
    dump = {}
    if (meta / "collator_dump.jsonl").exists():
        r = subprocess.run([sys.executable, "-I", "-B", str(HERE / "check_dump.py"), str(meta / "collator_dump.jsonl")] + REFS, capture_output=True, text=True)
        try:
            dump = json.loads(r.stdout)
        except ValueError:
            dump = {"error": (r.stdout + r.stderr)[-400:]}
    files = {lay: len((HERE / f"results_jm/growth/{arm}_A_{lay}.jsonl").read_text().splitlines()) if (HERE / f"results_jm/growth/{arm}_A_{lay}.jsonl").exists() else 0
             for lay in ("challenge", "regular", "paraphrase")}
    for s, d in (("dev", f"results/cp/{arm}_A_dev"), ("para", f"results/cp/{arm}_A_para")):
        files["cp_" + s] = len([p for p in (HERE / d).glob("*.json") if not p.name.startswith("_")]) if (HERE / d).is_dir() else 0
    n_ex = int(nex[0].replace(",", "")) if nex else None; n_st = int(tos[0].replace(",", "")) if tos else None
    valid = bool(n_ex == 2664 and n_st == 334 and ts.get("global_step") == 334 and dump.get("examples") == 32 and dump.get("input_ids_match_row") == 32
                 and dump.get("labels_exactly_header_plus_target_plus_im_end") == 32 and len(loaded) == 5 and all(p.endswith("checkpoint-334") for p in loaded)
                 and all(files[l] == 56 for l in ("challenge", "regular", "paraphrase")) and files["cp_dev"] == 320 and files["cp_para"] == 906)
    out[arm] = {"num_examples": n_ex, "steps": n_st, "filtered": filt[:1], "global_step": ts.get("global_step"), "loss_last": ts.get("loss_last"),
                "dump": dump, "loaded": loaded, "files": files, "valid": valid}
    print(f"| {arm} | {n_ex} | {n_st} | {filt[0] if filt else '—'} | {ts.get('global_step')} | {dump.get('input_ids_match_row')}/{dump.get('examples')} / "
          f"{dump.get('labels_exactly_header_plus_target_plus_im_end')}/{dump.get('examples')} | {len(loaded)} × {', '.join(sorted(set(p.split('/')[-1] for p in loaded)))} | "
          f"{files['challenge']}/{files['regular']}/{files['paraphrase']}; {files['cp_dev']} / {files['cp_para']} | {'yes' if valid else '**no**'} |")
(HERE / "results_jm").mkdir(exist_ok=True)
(HERE / "results_jm/validity.json").write_text(json.dumps(out, indent=1))
