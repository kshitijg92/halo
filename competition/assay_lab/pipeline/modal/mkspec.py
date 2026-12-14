"""Builds job specs (lists of commands) for lab.py::job."""
import json, sys
from pathlib import Path
R = "/workspace/participant/halo-assay-investigator"
MOD = f"{R}/assay_lab/modal"
RD = f"{R}/assay_lab/eval/runner"
GROWTH = f"{R}/overnight_assay/growth_stage0/train/sft.jsonl"
CPROWS = f"{R}/assay_lab/cellpainting/sft/sft_singleturn.jsonl"
BASE = "/vol/qwen3-8b"
M = ["--mem-budget-gib", "40", "--reserved-cap-gib", "70"]


def train(name, seed, maxlen, data, smoke=False, limit=3600):
    return {"cmd": ["PY", f"{MOD}/train_halo.py", f"/vol/runs/{name}", str(seed), str(maxlen), data] + (["smoke"] if smoke else []),
            "cwd": "/workspace", "limit": limit}


def growth(label, budget, layout, adapter=None, out="/vol/out/growth", extra=(), limit=1800, coe=True):
    cmd = ["PY", "-I", "-B", f"{MOD}/unmerged.py", "run_growth_eval.py", "--budget", budget, "--layout", layout, "--precision", "bf16",
           "--model", BASE, "--out", out, "--label", label] + M + list(extra)
    if adapter:
        cmd += ["--adapter", adapter]
    return {"cmd": cmd, "cwd": RD, "limit": limit, "continue_on_error": coe}


def cp(label, budget, set_, outdir, adapter=None, extra=(), limit=3600, coe=True):
    cmd = ["PY", "-I", "-B", f"{MOD}/unmerged.py", "run_cp_eval.py", "--budget", budget, "--set", set_, "--precision", "bf16",
           "--model", BASE, "--out", outdir, "--label", label] + M + list(extra)
    if adapter:
        cmd += ["--adapter", adapter]
    return {"cmd": cmd, "cwd": RD, "limit": limit, "continue_on_error": coe}


def arm_growth_evals(label, adapter):
    return [growth(label, "A", lay, adapter=adapter, limit=1200) for lay in ("challenge", "regular", "paraphrase")]


CPEX = f"{R}/assay_lab/cellpainting/sft/executor_variant/sft_singleturn.jsonl"
def vg(fam, label, which, out, limit, env=None, coe=True):
    d = {"cmd": ["PY", "-B", f"{MOD}/vllm_gen.py", fam, label, which, out], "cwd": "/tmp", "limit": limit, "continue_on_error": coe,
         "stall": 1500}
    if env:
        d["env"] = env
    return d


SPECS = {
    "B16k_growth_ch": [vg("growth", "vsmoke", "smoke", "/vol/out/smoke/vllm_growth", 900, {"SMOKE_MAX_NEW": "512"}, coe=False),
                       vg("cp", "vsmoke", "train_smoke", "/vol/out/smoke/vllm_cp", 900, {"SMOKE_MAX_NEW": "512"}, coe=False),
                       vg("growth", "base_B16k", "challenge", "/vol/out/growth", 4200)],
    "B16k_growth_reg": [vg("growth", "base_B16k", "regular", "/vol/out/growth", 4200)],
    "B16k_cp": [vg("cp", "base_B16k", "B48", "/vol/out/cp/base_B16k_B48", 5000)],
    "baseA_1": [growth("base_A", "A", lay, limit=1200) for lay in ("challenge", "regular", "paraphrase")]
               + [cp("base_A", "A", "dev", "/vol/out/cp/base_A_dev", limit=3000)],
    "baseA_para": [cp("base_A", "A", "dev_para", "/vol/out/cp/base_A_para", limit=4800)],
    "baseA_rep2": [growth("base_A_rep2", "A", "challenge", limit=1200),
                   cp("base_A_rep2", "A", "dev", "/vol/out/cp/base_A_rep2_dev", limit=3000)],
    "C_s20261202": [train("C_s20261202", 20261202, 3072, CPEX, limit=3000),
                    cp("C_s20261202_A", "A", "dev", "/vol/out/cp/C_s20261202_A_dev", adapter="LATEST:/vol/runs/C_s20261202", limit=3000),
                    cp("C_s20261202_A", "A", "dev_para", "/vol/out/cp/C_s20261202_A_para", adapter="LATEST:/vol/runs/C_s20261202", limit=4800)],
    "J_s20261202": [train("J_s20261202", 20261202, 3072, GROWTH + "," + CPEX, limit=3300)]
                   + arm_growth_evals("J_s20261202_A", "LATEST:/vol/runs/J_s20261202")
                   + [cp("J_s20261202_A", "A", "dev", "/vol/out/cp/J_s20261202_A_dev", adapter="LATEST:/vol/runs/J_s20261202", limit=3000),
                      cp("J_s20261202_A", "A", "dev_para", "/vol/out/cp/J_s20261202_A_para", adapter="LATEST:/vol/runs/J_s20261202", limit=4800)],
    **{f"G_s{sd}": [train(f"G_s{sd}", sd, 1024, GROWTH, limit=2400)] + arm_growth_evals(f"G_s{sd}_A", f"LATEST:/vol/runs/G_s{sd}")
       for sd in (20261203, 20261204)},
    **{f"J_s{sd}": [train(f"J_s{sd}", sd, 3072, GROWTH + "," + CPEX, limit=3300)]
       + arm_growth_evals(f"J_s{sd}_A", f"LATEST:/vol/runs/J_s{sd}")
       + [cp(f"J_s{sd}_A", "A", "dev", f"/vol/out/cp/J_s{sd}_A_dev", adapter=f"LATEST:/vol/runs/J_s{sd}", limit=3000),
          cp(f"J_s{sd}_A", "A", "dev_para", f"/vol/out/cp/J_s{sd}_A_para", adapter=f"LATEST:/vol/runs/J_s{sd}", limit=4800)]
       for sd in (20261203, 20261204)},
    "G_s20261202": [train("G_s20261202", 20261202, 1024, GROWTH, limit=2400)]
                   + arm_growth_evals("G_s20261202_A", "LATEST:/vol/runs/G_s20261202"),
    "smoke": [
        dict(train("smoke_G1", 20261202, 1024, GROWTH, smoke=True, limit=900)),
        dict(train("smoke_C1", 20261202, 3072, CPROWS, smoke=True, limit=900), continue_on_error=True),
        growth("smokeG_A", "A", "challenge", adapter="LATEST:/vol/runs/smoke_G1", out="/vol/out/smoke/growth", extra=["--shard", "0/28"], limit=600),
        cp("smoke_base_A", "A", "train_smoke", "/vol/out/smoke/cp_base", limit=900),
        cp("smoke_C_A", "A", "train_smoke", "/vol/out/smoke/cp_C", adapter="LATEST:/vol/runs/smoke_C1", limit=900),
    ],
}

# ---- growth repair batch (PREREG_GROWTH_REPAIR_2026-12-04): one container per seed ----
BAL = f"{R}/assay_lab/eval/growth_repair/sft_balanced.jsonl"
ROUT = "/vol/out/repair/growth"


def train_steps(name, seed, data, steps=198, limit=700):
    return {"cmd": ["PY", f"{MOD}/train_halo.py", f"/vol/runs/{name}", str(seed), "1024", data, f"max_steps={steps}"], "cwd": "/workspace",
            "limit": limit, "continue_on_error": True, "stall": 240}


def rep_evals(name, layouts=("challenge", "regular", "paraphrase")):
    return [dict(growth(f"{name}_A", "A", lay, adapter=f"LATEST:/vol/runs/{name}", out=ROUT, limit=300), stall=240) for lay in layouts]


for sd in (20261202, 20261203, 20261204):
    SPECS[f"rep_s{sd}"] = ([train_steps(f"G198_s{sd}", sd, GROWTH)] + rep_evals(f"G198_s{sd}")
                           + [train_steps(f"GB198_s{sd}", sd, BAL)] + rep_evals(f"GB198_s{sd}"))
SPECS["rep_s20261202"] += [dict(growth("G_s20261202_A", "A", "train", adapter="LATEST:/vol/runs/G_s20261202", out=ROUT, limit=480), stall=240),
                           dict(growth("G198_s20261202_A", "A", "train", adapter="LATEST:/vol/runs/G198_s20261202", out=ROUT, limit=480), stall=240)]
# ---- J vs C 3-seed comparison (PREREG_J_VS_C_3SEED_2026-12-04): C at seeds 20261203, 20261204, same recipe as C_s20261202 ----
for sd in (20261203, 20261204):
    SPECS[f"jc_C_s{sd}"] = [dict(train(f"C_s{sd}", sd, 3072, CPEX, limit=1100), stall=240),
                            dict(cp(f"C_s{sd}_A", "A", "dev", f"/vol/out/cp/C_s{sd}_A_dev", adapter=f"LATEST:/vol/runs/C_s{sd}", limit=400), stall=240),
                            dict(cp(f"C_s{sd}_A", "A", "dev_para", f"/vol/out/cp/C_s{sd}_A_para", adapter=f"LATEST:/vol/runs/C_s{sd}", limit=800), stall=240)]

# ---- JM batch (PREREG_JM_2026-12-04): growth exposure matched to G198 + CP rows at 2 passes, J recipe (2 epochs, max_length 3072) ----
JMG = f"{R}/assay_lab/eval/jm/jm_growth.jsonl"
JOUT = "/vol/out/jm/growth"
for sd in (20261202, 20261203, 20261204):
    SPECS[f"jm_s{sd}"] = ([dict(train(f"JM_s{sd}", sd, 3072, JMG + "," + CPEX, limit=1900), stall=240)]
                          + [dict(growth(f"JM_s{sd}_A", "A", lay, adapter=f"LATEST:/vol/runs/JM_s{sd}", out=JOUT, limit=300), stall=240)
                             for lay in ("challenge", "regular", "paraphrase")]
                          + [dict(cp(f"JM_s{sd}_A", "A", "dev", f"/vol/out/cp/JM_s{sd}_A_dev", adapter=f"LATEST:/vol/runs/JM_s{sd}", limit=400), stall=240),
                             dict(cp(f"JM_s{sd}_A", "A", "dev_para", f"/vol/out/cp/JM_s{sd}_A_para", adapter=f"LATEST:/vol/runs/JM_s{sd}", limit=800), stall=240)])

if __name__ == "__main__":
    name = sys.argv[1]
    Path(f"{MOD}/specs/{name}.json").write_text(json.dumps(SPECS[name], indent=1))
    print(f"{MOD}/specs/{name}.json")
