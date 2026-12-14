"""Job specs for the JM-R batch (PREREG_JMR.md), one H100 container per seed, run by lab.py::job (unchanged).
Identical to the JM specs (mkspec.py, SPECS["jm_s<seed>"]) except: the growth file is assay_lab/jmr/jmr_growth.jsonl, run names
JMR_s<seed>, outputs /vol/out/jmr/growth and /vol/out/cp/JMR_s<seed>_A_{dev,para}. Seed 20261202 gets one extra LAST step: the
shipped eval command (submission/halo/competition/assay_lab/run_eval.py, --split dev, HF engine, defaults) on its checkpoint-334,
timed as a whole process, to re-time the 30-minute rerun. Never --split final.
Writes assay_lab/jmr/specs/jmr_s<seed>.json. Usage: python3 -I -B mkspec_jmr.py"""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mkspec import CPEX, R, cp, growth, train  # noqa: E402

JMRG = f"{R}/assay_lab/jmr/jmr_growth.jsonl"
OUT = "/vol/out/jmr/growth"
SUB = f"{R}/submission"
SPECDIR = Path(f"{R}/assay_lab/jmr/specs")


def spec(sd):
    s = ([dict(train(f"JMR_s{sd}", sd, 3072, JMRG + "," + CPEX, limit=1900), stall=240)]
         + [dict(growth(f"JMR_s{sd}_A", "A", lay, adapter=f"LATEST:/vol/runs/JMR_s{sd}", out=OUT, limit=300), stall=240)
            for lay in ("challenge", "regular", "paraphrase")]
         + [dict(cp(f"JMR_s{sd}_A", "A", "dev", f"/vol/out/cp/JMR_s{sd}_A_dev", adapter=f"LATEST:/vol/runs/JMR_s{sd}", limit=400), stall=240),
            dict(cp(f"JMR_s{sd}_A", "A", "dev_para", f"/vol/out/cp/JMR_s{sd}_A_para", adapter=f"LATEST:/vol/runs/JMR_s{sd}", limit=800), stall=240)])
    if sd == 20261202:
        cmd = ["PY", f"{SUB}/halo/competition/assay_lab/run_eval.py", "--model", f"/vol/runs/JMR_s{sd}/checkpoint-334", "--base-model", "/vol/qwen3-8b",
               "--data", f"{SUB}/eval_data_dev", "--split", "dev", "--seed", "1", "--out", f"/vol/out/jmr/evalcmd/JMR_s{sd}"]
        assert "final" not in " ".join(cmd)
        s.append({"cmd": cmd, "cwd": f"{SUB}/halo", "limit": 1500, "stall": 900, "continue_on_error": True})
    return s


if __name__ == "__main__":
    SPECDIR.mkdir(parents=True, exist_ok=True)
    for sd in (20261202, 20261203, 20261204):
        p = SPECDIR / f"jmr_s{sd}.json"
        p.write_text(json.dumps(spec(sd), indent=1))
        print(p)
