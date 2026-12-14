"""REGRESS follow-up (not pre-registered; written after the main results): is lm-eval 0.4.13's IFEval checker deterministic on fixed
responses? Scoring the same JM s20261202 outputs twice gave prompt-level strict 231 then 232. This scores every arm's fixed responses
REPEATS times, each in a fresh Python process (subprocess), with the same image as lab_regress.ifeval_check, and reports which items
change. Writes ../regress/raw/<run>/ifeval_repeats.json. Usage: APP=assay-lab-regress-ifevaldet modal run ifevaldet_regress.py --run main"""
import json
import os
import sys
from pathlib import Path

import modal

REG = Path("/workspace/participant/halo-assay-investigator/assay_lab/regress")
app = modal.App(os.environ.get("APP", "assay-lab-regress-ifevaldet"))
ifeval_image = (modal.Image.debian_slim(python_version="3.11").pip_install("lm_eval[ifeval]==0.4.13")
                .run_commands("python -c \"import nltk; nltk.download('punkt'); nltk.download('punkt_tab')\""))
CHILD = r'''
import json, sys
from lm_eval.tasks.ifeval import utils as U
docs, resps = json.load(open(sys.argv[1]))
out = []
for d, r in zip(docs, resps):
    o = U.process_results({k: d[k] for k in ("key", "prompt", "instruction_id_list", "kwargs")}, [r])
    out.append([bool(o["prompt_level_strict_acc"]), [bool(x) for x in o["inst_level_strict_acc"]]])
print(json.dumps(out))
'''


@app.function(image=ifeval_image, cpu=2, memory=4096, timeout=1200)
def repeat_check(docs: list, responses: list, repeats: int):
    import subprocess
    import tempfile
    p = tempfile.mktemp(suffix=".json")
    json.dump([docs, responses], open(p, "w"))
    c = tempfile.mktemp(suffix=".py")
    open(c, "w").write(CHILD)
    return [json.loads(subprocess.run([sys.executable, c, p], capture_output=True, text=True, check=True).stdout) for _ in range(repeats)]


@app.local_entrypoint()
def main(run: str, repeats: int = 5):
    sys.path.insert(0, str(REG))
    from parse_regress import visible
    docs = {json.loads(x)["id"]: json.loads(x) for x in (REG / "items/ifeval.jsonl").read_text().splitlines() if x.strip()}
    res = {}
    for d in sorted((REG / "raw" / run).iterdir()):
        f = d / "ifeval.jsonl"
        if not f.is_file():
            continue
        rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        reps = repeat_check.remote([docs[r["id"]] for r in rows], [visible(r["raw"]) for r in rows], repeats)
        ids = [r["id"] for r in rows]
        flips = [ids[i] for i in range(len(ids)) if len({json.dumps(rep[i]) for rep in reps}) > 1]
        res[d.name] = {"prompt_strict_per_repeat": [sum(x[0] for x in rep) for rep in reps],
                       "inst_strict_per_repeat": [sum(sum(x[1]) for x in rep) for rep in reps], "items_changing": flips,
                       "changing_instructions": {i: docs[i]["instruction_id_list"] for i in flips}}
        print(d.name, res[d.name]["prompt_strict_per_repeat"], res[d.name]["inst_strict_per_repeat"], flips)
    (REG / "raw" / run / "ifeval_repeats.json").write_text(json.dumps(res, indent=1))
