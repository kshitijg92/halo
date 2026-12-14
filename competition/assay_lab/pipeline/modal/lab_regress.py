"""REGRESS Modal launcher (apps assay-lab-regress-*). Self-contained: does not import lab.py, never writes to assay-lab-dec04 (mounted
READ-ONLY at /vol for the base weights and the JM adapters); outputs go to the own volume assay-lab-regress (/rvol) and the return value.
GPU image = the Halo image our assay eval uses (public.ecr.aws/whitecircle/halo:hopper-1.3.0). IFEval checker image = separate debian_slim +
lm_eval[ifeval]==0.4.13 (no torch), CPU only. Files are placed at their local absolute paths; any path containing 'final' is refused.
Usage (from assay_lab/modal):  APP=assay-lab-regress-<x> REGRESS_TIMEOUT_S=<s> modal run lab_regress.py::<entrypoint> [--args]
  ifeval_selftest           CPU: checker import + nltk data + 3 synthetic scores
  smoke                     GPU: base on smoke/ items (plumbing, timing, memory) + adapter attach/validity/unload for 3 seeds
  main --deadline-s N       GPU: base, JM s02, s03, s04 on items/ (cost rule in gen_regress.py)
  score_ifeval --run R      CPU: lm-eval IFEval checkers on fetched raw generations under ../regress/raw/R/"""
import json
import os
import sys
import time
from pathlib import Path

import modal

ROOT = "/workspace/participant/halo-assay-investigator"
REG = Path(ROOT) / "assay_lab/regress"
APP = os.environ.get("APP", "assay-lab-regress-unset")
if modal.is_local():
    assert APP.startswith("assay-lab-regress-") and APP != "assay-lab-regress-unset", APP
TIMEOUT = int(os.environ.get("REGRESS_TIMEOUT_S", "900"))
app = modal.App(APP)
dec04 = modal.Volume.from_name("assay-lab-dec04").read_only()
rvol = modal.Volume.from_name("assay-lab-regress", create_if_missing=True)
BENCHES = ["mmlu", "arc", "gsm8k", "ifeval"]
FILES = (["overnight_assay/chat.jinja", "assay_lab/modal/gen_regress.py"]
         + [f"assay_lab/regress/{d}/{b}.jsonl" for d in ("items", "smoke") for b in BENCHES])
ENV = dict(HF_HUB_OFFLINE="1", WANDB_DISABLED="true", TOKENIZERS_PARALLELISM="false", HF_HOME="/tmp/hf",
           OMP_NUM_THREADS="4", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([]).env(ENV)
for rel in FILES:
    assert "final" not in rel, rel
    p = Path(ROOT) / rel
    if modal.is_local():
        assert p.is_file() and p.stat().st_size > 0, p
    image = image.add_local_file(p, str(p))
ifeval_image = (modal.Image.debian_slim(python_version="3.11").pip_install("lm_eval[ifeval]==0.4.13")
                .run_commands("python -c \"import nltk; nltk.download('punkt'); nltk.download('punkt_tab')\""))
SEEDS = ["JM_s20261202", "JM_s20261203", "JM_s20261204"]


@app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=TIMEOUT, volumes={"/vol": dec04, "/rvol": rvol}, retries=0,
              scaledown_window=2)
def gpu_gen(mode: str, run: str, deadline_s: int, models: list):
    sys.path.insert(0, f"{ROOT}/assay_lab/modal")
    import gen_regress
    t0 = time.time()
    items = f"{ROOT}/assay_lab/regress/{'smoke' if mode == 'smoke' else 'items'}"
    err = None
    try:
        return gen_regress.main(mode, items, f"/rvol/{run}", deadline_s, models, commit=rvol.commit)
    except Exception as e:  # noqa: BLE001
        err = repr(e)
        raise
    finally:
        d = Path("/rvol/spend"); d.mkdir(parents=True, exist_ok=True)
        (d / f"gpu_{run}_{int(t0)}.json").write_text(json.dumps({"run": run, "mode": mode, "gpu": "H100", "start": t0, "end": time.time(),
                                                                   "wall_s": round(time.time() - t0, 1), "error": err,
                                                                   "task_id": os.environ.get("MODAL_TASK_ID")}))
        rvol.commit()


@app.function(image=ifeval_image, cpu=2, memory=4096, timeout=900)
def ifeval_check(docs: list, responses: list):
    import importlib.metadata as md
    from lm_eval.tasks.ifeval import utils as U
    res = []
    for d, r in zip(docs, responses):
        doc = {"key": d["key"], "prompt": d["prompt"], "instruction_id_list": d["instruction_id_list"], "kwargs": d["kwargs"]}
        o = U.process_results(doc, [r])
        res.append({"id": d["id"], **{k: (list(map(bool, v)) if isinstance(v, list) else bool(v)) for k, v in o.items()}})
    return {"lm_eval": md.version("lm_eval"), "nltk": md.version("nltk"), "langdetect": md.version("langdetect"), "results": res}


@app.local_entrypoint()
def ifeval_selftest():
    docs = [json.loads(x) for x in (REG / "smoke/ifeval.jsonl").read_text().splitlines()[:3]]
    out = ifeval_check.remote(docs, ["", "hello world", "This is a test response. " * 50])
    print(json.dumps({k: v for k, v in out.items() if k != "results"}))
    for d, r in zip(docs, out["results"]):
        print(d["instruction_id_list"], r)


@app.local_entrypoint()
def smoke():
    res = gpu_gen.remote("smoke", "smoke", 0, ["base"] + SEEDS)
    (REG / "raw/smoke").mkdir(parents=True, exist_ok=True)
    (REG / "raw/smoke/validity_return.json").write_text(json.dumps(res, indent=1))
    print("SMOKE_RESULT", json.dumps({k: res.get(k) for k in ("runs", "adapters", "model_seconds", "total_s", "template_mismatch_vs_native_enable_thinking_false")}))


@app.local_entrypoint()
def main(deadline_s: int):
    res = gpu_gen.remote("main", "main", deadline_s, ["base"] + SEEDS)
    (REG / "raw/main").mkdir(parents=True, exist_ok=True)
    (REG / "raw/main/validity_return.json").write_text(json.dumps(res, indent=1))
    print("MAIN_RESULT", json.dumps({k: res.get(k) for k in ("runs", "skipped", "model_seconds", "total_s")}))


@app.local_entrypoint()
def score_ifeval(run: str):
    items_dir = REG / ("smoke" if run == "smoke" else "items")
    docs = {json.loads(x)["id"]: json.loads(x) for x in (items_dir / "ifeval.jsonl").read_text().splitlines() if x.strip()}
    sys.path.insert(0, str(REG))
    from parse_regress import visible
    for d in sorted((REG / "raw" / run).iterdir()):
        f = d / "ifeval.jsonl"
        if not f.is_file():
            continue
        rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        out = ifeval_check.remote([docs[r["id"]] for r in rows], [visible(r["raw"]) for r in rows])
        (d / "ifeval_scores.json").write_text(json.dumps(out, indent=1))
        n = len(out["results"])
        print(d.name, n, "prompt_strict", sum(r["prompt_level_strict_acc"] for r in out["results"]), "lm_eval", out["lm_eval"])
