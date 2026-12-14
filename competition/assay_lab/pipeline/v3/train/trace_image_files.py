"""Image file list for lab_v3.py (W8): records every repo file opened while run_v3_eval.py runs scripted over every train and ho_open
episode (W2-rendered train files) and open held-out episode of every family, plus the modules the HF path imports (no weights loaded). mkspec_v3.py turns the result into EXTRA_FILES.
Re-run on the frozen files before launch. Output: train/work/image_files_traced.json (repo-relative paths).
Usage (agentenv venv, transformers + torch CPU): python -I -B trace_image_files.py"""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3")
import guard  # noqa: E402  (V3 path guard: first action)
guard.install()
import importlib  # noqa: E402
import json  # noqa: E402
import runpy  # noqa: E402
import shutil  # noqa: E402

ROOT = "/workspace/participant/halo-assay-investigator/"
V3 = ROOT + "assay_lab/v3"
WORK = V3 + "/train/work"
seen = set()


def hook(ev, args):
    if ev == "open" and args and isinstance(args[0], (str, bytes)):
        p = args[0].decode() if isinstance(args[0], bytes) else args[0]
        if p.startswith(ROOT):
            seen.add(p[len(ROOT):])


sys.addaudithook(hook)
from pathlib import Path  # noqa: E402
inputs = []
for fam in ["growth", "cp", "v2", "kill"]:
    # the training episodes (probe400 is a subset) and the open held-out set (W7's file once it exists, else W2's rendered ho_open)
    op = f"{V3}/eval/open/{fam}.jsonl"
    for ep_file in [f"{V3}/wording/rendered/{fam}_train.jsonl", op if Path(op).is_file() else f"{V3}/wording/rendered/{fam}_ho_open.jsonl"]:
        inputs.append(ep_file[len(ROOT):])
        sys.argv = ["run_v3_eval.py", "--episodes", ep_file, "--family", fam, "--out", WORK + "/trace_eval",
                    "--label", "trace", "--model", ROOT + "day1_tests/assay_v2/hf/qwen3-8b", "--generator", "scripted"]
        runpy.run_path(V3 + "/eval/run_v3_eval.py", run_name="__main__")
for p in ["assay_lab/eval/runner", "assay_lab/modal", "assay_lab/eval/growth_base", "assay_lab/cellpainting/code"]:
    sys.path.insert(0, ROOT + p)
for m in ["fp8_patch", "plog", "loaders", "compat", "run_growth_base", "run_base", "eval_v2sft"]:
    try:
        importlib.import_module(m)
    except Exception as e:  # noqa: BLE001
        print("import", m, "failed:", repr(e)[:200])
rels = sorted(r for r in seen if not r.startswith("assay_lab/v3/train/work") and "/__pycache__/" not in r
              and r != "assay_lab/v3/train/trace_image_files.py")  # guard.py is opened before the hook; mkspec_v3 adds it explicitly
assert not any("final" in r or "/sealed/" in r for r in rels), rels
with open(WORK + "/image_files_traced.json", "w") as f:
    json.dump({"files": rels, "episode_inputs": inputs}, f, indent=0)
shutil.rmtree(WORK + "/trace_eval", ignore_errors=True)
print("TRACED", len(rels))
