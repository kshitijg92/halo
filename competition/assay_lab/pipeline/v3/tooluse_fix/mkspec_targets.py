"""Write the GPU spec, extra-files list and pins for gen_targets.py from candidates/RENDER_LOCAL_TARGETS.json (local, stdlib only).
Run after render_local.py: python3 -I -B mkspec_targets.py"""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = Path("/workspace/participant/halo-assay-investigator")
R = json.loads((HERE / "candidates/RENDER_LOCAL_TARGETS.json").read_text())
items = HERE / "candidates/v3t_candidates.jsonl"
index = HERE / "candidates/v3t_prompt_index.jsonl"
script = HERE / "gen_targets.py"
assert hashlib.sha256(items.read_bytes()).hexdigest() == R["items_sha256"], "candidates changed after render_local.py"
OUT = "/vol/out/v3/tooluse_fix/targets"
DEADLINE = 2400
spec = [{"cmd": ["PY", "-u", "-I", "-B", str(script), "--items", str(items), "--items-sha", R["items_sha256"], "--prompts-sha", R["prompts_sha256"],
                 "--index", str(index), "--out", OUT, "--deadline-s", str(DEADLINE)],
         "cwd": "/workspace", "limit": DEADLINE + 300, "stall": 600}]
for c in spec[0]["cmd"]:
    assert "final" not in c and "/sealed/" not in c, c
(HERE / "spec_targets.json").write_text(json.dumps(spec, indent=1) + "\n")
resume = [dict(spec[0], cmd=spec[0]["cmd"] + ["--resume"])]
(HERE / "spec_targets_resume.json").write_text(json.dumps(resume, indent=1) + "\n")
extra = [str(p.relative_to(ROOT)) for p in (script, items, index)]
(HERE / "extra_files_targets.txt").write_text(",".join(extra))
meta = {"tool": "assay_lab/v3/tooluse_fix/mkspec_targets.py", "date": subprocess.run(["date"], capture_output=True, text=True).stdout.strip(),
        "spec_sha256": hashlib.sha256((HERE / "spec_targets.json").read_bytes()).hexdigest(),
        "resume_spec_sha256": hashlib.sha256((HERE / "spec_targets_resume.json").read_bytes()).hexdigest(),
        "files_sha256": {e: hashlib.sha256((ROOT / e).read_bytes()).hexdigest() for e in extra},
        "render_local": R["tool"], "n_items": R["n_items"], "by_category": R["by_category"], "prompts_sha256": R["prompts_sha256"],
        "batch_plan": {k: R["batch_plan"][k] for k in ("n_batches", "token_budget", "max_batch", "max_new")},
        "estimate": R["estimate"], "deadline_s": DEADLINE, "app": "assay-lab-v3-tooluse-fix-targets", "label": "v3_tooluse_fix_targets",
        "output": OUT}
(HERE / "spec_targets.meta.json").write_text(json.dumps(meta, indent=1) + "\n")
print(json.dumps(meta, indent=1))
