"""Equivalence check of eval/analyze_tooluse_v3t.py against the original analyzer, on SYNTHETIC outputs only.
Regenerates the original's seeded synthetic 600-item outputs (analyze_tooluse.make_synthetic, random.Random(f"synthetic-{model}")) under
tooluse_fix/work/a5eq/, lays them out for the copy (main/base, main/V3_s20261202 = the original's V3, main/V3T_s20261202 = the original's
JM), and checks that the copy's V3 - base and V3T - base rows equal the original's V3 - base and JM - base rows in
regress/tooluse/analysis__synthetic_dryrun.json (a synthetic dry run; analysis_main.json is never opened).
Run: /workspace/participant/agentenv-posttraining-lab/.venv/bin/python -I -B eval/tests/test_analyze_equiv.py"""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

LANE = Path(__file__).resolve().parents[2]
TU = Path("/workspace/participant/halo-assay-investigator/assay_lab/regress/tooluse")
sys.path.insert(0, str(LANE / "eval"))
sys.path.insert(0, str(TU))
import analyze_tooluse as ORIG  # noqa: E402
import analyze_tooluse_v3t as A  # noqa: E402

work = LANE / "work/a5eq"
shutil.rmtree(work, ignore_errors=True)
ORIG.make_synthetic(work / "_synthetic_orig")
mine = work / "_synthetic_mine"
for src, dst in (("base", "base"), ("V3_s20261202", "V3_s20261202"), ("JM_s20261202", "V3T_s20261202")):
    (mine / "main" / dst).mkdir(parents=True)
    shutil.copyfile(work / "_synthetic_orig" / src / "bfcl.jsonl", mine / "main" / dst / "bfcl.jsonl")
o = A.analyze_set(mine, "main", "_synthetic_a5eq")
ref = json.loads((TU / "analysis__synthetic_dryrun.json").read_text())
n = 0
for r in A.ROWS:
    for mk, rk in (("V3_minus_base", "V3_minus_base"), ("V3T_minus_base", "JM_minus_base")):
        a, b = o["rows"][r][mk], ref["rows"][r][rk]
        assert all(a[k] == b[k] for k in ("diff", "lo", "hi", "reading")), (r, mk, a, b)
        n += 1
    assert o["rows"][r]["accuracy"]["V3T_s20261202"] == ref["rows"][r]["accuracy"]["JM_s20261202"]
    assert o["rows"][r]["accuracy"]["V3_s20261202"] == ref["rows"][r]["accuracy"]["V3_s20261202"]
print(f"EQUIV OK: {n} comparison rows identical to analysis__synthetic_dryrun.json (diff, lo, hi, reading); gate_a_pass", o["gate_a_pass"])
