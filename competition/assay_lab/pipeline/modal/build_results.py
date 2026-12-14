"""Writes STAGE1_RESULTS.md = HEAD (hand-written summary, results/summary_head.md) + generated tables (report.py) + verification + spend."""
import json, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
RES = HERE / "results"
head = (RES / "summary_head.md").read_text()
tables = subprocess.run([sys.executable, str(HERE / "report.py")], capture_output=True, text=True, check=True).stdout
V = json.loads((RES / "verify.json").read_text())
ver = ["\n## Verification: independent CPU re-scoring of every downloaded trajectory (`verify_modal.py` → `results/verify.json`)\n",
       "Growth: each saved visible output is re-parsed with model_dev's strict `json.loads` and replayed through the frozen `growth.Episode` "
       "(sha 1ab33e1e… asserted). Cell Painting: each turn's visible text is re-parsed with `run_base.parse_action` (extracted from the "
       "frozen runner source, sha 7bd82059…), and each saved action is replayed through the frozen env (sha 510dc8ce…) with fresh "
       "observations from the frozen tables.\n",
       "| Run | Units | Strict (re-scored) | Observation mismatches | Re-parse mismatches | Score mismatches vs saved |", "|---|---:|---:|---:|---:|---:|"]
tot = [0, 0, 0]
for k, v in sorted(V["growth"].items()):
    ver.append(f"| growth {k} | {v['n']} cases | {v['strict']} | {v['obs_mismatches']} | (parse inside replay) | {v['score_mismatches_vs_saved']} |")
    tot[0] += v["obs_mismatches"]; tot[2] += v["score_mismatches_vs_saved"]
for k, v in sorted(V["cp"].items()):
    ver.append(f"| CP {k} | {v['units']} units / {v['members']} members | {v['strict_units']} | {v['obs_mismatches']} | {v['reparse_mismatches']} of {v['turns']} turns | {v['score_mismatches_vs_saved']} |")
    tot[0] += v["obs_mismatches"]; tot[1] += v["reparse_mismatches"]; tot[2] += v["score_mismatches_vs_saved"]
ver.append(f"\n**Totals: {tot[0]} observation mismatches, {tot[1]} re-parse mismatches, {tot[2]} score mismatches.**\n")
spend = (HERE / "SPEND_LOG.md").read_text().split("## Snapshots (spend.py)")[1]
tail = (RES / "summary_tail.md").read_text() if (RES / "summary_tail.md").exists() else ""
(HERE / "STAGE1_RESULTS.md").write_text(head + "\n## Tables\n\n" + tables + "\n".join(ver) + "\n## Spend\n" + tail + "\nSnapshots from `SPEND_LOG.md`:\n" + spend)
print("wrote", HERE / "STAGE1_RESULTS.md")
