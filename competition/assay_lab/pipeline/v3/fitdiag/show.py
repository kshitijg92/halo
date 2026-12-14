"""Print a probe (training) episode: claim, key hidden fields, oracle trajectory with observations, and the model's turns at a checkpoint.
Usage: python3 -I -B assay_lab/v3/fitdiag/show.py <episode_id_prefix> [ckpt=2250] [--short]"""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3/envs")
import json
from pathlib import Path

V3 = Path("/workspace/participant/halo-assay-investigator/assay_lab/v3")
pref = sys.argv[1]
ck = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else "2250"
short = "--short" in sys.argv
ep = [e for e in map(json.loads, open(V3 / "train/probe400.jsonl")) if e["episode_id"].startswith(pref)][0]
fam = ep["family"]
import importlib
AD = importlib.import_module(f"{fam}_adapter")
h = ep["hidden"]
print("FAMILY", fam, "ID", ep["episode_id"], "AXES", json.dumps({k: ep["axes"].get(k) for k in ("claim_type", "mechanic", "subtype", "part_claim_types", "route", "plan_shape")}))
print("CLAIM:", ep["public"]["claim"] if "claim" in ep["public"] else ep["public"].get("description"))
hk = {k: h[k] for k in h if k not in ("fact_cells", "fact_conds", "fact_ngroups", "fact_witness", "decisive", "oracle_actions", "table", "source_refs", "controls")}
print("HIDDEN:", json.dumps(hk)[:1500])
if fam == "growth":
    print("TABLE:", json.dumps(ep["public"]["description"]["table"]), "CONTROLS:", json.dumps(h["controls"]))
    print("CLAIM:", ep["public"]["claim"])
if fam != "growth":
    st, sc = AD.decision_states(ep)
    print("--- ORACLE")
    for s in st:
        print("  A>", s["target"][:600])
        if not short:
            print("  O>", s["observation"].replace("\n", " | ")[:700])
res = V3 / f"results/dev/V3_s20261202/ckpt-{ck}/V3_s20261202_c{ck}__{fam}__probe400.jsonl"
r = [x for x in map(json.loads, open(res)) if x["episode_id"] == ep["episode_id"]][0]
print(f"--- MODEL ckpt-{ck} strict={r['strict']} pred={r['pred_verdict']} gold={r['gold_verdict']}")
for t in r["turns"]:
    print("  A>", (t.get("visible") or t.get("raw"))[:600])
    o = t["observation"] if isinstance(t["observation"], str) else json.dumps(t["observation"])
    if not short:
        print("  O>", o.replace("\n", " | ")[:700])
