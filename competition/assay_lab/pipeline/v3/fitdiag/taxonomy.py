"""Fit diagnosis, step 4: failure taxonomy over the five probe checkpoints (training episodes only).
Inputs: fitdiag/episodes.json (collect.py), fitdiag/labels.json (labels.py), fitdiag/target_tokens.json, train/probe400.jsonl and the
ckpt-* probe result files. Writes fitdiag/taxonomy.json. Run: python3 -I -B assay_lab/v3/fitdiag/taxonomy.py"""
import sys
sys.dont_write_bytecode = True
import json
from collections import Counter, defaultdict
from pathlib import Path

V3 = Path("/workspace/participant/halo-assay-investigator/assay_lab/v3")
FD = V3 / "fitdiag"
C = ["750", "1125", "1500", "1875", "2250"]
E = json.load(open(FD / "episodes.json"))
LAB = json.load(open(FD / "labels.json"))["per_episode"]
TT = {o["episode_id"]: o["tokens"] for o in json.load(open(FD / "target_tokens.json"))["over_380"] if o["verdict_turn"]}
probe = {e["episode_id"]: e for e in map(json.loads, open(V3 / "train/probe400.jsonl"))}
RES = {}
for c in C:
    for fam in ("growth", "v2", "kill"):
        for r in map(json.loads, open(V3 / f"results/dev/V3_s20261202/ckpt-{c}/V3_s20261202_c{c}__{fam}__probe400.jsonl")):
            RES[(c, r["episode_id"])] = r


def growth_gathered(ep, r):
    h = ep["hidden"]
    seen = {"endpoint"}
    for t in r["turns"]:
        o = t.get("observation")
        if isinstance(o, dict) and o.get("ref") == h["target"]:
            seen.add(o.get("field"))
    return any(set(alt) <= seen for alt in h["decisive"])


def qc_observed(r):
    for t in r["turns"]:
        a = t.get("action")
        if isinstance(a, dict) and a.get("name") == "compare" and not t.get("invalid"):
            cols = {(a.get("args") or {}).get(x, {}).get("column") for x in ("a", "b")}
            if cols == {"cell_count__ctrl", "cell_count__time0"}:
                return True
    return False


def model_route(r):
    names = []
    for t in r["turns"]:
        a = t.get("action")
        if isinstance(a, dict) and a.get("action") != "verdict":
            names.append(a.get("name") or a.get("target"))
    return names


def classify(eid, c):
    v = E[eid]
    z = v["ckpt"][c]
    ep = probe[eid]
    r = RES[(c, eid)]
    fam, typ, sub = v["family"], v["type"], v["sub"]
    gold, pred = v["gold"], z["pred"]
    lengths = [t.get("stop") for t in r["turns"]]
    if fam != "growth" and "length" in lengths:
        return "A_cap400" if eid in TT else "E_runaway_length", None
    if pred is None:
        return "E_no_verdict_or_invalid", None
    if pred == gold:
        return "D_right_verdict_proof_not_cited", None
    gathered = growth_gathered(ep, r) if fam == "growth" else bool(z["proof_observed"]) and bool(z["rule_observed"])
    h = ep["hidden"]
    if not gathered and fam == "kill" and typ == "M3" and pred == "unresolved" and qc_observed(r):
        return "B_decision_error", "kill:M3_passing_qc_judged_failing_then_stopped"
    if not gathered:
        return "C_evidence_not_gathered", f"{fam}:{typ}:pred_{pred}"
    # B: evidence gathered, wrong verdict -> what computation was needed
    h = ep["hidden"]
    if fam == "growth":
        return "B_decision_error", f"growth:{typ}"
    if fam == "v2":
        if typ in ("AND", "OR"):
            return "B_decision_error", f"v2:compound_{typ}"
        return "B_decision_error", f"v2:{typ}"
    mech = typ
    if mech == "M1":
        if h.get("mode") == "qc" and gold == "unresolved" and pred == h.get("naive_noqc_verdict"):
            return "B_decision_error", "kill:M1_ignored_failed_qc_amendment"
        if h.get("negated"):
            return "B_decision_error", f"kill:M1_negated_{h['term']}_polarity"
        return "B_decision_error", f"kill:M1_{h['term']}_threshold_or_mincount"
    if mech in ("M3", "M3_growth_qc"):
        if "qc_fail" in (sub or ""):
            return "B_decision_error", "kill:M3_ignored_failed_qc"
        return "B_decision_error", "kill:M3_misjudged_passing_qc"
    if mech == "M2":
        return "B_decision_error", "kill:M2_compound"
    return "B_decision_error", f"kill:M4_{sub}"


rows = []
for eid, v in E.items():
    for c in C:
        if not v["ckpt"][c]["strict"]:
            cls, subc = classify(eid, c)
            rows.append({"eid": eid, "ckpt": c, "family": v["family"], "type": v["type"], "sub": v["sub"], "gold": v["gold"],
                         "pred": v["ckpt"][c]["pred"], "class": cls, "subclass": subc,
                         "stable": all(not v["ckpt"][x]["strict"] for x in C),
                         "route": model_route(RES[(c, eid)])})
out = {"failures": rows}
summ = {}
for fam in ("growth", "v2", "kill"):
    f3 = [x for x in rows if x["family"] == fam and x["ckpt"] == "2250"]
    fa = [x for x in rows if x["family"] == fam]
    summ[fam] = {
        "fail_at_3.0": len(f3),
        "fail_at_3.0_stable_all5": sum(x["stable"] for x in f3),
        "fail_at_3.0_passed_earlier": sum(not x["stable"] for x in f3),
        "class_at_3.0": dict(Counter(x["class"] for x in f3)),
        "subclass_at_3.0": dict(Counter(f"{x['class']}|{x['subclass']}" for x in f3)),
        "failures_all_ckpts": len(fa),
        "class_all_ckpts": dict(Counter(x["class"] for x in fa)),
        "subclass_all_ckpts": dict(Counter(f"{x['class']}|{x['subclass']}" for x in fa)),
    }
out["summary"] = summ
(FD / "taxonomy.json").write_text(json.dumps(out, indent=1))
print(json.dumps(summ, indent=1))
