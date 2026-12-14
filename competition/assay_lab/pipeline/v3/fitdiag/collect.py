"""Fit diagnosis, step 1: per-episode table over the five V3_s20261202 probe checkpoints (training episodes only).

Reads: train/probe400.jsonl (training episodes, hidden/oracle fields) and results/dev/V3_s20261202/ckpt-*/V3_*__{fam}__probe400.jsonl.
Re-scores each model trajectory with the frozen family scorer (adapter score_replies) to get proof_observed / rule_observed.
Writes: fitdiag/episodes.json.  Run: python3 -I -B assay_lab/v3/fitdiag/collect.py
"""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3/envs")
import json
from collections import Counter
from pathlib import Path

V3 = Path("/workspace/participant/halo-assay-investigator/assay_lab/v3")
RES = V3 / "results/dev/V3_s20261202"
CKPTS = [750, 1125, 1500, 1875, 2250]
FAMS = ["growth", "v2", "kill"]

import kill_adapter as KA  # noqa: E402
import v2_adapter as VA  # noqa: E402
import growth_adapter as GA  # noqa: E402
AD = {"kill": KA, "v2": VA, "growth": GA}


def canon(a):
    if not isinstance(a, dict):
        return json.dumps(a)
    a = {k: v for k, v in a.items() if k not in ("verdict", "evidence", "note")}
    return json.dumps(a, sort_keys=True)


def subtype(ep):
    f = ep["family"]
    h = ep["hidden"]
    ax = ep.get("axes") or {}
    if f == "kill":
        return ax.get("mechanic") or ep["public"].get("mech"), h.get("subtype")
    if f == "v2":
        return ax.get("claim_type"), "+".join(ax.get("part_claim_types") or []) or ax.get("operator")
    return ax.get("claim_type"), None


probe = [json.loads(l) for l in open(V3 / "train/probe400.jsonl")]
out = {}
for fam in FAMS:
    eps = {e["episode_id"]: e for e in probe if e["family"] == fam}
    res = {}
    for c in CKPTS:
        f = RES / f"ckpt-{c}" / f"V3_s20261202_c{c}__{fam}__probe400.jsonl"
        res[c] = {r["episode_id"]: r for r in map(json.loads, open(f))}
        assert set(res[c]) == set(eps), (fam, c)
    for eid, ep in eps.items():
        h = ep["hidden"]
        orc = [a for a in ep["trajectory"] if a.get("action") != "verdict"]
        orc_set = Counter(canon(a) for a in orc)
        typ, sub = subtype(ep)
        row = {"family": fam, "type": typ, "sub": sub, "gold": h["verdict"], "ckpt": {}}
        for k in ("naive_base_verdict", "naive_noqc_verdict", "trap", "unresolved_cause", "margin_ratio", "applied_amendment",
                  "budget_binds", "min_plan_len", "mode", "negated", "term", "governing_sections"):
            if k in h:
                row[k] = h[k]
        row["oracle_n"] = len(orc)
        for c in CKPTS:
            r = res[c][eid]
            if fam == "growth":
                def _p(x):
                    try:
                        return json.loads(x)
                    except Exception:
                        return None
                allacts = [_p(t["raw"]) for t in r["turns"]]
                replies = [t["raw"] for t in r["turns"]]
            else:
                allacts = [t["action"] for t in r["turns"]]
                replies = [t["visible"] for t in r["turns"]]
            acts = [a for a in allacts if not (isinstance(a, dict) and a.get("action") == "verdict")]
            mset = Counter(canon(a) for a in acts)
            sc = AD[fam].score_replies(ep, replies)
            assert bool(sc["strict"]) == bool(r["strict"]), (fam, c, eid, sc, r["score"])
            row["ckpt"][c] = {
                "strict": bool(r["strict"]), "pred": r["pred_verdict"], "n_turns": r["n_turns"], "invalid": r["invalid_actions"],
                "acts_equal_oracle": mset == orc_set,
                "acts_superset_oracle": all(mset[k] >= v for k, v in orc_set.items()),
                "n_acts": len(acts),
                "proof_observed": sc.get("proof_observed"), "proof_cited": sc.get("proof_cited"),
                "citations_valid": sc.get("citations_valid"), "rule_observed": sc.get("rule_observed", True),
                "no_verdict": sc.get("no_verdict"),
            }
        out[eid] = row
(V3 / "fitdiag/episodes.json").write_text(json.dumps(out, indent=1))
print("wrote", len(out))
