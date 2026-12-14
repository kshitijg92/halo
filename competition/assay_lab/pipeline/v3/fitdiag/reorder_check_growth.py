"""Fit diagnosis: growth verdicts rewritten evidence-first with a computation note, replayed through the frozen growth loop/scorer.
Run: python3 -I -B assay_lab/v3/fitdiag/reorder_check_growth.py -> prints counts (strict old/new)."""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3/envs")
import json
from pathlib import Path
import growth_adapter as GA  # noqa: E402
V3 = Path("/workspace/participant/halo-assay-investigator/assay_lab/v3")
L = json.load(open(V3 / "fitdiag/labels.json"))["per_episode"]["growth"]
n = so = sn = 0
ex = None
for ep in map(json.loads, open(V3 / "wording/rendered/growth_train.jsonl")):
    st, sc = GA.decision_states(ep)
    old = [s["target"] for s in st]
    fin = json.loads(old[-1])
    h = ep["hidden"]
    c = h["controls"][h["target"]]
    tab = ep["public"]["description"]["table"]
    e = next(dict(zip(tab[0], r)) for r in tab[1:] if dict(zip(tab[0], r))["ref"] == h["target"])["endpoint"]
    parts = []
    if c["time_zero"] is not None:
        parts.append(f"{e} < {c['time_zero']}? {'yes' if e < c['time_zero'] else 'no'}")
    if c["vehicle"] is not None:
        parts.append(f"2x{e} = {round(2 * e, 2)} <= {c['vehicle']}? {'yes' if 2 * e <= c['vehicle'] else 'no'}")
    new_fin = {"action": "verdict", "evidence": fin["evidence"], "note": "; ".join(parts), "verdict": fin["verdict"]}
    new = old[:-1] + [json.dumps(new_fin, separators=(",", ":"))]
    r = GA.score_replies(ep, new)
    n += 1; so += int(sc["strict"]); sn += int(r["strict"])
    ex = ex or new[-1]
print({"n": n, "strict_old": so, "strict_new": sn, "example": ex})
