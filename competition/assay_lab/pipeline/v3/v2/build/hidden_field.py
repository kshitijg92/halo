"""G7 shortcut check for the v2 family: rigor-kit leakage.hidden_field over every public field (plus the claim slots), globally and per
claim type and per source. Wraps halo_rigor.checks.hidden_field in-process because `python3 -I` ignores PYTHONPATH.
Usage: python3 -I -B v2/build/hidden_field.py EPISODES.jsonl OUT.json"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3")
import guard  # noqa: E402

guard.install()
sys.dont_write_bytecode = True
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/rigor_kit")
from halo_rigor.checks import hidden_field  # noqa: E402


def rows(eps):
    pub, hid = [], []
    for e in eps:
        p = {k: v for k, v in e["public"].items()}
        p["claim_slots"] = e["claim_spec"]["slots"]
        pub.append(p)
        hid.append({"case_id": e["public"]["case_id"], "verdict": e["axes"]["verdict"]})
    return pub, hid


def run(eps, title, perms):
    pub, hid = rows(eps)
    r = hidden_field(pub, hid, "case_id", "verdict", permutations=perms, title=title)
    tab = r.tables[0].rows if r.tables else []
    top = sorted(tab, key=lambda x: -x[5])[:4]
    return {"title": title, "n": len(eps), "status": r.status, "findings": [f.message for f in r.findings],
            "top_fields": [{"field": t[0], "acc": t[3], "chance": t[4], "lift": t[5], "p_perm": t[7]} for t in top]}


def main(path, out):
    eps = [json.loads(l) for l in open(path)]
    res = [run(eps, "all", 199)]
    for key in ("claim_type", "source", "cell"):
        g = defaultdict(list)
        for e in eps:
            g[e["axes"][key]].append(e)
        for k in sorted(g):
            if len(g[k]) >= 30:
                res.append(run(g[k], f"{key}={k}", 199))
    Path(out).write_text(json.dumps(res, indent=1))
    flagged = [r for r in res if r["status"] != "PASS"]
    print(json.dumps({"file": path, "checks": len(res), "flagged": [(r["title"], r["findings"]) for r in flagged]}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
