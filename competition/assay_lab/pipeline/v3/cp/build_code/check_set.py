"""Construction checks and balance tables for one split (no model and no baseline is run here):
- counts per FM x structure x source x verdict; pair types; template use; T distribution; T redraws; design redraws; trap activation;
- every member has a SPEC v0.2 sufficient proof reachable within the budget B and the non-verdict action cap (cost of its distinct refs + 1
  inspect when Acquisition_IDs are needed, since IDs are revealed only by an inspect);
- every proof value is on the reference side of T by >= 0.05 (supported / refuted) and U proof evidence matches the rule (incl. explicit nulls);
- hidden/public files are consistent (same case ids; identical claim for both members of a pair; members of a pair have different verdicts).
Writes runs/check_<split>.json. Usage: python -I check_set.py <split>"""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import menu as M

CP = Path("/workspace/participant/halo-assay-investigator/assay_lab/v3/cp/work")  # V3 W3 patch: was Path(__file__).resolve().parents[1]


def ref_cost(ref):
    p = ref.split(":")
    name = p[1]
    return M.MENU[name][4], len(p) >= 3 and p[2] != "all"


def main(split):
    pub = [json.loads(l) for l in open(CP / f"cases/{split}_public.jsonl")]
    hid = {r["case_id"]: r for r in (json.loads(l) for l in open(CP / f"cases/{split}_hidden.jsonl"))}
    outs = json.loads((CP / f"data/outputs_{split}.json").read_text())
    assert {r["case_id"] for r in pub} == set(hid)
    claims = defaultdict(set); verd = defaultdict(list)
    for r in pub:
        claims[hid[r["case_id"]]["pair_id"]].add(r["claim"])
    for h in hid.values():
        verd[h["pair_id"]].append(h["verdict"])
    assert all(len(v) == 1 for v in claims.values()), "pair members with different claim text"
    assert all(len(v) == 2 and v[0] != v[1] for v in verd.values()), "pair members must have different verdicts"
    R = {"split": split, "n_pairs": len(verd), "n_cases": len(pub)}
    cell = Counter((h["fm"], h["structure"], h["source_group"], h["verdict"]) for h in hid.values())
    R["fm_structure_source_verdict"] = {"/".join(k): v for k, v in sorted(cell.items())}
    R["fm_verdict"] = {"/".join(k): v for k, v in sorted(Counter((h["fm"], h["verdict"]) for h in hid.values()).items())}
    R["fm_structure_verdict"] = {"/".join(k): v for k, v in sorted(Counter((h["fm"], h["structure"], h["verdict"]) for h in hid.values()).items())}
    R["verdict"] = dict(Counter(h["verdict"] for h in hid.values()))
    pairs = {}
    for h in hid.values():
        pairs[h["pair_id"]] = h
    R["fm_pair_type"] = {"/".join(k): v for k, v in sorted(Counter((h["fm"], h["pair_type"]) for h in pairs.values()).items())}
    R["templates_per_claim_type"] = {ct: dict(sorted(Counter(h["template_id"] for h in pairs.values() if h["claim_type"] == ct).items()))
                                     for ct in sorted({h["claim_type"] for h in pairs.values()})}
    Ts = [h["T"] for h in pairs.values()]
    R["T"] = {"min": min(Ts), "max": max(Ts), "mean": round(float(np.mean(Ts)), 3), "pairs_with_T_redraw": sum(h["T_draws"] > 1 for h in pairs.values())}
    R["members_with_design_redraw"] = sum(h["design_tries"] > 1 for h in hid.values())
    # trap activation (non-reference verdict from the trap analysis) on refuted members of trap structures
    trap = defaultdict(lambda: [0, 0])
    for h in hid.values():
        if h["verdict"] == "refuted" and h["structure"] in ("A1f", "x2", "C1", "C2"):
            trap[(h["fm"], h["structure"])][0] += int(h["trap_value"] is not None and h["trap_value"] >= h["T"] + 0.05); trap[(h["fm"], h["structure"])][1] += 1
    R["trap_active_on_refuted"] = {"/".join(k): f"{a}/{b}" for k, (a, b) in sorted(trap.items())}
    # proof checks (SPEC v0.2 sufficient-proof sets)
    UCHK = {"n_distinct_physical_plates": lambda v: v == 1, "n_acquisitions": lambda v: v == 1, "n_acquisition_pairs": lambda v: v == 0,
            "max_distinct_positions_per_perturbation": lambda v: v == 1, "max_positions_per_perturbation_within_acquisition": lambda v: v == 1,
            "n_eligible_queries": lambda v: v == 0, "max_dmso_wells_per_acquisition": lambda v: v < 16, "min_dmso_wells_per_acquisition": lambda v: v < 16,
            "n_dmso_wells": lambda v: v < 16, "value": lambda v: v is None}
    cap = M.MAX_ACTIONS - 1
    bad = []
    path_cost = Counter(); n_proofs = Counter()
    for h in hid.values():
        o = outs[h["item_id"]]
        best = None
        n_proofs[(h["verdict"], min(len(h["decisive"]), 99))] += 1
        assert h.get("decisive_v01") is not None
        for g in h["decisive"]:
            refs = sorted({d["ref"] for d in g})
            c = sum(ref_cost(r)[0] for r in refs)
            need_ids = any(ref_cost(r)[1] for r in refs) and not any(r.startswith("inspect") for r in refs)
            tot = c + int(need_ids); n = len(refs) + int(need_ids)
            if tot <= M.BUDGET and n <= cap:
                best = tot if best is None else min(best, tot)
            for d in g:
                v = o[d["ref"]][d["field"]]
                if v != d["value"]:
                    bad.append((h["case_id"], "stored value mismatch", d))
                if h["verdict"] == "supported" and not (d["field"] == "value" and v is not None and v >= h["T"] + 0.05 - 1e-9):
                    bad.append((h["case_id"], "S value", d, v))
                if h["verdict"] == "refuted" and not (d["field"] == "value" and v is not None and v <= h["T"] - 0.05 + 1e-9):
                    bad.append((h["case_id"], "R value", d, v))
                if h["verdict"] == "unresolved" and not (d["field"] in UCHK and UCHK[d["field"]](v)):
                    bad.append((h["case_id"], "U evidence", d, v))
        if not any(len(g) == len(gg) and all(a == b for a, b in zip(g, gg)) for gg in h["decisive_v01"] for g in h["decisive"]) and h["verdict"] != "unresolved":
            bad.append((h["case_id"], "v0.1 alternative missing from v0.2 proofs"))
        if best is None:
            bad.append((h["case_id"], "no proof reachable within budget"))
        else:
            path_cost[best] += 1
    R["budget"] = M.BUDGET; R["max_actions_incl_verdict_turn"] = M.MAX_ACTIONS
    R["proof_sets_per_member"] = {f"{v}/{k}": c for (v, k), c in sorted(n_proofs.items())}
    R["cheapest_decisive_path_cost"] = dict(sorted(path_cost.items()))
    R["problems"] = bad[:20]; R["n_problems"] = len(bad)
    (CP / f"runs/check_{split}.json").write_text(json.dumps(R, indent=1))
    print(json.dumps({k: v for k, v in R.items() if k not in ("fm_structure_source_verdict",)}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
