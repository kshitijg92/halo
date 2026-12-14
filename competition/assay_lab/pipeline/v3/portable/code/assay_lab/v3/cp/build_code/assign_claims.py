"""Attach claim wording to built pairs and write SPEC v0.2 case files (Stage-0 Amendment 1: v0.2 description with the published rules,
budget B = 3 / max_actions = 4 incl. the free verdict turn, hidden `decisive` = v0.2 sufficient-proof sets from proofs.py; the v0.1 sets are
kept as `decisive_v01`).
Rule (fixed): within each claim type, pairs (in pair-id order) take templates cyclically from the sorted template ids of that split's template
set; the wording variant is drawn with rng([11, split_seed, pid]). Both members of a pair get the identical claim text.
Writes cases/<split>_public.jsonl and cases/<split>_hidden.jsonl.
Usage: python -I assign_claims.py <train|dev|final>"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import menu as M
from build import RULE, SEED
from proofs import proofs
from sources import registry

CP = Path(__file__).resolve().parents[1] / "work"  # PORTABLE (path): <v3>/cp/work; V3 W3 patch: was Path(__file__).resolve().parents[1]


def templates_for(split):
    if split == "train":
        from templates_train import TRAIN as T
        return T
    # V3 W3 patch: the dev and final template modules are not copied and must never be imported by V3 builders.
    raise RuntimeError(f"V3 copy builds train only (split {split!r} templates are stubbed out)")


def main(split):
    T = templates_for(split)
    pairs = json.loads((CP / f"data/pairs_{split}.json").read_text())
    shas = json.loads((CP / f"data/source_sha256_{split}.json").read_text())
    reg = {s["key"]: s for s in registry()[split]}
    items = {r["item_id"]: r for r in (json.loads(l) for l in open(CP / f"data/items_{split}.jsonl"))}
    outs = json.loads((CP / f"data/outputs_{split}.json").read_text())  # precomputed table lookup only (construction; nothing is scored)
    cnt = {}
    pub, hid = [], []
    for p in pairs:
        ct = p["claim_type"]; ids = sorted(T[ct]); i = cnt.get(ct, 0); cnt[ct] = i + 1
        tid = ids[i % len(ids)]
        w = int(np.random.default_rng([11, SEED[split], p["pid"]]).integers(len(T[ct][tid])))
        claim = T[ct][tid][w].format(T=f"{p['T']:.2f}", Tp=f"{round(p['T'] * 100):d}")
        p["template_id"], p["wording"], p["claim"] = tid, w, claim
        for m in p["members"]:
            cid = m["item_id"]
            pub.append({"case_id": cid, "family": "cellpainting", "claim": claim, "description": M.description(), "menu": M.menu_public(),
                        "budget": M.BUDGET, "max_actions": M.MAX_ACTIONS, "item_id": cid})
            hid.append({"case_id": cid, "item_id": cid, "split": split, "pair_id": p["pair_id"], "fm": p["fm"], "claim_type": ct, "pair_type": p["pair_type"],
                        "template_id": tid, "wording": w, "T": p["T"], "rule": RULE[ct], "verdict": m["verdict"],
                        "decisive": proofs({"case_id": cid, "claim_type": ct, "verdict": m["verdict"], "decisive": m["decisive"]}, items[cid], outs[cid]),
                        "decisive_v01": m["decisive"], "scorer_contract": "SPEC v0.2",
                        "structure": m["structure"], "source_group": m["source_group"], "trap_value": m["trap_value"],
                        "design_tries": m["design_tries"], "T_draws": p["T_draws"],
                        "source_refs": [{"source_key": k, "file": Path(reg[k]["path"]).name, "batch": reg[k]["batch"], "barcode": reg[k]["barcode"],
                                         "sha256": shas[reg[k]["path"]], "origin": reg[k]["origin"]} for k in m["source_keys"]]})
    (CP / "cases").mkdir(exist_ok=True)
    for name, rows in [("public", pub), ("hidden", hid)]:
        with open(CP / f"cases/{split}_{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, sort_keys=True) + "\n")
    (CP / f"data/pairs_{split}.json").write_text(json.dumps(pairs, indent=1))
    print(split, "pairs", len(pairs), "cases", len(pub), "templates used", {k: len(set(p["template_id"] for p in pairs if p["claim_type"] == k)) for k in T})


if __name__ == "__main__":
    main(sys.argv[1])
