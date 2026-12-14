"""SPEC v0.2 proof sets (Stage-0 Amendment 1). Derived OUTSIDE build.py from the frozen build artefacts (the v0.1 `decisive` sets, the
engine item and the precomputed output table), so items, outputs and pairs stay byte-identical.

hidden `decisive` (v0.2) = list of alternative SUFFICIENT PROOFS under the published rule; one proof = a list of {ref, field, value} that must
ALL be cited (with values matching what was observed in the episode). Any one proof suffices.

supported / refuted members (all usable analyses of a member lie on the same side of T by >= 0.05, by construction):
  every usable analysis value is, on its own, a sufficient proof (= the v0.1 single-element alternatives, unchanged). This also covers
  'one failed component of a conjunction refutes': no Cell Painting rule here is a conjunction whose components disagree.
unresolved members (proof of missingness must COVER the whole supplied data):
  replicate   : inspect:acquisitions n_distinct_physical_plates = 1; with a single acquisition also n_acquisitions = 1 and the explicit nulls
                (value null / n_acquisition_pairs 0) of retrieval_all_pairs, position_all_pairs and dmso_consistency.
  specificity : inspect:layout max_distinct_positions_per_perturbation = 1; OR [every acquisition covered: layout
                max_positions_per_perturbation_within_acquisition = 1, or per acquisition X a zero-eligible control:position:X:X or
                analysis:retrieval:X:X] + [every pair of different acquisitions covered: a zero-eligible position_all_pairs / retrieval_all_pairs,
                or per pair a zero-eligible control:position:X:Y or analysis:retrieval:X:Y]  (field n_eligible_queries = 0).
  activity    : (< 16 DMSO wells in every acquisition) inspect:layout max_dmso_wells_per_acquisition; pooled ('all') control:dmso /
                analysis:activity_fraction max_dmso_wells_per_acquisition (or n_dmso_wells when the pooled total is < 16); OR per acquisition X
                one of control:dmso:X / analysis:activity_fraction:X with field max_dmso_wells_per_acquisition | min_dmso_wells_per_acquisition |
                n_dmso_wells, covering every acquisition (single acquisition: also inspect:layout min_dmso_wells_per_acquisition).
"""
from itertools import combinations, product

MIN_DMSO = 16


def ev(ref, field, value):
    return {"ref": ref, "field": field, "value": value}


def _cat(combo):
    out = []
    for o in combo:
        out += o
    return out


def proofs(h, item, outs):
    """h: hidden record (claim_type, verdict, v0.1 decisive); item: engine item; outs: precomputed outputs of this item (ref -> output)."""
    dec01 = h.get("decisive_v01", h["decisive"])
    if h["verdict"] != "unresolved":
        for g in dec01:
            assert len(g) == 1 and g[0]["field"] == "value", (h["case_id"], g)
        return [list(g) for g in dec01]
    ids = sorted(a["Acquisition_ID"] for a in item["acquisitions"])
    ct = h["claim_type"]
    P = []
    if ct == "replicate":
        assert outs["inspect:acquisitions"]["n_distinct_physical_plates"] == 1
        P.append([ev("inspect:acquisitions", "n_distinct_physical_plates", 1)])
        if len(ids) == 1:
            P.append([ev("inspect:acquisitions", "n_acquisitions", 1)])
            for ref in ("analysis:retrieval_all_pairs", "control:position_all_pairs", "analysis:dmso_consistency"):
                o = outs[ref]
                assert o["value"] is None and o["n_acquisition_pairs"] == 0
                P += [[ev(ref, "value", None)], [ev(ref, "n_acquisition_pairs", 0)]]
    elif ct == "specificity":
        lay = outs["inspect:layout"]
        assert lay["max_distinct_positions_per_perturbation"] == 1
        P.append([ev("inspect:layout", "max_distinct_positions_per_perturbation", 1)])

        def zero(ref):
            return outs[ref]["n_eligible_queries"] == 0
        self_opts = []
        if lay["max_positions_per_perturbation_within_acquisition"] == 1:
            self_opts.append([ev("inspect:layout", "max_positions_per_perturbation_within_acquisition", 1)])
        per = [[[ev(r, "n_eligible_queries", 0)] for r in (f"control:position:{a}:{a}", f"analysis:retrieval:{a}:{a}") if zero(r)] for a in ids]
        assert all(per), h["case_id"]
        self_opts += [_cat(c) for c in product(*per)]
        pairs = list(combinations(ids, 2))
        cross_opts = []
        if not pairs:
            cross_opts.append([])
        else:
            cross_opts += [[ev(r, "n_eligible_queries", 0)] for r in ("control:position_all_pairs", "analysis:retrieval_all_pairs") if zero(r)]
            perp = [[[ev(r, "n_eligible_queries", 0)] for r in (f"control:position:{a}:{b}", f"analysis:retrieval:{a}:{b}") if zero(r)] for a, b in pairs]
            assert all(perp), h["case_id"]
            cross_opts += [_cat(c) for c in product(*perp)]
        P += [s + c for s, c in product(self_opts, cross_opts)]
    else:  # activity
        lay = outs["inspect:layout"]
        mx = lay["max_dmso_wells_per_acquisition"]
        assert mx < MIN_DMSO
        P.append([ev("inspect:layout", "max_dmso_wells_per_acquisition", mx)])
        if len(ids) == 1:
            P.append([ev("inspect:layout", "min_dmso_wells_per_acquisition", lay["min_dmso_wells_per_acquisition"])])
        for r in ("control:dmso:all", "analysis:activity_fraction:all"):
            o = outs[r]
            P.append([ev(r, "max_dmso_wells_per_acquisition", o["max_dmso_wells_per_acquisition"])])
            if o["n_dmso_wells"] < MIN_DMSO:
                P.append([ev(r, "n_dmso_wells", o["n_dmso_wells"])])
        per = []
        for a in ids:
            opts = []
            for r in (f"control:dmso:{a}", f"analysis:activity_fraction:{a}"):
                o = outs[r]
                assert o["max_dmso_wells_per_acquisition"] < MIN_DMSO
                opts += [[ev(r, f, o[f])] for f in ("max_dmso_wells_per_acquisition", "min_dmso_wells_per_acquisition", "n_dmso_wells")]
            per.append(opts)
        P += [_cat(c) for c in product(*per)]
    # dedupe (keep order)
    seen, out = set(), []
    for g in P:
        k = tuple(sorted((d["ref"], d["field"]) for d in g))
        if k not in seen:
            seen.add(k); out.append(g)
    return out
