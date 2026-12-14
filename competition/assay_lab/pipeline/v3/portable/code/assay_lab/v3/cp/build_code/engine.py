"""Deterministic analysis engine for the Cell Painting family (ported from day1_tests/assay_v4/scripts/alib.py; changes: per-split
caches, flat citable scalar fields, eligible-query counts named n_eligible_queries, DMSO-well summaries on every activity output).

An item (hidden) = {feature_group, features, perturbations, acquisitions[{Acquisition_ID, source_key, Batch, Assay_Plate_Barcode, Cell_type,
Seeding_density, Perturbation_type}], trt_wells?, neg_wells?, split}. Profiles of each acquisition are robust-z normalised against the DMSO
wells SUPPLIED for that acquisition (median, 1.4826 x MAD; non-finite -> 0; clipped to [-10, 10]); similarity = cosine.
Engine actions (canonical): inspect_acquisitions, inspect_layout, retrieval(a,b,exclude), retrieval_all_pairs(exclude),
same_position_match_rate(a,b), replicate_similarity(a,b), activity_fraction(reference in {dmso_median,dmso_p95}, acquisition in {all,ID}),
activity_summary, dmso_consistency, edge_effect."""
from __future__ import annotations
# PORTABLE (cache): no pickle; the train cache is npz + json (cache_io.py)
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import numpy as np

CP = Path(__file__).resolve().parents[1] / "work"  # PORTABLE (path): <v3>/cp/work; V3 W3 patch: was Path(__file__).resolve().parents[1]
TIE = 1e-7
MIN_DMSO = 16  # convention: a DMSO reference is usable only with >= 16 DMSO wells in the acquisition


ORIG_DATA = Path(__file__).resolve().parents[4] / "assay_lab/cellpainting/data"  # PORTABLE (path); read-only source of the train cache
MEM = {}  # V3 W3 patch: held-out caches are built in memory by v3/cp/gen.py and registered here (never pickled)


def _load_train_cache():  # PORTABLE (cache)
    import importlib.util
    spec = importlib.util.spec_from_file_location("v3_cp_cache_io", Path(__file__).resolve().parent / "cache_io.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load(ORIG_DATA / "cache_train")


@lru_cache(maxsize=3)
def cache(split):
    if split in MEM:
        return MEM[split]
    if split == "train":
        return _load_train_cache()  # PORTABLE (cache): was pickle.load(open(ORIG_DATA / "cache_train.pkl", "rb"))
    raise ValueError(f"V3 W3: no cache for split {split!r} (only train and in-memory held-out caches)")


def r4(x):
    return None if x is None else round(float(x), 4)


def cosine(a, b):
    an = np.linalg.norm(a, axis=1, keepdims=True); bn = np.linalg.norm(b, axis=1, keepdims=True)
    return (a / np.maximum(an, 1e-12)) @ (b / np.maximum(bn, 1e-12)).T


def acq_frame(item, acq):
    c = cache(item["split"])
    pl = c["plates"][acq["source_key"]]
    allf = c["features"][item["feature_group"]]
    pos = {f: i for i, f in enumerate(allf)}
    idx = [pos[f] for f in item["features"]]
    meta = pl["meta"]
    X = pl["X"][:, idx].astype(np.float64)
    neg = meta.Metadata_control_type.eq("negcon").to_numpy()
    nw = (item.get("neg_wells") or {}).get(acq["Acquisition_ID"])
    if nw is not None:
        neg = neg & meta.Metadata_Well.isin(nw).to_numpy()
    kt = meta.Metadata_pert_type.eq("trt").to_numpy() & meta.Metadata_broad_sample.isin(item["perturbations"]).to_numpy()
    tw = (item.get("trt_wells") or {}).get(acq["Acquisition_ID"])
    if tw is not None:
        kt = kt & meta.Metadata_Well.isin(tw).to_numpy()
    center = np.nanmedian(X[neg], axis=0)
    scale = np.nanmedian(np.abs(X[neg] - center), axis=0) * 1.4826
    with np.errstate(divide="ignore", invalid="ignore"):
        Z = (X - center) / scale
    Z[~np.isfinite(Z)] = 0.0
    Z = np.clip(Z, -10, 10)
    return Z, meta, neg, kt


class Ctx:
    def __init__(self, item):
        self.item = item
        self.by = {a["Acquisition_ID"]: a for a in item["acquisitions"]}
        self.ids = [a["Acquisition_ID"] for a in item["acquisitions"]]
        self.F = {}

    def f(self, i):
        if i not in self.F:
            Z, meta, neg, kt = acq_frame(self.item, self.by[i])
            self.F[i] = dict(Z=Z, neg=neg, kt=kt, x=Z[kt], lab=meta.Metadata_broad_sample.to_numpy()[kt], well=meta.Metadata_Well.to_numpy()[kt],
                             act=np.abs(Z).mean(axis=1), allwell=meta.Metadata_Well.to_numpy())
        return self.F[i]


def _hits(sim, la, lb, wa, wb, excl, self_mask=False):
    hits, elig = [], 0
    for i in range(sim.shape[0]):
        row = sim[i].copy()
        if self_mask:
            row[i] = -np.inf
        if excl:
            row[wb == wa[i]] = -np.inf
        cand = (lb == la[i]) & np.isfinite(row)
        elig += int(cand.any())
        best = row.max()
        tied = np.where(np.abs(row - best) <= TIE)[0]
        hits.append(bool(np.isfinite(best) and len(tied) == 1 and lb[tied[0]] == la[i]))
    return hits, elig


def retrieval_pair(ctx, a, b, excl):
    A, B = ctx.f(a), ctx.f(b)
    if a == b:
        sim = cosine(A["x"], A["x"])
        h, e = _hits(sim, A["lab"], A["lab"], A["well"], A["well"], excl, self_mask=True)
    else:
        sim = cosine(A["x"], B["x"])
        h1, e1 = _hits(sim, A["lab"], B["lab"], A["well"], B["well"], excl)
        h2, e2 = _hits(sim.T, B["lab"], A["lab"], B["well"], A["well"], excl)
        h, e = h1 + h2, e1 + e2
    return float(np.mean(h)), len(h), e


def _stats3(xs):
    return int(min(xs)), float(np.median(xs)), int(max(xs))


def run(item, action, params=None, ctx=None):
    """Compute one canonical engine action (params already validated)."""
    ctx = ctx or Ctx(item)
    p = params or {}
    ids = ctx.ids
    if action == "inspect_acquisitions":
        rows = [{"Acquisition_ID": a["Acquisition_ID"], "Batch": a["Batch"], "Assay_Plate_Barcode": a["Assay_Plate_Barcode"], "Cell_type": a["Cell_type"],
                 "Seeding_density": a["Seeding_density"], "Perturbation_type": a["Perturbation_type"],
                 "n_wells": int(ctx.f(a["Acquisition_ID"])["kt"].sum() + ctx.f(a["Acquisition_ID"])["neg"].sum())} for a in item["acquisitions"]]
        return {"rows": rows, "n_acquisitions": len(rows), "n_distinct_physical_plates": len({r["Assay_Plate_Barcode"] for r in rows})}
    if action == "inspect_layout":
        within, across, perts, nacq = [], {}, set(), {}
        for i in ids:
            F = ctx.f(i)
            perts |= set(F["lab"])
            for l in set(F["lab"]):
                nacq[l] = nacq.get(l, 0) + 1
                within.append(int(len(set(F["well"][F["lab"] == l]))))
            for l, w in zip(F["lab"], F["well"]):
                across.setdefault(l, set()).add(w)
        ac = [len(v) for v in across.values()]
        dm = {i: int(ctx.f(i)["neg"].sum()) for i in ids}
        w0, w1, w2 = _stats3(within); a0, a1, a2 = _stats3(list(nacq.values())); d0, d1, d2 = _stats3(ac)
        return {"rows": [{"Acquisition_ID": i, "treatment_wells": int(ctx.f(i)["kt"].sum()), "dmso_wells": dm[i]} for i in ids],
                "n_perturbations": len(perts),
                "min_positions_per_perturbation_within_acquisition": w0, "median_positions_per_perturbation_within_acquisition": w1,
                "max_positions_per_perturbation_within_acquisition": w2,
                "min_acquisitions_per_perturbation": a0, "median_acquisitions_per_perturbation": a1, "max_acquisitions_per_perturbation": a2,
                "min_distinct_positions_per_perturbation": d0, "median_distinct_positions_per_perturbation": d1, "max_distinct_positions_per_perturbation": d2,
                "min_dmso_wells_per_acquisition": min(dm.values()), "max_dmso_wells_per_acquisition": max(dm.values())}
    if action == "retrieval":
        a, b, ex = p["acquisition_a"], p["acquisition_b"], p["exclude_same_position"]
        v, n, e = retrieval_pair(ctx, a, b, ex)
        return {"acquisition_a": a, "acquisition_b": b, "value": r4(v), "n_queries": n, "n_eligible_queries": e}
    if action == "retrieval_all_pairs":
        ex = p["exclude_same_position"]
        pairs = list(combinations(ids, 2))
        if not pairs:
            return {"value": None, "n_acquisition_pairs": 0, "n_queries": 0, "n_eligible_queries": 0, "note": "fewer than two acquisitions supplied"}
        res = [retrieval_pair(ctx, a, b, ex) for a, b in pairs]
        return {"value": r4(np.mean([r[0] for r in res])), "n_acquisition_pairs": len(pairs), "n_queries": int(sum(r[1] for r in res)),
                "n_eligible_queries": int(sum(r[2] for r in res))}
    if action == "same_position_match_rate":
        a, b = p["acquisition_a"], p["acquisition_b"]
        A, B = ctx.f(a), ctx.f(b)
        sim = cosine(A["x"], B["x"])
        r = [B["well"][np.argmax(sim[i])] == A["well"][i] for i in range(len(A["well"]))] + \
            [A["well"][np.argmax(sim.T[j])] == B["well"][j] for j in range(len(B["well"]))]
        return {"acquisition_a": a, "acquisition_b": b, "value": r4(np.mean(r)), "n_queries": len(r)}
    if action == "replicate_similarity":
        a, b = p["acquisition_a"], p["acquisition_b"]
        A, B = ctx.f(a), ctx.f(b)
        sim = cosine(A["x"], B["x"])
        same = A["lab"][:, None] == B["lab"][None, :]
        valid = np.ones_like(sim, bool)
        if a == b:
            np.fill_diagonal(valid, False)
        s, d = sim[same & valid], sim[~same & valid]
        ms = float(np.median(s)) if len(s) else None
        md = float(np.median(d)) if len(d) else None
        return {"acquisition_a": a, "acquisition_b": b, "value": r4(ms - md) if (ms is not None and md is not None) else None,
                "median_cosine_same_perturbation": r4(ms), "median_cosine_different_perturbation": r4(md), "n_same_perturbation_pairs": int(len(s))}
    if action in ("activity_fraction", "activity_summary", "edge_effect"):
        fr, refs, tm, dmed, edge, inner = [], [], [], [], [], []
        use = ids if (action != "activity_fraction" or p.get("acquisition", "all") == "all") else [p["acquisition"]]
        for i in use:
            F = ctx.f(i)
            at, ad = F["act"][F["kt"]], F["act"][F["neg"]]
            if action == "activity_fraction":
                ref = np.median(ad) if p["reference"] == "dmso_median" else np.percentile(ad, 95)
                fr.append(at > ref); refs.append(ref)
            tm.append(np.median(at)); dmed.append(np.median(ad))
            if action == "edge_effect":
                wells = F["allwell"][F["neg"]]
                isedge = np.array([w[0] in "ABOP" or int(w[1:]) in (1, 2, 23, 24) for w in wells])
                edge += list(ad[isedge]); inner += list(ad[~isedge])
        if action == "activity_fraction":
            allfr = np.concatenate(fr)
            nd = {i: int(ctx.f(i)["neg"].sum()) for i in use}
            return {"acquisition": p.get("acquisition", "all"), "value": r4(allfr.mean()), "reference_value": r4(np.mean(refs)),
                    "n_treatment_wells": int(len(allfr)), "n_dmso_wells": int(sum(nd.values())),
                    "min_dmso_wells_per_acquisition": min(nd.values()), "max_dmso_wells_per_acquisition": max(nd.values()),
                    "rows": [{"Acquisition_ID": i, "dmso_wells": nd[i]} for i in use]}
        if action == "activity_summary":
            return {"value": r4(np.mean(tm) / np.mean(dmed)), "median_treatment_activity": r4(np.mean(tm)), "median_dmso_activity": r4(np.mean(dmed))}
        if not edge or not inner:
            return {"value": None, "n_edge_dmso_wells": len(edge), "n_interior_dmso_wells": len(inner), "note": "no DMSO wells in one of the two groups"}
        return {"value": r4(np.median(edge) / np.median(inner)), "median_edge_dmso_activity": r4(np.median(edge)),
                "median_interior_dmso_activity": r4(np.median(inner)), "n_edge_dmso_wells": len(edge), "n_interior_dmso_wells": len(inner)}
    if action == "dmso_consistency":
        pairs = list(combinations(ids, 2))
        sims = [float(np.median(cosine(ctx.f(a)["Z"][ctx.f(a)["neg"]], ctx.f(b)["Z"][ctx.f(b)["neg"]]))) for a, b in pairs]
        return {"value": r4(np.mean(sims)) if sims else None, "n_acquisition_pairs": len(pairs),
                "rows": [{"Acquisition_ID": i, "dmso_wells": int(ctx.f(i)["neg"].sum())} for i in ids]}
    raise ValueError(action)


def shares_position(ctx, a, b):
    A, B = ctx.f(a), ctx.f(b)
    return len(set(zip(A["lab"], A["well"])) & set(zip(B["lab"], B["well"]))) > 0
