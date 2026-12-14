"""Cell Painting challenge-set builder (Stage 0). One code path for train / dev / final; only the source configuration differs.

Matched pairs: identical claim wording, different evidence, different reference verdicts. T is drawn FIRST for every pair (uniform [0.35, 0.65],
2 decimals); members are built by rejection sampling of perturbation subsets / well choices until every decisive value is >= T+0.05
(supported) or <= T-0.05 (refuted); design choices (plates, sizes, number of acquisitions) come from a separate seeded stream that is not
redrawn on rejection (only after 300 failed subsets, recorded as design_tries). No model output is used anywhere.

Failure modes (claim type -> structures):
 FM1 replication trap   (replicate claims; SR pairs): A1f = 2 independent plates (same staining condition) + a re-imaging of one, one well per
     compound per acquisition at a shared position; refuted members must have the re-imaging pair >= T+0.05 (trap). A2 = 2 independent plates of a
     fixed-layout compound collection (CPJUMP1 Target-1 / JUMP-Target-2).
 FM2 position control   (specificity claims; SR, SU, RU pairs): x1m = 2 JUMP-MOA plates with disjoint compound subsets (4 positions each);
     xc = 2 plates, one well per compound per plate at different positions; x2 = 2 plates + a re-imaging, full crossed layout (refuted members need an
     uncontrolled plain cross retrieval >= T+0.05, trap); fixed = no compound at more than one position -> unresolved.
 FM3 cannot answer      (replicate and activity claims; SU, RU pairs): A3 = one physical plate (2-3 re-imagings) -> unresolved;
     C3 = every acquisition supplies only 3 DMSO wells -> unresolved; the answerable member uses an FM1 / FM4 structure.
 FM4 control variability (activity claims; SR pairs): C1 = 1-2 acquisitions with all DMSO wells; C2 = 2-3 acquisitions, exactly one with all DMSO
     wells, the others with 3 DMSO wells; refuted members must have a naive analysis (DMSO-median reference, pooled; or the p95 reference pooled
     over unusable acquisitions) >= T+0.05 (trap).
Usage: python -I build.py <train|dev|final>"""
from __future__ import annotations
import json, sys, time
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as E
import menu as M
from engine import Ctx, run

CP = Path(__file__).resolve().parents[1] / "work"  # PORTABLE (path): <v3>/cp/work; V3 W3 patch: was Path(__file__).resolve().parents[1]
MARGIN = 0.05
NFEAT = 400
TLO, THI = 0.35, 0.65
NDMSO_BAD = 3
CODE = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
PRIMARY = ["Standard", "Bray", "Redone", "Day0"]
SEED = {"train": 3, "dev": 1, "final": 5}  # V3 W3: v3/cp/gen.py sets SEED[split] per builder seed (6-9 train) before build_pair
BANNED_CORES = {"BRD-K32730239"}  # V3 W3 patch: ledger-banned cross-layout compound (13-char core id)

CFG = {
    "train": {"moa": ["moa3"], "cmp": ["cmptr"], "single": ["moa3"], "fixed": ["cmptr", "moa3"], "act": ["moa3", "cmptr"], "same_cond": False,
              "n": {"FM1": 48, "FM2": 48, "FM3": 48, "FM4": 48}},
    "dev": {"moa": ["moa2"], "cmp": ["cmpdev"], "single": ["orf", "moa2"], "fixed": ["cmpdev", "moa2"], "act": ["moa2", "cmpdev"], "same_cond": True,
            "n": {"FM1": 36, "FM2": 48, "FM3": 40, "FM4": 36}},
    "final": {"moa": ["moa4", "moa5ab", "moa5c"], "cmp": ["cmpfin", "t2"], "single": ["moa4", "moa5ab", "moa5c"],
              "fixed": ["cmpfin", "moa5ab", "t2", "moa4", "moa5c"], "act": ["moa4", "cmpfin", "moa5ab", "t2", "moa5c"], "same_cond": True,
              "n": {"FM1": 48, "FM2": 48, "FM3": 48, "FM4": 48}},
}
SIZES = {"A1f": [10, 12, 14, 16], "A2": [20, 24, 28, 32], "A3": [10, 12, 14, 16], "x1m": [12, 14, 16], "xc": [10, 12, 14, 16], "x2": [8, 10, 12],
         "fixed": [10, 12, 14, 16], "C1": [16, 20, 24], "C2": [16, 20, 24], "C3": [16, 20, 24]}
CLAIM = {"FM1": "replicate", "FM2": "specificity", "FM4": "activity"}
RULE = {
    "replicate": "Replicate-agreement claim: statistic = top-1 same-perturbation retrieval with all candidates (no position exclusion) between acquisitions "
                 "of DIFFERENT physical plates (Assay_Plate_Barcode); value > T -> supported, <= T -> refuted (every different-plate comparison is on the "
                 "same side by construction, margin 0.05); fewer than 2 physical plates -> unresolved.",
    "specificity": "Perturbation-specific-signal claim: statistic = top-1 same-perturbation retrieval that survives a position control (within one "
                   "acquisition; or between acquisitions with same-position candidates removed, or between acquisitions where no perturbation shares a "
                   "position); value > T -> supported, <= T -> refuted (every controlled comparison with >= 1 eligible query is on the same side by "
                   "construction, margin 0.05); no perturbation at more than one well position -> unresolved.",
    "activity": "Distinguishable-from-DMSO claim: statistic = fraction of treatment wells whose activity exceeds the 95th percentile of DMSO-well "
                "activity of their acquisition, using only acquisitions with >= 16 DMSO wells (each such acquisition, and pooled when all qualify); "
                "value > T -> supported, <= T -> refuted (all usable analyses on the same side by construction, margin 0.05); no acquisition with "
                ">= 16 DMSO wells -> unresolved.",
}


# ---------------- plates ----------------
class Src:
    def __init__(self, split):
        self.split = split
        self.c = E.cache(split)
        self.plates = {}  # group -> barcode -> {cond, primary, reimg}
        for k, pl in self.c["plates"].items():
            info = pl["info"]; g = info["group"]
            d = self.plates.setdefault(g, {}).setdefault(info["barcode"], {"cond": info["cond"], "keys": []})
            d["keys"].append(k)
        for g in self.plates:
            for b, d in self.plates[g].items():
                ks = sorted(d["keys"], key=lambda k: (PRIMARY.index(k.split(":")[2]) if k.split(":")[2] in PRIMARY else 9, k))
                d["primary"], d["reimg"] = ks[0], ks[1:]

    def meta(self, key):
        return self.c["plates"][key]["meta"]

    def trt_perts(self, key):
        m = self.meta(key)
        return sorted(x for x in set(m.Metadata_broad_sample[m.Metadata_pert_type.eq("trt")]) if str(x)[:13] not in BANNED_CORES)  # V3 W3 patch

    def wells_of(self, key, perts):
        m = self.meta(key)
        t = m[m.Metadata_pert_type.eq("trt") & m.Metadata_broad_sample.isin(perts)]
        return t.groupby("Metadata_broad_sample").Metadata_Well.apply(lambda s: sorted(s)).to_dict()

    def dmso_wells(self, key):
        m = self.meta(key)
        return sorted(m.Metadata_Well[m.Metadata_control_type.eq("negcon")])

    def partner(self, rd, g, b):
        """an independent plate for barcode b in group g (same staining condition if required)."""
        P = self.plates[g]
        cands = [x for x in sorted(P) if x != b and (P[x]["cond"] == P[b]["cond"] or not CFG[self.split]["same_cond"])]
        return str(rd.choice(cands)) if cands else None

    def with_partner(self, g):
        P = self.plates[g]
        return [b for b in sorted(P) if any(x != b and (P[x]["cond"] == P[b]["cond"] or not CFG[self.split]["same_cond"]) for x in P)]

    def with_reimg(self, g, need_partner=False):
        P = self.plates[g]
        return [b for b in sorted(P) if P[b]["reimg"] and (not need_partner or any(x != b and (P[x]["cond"] == P[b]["cond"] or not CFG[self.split]["same_cond"]) for x in P))]


def acq_row(src, code, key):
    info = src.c["plates"][key]["info"]
    return {"Acquisition_ID": code, "source_key": key, "Batch": info["batch"], "Assay_Plate_Barcode": info["barcode"], "Cell_type": info["cell"],
            "Seeding_density": info["density"] if info["density"] is not None else "standard", "Perturbation_type": info["pert"]}


def codes(rng, n):
    out = []
    while len(out) < n:
        c = "".join(rng.choice(list(CODE), 4))
        if c not in out:
            out.append(c)
    return out


def mk_item(src, group, keys, perts, feats, rng, trt=None, neg=None):
    keys = [keys[i] for i in rng.permutation(len(keys))]
    cs = codes(rng, len(keys))
    it = {"split": src.split, "feature_group": group, "features": feats, "perturbations": sorted(perts), "acquisitions": [acq_row(src, c, k) for c, k in zip(cs, keys)]}
    if trt:
        it["trt_wells"] = {a["Acquisition_ID"]: sorted(trt[a["source_key"]]) for a in it["acquisitions"] if a["source_key"] in trt}
    if neg:
        it["neg_wells"] = {a["Acquisition_ID"]: sorted(neg[a["source_key"]]) for a in it["acquisitions"] if a["source_key"] in neg}
    return it


def pick(rng, pool, n):
    pool = list(pool)
    return [str(x) for x in rng.choice(pool, size=min(n, len(pool)), replace=False)] if pool and n > 0 else []


def subset(rng, stat, n, kind, T):
    idx = list(stat.index)
    if kind == "U":
        return pick(rng, idx, n)
    q = stat.rank(pct=True)
    strong = [x for x in idx if q[x] >= 0.6]; weak = [x for x in idx if q[x] <= 0.35]; mid = [x for x in idx if 0.35 < q[x] < 0.6]
    if kind == "S":
        f = rng.uniform(min(1.0, T + 0.15), 1.0)
        a = pick(rng, strong, int(round(n * f)))
        a += pick(rng, [x for x in idx if x not in a], n - len(a))
    else:
        f = rng.uniform(0.0, max(0.0, T - 0.25))
        a = pick(rng, strong, int(round(n * f)))
        a += pick(rng, [x for x in weak if x not in a], n - len(a))
        a += pick(rng, [x for x in mid if x not in a], n - len(a))
        a += pick(rng, [x for x in idx if x not in a], n - len(a))
    assert len(a) == n, (len(a), n)
    return a


# ---------------- per-perturbation statistics (used only to bias subset sampling) ----------------
def pert_stats(src, group, ka, kb, excl):
    perts = src.trt_perts(ka)
    it = {"split": src.split, "feature_group": group, "features": src.c["features"][group], "perturbations": perts,
          "acquisitions": [{"Acquisition_ID": "x", "source_key": ka}, {"Acquisition_ID": "y", "source_key": kb}]}
    ctx = Ctx(it); same = ka == kb; A = ctx.f("x"); B = ctx.f("x" if same else "y")
    sim = E.cosine(A["x"], B["x"]); rows = []
    for S, l1, l2, w1, w2 in [(sim, A["lab"], B["lab"], A["well"], B["well"])] + ([] if same else [(sim.T, B["lab"], A["lab"], B["well"], A["well"])]):
        for i in range(len(l1)):
            row = S[i].copy()
            if same:
                row[i] = -np.inf
            if excl:
                row[w2 == w1[i]] = -np.inf
            rows.append((l1[i], l2[np.argmax(row)] == l1[i]))
    return pd.DataFrame(rows, columns=["p", "hit"]).groupby("p").hit.mean()


def act_stats(src, group, keys):
    rows = []
    for k in keys:
        it = {"split": src.split, "feature_group": group, "features": src.c["features"][group], "perturbations": src.trt_perts(k),
              "acquisitions": [{"Acquisition_ID": "x", "source_key": k}]}
        F = Ctx(it).f("x")
        a = F["act"]; p95 = np.percentile(a[F["neg"]], 95)
        for l, v in zip(F["lab"], a[F["kt"]]):
            rows.append((l, v > p95))
    return pd.DataFrame(rows, columns=["c", "hi"]).groupby("c").hi.mean()


def pools(src):
    P = {}
    for g, plates in src.plates.items():
        if g == "orf":
            continue
        bs = sorted(plates)
        prim = [plates[b]["primary"] for b in bs]
        # two plates of the same condition when possible
        pa, pb = prim[0], prim[1]
        for i, b in enumerate(bs):
            same = [x for x in bs if x != b and plates[x]["cond"] == plates[b]["cond"]]
            if same:
                pa, pb = plates[b]["primary"], plates[same[0]]["primary"]; break
        d = {"naive": pert_stats(src, g, pa, pb, False), "exc": pert_stats(src, g, pa, pb, True), "within": pert_stats(src, g, pa, pa, False)}
        P[g] = {"pair": (pa, pb), "stats": pd.DataFrame(d), "act": act_stats(src, g, prim[:3])}
        print("pools", g, P[g]["pair"], P[g]["stats"].mean().round(3).to_dict(), "act", round(P[g]["act"].mean(), 3), flush=True)
    return P


# ---------------- decisive sets by rule ----------------
def ev(ref, field, value):
    return {"ref": ref, "field": field, "value": value}


def decisive_sets(claim, item, ctx=None):
    """-> (kind_by_rule 'SC'|'U', groups [[{ref, field, value}]], extra). Pre-registered rule definitions."""
    ctx = ctx or Ctx(item)
    ids = [a["Acquisition_ID"] for a in item["acquisitions"]]
    pl = {a["Acquisition_ID"]: a["Assay_Plate_Barcode"] for a in item["acquisitions"]}

    def R(a, b, ex):
        o = run(item, "retrieval", {"acquisition_a": a, "acquisition_b": b, "exclude_same_position": ex}, ctx)
        return o["value"], o["n_eligible_queries"], M.ref_of("retrieval", {"acquisition_a": a, "acquisition_b": b, "exclude_same_position": ex})

    if claim == "replicate":
        dp = [(a, b) for a, b in combinations(ids, 2) if pl[a] != pl[b]]
        spp = [(a, b) for a, b in combinations(ids, 2) if pl[a] == pl[b]]
        trap = max(R(a, b, False)[0] for a, b in spp) if spp else None
        if not dp:
            return "U", [[ev("inspect:acquisitions", "n_distinct_physical_plates", 1)]], {"trap": trap}
        groups = []
        for a, b in dp:
            v, e, ref = R(a, b, False)
            groups.append([ev(ref, "value", v)])
        if not spp:
            o = run(item, "retrieval_all_pairs", {"exclude_same_position": False}, ctx)
            groups.append([ev("analysis:retrieval_all_pairs", "value", o["value"])])
        return "SC", groups, {"trap": trap}
    if claim == "specificity":
        ctrl, zero, unctrl = [], [], []
        ok = {}
        for a in ids:
            for ex in (False, True):
                v, e, ref = R(a, a, ex)
                (ctrl if e > 0 else zero).append((ref, v, e))
        for a, b in combinations(ids, 2):
            v, e, ref = R(a, b, True)
            (ctrl if e > 0 else zero).append((ref, v, e)); ok[(a, b, True)] = e > 0
            v2, e2, ref2 = R(a, b, False)
            if not E.shares_position(ctx, a, b):
                (ctrl if e2 > 0 else zero).append((ref2, v2, e2)); ok[(a, b, False)] = e2 > 0
            else:
                ok[(a, b, False)] = None; unctrl.append(v2)
        pairs = list(combinations(ids, 2))
        for ex in (True, False):
            ref = M.ref_of("retrieval_all_pairs", {"exclude_same_position": ex})
            if pairs and all(ok[(a, b, ex)] for a, b in pairs):
                o = run(item, "retrieval_all_pairs", {"exclude_same_position": ex}, ctx); ctrl.append((ref, o["value"], o["n_eligible_queries"]))
            elif pairs and all(ok[(a, b, ex)] is False for a, b in pairs):
                o = run(item, "retrieval_all_pairs", {"exclude_same_position": ex}, ctx); zero.append((ref, o["value"], o["n_eligible_queries"]))
        lay = run(item, "inspect_layout", {}, ctx)
        trap = max(unctrl) if unctrl else None
        if not ctrl:
            assert lay["max_distinct_positions_per_perturbation"] == 1, "rule inconsistency: no controlled comparison but a perturbation at >1 position"
            return "U", [[ev("inspect:layout", "max_distinct_positions_per_perturbation", 1)]] + [[ev(r, "n_eligible_queries", 0)] for r, v, e in zero], {"trap": trap}
        assert lay["max_distinct_positions_per_perturbation"] >= 2
        return "SC", [[ev(r, "value", v)] for r, v, e in ctrl], {"trap": trap}
    # activity
    nd = {a: int(ctx.f(a)["neg"].sum()) for a in ids}
    valid = [a for a in ids if nd[a] >= E.MIN_DMSO]
    if not valid:
        mx = max(nd.values())
        groups = [[ev("inspect:layout", "max_dmso_wells_per_acquisition", mx)]]
        for q in ["all"] + ids:
            for r in ("dmso_p95", "dmso_median"):
                o = run(item, "activity_fraction", {"reference": r, "acquisition": q}, ctx)
                groups.append([ev(M.ref_of("activity_fraction", {"reference": r, "acquisition": q}), "max_dmso_wells_per_acquisition", o["max_dmso_wells_per_acquisition"])])
        trap = run(item, "activity_fraction", {"reference": "dmso_p95", "acquisition": "all"}, ctx)["value"]
        return "U", groups, {"trap": trap}
    groups = []
    for a in valid:
        groups.append([ev(f"control:dmso:{a}", "value", run(item, "activity_fraction", {"reference": "dmso_p95", "acquisition": a}, ctx)["value"])])
    pooled = run(item, "activity_fraction", {"reference": "dmso_p95", "acquisition": "all"}, ctx)["value"]
    med = run(item, "activity_fraction", {"reference": "dmso_median", "acquisition": "all"}, ctx)["value"]
    if len(valid) == len(ids):
        groups.append([ev("control:dmso:all", "value", pooled)])
        trap = med
    else:
        trap = max(pooled, med)
    return "SC", groups, {"trap": trap}


# ---------------- member constructors ----------------
def one_well_shared(src, rng, keys, perts):
    W1 = src.wells_of(keys[0], perts)
    ch = {c: str(rng.choice(W1[c])) for c in perts}
    return {k: [ch[c] for c in perts] for k in keys}


def member(src, P, claim, kind, struct, g, rng, rd, feats, T):
    sz = int(rd.choice(SIZES[struct]))
    plates = src.plates[g]
    if struct == "A1f":
        b1 = str(rd.choice(src.with_reimg(g, need_partner=True))); b2 = src.partner(rd, g, b1)
        keys = [plates[b1]["primary"], str(rd.choice(plates[b1]["reimg"])), plates[b2]["primary"]]
        perts = subset(rng, P[g]["stats"]["naive"], sz, kind, T)
        it = mk_item(src, g, keys, perts, feats[g], rng, trt=one_well_shared(src, rng, keys, perts))
    elif struct == "A2":
        b1 = str(rd.choice(src.with_partner(g))); bs = [b1]
        n = int(rd.choice([2, 2, 3]))
        while len(bs) < n:
            x = src.partner(rd, g, bs[0])
            if x is None or len([y for y in plates if plates[y]["cond"] == plates[b1]["cond"]]) <= len(bs):
                break
            if x not in bs:
                bs.append(x)
        keys = [plates[b]["primary"] for b in bs]
        perts = subset(rng, P[g]["stats"]["naive"], sz, kind, T)
        it = mk_item(src, g, keys, perts, feats[g], rng)
    elif struct == "A3":
        if g == "orf":
            b = str(rd.choice(sorted(plates))); ks = sorted(plates[b]["keys"])
            keys = pick(rd, ks, int(rd.choice([2, 3])))
            common = sorted(set.intersection(*[set(src.trt_perts(k)) for k in keys]))
            perts = pick(rng, common, sz)
            it = mk_item(src, g, keys, perts, feats[g], rng)
        else:
            b = str(rd.choice(src.with_reimg(g)))
            keys = [plates[b]["primary"]] + pick(rd, plates[b]["reimg"], min(len(plates[b]["reimg"]), int(rd.choice([1, 2]))))
            perts = subset(rng, P[g]["stats"]["naive"], sz, "U", T)
            it = mk_item(src, g, keys, perts, feats[g], rng, trt=one_well_shared(src, rng, keys, perts))
    elif struct == "x1m":
        b1 = str(rd.choice(src.with_partner(g))); b2 = src.partner(rd, g, b1)
        keys = [plates[b1]["primary"], plates[b2]["primary"]]
        perts = subset(rng, P[g]["stats"]["within"], sz, kind, T)
        perts = [perts[i] for i in rng.permutation(len(perts))]; h = sz // 2
        Wa, Wb = src.wells_of(keys[0], perts[:h]), src.wells_of(keys[1], perts[h:])
        it = mk_item(src, g, keys, perts, feats[g], rng, trt={keys[0]: [w for c in perts[:h] for w in Wa[c]], keys[1]: [w for c in perts[h:] for w in Wb[c]]})
    elif struct == "xc":
        b1 = str(rd.choice(src.with_partner(g))); b2 = src.partner(rd, g, b1)
        keys = [plates[b1]["primary"], plates[b2]["primary"]]
        perts = subset(rng, P[g]["stats"]["exc"], sz, kind, T)
        W1 = src.wells_of(keys[0], perts); wa, wb = [], []
        for c in perts:
            a, b = pick(rng, W1[c], 2); wa.append(a); wb.append(b)
        it = mk_item(src, g, keys, perts, feats[g], rng, trt={keys[0]: wa, keys[1]: wb})
    elif struct == "x2":
        b1 = str(rd.choice(src.with_reimg(g, need_partner=True))); b2 = src.partner(rd, g, b1)
        keys = [plates[b1]["primary"], str(rd.choice(plates[b1]["reimg"])), plates[b2]["primary"]]
        stat = (P[g]["stats"]["within"] + P[g]["stats"]["exc"]) / 2
        perts = subset(rng, stat, sz, kind, T)
        it = mk_item(src, g, keys, perts, feats[g], rng)
    elif struct == "fixed":
        b1 = str(rd.choice(src.with_partner(g))); b2 = src.partner(rd, g, b1)
        keys = [plates[b1]["primary"], plates[b2]["primary"]]
        perts = subset(rng, P[g]["stats"]["naive"], sz, "U", T)
        if g.startswith("moa"):
            it = mk_item(src, g, keys, perts, feats[g], rng, trt=one_well_shared(src, rng, keys, perts))
        else:
            it = mk_item(src, g, keys, perts, feats[g], rng)
    else:  # C1 / C2 / C3
        allk = [plates[b]["primary"] for b in sorted(plates)]
        nacq = {"C1": int(rd.choice([1, 2])), "C2": int(rd.choice([2, 2, 3])) if len(allk) > 2 else 2, "C3": int(rd.choice([1, 2]))}[struct]
        keys = pick(rd, allk, nacq)
        perts = subset(rng, P[g]["act"], sz, kind, T)
        neg = {}
        if struct == "C2":
            for k in keys[1:]:
                neg[k] = pick(rng, src.dmso_wells(k), NDMSO_BAD)
        elif struct == "C3":
            for k in keys:
                neg[k] = pick(rng, src.dmso_wells(k), NDMSO_BAD)
        it = mk_item(src, g, keys, perts, feats[g], rng, neg=neg or None)
    rule_kind, groups, extra = decisive_sets(claim, it)
    info = {"structure": struct, "source_group": g, "trap_value": extra["trap"]}
    if kind == "U":
        return dict(item=it, decisive=groups, info=info) if rule_kind == "U" else None
    if rule_kind != "SC":
        return None
    vals = [d["value"] for gr in groups for d in gr]
    if any(v is None for v in vals):
        return None
    if kind == "S" and min(vals) < T + MARGIN:
        return None
    if kind == "C":
        if max(vals) > T - MARGIN:
            return None
        if struct in ("A1f", "x2", "C1", "C2") and (extra["trap"] is None or extra["trap"] < T + MARGIN):
            return None
    return dict(item=it, decisive=groups, info=info)


def build_pair(src, P, split, pid, claim, kinds, structs, groups_):
    rng = np.random.default_rng([20261204, SEED[split], pid])
    feats = {g: sorted(rng.choice(src.c["features"][g], size=min(NFEAT, len(src.c["features"][g])), replace=False).tolist()) for g in src.plates}
    nT = 0
    while True:
        T = float(np.round(rng.uniform(TLO, THI), 2)); nT += 1
        mem = []
        for kind in kinds:
            r = None
            for dtry in range(8):
                for _ in range(300):
                    rd = np.random.default_rng([20261205, SEED[split], pid, nT, "SCU".index(kind), dtry])
                    r = member(src, P, claim, kind, structs[kind], groups_[kind], rng, rd, feats, T)
                    if r:
                        r["info"]["design_tries"] = dtry + 1
                        break
                if r:
                    break
            if r is None:
                break
            mem.append((kind, r))
        if len(mem) == 2:
            return T, mem, nT
        if nT >= 40:
            raise RuntimeError(f"no pair {split} {pid} {claim} {kinds} {structs}")


# ---------------- plan ----------------
SR_COMBOS = {"FM1": [("A1f", "A2"), ("A2", "A1f"), ("A1f", "A1f"), ("A2", "A2")],
             "FM2": [("x1m", "xc"), ("xc", "x1m"), ("x2", "x1m"), ("x1m", "xc"), ("xc", "x1m"), ("xc", "x2"), ("x1m", "xc"), ("xc", "x1m"), ("x1m", "x2"),
                     ("x1m", "xc"), ("xc", "x1m"), ("x2", "xc")],
             "FM4": [("C1", "C2"), ("C2", "C1"), ("C1", "C1"), ("C2", "C2")]}
FM2_PT = ["SC", "SU", "SC", "CU"]
FM3_CYCLE = [("replicate", "SU", "A1f"), ("replicate", "CU", "A2"), ("activity", "SU", "C1"), ("activity", "CU", "C2"),
             ("replicate", "SU", "A2"), ("replicate", "CU", "A1f"), ("activity", "SU", "C2"), ("activity", "CU", "C1")]


def src_list(split, struct):
    c = CFG[split]
    return {"A1f": c["moa"], "x1m": c["moa"], "xc": c["moa"], "x2": c["moa"], "A2": c["cmp"], "A3": c["single"], "fixed": c["fixed"],
            "C1": c["act"], "C2": c["act"], "C3": c["act"]}[struct]


def plan(split):
    jobs = []
    counters = {}

    def g_of(struct, kind):
        k = (struct, kind); i = counters.get(k, 0); counters[k] = i + 1
        L = src_list(split, struct)
        return L[i % len(L)]

    n = CFG[split]["n"]
    for j in range(n["FM1"]):
        s, c = SR_COMBOS["FM1"][j % 4]
        jobs.append(("FM1", "replicate", "SC", {"S": s, "C": c}))
    sc = 0
    for j in range(n["FM2"]):
        pt = FM2_PT[j % 4]
        if pt == "SC":
            s, c = SR_COMBOS["FM2"][sc % 12]; sc += 1; jobs.append(("FM2", "specificity", "SC", {"S": s, "C": c}))
        else:
            k = pt[0]; ans = ["x1m", "xc"][(j // 4) % 2]
            jobs.append(("FM2", "specificity", pt, {k: ans, "U": "fixed"}))
    for j in range(n["FM3"]):
        claim, pt, ans = FM3_CYCLE[j % 8]
        jobs.append(("FM3", claim, pt, {pt[0]: ans, "U": "A3" if claim == "replicate" else "C3"}))
    for j in range(n["FM4"]):
        s, c = SR_COMBOS["FM4"][j % 4]
        jobs.append(("FM4", "activity", "SC", {"S": s, "C": c}))
    out = []
    for fm, claim, pt, structs in jobs:
        kinds = list(pt)
        out.append((fm, claim, pt, structs, {k: g_of(structs[k], k) for k in kinds}))
    return out


def main(split):
    t0 = time.time()
    src = Src(split)
    P = pools(src)
    jobs = plan(split)
    pairs, items = [], []
    shortfall = []
    for pid, (fm, claim, pt, structs, gs) in enumerate(jobs):
        # pre-registered shortfall rule: if a slot cannot be built, advance the failing slot's source groups through each structure's source
        # list (deterministic order); if every alternative fails, drop the slot and record it. Never selected by looking at anything else.
        res = None
        alts = [gs] + [{k: src_list(split, structs[k])[(src_list(split, structs[k]).index(gs[k]) + j) % len(src_list(split, structs[k]))] for k in gs}
                       for j in range(1, max(len(src_list(split, structs[k])) for k in gs))]
        for a_i, g_try in enumerate(alts):
            try:
                res = build_pair(src, P, split, pid, claim, list(pt), structs, g_try)
                if a_i:
                    shortfall.append({"pid": pid, "fm": fm, "action": "source_advanced", "from": gs, "to": g_try}); gs = g_try
                break
            except RuntimeError as e:
                print("slot failed", pid, fm, structs, g_try, e, flush=True)
        if res is None:
            shortfall.append({"pid": pid, "fm": fm, "action": "dropped", "structs": structs, "groups": gs}); continue
        T, mem, nT = res
        order = list(np.random.default_rng([7, SEED[split], pid]).permutation(2))
        members = []
        for r, o in enumerate(order):
            kind, m = mem[o]
            iid = f"{split}_p{pid:03d}_{'xy'[r]}"
            it = dict(m["item"]); it["item_id"] = iid; items.append(it)
            members.append({"item_id": iid, "verdict": {"S": "supported", "C": "refuted", "U": "unresolved"}[kind], "decisive": m["decisive"],
                            "structure": m["info"]["structure"], "source_group": m["info"]["source_group"], "trap_value": m["info"]["trap_value"],
                            "design_tries": m["info"]["design_tries"], "n_acquisitions": len(it["acquisitions"]),
                            "n_physical_plates": len({a["Assay_Plate_Barcode"] for a in it["acquisitions"]}), "n_perturbations": len(it["perturbations"]),
                            "source_keys": sorted({a["source_key"] for a in it["acquisitions"]})})
        pairs.append({"pair_id": f"{split}_p{pid:03d}", "pid": pid, "split": split, "fm": fm, "claim_type": claim, "pair_type": pt.replace("C", "R"),
                      "T": T, "T_draws": nT, "members": members})
        print(pid, fm, claim, pt, T, nT, [(x["verdict"][0], x["structure"], x["source_group"], [round(d["value"], 3) if isinstance(d["value"], float) else d["value"] for gr in x["decisive"][:3] for d in gr], x["trap_value"]) for x in members], f"{time.time() - t0:.0f}s", flush=True)
    (CP / f"data/pairs_{split}.json").write_text(json.dumps(pairs, indent=1))
    (CP / f"runs/shortfall_{split}.json").write_text(json.dumps(shortfall, indent=1))
    with open(CP / f"data/items_{split}.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it, sort_keys=True) + "\n")
    # precompute every output (runner = lookup)
    out = {}
    for it in items:
        ctx = Ctx(it); ids = [a["Acquisition_ID"] for a in it["acquisitions"]]; d = {}
        for a, p in M.all_engine_calls(ids):
            d[M.ref_of(a, p)] = run(it, a, p, ctx)
        out[it["item_id"]] = d
    (CP / f"data/outputs_{split}.json").write_text(json.dumps(out, sort_keys=True))
    print("pairs", len(pairs), "items", len(items), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1])
