"""V3 v2-family generator library (W4). Started from a copy of assay_lab/v2/code/gen.py (frozen); the v2 build_* functions (which read
v2 data, including the guard-denied canon_cp.json) are replaced by V3 builders over the V3 canons in v3/v2/data. Kept from v2: dose text
(dtext/g3), pick_T, TERMS, clause/rule wording (now registry ids in wording.py), description layout, G.evaluate semantics.

Changes against the known v2 shortcuts (DESIGN_V3 G7):
  * every claim parameter (condition, dose, cmp, threshold, stat, min_n, delta, eps, site, term) is drawn from ONE distribution for all
    three verdicts; an unresolved claim keeps a "shadow" threshold computed from real data, then the table is edited so the claimed
    condition is missing (dropped dose / line / agent / site / plate, or too few replicates);
  * unresolved doses are real tested doses of the series (no fixed 12-value list); unresolved multi-center items use any site;
    REPLICATE / TREND targets never sit on Center 2 (one replicate per condition there, so it could only ever be unresolved);
  * random non-target cells are also dropped / thinned, so missing rows and short replicate sets are not unresolved-only.
"""
from __future__ import annotations

import json
import math
import random
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grammar as G  # noqa: E402
import wording as W  # noqa: E402
from engine import BUDGET, MAX_ACTIONS, sig, fmt  # noqa: E402
from prompt import first_prompt  # noqa: E402

V2V3 = HERE.parent
DATA = V2V3 / "data"


class Retry(Exception):
    pass


# ------------------------------------------------------------------ text helpers (v2)
def g3(x):
    return f"{sig(x, 3):.6g}"


def dtext(d, rng, prefer=None):
    """Dose text, mixing units (uM / nM) so the reader must convert (v2)."""
    use_nm = (prefer == "nM") or (prefer is None and (d < 0.1 or rng.random() < 0.35))
    return f"{g3(d * 1000)} nM" if use_nm else f"{g3(d)} µM"


def tnum(T):
    return fmt(T)


def logdist(d, doses):
    return min(abs(math.log10(d / x)) for x in doses) if doses else 9.9


def near_miss(d, doses):
    return any(0.0043 < abs(math.log10(d / x)) < 0.15 for x in doses)


def pick_T(x, cmp, verdict, margin, rng, decimals=2):
    """v2 pick_T: a threshold on the side of x that makes the claim `verdict`, at least 1.1 margins away."""
    for _ in range(50):
        gap = margin * rng.uniform(1.3, 3.5)
        below = cmp in ("<", "<=")
        T = x + gap if (below == (verdict == "supported")) else x - gap
        T = round(T, decimals) if abs(T) < 10 else float(sig(T, 2))
        if abs(T - x) >= margin * 1.1 and G.CMP[cmp](x, T) == (verdict == "supported"):
            return T
    raise Retry("no threshold")


# ------------------------------------------------------------------ sources
def _load(name):
    d = json.loads((DATA / f"canon_{name}.json").read_text())
    recs = d["records"]
    for r in recs:
        if "dose_uM" in r:
            r["dose"] = r.pop("dose_uM")
    return recs, d["origin"]


def dkey(d):
    return float(sig(d, 3))


class Growth:
    """A growth-type source: brca (group = line), mc (group = site), center1 (group = plate; claims pool plates)."""

    def __init__(self, name, recs, group_dim, lab_of):
        self.name, self.recs, self.gdim, self.lab_of = name, recs, group_dim, lab_of
        self.by = {}
        for r in recs:
            self.by.setdefault((r[group_dim], r["agent"]), []).append(r)
        self.groups = sorted({r[group_dim] for r in recs})
        self.agents = sorted({r["agent"] for r in recs})
        self.series = {k: sorted({dkey(r["dose"]) for r in v}) for k, v in self.by.items()}


class CPSrc:
    def __init__(self, recs):
        self.recs = [r for r in recs if r["group"] == "moa3"]
        for r in self.recs:
            r["imaging"] = r["imaging_run"]
        self.plates = sorted({r["plate"] for r in self.recs})
        self.perts = sorted({r["pert"] for r in self.recs if r["role"] == "treatment"})
        self.broad = {r["pert"]: r["broad"] for r in self.recs if r["role"] == "treatment"}
        self.repeat_plates = sorted({r["plate"] for r in self.recs if r["imaging"] == "repeat"})


def load_sources(split, ledger_units):
    """Sources visible to one split. train: BRCA train lines, mc Centers 2-5, CP train plates; ho_*: BRCA GH-L lines of that split,
    center-1 scientist(s) of that split."""
    out = {}
    brca, _ = _load("brca")
    keep = [r for r in brca if r["split"] == split]
    out["brca"] = Growth("brca", keep, "line", lambda r: "brca_lsp")
    if split == "train":
        mc, _ = _load("mc")
        out["mc"] = Growth("mc", mc, "site", lambda r: r["lab"])
        cp, _ = _load("cp_train")
        out["cp"] = CPSrc(cp)
    else:
        c1, _ = _load("center1")
        labs = {k for k, v in ledger_units["labs"].items() if k.startswith("hms_center1_") and v == split}
        keep = [r for r in c1 if r["lab"] in labs]
        out["center1"] = Growth("center1", keep, "plate", lambda r: r["lab"])
    return out


# ------------------------------------------------------------------ table skeletons and edits (growth)
def sel(recs, cond):
    return G.sel(recs, cond)


def growth_cond_dims(src):
    return {"brca": ("line", "agent", "dose"), "mc": ("site", "agent", "dose"), "center1": ("agent", "dose")}[src.name]


def growth_skeleton(src, rng, n_groups, n_agents, need_groups=()):
    """Pick groups, agents and per-agent dose subsets; return the selected records (copies)."""
    groups = list(need_groups) + [g for g in rng.sample(src.groups, len(src.groups)) if g not in need_groups]
    groups = groups[:n_groups]
    if len(groups) < 1:
        raise Retry("groups")
    ags = sorted({a for (g, a) in src.by if g == groups[0]})
    if len(ags) < n_agents:
        raise Retry("agents")
    agents = rng.sample(ags, n_agents)
    doses = {}
    for a in agents:
        ser = src.series.get((groups[0], a), [])
        if src.name == "mc":
            doses[a] = None   # every site keeps its own concentration series
            continue
        if len(ser) < 4:
            raise Retry("series")
        k = rng.randint(4, min(6, len(ser)))
        doses[a] = sorted(rng.sample(ser, k))
    recs = []
    for g in groups:
        for a in agents:
            for r in src.by.get((g, a), []):
                if doses[a] is None or dkey(r["dose"]) in doses[a]:
                    recs.append(dict(r))
    if src.name == "center1":   # plates pooled: keep only plates present (already by group)
        pass
    return {"groups": groups, "agents": agents, "doses": doses, "recs": recs}


def renumber(recs, src):
    """Contiguous replicate indices per condition after edits (rids unchanged)."""
    key = (lambda r: (r[src.gdim], r["agent"], dkey(r["dose"]))) if src.name != "center1" else \
        (lambda r: (r["plate"], r["agent"], dkey(r["dose"])))
    seen = {}
    for r in recs:
        k = key(r)
        seen[k] = seen.get(k, 0) + 1
        r["rep"] = seen[k]
    return recs


def drop(recs, cond):
    return [r for r in recs if not all(G.match(r[d], v, d) for d, v in cond.items())]


def thin(recs, cond, k, rng):
    idx = [i for i, r in enumerate(recs) if all(G.match(r[d], v, d) for d, v in cond.items())]
    if len(idx) <= k:
        return recs
    keep = set(rng.sample(idx, k))
    return [r for i, r in enumerate(recs) if i not in idx or i in keep]


def noise(recs, src, rng, protect, p_drop=0.06, p_thin=0.1):
    """Drop / thin random non-protected conditions, so missing rows and short replicate sets also occur off-target."""
    dims = growth_cond_dims(src) if src.name != "center1" else ("plate", "agent", "dose")
    conds = sorted({tuple((d, r[d] if d != "dose" else dkey(r["dose"])) for d in dims) for r in recs}, key=str)
    for c in conds:
        cd = dict(c)
        if any(protect(cd)):
            continue
        u = rng.random()
        if u < p_drop:
            recs = drop(recs, cd)
        elif u < p_drop + p_thin:
            n = len(sel(recs, cd))
            if n >= 2:
                recs = thin(recs, cd, rng.randint(1, n - 1), rng)
    return recs


def overlaps(cond, other):
    """True if every dim the two conditions share has the same value (the edit of one could touch the other)."""
    common = set(cond) & set(other)
    return all(G.match(cond[d], other[d], d) if d in ("dose", "rep") else str(cond[d]).lower() == str(other[d]).lower() for d in common)


# ------------------------------------------------------------------ atoms (growth)
GR_MARGIN = 0.05


def growth_conds(recs, src, min_n=1):
    dims = growth_cond_dims(src)
    cs = {}
    for r in recs:
        if r.get("GR") is None:
            continue
        k = tuple(r[d] if d != "dose" else dkey(r["dose"]) for d in dims)
        cs[k] = cs.get(k, 0) + 1
    return [dict(zip(dims, k)) for k, n in sorted(cs.items(), key=lambda kv: str(kv[0])) if n >= min_n]


def stat(vals, st):
    return G.stat_of(vals, st)


def choose_term(spec, src_kind, rng):
    """v2 term logic: with p = 0.3 replace the comparison word by a term of the same direction whose range contains T."""
    pool = W.TERMS[src_kind]
    below = spec["cmp"] in ("<", "<=")
    cands = [(w, c) for w, c in pool if (c in ("<", "<=")) == below and W.TERM_RANGE[w][0] <= spec["T"] <= W.TERM_RANGE[w][1]]
    if cands and rng.random() < 0.3:
        w, c = rng.choice(cands)
        spec["cmp"] = c
        spec["term"] = {"word": w}
    return spec


DIR_CMPS = {"below": ["<", "<="], "above": [">", ">="]}


def growth_atom(op, form, v, src, sk, rng, avoid=(), params=None):
    """-> atom {spec, edit (None | ('drop', cond) | ('thin', cond, k) | ('swap', dim, new)), protect [conds]}
    params (planned per item by the CLI; None for AND/OR parts): dir (below/above) for LEVEL and the vehicle ratio, loss for net loss."""
    params = params or {}
    recs = sk["recs"]
    shadow = v if v != "unresolved" else rng.choice(["supported", "refuted"])
    if op == "LEVEL":
        cs = [c for c in growth_conds(recs, src) if not any(overlaps(c, a) for a in avoid)]
        if not cs:
            raise Retry("no cond")
        c = rng.choice(cs)
        st = rng.choice(["mean", "median"])
        cmp = rng.choice(DIR_CMPS[params["dir"]] if "dir" in params else ["<", "<=", ">", ">="])
        x = stat(G.vals_cells(sel(recs, c), "GR")[0], st)
        T = pick_T(x, cmp, shadow, GR_MARGIN, rng)
        spec = choose_term({"op": "LEVEL", "cond": c, "measure": "GR", "stat": st, "cmp": cmp, "T": T},
                           "brca" if src.name in ("brca", "center1") else "mc", rng)
        return {"spec": spec, "edit": absent_edit(c, src, sk, rng) if v == "unresolved" else None, "protect": [c]}
    if op == "REPLICATE":
        min_n = rng.choice([2, 3]) if src.name != "center1" else rng.choice([3, 4])
        cs = [c for c in growth_conds(recs, src, min_n) if not any(overlaps(c, a) for a in avoid)]
        if src.name == "mc":
            cs = [c for c in cs if c["site"] != "Center 2"]
        if not cs:
            raise Retry("no cond")
        c = rng.choice(cs)
        vals = G.vals_cells(sel(recs, c), "GR")[0]
        rg = max(vals) - min(vals)
        delta = round(rg + rng.uniform(1.3, 3) * 0.03, 2) if shadow == "supported" else round(rg - rng.uniform(1.3, 3) * 0.03, 2)
        if delta < 0.02:
            raise Retry("delta")
        spec = {"op": "REPLICATE", "cond": c, "measure": "GR", "delta": delta, "min_n": min_n}
        edit = None
        if v == "unresolved":
            edit = ("thin", c, rng.randint(1, min_n - 1)) if rng.random() < 0.7 else absent_edit(c, src, sk, rng)
        return {"spec": spec, "edit": edit, "protect": [c]}
    if op == "CTRL_RATIO":
        cs = [c for c in growth_conds(recs, src) if not any(overlaps(c, a) for a in avoid)]
        rng.shuffle(cs)
        if form == "netloss":
            want_loss = params["loss"] if "loss" in params else rng.random() < 0.5
            for c in cs[:60]:
                rs = sel(recs, c)
                r_ = statistics.fmean([r["count"] for r in rs]) / statistics.fmean([r["t0"] for r in rs])
                if abs(r_ - 1) < 0.08 or (r_ < 1) != want_loss:
                    continue
                if v == "unresolved":
                    cmp = rng.choice(["<", ">="])
                else:
                    cmp = ("<" if want_loss else ">=") if v == "supported" else (">=" if want_loss else "<")
                spec = {"op": "CTRL_RATIO", "cond": c, "measure": "count", "control": {"kind": "column", "measure": "t0"}, "stat": "mean",
                        "form": "netloss", "cmp": cmp, "T": 1.0}
                return {"spec": spec, "edit": absent_edit(c, src, sk, rng) if v == "unresolved" else None, "protect": [c]}
            raise Retry("netloss cond")
        cmp = {"below": "<=", "above": ">"}[params["dir"]] if "dir" in params else rng.choice(["<=", ">"])
        for c in cs[:40]:
            rs = sel(recs, c)
            r_ = statistics.fmean([r["count"] for r in rs]) / statistics.fmean([r["ctrl"] for r in rs])
            gap = 0.05 * rng.uniform(1.3, 3.5)
            T = round(r_ + gap if (cmp == "<=") == (shadow == "supported") else r_ - gap, 2)
            if not (0.05 <= T <= 0.95) or abs(T - r_) < 0.06 or G.CMP[cmp](r_, T) != (shadow == "supported"):
                continue
            spec = {"op": "CTRL_RATIO", "cond": c, "measure": "count", "control": {"kind": "column", "measure": "ctrl"}, "stat": "mean",
                    "form": "ratio", "cmp": cmp, "T": T}
            return {"spec": spec, "edit": absent_edit(c, src, sk, rng) if v == "unresolved" else None, "protect": [c]}
        raise Retry("ratio cond")
    raise KeyError(op)


def absent_edit(c, src, sk, rng):
    """How an unresolved claim's condition goes missing. All mechanisms keep a realistic dose / threshold."""
    u = rng.random()
    if src.name == "brca":
        if u < 0.45:
            return ("drop", c)
        if u < 0.65:
            return ("drop", {"agent": c["agent"], "dose": c["dose"]})          # the dose is missing for every line of that drug
        if u < 0.82:
            return ("swap", "line", None)
        return ("swap", "agent", None)
    if src.name == "mc":
        site, a = c["site"], c["agent"]
        other = sorted({dkey(r["dose"]) for r in src.recs if r["agent"] == a and r["site"] != site} -
                       {dkey(r["dose"]) for r in src.recs if r["agent"] == a and r["site"] == site})
        other = [d for d in other if logdist(d, [dkey(r["dose"]) for r in src.recs if r["agent"] == a and r["site"] == site]) >= 0.15]
        if u < 0.4 and other:
            return ("redose", rng.choice(other))                                 # a concentration only other sites tested
        if u < 0.7:
            return ("drop", c)
        return ("swap", "site", None)
    if src.name == "center1":
        if u < 0.65:
            return ("drop", c)
        return ("swap", "agent", None)
    raise KeyError(src.name)


def apply_edit(atom, src, sk, rng, mentioned):
    """Apply an unresolved atom's edit to the skeleton records (in place on sk['recs']); may rewrite the atom's condition."""
    e = atom["edit"]
    if e is None:
        return
    spec = atom["spec"]
    c = spec["cond"]
    if e[0] == "drop":
        sk["recs"] = drop(sk["recs"], e[1])
    elif e[0] == "thin":
        sk["recs"] = thin(sk["recs"], e[1], e[2], rng)
    elif e[0] == "redose":
        spec["cond"] = {**c, "dose": e[1]}
    elif e[0] == "swap":
        dim = e[1]
        if dim in ("line", "site"):
            pool = [g for g in src.groups if g not in sk["groups"] and g not in mentioned.get(dim, set())]
        else:
            pool = [a for a in src.agents if a not in sk["agents"] and a not in mentioned.get("agent", set())]
            # the swapped-in drug must have been tested at that dose somewhere in the source (a real dose of its series)
            pool = [a for a in pool if any(c["dose"] in s for (g, aa), s in src.series.items() if aa == a)]
        if not pool:
            raise Retry("swap pool")
        spec["cond"] = {**c, dim: rng.choice(pool)}
    atom["protect"].append(spec["cond"])


# ------------------------------------------------------------------ held-out operators (BRCA lines, center-1 plates)
def heldout_atom(op, v, src, sk, rng, params=None):
    params = params or {}
    nk = params.get("nk")
    recs = sk["recs"]
    shadow = v if v != "unresolved" else rng.choice(["supported", "refuted"])
    by = "line" if src.name == "brca" else "plate"
    if op == "TREND":
        pairs = sorted({(r["line"], r["agent"]) for r in recs}) if src.name == "brca" else sorted({(None, r["agent"]) for r in recs})
        rng.shuffle(pairs)
        min_n = params.get("min_n") or (rng.choice([2, 3]) if src.name == "brca" else rng.choice([3, 4]))
        eps = params.get("eps") or rng.choice([0.02, 0.05, 0.08, 0.1])
        for line, a in pairs:
            cond = {"line": line, "agent": a} if line is not None else {"agent": a}
            rs = sel(recs, cond)
            ds = sorted({dkey(r["dose"]) for r in rs})
            if len(ds) < 3:
                continue
            for _ in range(6):
                k = rng.randint(3, min(5, len(ds)))
                j = rng.randint(0, len(ds) - k)
                lo, hi = ds[j], ds[j + k - 1]
                gs = G.dose_groups(rs, "GR", lo, hi)
                if any(len(x) < min_n for _, x, _ in gs):
                    continue
                means = [statistics.fmean(x) for _, x, _ in gs]
                ups = [means[q + 1] - means[q] for q in range(len(means) - 1)]
                if (max(ups) <= eps) != (shadow == "supported"):
                    continue
                if shadow == "supported" and min(eps - u for u in ups) < 0.03:
                    continue
                if shadow == "refuted" and min(u - eps for u in ups if u > eps) < 0.03:
                    continue
                spec = {"op": "TREND", "cond": cond, "measure": "GR", "lo": lo, "hi": hi, "eps": eps, "min_n": min_n}
                edit = None
                if v == "unresolved":
                    d = rng.choice([d for d, _, _ in gs])
                    edit = ("thin", {**cond, "dose": d}, rng.randint(1, min_n - 1))
                return {"spec": spec, "edit": edit, "protect": [cond]}
        raise Retry("trend")
    # CONSISTENCY / AT_LEAST_K over groups (lines / plates) at one (agent, dose)
    conds = sorted({(r["agent"], dkey(r["dose"])) for r in recs}, key=str)
    rng.shuffle(conds)
    st = rng.choice(["mean", "median"])
    cmp = rng.choice(["<", "<=", ">", ">="])
    for a, d in conds[:30]:
        cond = {"agent": a, "dose": d}
        gs = G.group_vals(recs, {"cond": cond, "by": by, "measure": "GR"})
        if len(gs) < 2:
            continue
        xs = sorted(stat(x, st) for _, x, _ in gs)
        if op == "CONSISTENCY":
            min_groups = params.get("min_groups") or rng.choice([2, 3])
            if len(gs) < min_groups:
                continue
            below = cmp in ("<", "<=")
            if shadow == "supported":
                T = (xs[-1] if below else xs[0]) + (1 if below else -1) * rng.uniform(1.3, 3) * 0.05
            else:
                if xs[-1] - xs[0] < 0.12:
                    continue
                T = rng.uniform(xs[0] + 0.055, xs[-1] - 0.055)
            spec = {"op": "CONSISTENCY", "cond": cond, "by": by, "measure": "GR", "stat": st, "cmp": cmp, "T": round(T, 2),
                    "min_groups": min_groups}
            edit = None
            if v == "unresolved":   # keep fewer than min_groups groups that tested the condition
                tested = [g for g, _, _ in gs]
                rng.shuffle(tested)
                keep = rng.randint(1, min_groups - 1)
                edit = ("drop_groups", cond, by, tested[keep:])
            return {"spec": spec, "edit": edit, "protect": [cond]}
        # AT_LEAST_K: the named groups and k are fixed first (independent of the verdict); thresholds are then searched
        tested = [g for g, _, _ in gs]
        if nk is None:
            n = rng.choice([x for x in (2, 3, 4) if x <= len(tested)])
            k = rng.randint(1, n - 1) if n > 2 else rng.choice([1, 2])
        else:   # planned per item (cycled within each verdict stratum) so that n and k carry no verdict signal
            n, k = nk
            if len(tested) < n:
                continue
        groups = sorted(rng.sample(tested, n))
        drop_g = sorted(rng.sample(groups, 1 if n < 3 else rng.choice([1, 2]))) if v == "unresolved" else []
        recs2 = recs
        for g in drop_g:
            recs2 = drop(recs2, {**cond, by: g})
        ctx = {"extra": {}, "margin_abs": {"GR": 0.05}, "ratio_margin": 0.05}
        for _ in range(16):
            T = round(rng.uniform(xs[0] - 0.1, xs[-1] + 0.1), 2)
            spec = {"op": "AT_LEAST_K", "cond": cond, "by": by, "groups": groups, "k": k, "measure": "GR", "stat": st, "cmp": cmp, "T": T}
            G.reset_reg()
            vv, _, _, mm = G.evaluate(spec, recs2, None, ctx)
            if vv == v and mm >= 1.0:
                edit = ("drop_groups", cond, by, drop_g) if drop_g else None
                return {"spec": spec, "edit": edit, "protect": [cond]}
    raise Retry(op)


def apply_heldout_edit(atom, sk, rng):
    e = atom["edit"]
    if e is None:
        return
    if e[0] == "thin":
        sk["recs"] = thin(sk["recs"], e[1], e[2], rng)
    elif e[0] == "drop_groups":
        _, cond, by, gs = e
        for g in gs:
            sk["recs"] = drop(sk["recs"], {**cond, by: g})


# ------------------------------------------------------------------ Cell Painting (train plates, moa3)
CP_MARGIN = 0.1


def cp_skeleton(cp, rng, need_plates=(), need_perts=()):
    plates = list(need_plates) + [p for p in rng.sample(cp.plates, len(cp.plates)) if p not in need_plates]
    plates = plates[:rng.randint(2, 3)]
    perts = list(need_perts) + [p for p in rng.sample(cp.perts, len(cp.perts)) if p not in need_perts]
    perts = perts[:rng.randint(4, 6)]
    acqs = {(p, "original") for p in plates}
    for p in plates:
        if p in cp.repeat_plates and rng.random() < 0.5:
            acqs.add((p, "repeat"))
    recs = [dict(r) for r in cp.recs if (r["plate"], r["imaging"]) in acqs and (r["role"] != "treatment" or r["pert"] in perts)]
    return {"groups": plates, "agents": perts, "recs": recs}


def cp_atom(op, v, cp, sk, rng, avoid=(), params=None):
    params = params or {}
    recs = sk["recs"]
    shadow = v if v != "unresolved" else rng.choice(["supported", "refuted"])
    cands = sorted({(r["pert"], r["plate"]) for r in recs if r["role"] == "treatment" and r["imaging"] == "original"})
    cands = [x for x in cands if not any(overlaps({"pert": x[0], "plate": x[1]}, a) for a in avoid)]
    if not cands:
        raise Retry("cp cands")
    rng.shuffle(cands)
    # CTRL_RATIO: half the claims sit on active compounds, half on inactive ones, for every verdict (planned per item when given)
    want_active = params["active"] if "active" in params else rng.random() < 0.5
    for pert, plate in cands[:30]:
        c = {"pert": pert, "plate": plate, "imaging": "original"}
        vals = G.vals_cells(sel(recs, c), "activity")[0]
        if op == "LEVEL":
            st = rng.choice(["mean", "median"])
            cmp = rng.choice(DIR_CMPS[params["dir"]] if "dir" in params else ["<", "<=", ">", ">="])
            T = pick_T(stat(vals, st), cmp, shadow, CP_MARGIN, rng)
            spec = choose_term({"op": "LEVEL", "cond": c, "measure": "activity", "stat": st, "cmp": cmp, "T": T}, "cp", rng)
            return {"spec": spec, "edit": cp_absent(c, cp, sk, rng) if v == "unresolved" else None, "protect": [c]}
        if op == "REPLICATE":
            min_n = rng.choice([3, 4])
            if len(vals) < min_n:
                continue
            rg = max(vals) - min(vals)
            delta = sig(rg + rng.uniform(1.3, 3) * 0.06, 2) if shadow == "supported" else sig(rg - rng.uniform(1.3, 3) * 0.06, 2)
            if delta <= 0.05:
                continue
            spec = {"op": "REPLICATE", "cond": c, "measure": "activity", "delta": delta, "min_n": min_n}
            edit = None
            if v == "unresolved":
                edit = ("thin", c, rng.randint(1, min_n - 1)) if rng.random() < 0.7 else cp_absent(c, cp, sk, rng)
            return {"spec": spec, "edit": edit, "protect": [c]}
        if op == "CTRL_RATIO":
            st = rng.choice(["mean", "median"])
            ctl = {"kind": "rows", "cond": {"role": "negative control", "plate": plate, "imaging": "original"}, "measure": "activity"}
            b = G.vals_cells(sel(recs, ctl["cond"]), "activity")[0]
            if not b:
                continue
            r_ = stat(vals, st) / stat(b, st)
            if (r_ >= 1.5) != want_active:
                continue
            cmp = {"below": "<", "above": ">="}[params["dir"]] if "dir" in params else rng.choice([">=", "<"])
            gap = max(0.12, 0.08 * r_) * rng.uniform(1.4, 3.0)
            T = round(r_ + gap if (cmp == "<") == (shadow == "supported") else r_ - gap, 1)
            if T < 0.5 or abs(r_ - T) < max(0.12, 0.08 * T) * 1.05 or G.CMP[cmp](r_, T) != (shadow == "supported"):
                continue
            spec = {"op": "CTRL_RATIO", "cond": c, "measure": "activity", "control": ctl, "stat": st, "form": "ratio", "cmp": cmp, "T": T}
            return {"spec": spec, "edit": cp_absent(c, cp, sk, rng) if v == "unresolved" else None, "protect": [c, ctl["cond"]]}
        raise KeyError(op)
    raise Retry("cp atom")


def cp_absent(c, cp, sk, rng):
    u = rng.random()
    if u < 0.4:
        return ("drop", {"pert": c["pert"], "plate": c["plate"]})       # every acquisition of that plate loses the compound
    if u < 0.75:
        return ("swap", "plate", None)
    return ("swap", "pert", None)


def apply_cp_edit(atom, cp, sk, rng, mentioned):
    e = atom["edit"]
    if e is None:
        return
    spec = atom["spec"]
    c = spec["cond"]
    if e[0] == "drop":
        sk["recs"] = drop(sk["recs"], e[1])
    elif e[0] == "thin":
        sk["recs"] = thin(sk["recs"], e[1], e[2], rng)
    elif e[0] == "swap":
        if e[1] == "plate":
            pool = [p for p in cp.plates if p not in sk["groups"] and p not in mentioned.get("plate", set())]
        else:
            pool = [p for p in cp.perts if p not in sk["agents"] and p not in mentioned.get("pert", set())]
        if not pool:
            raise Retry("cp swap")
        spec["cond"] = {**c, e[1]: rng.choice(pool)}
        if spec["op"] == "CTRL_RATIO" and e[1] == "plate":
            spec["control"]["cond"] = {**spec["control"]["cond"], "plate": spec["cond"]["plate"]}
    atom["protect"].append(spec["cond"])


# ------------------------------------------------------------------ claim wording (registry frames)
def frame_key(spec, src_name):
    op = spec["op"]
    s = {"center1": "brca"}.get(src_name, src_name)   # center-1 train-operator claims reuse the BRCA frames with L = MCF10A
    if op == "LEVEL":
        return f"LEVEL{'_TERM' if spec.get('term') else ''}/{s}"
    if op == "CTRL_RATIO":
        if src_name == "cp":
            return f"CTRL_RATIO.cpneg/cp/{'ge' if spec['cmp'] in ('>', '>=') else 'lt'}"
        if spec["form"] == "netloss":
            return f"CTRL_RATIO.netloss/{s}/{'lt1' if spec['cmp'] == '<' else 'ge1'}"
        return f"CTRL_RATIO.vehicle/{s}/{'le' if spec['cmp'] == '<=' else 'gt'}"
    if op == "REPLICATE":
        return f"REPLICATE/{s}"
    if op in ("TREND", "CONSISTENCY", "AT_LEAST_K"):
        return f"{op}/{'line' if src_name == 'brca' else ('line' if op == 'TREND' else 'plate')}"
    raise KeyError(op)


def claim_type(spec, src_name):
    op = spec["op"]
    if op == "CTRL_RATIO":
        return "CTRL_RATIO." + ("cpneg" if src_name == "cp" else ("netloss" if spec["form"] == "netloss" else "vehicle"))
    return op


def atom_slots(spec, src_name, rng):
    c = spec.get("cond", {})
    s = {}
    if src_name == "cp":
        s["P"], s["plate"] = c.get("pert"), c.get("plate")
    else:
        s["A"] = c.get("agent")
        s["L"] = c.get("line", "MCF10A")
        if "site" in c:
            s["S"] = c["site"]
        if "dose" in c:
            s["D"] = dtext(c["dose"], rng)
    op = spec["op"]
    if op in ("LEVEL", "CONSISTENCY", "AT_LEAST_K"):
        s["st"], s["cw"], s["T"] = spec["stat"], rng.choice(W.CMPW[spec["cmp"]]), tnum(spec["T"])
        if spec.get("term"):
            s["word"] = spec["term"]["word"]
    if op == "CTRL_RATIO":
        T = spec["T"]
        if src_name == "cp":
            s["Tx"] = g3(T)
        else:
            s["Tpct"], s["X"] = g3(T * 100), str(round((1 - T) * 100))
    if op == "REPLICATE":
        s["dl"] = g3(spec["delta"])
    if op == "TREND":
        s["lo"], s["hi"] = dtext(spec["lo"], rng), dtext(spec["hi"], rng)
    if op == "AT_LEAST_K":
        gs = spec["groups"]
        s["k"], s["n"], s["gl"] = str(spec["k"]), str(len(gs)), ", ".join(gs[:-1]) + " and " + gs[-1]
    return s


def clause(spec, src_name, rng):
    """-> render node {string_id, slots[, parts]} and its text."""
    if spec["op"] in ("AND", "OR"):
        n1, t1 = clause(spec["parts"][0], src_name, rng)
        n2, t2 = clause(spec["parts"][1], src_name, rng)
        fid = rng.choice(W.usable_frames(spec["op"]))
        slots = {"c1": t1, "c2": t2}
        return {"string_id": fid, "slots": slots, "parts": [n1, n2]}, W.fill(fid, **slots)
    fk = frame_key(spec, src_name)
    ids = W.usable_frames(fk)
    if not ids:
        raise KeyError(f"no usable frame for {fk}")
    fid = rng.choice(ids)
    slots = atom_slots(spec, src_name, rng)
    need = {f for _, f, _, _ in __import__("string").Formatter().parse(W.text_of(fid)) if f}
    slots = {k: v for k, v in slots.items() if k in need}
    return {"string_id": fid, "slots": slots}, W.fill(fid, **slots)


def claim_text(spec, src_name, rng):
    node, text = clause(spec, src_name, rng)
    top = {"string_id": W.WRAP, "slots": {"c": W.cap(text)}, "parts": [node]}
    return top, W.fill(W.WRAP, c=W.cap(text))


# ------------------------------------------------------------------ measurement rules and description
def gr_col(schema, used):
    cs = G.measure_cols(schema, "GR")
    if len(cs) == 1:
        return W.fill("v2:frozen:lex:grcol_one", used, c=cs[0])
    return W.fill("v2:frozen:lex:grcol_many", used, cols=", ".join(f"`{c}`" for c in cs))


def rule_lines(spec, src, schema, used):
    out, owner = [], []

    def add(sid, p, **slots):
        out.append((W.fill(sid, used, **slots), sid))
        owner.append(p)

    def one(s):
        op = s["op"]
        if op in ("AND", "OR"):
            for p in s["parts"]:
                one(p)
            return
        if op == "LEVEL":
            if s.get("term"):
                word = W.cap(s["term"]["word"])
                if src == "cp":
                    add("v2:frozen:rule:level_term_cp", s, Word=word, stat=s["stat"], cmp_rule=W.CMP_RULE[s["cmp"]], T=tnum(s["T"]))
                else:
                    add("v2:frozen:rule:level_term_gr", s, Word=word, stat=s["stat"], gr_col=gr_col(schema, used),
                        cmp_rule=W.CMP_RULE[s["cmp"]], T=tnum(s["T"]))
            elif src == "brca":
                add("v2:frozen:rule:level_brca", s, stat=s["stat"], gr_col=gr_col(schema, used))
            elif src == "mc":
                add("v2:frozen:rule:level_mc", s, stat=s["stat"])
            elif src == "center1":
                add("v2:train:rule:level_c1", s, stat=s["stat"], gr=G.measure_cols(schema, "GR")[0])
            else:
                add("v2:frozen:rule:level_cp", s, stat=s["stat"])
        elif op == "CTRL_RATIO":
            if src == "cp":
                add("v2:frozen:rule:ratio_cp", s, stat=s["stat"])
            elif s["form"] == "netloss":
                add("v2:frozen:rule:netloss", s, cnt=G.measure_cols(schema, "count")[0], t0=G.measure_cols(schema, "t0")[0])
            else:
                add("v2:frozen:rule:vehicle", s, cnt=G.measure_cols(schema, "count")[0], ctl=G.measure_cols(schema, "ctrl")[0])
        elif op == "REPLICATE":
            unit = "wells" if src in ("cp", "center1") else ("values" if schema["name"] == "brca_wide" else "rows")
            scope = {"cp": "v2:frozen:lex:scope_cp", "mc": "v2:frozen:lex:scope_mc", "brca": "v2:frozen:lex:scope_brca",
                     "center1": "v2:train:lex:scope_c1"}[src]
            mcol = "`activity`" if src == "cp" else gr_col(schema, used)
            add("v2:frozen:rule:replicate", s, mcol=mcol, scope=W.fill(scope, used), delta=g3(s["delta"]), min_n=s["min_n"], unit=unit)
        elif op == "TREND":
            if src == "brca":
                add("v2:train:rule:trend_line", s, gr_col=gr_col(schema, used), eps=g3(s["eps"]), min_n=s["min_n"])
            else:
                add("v2:train:rule:trend_c1", s, gr=G.measure_cols(schema, "GR")[0], eps=g3(s["eps"]), min_n=s["min_n"])
        elif op == "CONSISTENCY":
            if src == "brca":
                add("v2:train:rule:consistency_line", s, min_groups=s["min_groups"], stat=s["stat"], gr_col=gr_col(schema, used))
            else:
                add("v2:train:rule:consistency_plate", s, min_groups=s["min_groups"], stat=s["stat"], gr=G.measure_cols(schema, "GR")[0])
        elif op == "AT_LEAST_K":
            if src == "brca":
                add("v2:train:rule:atleast_line", s, stat=s["stat"], gr_col=gr_col(schema, used))
            else:
                add("v2:train:rule:atleast_plate", s, stat=s["stat"], gr=G.measure_cols(schema, "GR")[0])

    one(spec)
    texts = [t for t, _ in out]
    kind = lambda x: x.split(":")[0][:60] if ":" in x[:80] else x[:45]   # noqa: E731  (v2 grouping)
    groups = {}
    for x in texts:
        groups.setdefault(kind(x), set()).add(x)
    labels = {}
    if spec["op"] in ("AND", "OR"):
        for p in spec["parts"]:
            labels[id(p)] = part_label(p, src, used)
        if len(set(labels.values())) < len(labels):
            labels = {id(p): W.fill("v2:frozen:lex:part_ord", used, ord=("first", "second")[i]) for i, p in enumerate(spec["parts"])}
    seen, dedup = set(), []
    for x, p in zip(texts, owner):
        if len(groups[kind(x)]) > 1 and id(p) in labels:
            x = W.fill("v2:frozen:rule:part_prefix", used, label=labels[id(p)], rule=(x[0].lower() + x[1:]) if not x.startswith("'") else x)
        if x not in seen:
            seen.add(x)
            dedup.append(x)
    return dedup


def part_label(p, src, used):
    c = p.get("cond", {})
    who = c.get("agent") or c.get("pert") or ""
    if "site" in c:
        where = W.fill("v2:frozen:lex:where_site", used, site=c["site"])
    elif "plate" in c:
        where = W.fill("v2:frozen:lex:where_plate", used, plate=c["plate"])
    elif "line" in c:
        where = W.fill("v2:frozen:lex:where_line", used, line=c["line"])
    else:
        where = ""
    return W.fill("v2:frozen:lex:part_about", used, who=who, where=where)


def schema_desc_id(sn):
    return f"v2:{'train' if G.SCHEMA_SPLIT.get(sn) == 'heldout' else 'frozen'}:desc:schema:{sn}"


def description(schema, src, spec, used):
    sn = schema["name"]
    pool = "train" if G.SCHEMA_SPLIT.get(sn) == "heldout" else "frozen"
    used.append(schema_desc_id(sn))
    lines = [schema["description"], "", W.fill("v2:frozen:desc:columns_head", used)]
    for c in schema["columns"]:
        used.append(f"v2:{pool}:desc:col:{sn}:{c['name']}")
        u = W.fill("v2:frozen:desc:unit_suffix", used, unit=c["unit"]) if c.get("unit") else ""
        lines.append(W.fill("v2:frozen:desc:column_line", used, name=c["name"], kind=c["kind"], u=u, desc=c["desc"]))
    lines.append("")
    lines.append(W.fill("v2:frozen:desc:budget", used, budget=BUDGET, n_actions=MAX_ACTIONS - 1))
    lines.append("")
    lines.append(W.fill("v2:frozen:desc:rules_head", used))
    rl = [W.fill(f"v2:frozen:rule:general{i}", used) for i in range(3)]
    if src != "cp":
        rl.append(W.fill("v2:frozen:rule:units", used))
    if src == "cp":
        rl.append(W.fill("v2:frozen:rule:cp_plates", used))
    rl.append(W.fill("v2:frozen:rule:compose", used))
    if "AT_LEAST_K" in G.ops_in(spec):
        rl.append(W.fill("v2:train:rule:atleast_lines_compose" if src == "brca" else "v2:frozen:rule:atleast", used))
    rl += rule_lines(spec, src, schema, used)
    lines += [W.fill("v2:frozen:desc:rule_line", used, rule=x) for x in rl]
    return "\n".join(lines)
