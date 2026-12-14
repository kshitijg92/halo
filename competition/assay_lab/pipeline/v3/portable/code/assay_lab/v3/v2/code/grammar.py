"""[V3 W4 copy of assay_lab/v2/code/grammar.py; patched: schema args may be a schema dict (per-item column order),
render() takes a column order, new schemas brca_long_ho (held-out variant) and center1_long (held-out lab).]
Assay Lab v2 pilot: schemas (renderers), measurement rules, claim grammar (atoms + compositions), NL templates (train and test
pools are disjoint), reference verdicts with decisive proofs, and oracle plans.

Atom specs (canonical dims: line, agent, dose (uM), rep, site | plate, imaging, well, pert, role):
  LEVEL       {cond, measure, stat, cmp, T}
  CTRL_RATIO  {cond, measure, control: {kind: column, measure} | {kind: rows, cond, measure}, stat, form: ratio|netloss, cmp, T}
  REPLICATE   {cond, measure, delta, min_n}
  TREND       {cond, measure, lo, hi, eps, min_n}                       (held out)
  CONSISTENCY {cond, by, measure, stat, cmp, T, min_groups}             (held out)
  AT_LEAST_K  {cond, by, groups, k, measure, stat, cmp, T}              (held out)
  AND / OR    {parts: [atom, atom]}
Three-valued (Kleene) composition: AND supported iff all parts supported, refuted iff any part refuted; OR supported iff any part
supported, refuted iff all refuted; AT_LEAST_K supported iff >= k parts supported, refuted iff more than n - k parts refuted.
"""
from __future__ import annotations

import itertools
import statistics

from engine import cell_key as _cell_key, pair_key as _pair_key, cond_key as _cond_key, ngroups_key, sig

REG = {"fact_cells": {}, "fact_conds": {}, "fact_ngroups": {}, "fact_witness": {}}   # filled during evaluate(); finish() resets it before the final evaluation


def reset_reg():
    REG["fact_cells"], REG["fact_conds"], REG["fact_ngroups"], REG["fact_witness"] = {}, {}, {}, {}


def cell_key(stat, cells):
    k = _cell_key(stat, cells)
    REG["fact_cells"][k] = {"stat": stat, "cells": sorted(cells)}
    return k


def pair_key(stat, a, b):
    k = _pair_key(stat, a, b)
    REG["fact_cells"][k] = {"stat": stat, "cells": sorted(set(a) | set(b))}
    return k


def cond_key(cond):
    k = _cond_key(cond)
    REG["fact_conds"][k] = dict(cond)
    return k

HELDOUT_OPS = {"TREND", "CONSISTENCY", "AT_LEAST_K"}
NUMERIC_DIMS = {"dose", "rep"}


# ------------------------------------------------------------------ schemas
def col(name, kind, dim, desc, numeric=False, scale=1.0, unit=None):
    c = {"name": name, "kind": kind, "dim": dim, "desc": desc, "numeric": numeric, "scale": scale}
    if unit:
        c["unit"] = unit
    return c


GR_DESC = "growth-rate inhibition (GR) value: 1 = growth as in untreated control, 0 = no net growth (cytostatic), below 0 = net cell loss"
SCHEMAS = {
    "brca_long": {
        "name": "brca_long", "layout": "long",
        "description": ("Dose-response table from the HMS LINCS breast-cancer cell-line profiling screen (one site, 72 h drug exposure). "
                        "One row per replicate measurement of a (cell line, drug, concentration) condition."),
        "columns": [col("cell_line", "key", "line", "cell line"), col("agent", "key", "agent", "drug"),
                    col("concentration", "key", "dose", "drug concentration", True, 1.0, "uM (micromolar)"),
                    col("replicate", "key", "rep", "replicate index within the condition", True),
                    col("GRvalue", "measure", "GR", GR_DESC), col("cell_count", "measure", "count", "viable cells counted at the end of treatment"),
                    col("cell_count__ctrl", "measure", "ctrl", "mean viable-cell count of the vehicle (DMSO) control wells on the same plate, end of treatment"),
                    col("cell_count__time0", "measure", "t0", "viable-cell count at the time of drug addition (time zero)")]},
    "brca_wide": {
        "name": "brca_wide", "layout": "wide",
        "description": ("Dose-response table from the HMS LINCS breast-cancer cell-line profiling screen (one site, 72 h drug exposure). "
                        "One row per (cell line, drug, dose) condition; the replicate GR values sit side by side in columns gr_rep1 to gr_rep4 "
                        "(null where the condition has fewer replicates)."),
        "columns": [col("line", "key", "line", "cell line"), col("drug", "key", "agent", "drug"),
                    col("dose_nM", "key", "dose", "drug concentration", True, 1000.0, "nM (nanomolar)")]
                   + [col(f"gr_rep{k}", "measure", "GR", f"GR value of replicate {k} ({GR_DESC})") for k in (1, 2, 3, 4)]},
    "mc_long": {
        "name": "mc_long", "layout": "long",
        "description": ("Multi-center reproducibility table: MCF10A breast epithelial cells treated with the same drugs at several independent "
                        "centers (sites), 72 h exposure. One row per replicate well measurement of a (site, compound, concentration) condition. "
                        "Sites chose their own concentration series, so not every concentration was tested at every site. Concentrations close to the "
                        "half-log series (1 or 3.16 x 10^k uM, within 0.025 log10 units) are shown as that nominal value."),
        "columns": [col("site", "key", "site", "testing center"), col("compound", "key", "agent", "drug"),
                    col("conc_uM", "key", "dose", "drug concentration", True, 1.0, "uM (micromolar)"),
                    col("rep", "key", "rep", "replicate index within the site's condition", True),
                    col("GR", "measure", "GR", GR_DESC), col("end_count", "measure", "count", "cells counted at the end of treatment"),
                    col("vehicle_count", "measure", "ctrl", "mean cell count of the site's vehicle-control wells on the same plate, end of treatment"),
                    col("t0_count", "measure", "t0", "cell count at the time of drug addition (time zero)")]},
    "cp_long": {
        "name": "cp_long", "layout": "long",
        "description": ("Cell Painting morphology table (JUMP pilot, U2OS cells, 384-well plates). One row per well. `activity` is the mean absolute "
                        "robust z-score of the well's CellProfiler features, normalised against the negative-control wells of the same "
                        "acquisition (higher = morphology further from control). Compound identities are masked. Each compound occupies "
                        "four wells per plate."),
        "columns": [col("plate_barcode", "key", "plate", "physical plate"), col("imaging_run", "key", "imaging", "which imaging run of the plate"),
                    col("well", "key", "well", "well position"), col("treatment", "key", "pert", "masked compound ID, or DMSO"),
                    col("role", "key", "role", "treatment or negative control"),
                    col("activity", "measure", "activity", "mean absolute robust z-score versus the plate's negative-control wells")]},
}

# ---- V3 additions (W4). Agent-written structural text (registry pool "train", used only in ho_* episodes).
SCHEMAS["brca_long_ho"] = {
    "name": "brca_long_ho", "layout": "long",
    "description": ("Breast-cancer cell-line drug-response table (HMS LINCS profiling screen, 72 h exposure). Each row is one replicate "
                    "measurement of a (cell line, compound, concentration) condition; concentrations are in nanomolar."),
    "columns": [col("line_name", "key", "line", "cell line"), col("compound", "key", "agent", "drug"),
                col("conc_nM", "key", "dose", "drug concentration", True, 1000.0, "nM (nanomolar)"),
                col("replicate_id", "key", "rep", "replicate index within the condition", True),
                col("gr", "measure", "GR", GR_DESC), col("cells_end", "measure", "count", "viable cells counted at the end of treatment"),
                col("cells_vehicle", "measure", "ctrl", "mean viable-cell count of the vehicle (DMSO) control wells on the same plate, end of treatment"),
                col("cells_t0", "measure", "t0", "viable-cell count at the time of drug addition (time zero)")]}
SCHEMAS["center1_long"] = {
    "name": "center1_long", "layout": "long",
    "description": ("MCF 10A drug-response table from one testing center of the LINCS multi-center reproducibility study (one scientist, "
                    "72 h drug exposure, 384-well plates). One row per treated well; each plate carries three wells of every "
                    "(drug, concentration) condition it tested."),
    "columns": [col("plate", "key", "plate", "plate barcode"), col("well", "key", "well", "well position"),
                col("drug", "key", "agent", "drug"), col("conc_uM", "key", "dose", "drug concentration", True, 1.0, "uM (micromolar)"),
                col("well_rep", "key", "rep", "replicate index of the well within its plate and condition", True),
                col("GR", "measure", "GR", GR_DESC), col("live_cells", "measure", "count", "cells counted in the well at the end of treatment"),
                col("vehicle_cells", "measure", "ctrl", "mean cell count of the plate's vehicle-control wells, end of treatment"),
                col("t0_cells", "measure", "t0", "cell count at the time of drug addition (time zero)")]}

SCHEMA_SPLIT = {"brca_long": "train", "brca_wide": "train", "mc_long": "train", "cp_long": "train", "brca_long_ho": "heldout",
                "center1_long": "heldout"}


def _S(schema):
    """A schema name or a (per-item, column-permuted) schema dict -> schema dict."""
    return schema if isinstance(schema, dict) else SCHEMAS[schema]


def render(schema_name, recs, order=None):
    """-> (rows, cells) for the canonical records of one item. `order`: column names in display order (row dict key order)."""
    S = _S(schema_name)
    rows, cells = _render(S, recs)
    if order:
        assert sorted(order) == sorted(c["name"] for c in S["columns"])
        rows = [{k: r[k] for k in order} for r in rows]
    return rows, cells


def _render(S, recs):
    rows, cells = [], {}
    if S["layout"] == "long":
        keyc = [c for c in S["columns"] if c["kind"] == "key"]
        mc = [c for c in S["columns"] if c["kind"] == "measure"]
        for r in recs:
            row = {}
            for c in keyc:
                v = r[c["dim"]]
                row[c["name"]] = sig(v * c["scale"], 3) if c["numeric"] and c["dim"] == "dose" else v
            for c in mc:
                row[c["name"]] = r.get(c["dim"])
                if r.get(c["dim"]) is not None:
                    cells[(len(rows), c["name"])] = f"{r['rid']}|{c['dim']}"
            rows.append(row)
        return rows, cells
    # brca_wide: one row per (line, agent, dose); replicate k -> gr_rep{k}
    groups = {}
    for r in recs:
        groups.setdefault((r["line"], r["agent"], r["dose"]), {})[r["rep"]] = r
    for (line, agent, dose), reps in groups.items():
        row = {"line": line, "drug": agent, "dose_nM": sig(dose * 1000.0, 3)}
        for k in (1, 2, 3, 4):
            r = reps.get(k)
            row[f"gr_rep{k}"] = r["GR"] if r else None
            if r and r["GR"] is not None:
                cells[(len(rows), f"gr_rep{k}")] = f"{r['rid']}|GR"
        rows.append(row)
    return rows, cells


def colname(schema_name, dim):
    for c in _S(schema_name)["columns"]:
        if c["dim"] == dim and c["kind"] == "key":
            return c
    raise KeyError(dim)


def measure_cols(schema_name, measure):
    return [c["name"] for c in _S(schema_name)["columns"] if c["kind"] == "measure" and c["dim"] == measure]


def where_of(schema_name, cond):
    """canonical cond -> rendered where object."""
    w = {}
    for d, v in cond.items():
        c = colname(schema_name, d)
        w[c["name"]] = sig(v * c["scale"], 3) if c["numeric"] and d == "dose" else v
    return w


def measure_arg(schema_name, measure):
    cs = measure_cols(schema_name, measure)
    return ("column", cs[0]) if len(cs) == 1 else ("columns", cs)


# ------------------------------------------------------------------ selection and statistics on canonical records
def match(v, x, dim):
    if dim in NUMERIC_DIMS:
        return abs(float(v) - float(x)) <= 1e-9 or abs(float(v) - float(x)) / abs(float(x)) <= 0.01
    return str(v).strip().lower() == str(x).strip().lower()


def sel(recs, cond):
    return [r for r in recs if all(match(r[d], v, d) for d, v in cond.items())]


def vals_cells(rs, measure):
    out = [(r[measure], f"{r['rid']}|{measure}") for r in rs if r.get(measure) is not None]
    return [v for v, _ in out], [c for _, c in out]


def stat_of(vals, stat):
    if not vals:
        return None
    return {"mean": statistics.fmean, "median": statistics.median, "min": min, "max": max,
            "range": lambda x: max(x) - min(x), "n": len}[stat](vals)


CMP = {"<": lambda x, t: x < t, "<=": lambda x, t: x <= t, ">": lambda x, t: x > t, ">=": lambda x, t: x >= t}


def cond_variants(cond, extra):
    """n0 / n_groups keys accept the canonical condition and the condition plus constant dims the model may add."""
    out = [dict(cond)]
    for k, v in extra.items():
        if k not in cond:
            out.append({**cond, k: v})
    return out


class Unresolvable(Exception):
    pass


# ------------------------------------------------------------------ evaluation: -> (verdict, decisive alternatives, plan, margin)
def evaluate(spec, recs, schema_name, ctx):
    """ctx: {"extra": constant dims, "margin_abs": {measure: abs margin}, "ratio_margin": float}
    plan: list of (action dict, [field names to cite per decisive alternative 0]) built for the FIRST decisive alternative."""
    op = spec["op"]
    if op in ("AND", "OR"):
        res = [evaluate(p, recs, schema_name, ctx) for p in spec["parts"]]
        vs = [r[0] for r in res]
        if op == "AND":
            if all(v == "supported" for v in vs):
                verdict, alts = "supported", _product([r[1] for r in res])
            elif any(v == "refuted" for v in vs):
                verdict, alts = "refuted", [a for r in res if r[0] == "refuted" for a in r[1]]
            else:
                verdict = "unresolved"
                alts = _product([r[1] for r in res if r[0] == "supported"] + [[a for r in res if r[0] == "unresolved" for a in r[1]]])
        else:
            if any(v == "supported" for v in vs):
                verdict, alts = "supported", [a for r in res if r[0] == "supported" for a in r[1]]
            elif all(v == "refuted" for v in vs):
                verdict, alts = "refuted", _product([r[1] for r in res])
            else:
                verdict = "unresolved"
                alts = _product([r[1] for r in res if r[0] == "refuted"] + [[a for r in res if r[0] == "unresolved" for a in r[1]]])
        return verdict, alts, None, min(r[3] for r in res)
    f = {"LEVEL": ev_level, "CTRL_RATIO": ev_ratio, "REPLICATE": ev_replicate, "TREND": ev_trend, "CONSISTENCY": ev_consistency,
         "AT_LEAST_K": ev_atleast}[op]
    return f(spec, recs, schema_name, ctx)


def _product(lists):
    out = []
    for combo in itertools.product(*lists):
        merged = []
        for a in combo:
            for x in a:
                if x not in merged:
                    merged.append(x)
        out.append(merged)
        if len(out) >= 300:
            break
    return out


def margin_for(measure, T, ctx):
    return max(ctx["margin_abs"].get(measure, 0.05), 0.05 * abs(T))


def ev_level(s, recs, sn, ctx):
    rs = sel(recs, s["cond"])
    vals, cells = vals_cells(rs, s["measure"])
    if not vals:
        return "unresolved", [[cond_key(c)] for c in cond_variants(s["cond"], ctx["extra"])], None, 9.9
    x = stat_of(vals, s["stat"])
    ok = CMP[s["cmp"]](x, s["T"])
    return ("supported" if ok else "refuted"), [[cell_key(s["stat"], cells)]], None, abs(x - s["T"]) / margin_for(s["measure"], s["T"], ctx)


def ev_ratio(s, recs, sn, ctx):
    rs = sel(recs, s["cond"])
    va, ca = vals_cells(rs, s["measure"])
    ctl = s["control"]
    if ctl["kind"] == "column":
        vb, cb = vals_cells(rs, ctl["measure"])
    else:
        vb, cb = vals_cells(sel(recs, ctl["cond"]), ctl["measure"])
    if not va:
        return "unresolved", [[cond_key(c)] for c in cond_variants(s["cond"], ctx["extra"])], None, 9.9
    if not vb:
        cc = s["cond"] if ctl["kind"] == "column" else ctl["cond"]
        return "unresolved", [[cond_key(c)] for c in cond_variants(cc, ctx["extra"])], None, 9.9
    st = s["stat"]
    r = stat_of(va, st) / stat_of(vb, st)
    ok = CMP[s["cmp"]](r, s["T"])
    alts = [[pair_key(f"ratio_{st}", ca, cb)], [pair_key(f"ratio_{st}", cb, ca)], [cell_key(st, ca), cell_key(st, cb)]]
    if s["form"] == "netloss" and st == "mean" and s["T"] == 1.0:
        alts += [[pair_key("diff_mean", ca, cb)], [pair_key("diff_mean", cb, ca)]]
    m = abs(r - s["T"]) / max(ctx["ratio_margin"], 0.05 * abs(s["T"]))
    return ("supported" if ok else "refuted"), alts, None, m


def ev_replicate(s, recs, sn, ctx):
    rs = sel(recs, s["cond"])
    vals, cells = vals_cells(rs, s["measure"])
    if not vals:
        return "unresolved", [[cond_key(c)] for c in cond_variants(s["cond"], ctx["extra"])], None, 9.9
    if len(vals) < s["min_n"]:
        return "unresolved", [[cell_key("n", cells)]], None, 9.9
    rg = max(vals) - min(vals)
    ok = rg <= s["delta"]
    m = abs(rg - s["delta"]) / max(ctx["margin_abs"].get(s["measure"], 0.05) * 0.6, 0.1 * s["delta"])
    rk = cell_key("range", cells)
    if not ok:   # refutation witness: any two cited replicate cells further apart than the tolerance
        REG["fact_witness"][rk] = {"cells": sorted(cells), "gt": s["delta"]}
    return ("supported" if ok else "refuted"), [[rk], [cell_key("min", cells), cell_key("max", cells)]], None, m


def dose_groups(rs, measure, lo, hi):
    ds = sorted({r["dose"] for r in rs if lo * 0.99 <= r["dose"] <= hi * 1.01})
    out = []
    for d in ds:
        g = [r for r in rs if match(r["dose"], d, "dose")]
        v, c = vals_cells(g, measure)
        out.append((d, v, c))
    return out


def ev_trend(s, recs, sn, ctx):
    rs = sel(recs, s["cond"])
    gs = dose_groups(rs, s["measure"], s["lo"], s["hi"])
    if len(gs) < 3:
        raise Unresolvable("fewer than 3 doses in range (generator avoids this form)")
    low = [(d, v, c) for d, v, c in gs if len(v) < s["min_n"]]
    if low:
        return "unresolved", [[cell_key("n", c)] for d, v, c in low if c], None, 9.9
    means = [statistics.fmean(v) for _, v, _ in gs]
    viol, slack = [], []
    for i in range(len(gs) - 1):
        up = means[i + 1] - means[i]
        if up > s["eps"]:
            viol.append(i)
        slack.append(abs(up - s["eps"]))
    scale = max(ctx["margin_abs"].get(s["measure"], 0.05) * 0.6, 0.02)
    # V3 W4: refuted is robust when every violating step (each a decisive alternative) clears eps; non-violating steps cannot flip it
    m = (min(slack[i] for i in viol) if viol else min(slack)) / scale
    if viol:
        return "refuted", [[cell_key("mean", gs[i][2]), cell_key("mean", gs[i + 1][2])] for i in viol], None, m
    return "supported", [[cell_key("mean", c) for _, _, c in gs]], None, m


def group_vals(recs, s):
    rs = sel(recs, s["cond"])
    groups = {}
    for r in rs:
        groups.setdefault(r[s["by"]], []).append(r)
    out = []
    for g in sorted(groups):
        v, c = vals_cells(groups[g], s["measure"])
        if v:
            out.append((g, v, c))
    return out


def ev_consistency(s, recs, sn, ctx):
    gs = group_vals(recs, s)
    if len(gs) < s["min_groups"]:
        alts = [[ngroups_key(c, s["by"])] for c in cond_variants(s["cond"], ctx["extra"])]
        for a in alts:
            REG["fact_ngroups"][a[0]] = {"by": s["by"], "min": s["min_groups"]}
        # or: an absence proof for every other site/plate in the table (so at most min_groups - 1 tested it)
        tested = {g for g, _, _ in gs}
        others = sorted({r[s["by"]] for r in recs if r.get(s["by"]) is not None} - tested)
        if others and len(tested) + 0 < s["min_groups"]:
            for c in cond_variants(s["cond"], ctx["extra"]):
                alts.append([cond_key({**c, s["by"]: g}) for g in others])
        return "unresolved", alts, None, 9.9
    xs = [stat_of(v, s["stat"]) for _, v, _ in gs]
    oks = [CMP[s["cmp"]](x, s["T"]) for x in xs]
    m = min(abs(x - s["T"]) for x in xs) / margin_for(s["measure"], s["T"], ctx)
    if all(oks):
        return "supported", [[cell_key(s["stat"], c) for _, _, c in gs]], None, m
    return "refuted", [[cell_key(s["stat"], gs[i][2])] for i, ok in enumerate(oks) if not ok], None, m


def ev_atleast(s, recs, sn, ctx):
    gs = {g: (v, c) for g, v, c in group_vals(recs, s)}
    parts = []
    for g in s["groups"]:
        if g in gs:
            v, c = gs[g]
            x = stat_of(v, s["stat"])
            parts.append((g, "supported" if CMP[s["cmp"]](x, s["T"]) else "refuted", [cell_key(s["stat"], c)], abs(x - s["T"])))
        else:
            parts.append((g, "unresolved", None, 9.9))
    n, k = len(parts), s["k"]
    ns = sum(p[1] == "supported" for p in parts); nr = sum(p[1] == "refuted" for p in parts)
    m = min(p[3] for p in parts if p[2]) / margin_for(s["measure"], s["T"], ctx) if any(p[2] for p in parts) else 9.9
    if ns >= k:
        sup = [p for p in parts if p[1] == "supported"]
        alts = [[x for p in combo for x in p[2]] for combo in itertools.combinations(sup, k)]
        return "supported", alts, None, m
    if nr > n - k:
        ref = [p for p in parts if p[1] == "refuted"]
        alts = [[x for p in combo for x in p[2]] for combo in itertools.combinations(ref, n - k + 1)]
        return "refuted", alts, None, m
    # unresolved: cite every tested group's value plus the group count
    base = [x for p in parts if p[2] for x in p[2]]
    alts = [base + [ngroups_key(c, s["by"])] for c in cond_variants(s["cond"], ctx["extra"])]
    missing = [p[0] for p in parts if not p[2]]
    if missing:   # or: an absence proof for each untested named group
        for c in cond_variants(s["cond"], ctx["extra"]):
            alts.append(base + [cond_key({**c, s["by"]: g}) for g in missing])
    return "unresolved", alts, None, m


# ------------------------------------------------------------------ oracle plan: actions whose facts cover decisive alternative 0
def oracle_actions(spec, sn):
    """Minimal action list that observes every fact any decisive alternative of this spec might need (deduplicated)."""
    op = spec["op"]
    if op in ("AND", "OR"):
        acts = []
        for p in spec["parts"]:
            for a in oracle_actions(p, sn):
                if a not in acts:
                    acts.append(a)
        return acts
    mk, mv = measure_arg(sn, spec["measure"])
    if op in ("LEVEL", "REPLICATE"):
        return [{"action": "analysis", "name": "summarize", "args": {"where": where_of(sn, spec["cond"]), mk: mv}}]
    if op == "CTRL_RATIO":
        ctl = spec["control"]
        b = {"where": where_of(sn, spec["cond"] if ctl["kind"] == "column" else ctl["cond"]), "column": measure_cols(sn, ctl["measure"])[0]}
        return [{"action": "control", "name": "compare", "args": {"a": {"where": where_of(sn, spec["cond"]), "column": mv}, "b": b}}]
    if op == "TREND":
        return [{"action": "analysis", "name": "groupby", "args": {"where": where_of(sn, spec["cond"]), "by": colname(sn, "dose")["name"], "column": mv}}]
    if op in ("CONSISTENCY", "AT_LEAST_K"):
        return [{"action": "analysis", "name": "groupby", "args": {"where": where_of(sn, spec["cond"]), "by": colname(sn, spec["by"])["name"], "column": mv}}]
    raise KeyError(op)


def ops_in(spec):
    if spec["op"] in ("AND", "OR"):
        return [spec["op"]] + [o for p in spec["parts"] for o in ops_in(p)]
    return [spec["op"]]
