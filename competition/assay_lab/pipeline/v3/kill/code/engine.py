"""Assay Lab v2 pilot environment: rendered assay tables, budgeted actions, observed facts and the strict scorer.

A case's table is a list of rendered rows (dict column -> value) in the source's schema. Measure cells map to canonical cell ids
("<rid>|<measure>"), so statistics computed through different actions, filters or layouts that cover the same cells are the same FACT.
A fact key is a string:  "<stat>|<cellset hash>"  (single group),  "<stat>|<hash a>|<hash b>"  (compare),
"n0|<condition hash>"  (a filter that matched no measured cell),  "n_groups|<condition hash>|<by dim>"  (groupby group count).
Proof (strict): verdict correct AND every citation valid AND the cited top-level fields' facts contain one decisive alternative.

Actions (one JSON object per assistant turn; each non-verdict action costs 1):
  {"action": "inspect", "target": "schema"}
  {"action": "inspect", "target": "rows", "args": {"where": {...}}}
  {"action": "analysis", "name": "summarize", "args": {"where": {...}, "column": "<measure column>"}}   ("columns": [..] also accepted)
  {"action": "analysis", "name": "groupby", "args": {"where": {...}, "by": "<key column>", "column": "<measure column>"}}
  {"action": "control", "name": "compare", "args": {"a": {"where": {...}, "column": ".."}, "b": {"where": {...}, "column": ".."}}}
  {"action": "verdict", "verdict": "supported|refuted|unresolved", "evidence": [{"ref": .., "field": .., "value": ..}], "note": ".."}
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import statistics

BUDGET = 4
MAX_ACTIONS = 5          # assistant turns including the free verdict turn -> at most 4 non-verdict actions
ROWS_SHOWN = 12
MAX_GROUPS = 16
VERDICTS = ("supported", "refuted", "unresolved")


def H(items):
    return hashlib.sha1(",".join(sorted(str(x) for x in items)).encode()).hexdigest()[:16]


def cell_key(stat, cells):
    return f"{stat}|{H(cells)}"


def pair_key(stat, a, b):
    return f"{stat}|{H(a)}|{H(b)}"


def cond_key(cond):
    """cond: dict canonical dim -> canonical value (numbers rounded to 3 s.f., strings lower-case)."""
    return "n0|" + H(f"{k}={canon_val(v)}" for k, v in cond.items())


def ngroups_key(cond, by):
    return "n_groups|" + H(f"{k}={canon_val(v)}" for k, v in cond.items()) + "|" + by


def canon_val(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return f"{sig(float(v), 3):g}"
    return str(v).strip().lower()


def sig(x, n=4):
    if x is None:
        return None
    x = float(x)
    if x == 0:
        return 0.0
    return round(x, -int(math.floor(math.log10(abs(x)))) + (n - 1))


def fmt(v):
    if v is None:
        return "null"
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, float):
        v = sig(v, 4)
        s = f"{v:.6g}"
        return s
    return str(v)


def close(x, v):
    """Citation value match (as v1): |x - v| <= 0.005 or <= 1% of |v|; x/100 also accepted; null only matches null."""
    if v is None:
        return x is None
    if isinstance(v, str):
        return isinstance(x, str) and x.strip().lower() == v.strip().lower()
    if isinstance(x, bool) or x is None:
        return False
    try:
        x = float(x); v = float(v)
    except Exception:
        return False
    if x != x or v != v:
        return False
    for xx in (x, x / 100.0):
        if abs(xx - v) <= 0.005 or (v != 0 and abs(xx - v) / abs(v) <= 0.01):
            return True
    return False


def num_match(x, v):
    """Filter value match for numeric key columns: within 1% relative (or 1e-9 absolute)."""
    try:
        x = float(x); v = float(v)
    except Exception:
        return False
    return abs(x - v) <= 1e-9 or (v != 0 and abs(x - v) / abs(v) <= 0.01)


class Table:
    """schema: {"name", "description", "columns": [{"name", "kind": key|measure, "dim" (key: canonical dim; measure: canonical measure),
    "numeric": bool, "unit", "desc", "scale" (key: rendered = canonical * scale)}]}; rows: rendered dicts; cells: {(i, col): cell id}."""

    def __init__(self, schema, rows, cells):
        self.schema, self.rows, self.cells = schema, rows, cells
        self.cols = {c["name"]: c for c in schema["columns"]}
        self.lc = {c["name"].lower(): c["name"] for c in schema["columns"]}

    def col(self, name, kind=None):
        if not isinstance(name, str) or name.strip().lower() not in self.lc:
            raise ValueError(f"unknown column {name!r}; columns: {', '.join(self.cols)}")
        c = self.cols[self.lc[name.strip().lower()]]
        if kind and c["kind"] != kind:
            raise ValueError(f"column {c['name']!r} is a {c['kind']} column, not a {kind} column")
        return c

    def where(self, w):
        """-> (matching row indices, canonical condition dict) for a where-object."""
        if w is None:
            w = {}
        if not isinstance(w, dict):
            raise ValueError("where must be an object mapping column names to a value or a list of values")
        conds, canon = [], {}
        for k, v in w.items():
            c = self.col(k)
            if c["kind"] != "key":
                raise ValueError(f"where can only filter key columns; {c['name']!r} is a measure column")
            vals = v if isinstance(v, list) else [v]
            if not vals or any(isinstance(x, (dict, list)) for x in vals):
                raise ValueError(f"where value for {c['name']!r} must be a value or a list of values")
            conds.append((c, vals))
            if len(vals) == 1:
                cv = vals[0]
                if c.get("numeric"):
                    try:
                        cv = float(cv) / c.get("scale", 1.0)
                    except Exception:
                        raise ValueError(f"where value for numeric column {c['name']!r} must be a number")
                canon[c["dim"]] = cv
            else:
                canon[c["dim"]] = "|".join(sorted(canon_val(x) for x in vals))
        out = []
        for i, r in enumerate(self.rows):
            ok = True
            for c, vals in conds:
                x = r.get(c["name"])
                if c.get("numeric"):
                    ok = any(num_match(x, y) for y in vals)
                else:
                    ok = any(str(x).strip().lower() == str(y).strip().lower() for y in vals)
                if not ok:
                    break
            if ok:
                out.append(i)
        return out, canon

    def measure_cells(self, idx, cols):
        vals, cells, nnull = [], [], 0
        for i in idx:
            for c in cols:
                v = self.rows[i].get(c["name"])
                if v is None:
                    nnull += 1
                    continue
                vals.append(float(v)); cells.append(self.cells[(i, c["name"])])
        return vals, cells, nnull


def stats(vals):
    if not vals:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None, "range": None}
    return {"n": len(vals), "mean": sig(statistics.fmean(vals)), "median": sig(statistics.median(vals)), "min": sig(min(vals)),
            "max": sig(max(vals)), "range": sig(max(vals) - min(vals))}


def wref(w):
    if not w:
        return "all"
    return ";".join(f"{k}={','.join(str(x) for x in (v if isinstance(v, list) else [v]))}" for k, v in sorted(w.items(), key=lambda kv: str(kv[0]).lower()))


class Env:
    def __init__(self, case, table):
        self.case, self.t = case, table
        self.left, self.n_actions, self.n_invalid, self.done = BUDGET, 0, 0, False
        self.cap = MAX_ACTIONS - 1
        self.trajectory, self.final = [], None

    # ---------------- actions ----------------
    def run(self, a):
        """-> (ref, name, fields: ordered dict, facts: {field: fact key}, table rows or None)."""
        if not isinstance(a, dict):
            raise ValueError("the reply is not a JSON object")
        kind = a.get("action")
        args = a.get("args") or {}
        if not isinstance(args, dict):
            raise ValueError("args must be an object")
        t = self.t
        if kind == "inspect":
            tgt = a.get("target")
            if tgt == "schema":
                f = {"n_rows": len(t.rows)}
                for c in t.schema["columns"]:
                    if c["kind"] == "key":
                        vals = sorted({r.get(c["name"]) for r in t.rows if r.get(c["name"]) is not None}, key=lambda x: (isinstance(x, str), x))
                        f[f"values[{c['name']}]"] = ", ".join(fmt(x) for x in vals[:60]) + (f" ... ({len(vals)} distinct)" if len(vals) > 60 else "")
                return "inspect:schema", "schema", f, {}, None
            if tgt == "rows":
                idx, canon = t.where(args.get("where"))
                f = {"n_matching_rows": len(idx)}
                facts = {}
                if not idx:
                    facts["n_matching_rows"] = cond_key(canon)
                elif t.schema.get("layout", "long") == "long":
                    ks = []
                    for c in t.schema["columns"]:
                        if c["kind"] == "measure":
                            _, cells, nnull = t.measure_cells(idx, [c])
                            if cells and not nnull:
                                ks.append(cell_key("n", cells))
                    facts["n_matching_rows"] = ks
                self._row_idx = idx[:ROWS_SHOWN]
                return f"rows:{wref(args.get('where'))}", "rows", f, facts, [t.rows[i] for i in idx[:ROWS_SHOWN]]
            raise ValueError(f"unknown inspect target {tgt!r}; valid: schema, rows")
        if kind == "analysis":
            name = a.get("name")
            if name == "summarize":
                cols = args.get("columns") if args.get("columns") is not None else args.get("column")
                cols = cols if isinstance(cols, list) else [cols]
                cols = [t.col(c, "measure") for c in cols]
                idx, canon = t.where(args.get("where"))
                vals, cells, nnull = t.measure_cells(idx, cols)
                s = stats(vals)
                f = {"n": s["n"], "n_null": nnull, "mean": s["mean"], "median": s["median"], "min": s["min"], "max": s["max"], "range": s["range"]}
                facts = {}
                if cells:
                    for k in ("n", "mean", "median", "min", "max", "range"):
                        facts[k] = cell_key(k, cells)
                else:
                    facts["n"] = cond_key(canon)
                ref = f"summarize:{wref(args.get('where'))}:{'+'.join(c['name'] for c in cols)}"
                return ref, "summarize", f, facts, None
            if name == "groupby":
                by = t.col(args.get("by"), "key")
                col = t.col(args.get("column"), "measure")
                idx, canon = t.where(args.get("where"))
                groups = {}
                for i in idx:
                    g = t.rows[i].get(by["name"])
                    groups.setdefault(g, []).append(i)
                keys = sorted(groups, key=lambda x: (isinstance(x, str), x))
                if len(keys) > MAX_GROUPS:
                    raise ValueError(f"{len(keys)} groups; at most {MAX_GROUPS} allowed: narrow the where filter")
                f = {"n_groups": len(keys)}
                facts = {"n_groups": ngroups_key(canon, by["dim"])}
                for g in keys:
                    vals, cells, _ = t.measure_cells(groups[g], [col])
                    s = stats(vals)
                    gl = fmt(g)
                    for k in ("n", "mean", "median", "range"):
                        f[f"{k}[{gl}]"] = s[k]
                        if cells:
                            facts[f"{k}[{gl}]"] = cell_key(k, cells)
                ref = f"groupby:{wref(args.get('where'))}:by={by['name']}:{col['name']}"
                return ref, "groupby", f, facts, None
            raise ValueError(f"unknown analysis {name!r}; valid: summarize, groupby")
        if kind == "control":
            name = a.get("name")
            if name != "compare":
                raise ValueError(f"unknown control {name!r}; valid: compare")
            A, B = args.get("a"), args.get("b")
            if not isinstance(A, dict) or not isinstance(B, dict):
                raise ValueError("compare needs args a and b, each {\"where\": {...}, \"column\": \"<measure column>\"}")
            ca, cb = t.col(A.get("column"), "measure"), t.col(B.get("column"), "measure")
            ia, cna = t.where(A.get("where")); ib, cnb = t.where(B.get("where"))
            va, cella, _ = t.measure_cells(ia, [ca]); vb, cellb, _ = t.measure_cells(ib, [cb])
            sa, sb = stats(va), stats(vb)
            f = {"n_a": sa["n"], "mean_a": sa["mean"], "median_a": sa["median"], "n_b": sb["n"], "mean_b": sb["mean"], "median_b": sb["median"]}
            facts = {}
            if cella:
                facts.update(n_a=cell_key("n", cella), mean_a=cell_key("mean", cella), median_a=cell_key("median", cella))
            else:
                facts["n_a"] = cond_key(cna)
            if cellb:
                facts.update(n_b=cell_key("n", cellb), mean_b=cell_key("mean", cellb), median_b=cell_key("median", cellb))
            else:
                facts["n_b"] = cond_key(cnb)
            if va and vb:
                ma, mb = statistics.fmean(va), statistics.fmean(vb)
                da, db = statistics.median(va), statistics.median(vb)
                f["diff_mean"] = sig(ma - mb)
                f["ratio_mean"] = sig(ma / mb) if mb else None
                f["ratio_median"] = sig(da / db) if db else None
                facts["diff_mean"] = pair_key("diff_mean", cella, cellb)
                if mb:
                    facts["ratio_mean"] = pair_key("ratio_mean", cella, cellb)
                if db:
                    facts["ratio_median"] = pair_key("ratio_median", cella, cellb)
            else:
                f["diff_mean"] = f["ratio_mean"] = f["ratio_median"] = None
            ref = f"compare:{wref(A.get('where'))}:{ca['name']}:vs:{wref(B.get('where'))}:{cb['name']}"
            return ref, "compare", f, facts, None
        raise ValueError(f"unknown action {kind!r}; valid: inspect, analysis, control, verdict")

    def step(self, action):
        if self.done:
            raise RuntimeError("episode is over")
        if isinstance(action, dict) and action.get("action") == "verdict":
            self.final = action; self.done = True
            self.trajectory.append({"action": action, "kind": "verdict"})
            return "verdict recorded", True, {"cost": 0, "invalid": False}
        if self.n_actions >= self.cap or self.left <= 0:
            self.done = True
            self.trajectory.append({"action": action, "kind": "no_verdict"})
            return "no actions or budget left; episode ended without a verdict", True, {"cost": 0, "invalid": True}
        self._row_idx = None
        try:
            ref, name, fields, facts, rows = self.run(action)
            cost = 1
            self.left -= cost; invalid = False
        except (ValueError, TypeError, KeyError) as e:
            ref, name, fields, facts, rows, cost, invalid = "error", str((action or {}).get("name") or (action or {}).get("target") or (action or {}).get("action")) if isinstance(action, dict) else "invalid", {"error": str(e)}, {}, None, 0, True
            self.n_invalid += 1
        self.n_actions += 1
        obs = render(ref, name, fields, rows, cost, self.left, max(0, self.cap - self.n_actions))
        if self.n_actions >= self.cap or self.left <= 0:
            obs += "\nNo actions remain: this is your free verdict turn; reply with your verdict JSON."
        self.trajectory.append({"action": action, "kind": "invalid" if invalid else "action", "ref": ref, "fields": fields, "facts": facts,
                                "rows": rows, "row_idx": self._row_idx if not invalid else None, "cost": cost})
        return obs, False, {"cost": cost, "invalid": invalid, "ref": ref}


def render(ref, name, fields, rows, cost, left, actions_left):
    lines = [f"ref: {ref}", f"action: {name} (cost {cost}); budget left: {left}; actions left: {actions_left}"]
    if "error" in fields:
        lines.append(f"error: {fields['error']}")
        return "\n".join(lines)
    for k, v in fields.items():
        lines.append(f"{k}: {fmt(v)}")
    if rows is not None:
        if rows:
            cols = list(rows[0])
            lines.append(f"table (first {min(len(rows), ROWS_SHOWN)} matching rows):")
            lines.append(" | ".join(cols))
            for r in rows:
                lines.append(" | ".join(fmt(r.get(c)) for c in cols))
    return "\n".join(lines)


def norm_ref(r):
    return str(r).strip().strip("`").lower() if r is not None else ""


DERIVABLE = {"mean", "median", "min", "max", "range", "ratio_mean", "ratio_median", "diff_mean"}


def _listed(text):
    if not isinstance(text, str) or "..." in text:
        return None
    return [x.strip() for x in text.split(",") if x.strip()]


def _cite_value_ok(cited, shown):
    if close(cited, shown):
        return True
    if isinstance(shown, str):
        if isinstance(cited, str) and " ".join(shown.split()).lower() == " ".join(cited.split()).lower():
            return True
        items = _listed(shown)
        if isinstance(cited, list) and items is not None and len(cited) == len(items):
            return all(close(c, (float(x) if _isnum(x) else x)) for c, x in zip(cited, items))
    return False


def _isnum(x):
    try:
        float(x)
        return True
    except (TypeError, ValueError):
        return False


def score_trajectory(traj, hidden, table=None):
    """strict = verdict correct AND every citation valid AND the citations prove one decisive alternative. A decisive fact is proven by
    (a) citing a top-level field whose fact it is; (b) for a statistic over a cell set, citing every cell of the set as a table cell of an
    observed `rows` result (the statistic is then computable); for a replicate count in a wide row, citing every replicate cell of the row
    including the nulls; (c) for an untested condition, citing a schema `values[col]` list that lacks the condition's value for that column.
    proof_observed applies the same tests to everything observed in the episode (cited or not)."""
    observed = {}
    cost = n_actions = n_invalid = 0
    final = None
    for s in traj:
        if s["kind"] == "verdict":
            final = s["action"]
        elif s["kind"] in ("action", "invalid"):
            n_actions += 1; cost += s.get("cost", 0); n_invalid += s["kind"] == "invalid"
            if s["kind"] == "action":
                observed[norm_ref(s["ref"])] = s
    verdict = final.get("verdict") if isinstance(final, dict) else None
    verdict = verdict.strip().lower() if isinstance(verdict, str) else None
    ev = final.get("evidence") if isinstance(final, dict) else None
    ev = ev if isinstance(ev, list) else []
    C = {"facts": set(), "cells": set(), "nulls": set(), "lists": [], "groupbys": [], "listings": []}
    O = {"facts": set(), "cells": set(), "nulls": set(), "lists": [], "groupbys": [], "listings": []}

    def add_obs(o, k, into):
        fk = o["facts"].get(k)
        for x in (fk if isinstance(fk, list) else [fk] if fk else []):
            into["facts"].add(x)
        if k.startswith("values[") and table is not None:
            into["lists"].append((k[7:-1], o["fields"][k]))
        if table is not None and isinstance(o.get("action"), dict) and o["action"].get("name") == "groupby" and "n_groups" in o["fields"]:
            try:
                args = o["action"].get("args") or {}
                _, canon = table.where(args.get("where"))
                byc = table.col(args.get("by"), "key")
            except Exception:
                return
            labels = [x[2:-1] for x in o["fields"] if x.startswith("n[")]
            g = (cond_key(canon), byc, tuple(labels))
            if g not in into["groupbys"]:
                into["groupbys"].append(g)

    def add_cell(o, j, col, into, value):
        ri = o.get("row_idx") or []
        if table is None or j >= len(ri):
            return
        if value is None:
            into["nulls"].add((ri[j], col))
        else:
            cid = table.cells.get((ri[j], col))
            if cid:
                into["cells"].add(cid)

    for o in observed.values():
        for k in o["fields"]:
            add_obs(o, k, O)
        for j, r in enumerate(o.get("rows") or []):
            for col, v in r.items():
                add_cell(o, j, col, O, v)

    def add_listing(o, into):
        """a complete `rows` result (every matching row shown): its filter and the shown rows."""
        a = o.get("action") if isinstance(o.get("action"), dict) else {}
        if table is None or a.get("target") != "rows" or o["fields"].get("n_matching_rows", 99) > len(o.get("row_idx") or []):
            return
        try:
            _, canon = table.where((a.get("args") or {}).get("where"))
        except Exception:
            return
        g = (cond_key(canon), tuple(o.get("row_idx") or []))
        if g not in into["listings"]:
            into["listings"].append(g)

    for o in observed.values():
        add_listing(o, O)

    def cite(e):
        if not isinstance(e, dict):
            return None
        o = observed.get(norm_ref(e.get("ref")))
        if o is None:
            return None
        f = str(e.get("field", "")).strip()
        flds = o["fields"]
        fl = {k.lower(): k for k in flds}
        if f.lower() in fl and _cite_value_ok(e.get("value"), flds[fl[f.lower()]]):
            add_obs(o, fl[f.lower()], C)
            add_listing(o, C)
            return "top"
        hit = False
        for j, r in enumerate(o.get("rows") or []):
            rl = {k.lower(): k for k in r}
            if f.lower() in rl and close(e.get("value"), r[rl[f.lower()]]):
                hit = True
                add_cell(o, j, rl[f.lower()], C, r[rl[f.lower()]])
        if not hit:   # a list of values of one column of the shown rows (each item matched to a distinct row)
            v = e.get("value")
            items = v if isinstance(v, list) else (_listed(v) if isinstance(v, str) and "," in v else None)
            rows_ = o.get("rows") or []
            if items:
                used, ok = set(), True
                for it in items:
                    if isinstance(it, str) and _isnum(it):
                        it = float(it)
                    m = next((j for j, r in enumerate(rows_) if j not in used and
                              any(k.lower() == f.lower() and close(it, r[k]) for k in r)), None)
                    if m is None:
                        ok = False; break
                    used.add(m)
                if ok:
                    hit = True
                    for j in used:
                        col = next(k for k in rows_[j] if k.lower() == f.lower())
                        add_cell(o, j, col, C, rows_[j][col])
        if hit:
            add_listing(o, C)
        return "row" if hit else None

    kinds = [cite(e) for e in ev]
    cites_valid = bool(ev) and all(k is not None for k in kinds)
    fcells = hidden.get("fact_cells", {})
    fconds = hidden.get("fact_conds", {})
    inv = {v: k for k, v in table.cells.items()} if table is not None else {}

    def absent_by_list(cond, lists):
        for colname, text in lists:
            c = table.cols.get(colname) if table is not None else None
            vals = _listed(text)
            if not c or vals is None or c["dim"] not in cond:
                continue
            v = cond[c["dim"]]
            if c.get("numeric"):
                try:
                    vv = float(v) * c.get("scale", 1.0)
                except (TypeError, ValueError):
                    continue
                if not any(num_match(x, vv) for x in vals):
                    return True
            elif not any(x.lower() == str(v).strip().lower() for x in vals):
                return True
        return False

    fngroups = hidden.get("fact_ngroups", {})

    def absent_by_groupby(cond, gbs):
        """A groupby over the condition minus one key dimension lists every group (the runner refuses > MAX_GROUPS); if the condition's
        value for that dimension is not among the listed groups, the condition has no rows."""
        for ck, byc, labels in gbs:
            d = byc["dim"]
            if d not in cond:
                continue
            rest = {x: v for x, v in cond.items() if x != d}
            if cond_key(rest) != ck:
                continue
            v = cond[d]
            if byc.get("numeric"):
                try:
                    vv = float(v) * byc.get("scale", 1.0)
                except (TypeError, ValueError):
                    continue
                if not any(_isnum(x) and num_match(float(x), vv) for x in labels):
                    return True
            elif not any(x.strip().lower() == str(v).strip().lower() for x in labels):
                return True
        return False

    keycol = {c["dim"]: c for c in table.schema["columns"] if c["kind"] == "key"} if table is not None else {}

    def absent_by_listing(cond, listings):
        """a complete rows listing over the condition minus one key dimension, with no row at the condition's value."""
        for ck, ridx in listings:
            for d, v in cond.items():
                c = keycol.get(d)
                if c is None or cond_key({x: y for x, y in cond.items() if x != d}) != ck:
                    continue
                vals = [table.rows[i].get(c["name"]) for i in ridx]
                if c.get("numeric"):
                    try:
                        vv = float(v) * c.get("scale", 1.0)
                    except (TypeError, ValueError):
                        continue
                    if not any(_isnum(x) and num_match(float(x), vv) for x in vals):
                        return True
                elif not any(str(x).strip().lower() == str(v).strip().lower() for x in vals):
                    return True
        return False

    fwitness = hidden.get("fact_witness", {})

    def witnessed(k, S):
        w = fwitness.get(k)
        if not w:
            return False
        vals = []
        for cid in set(w["cells"]) & S["cells"]:
            i, col = inv[cid]
            x = table.rows[i].get(col)
            if _isnum(x):
                vals.append(float(x))
        return len(vals) >= 2 and max(vals) - min(vals) > w["gt"]

    def too_few_by_list(spec, lists):
        for colname, text in lists:
            c = table.cols.get(colname) if table is not None else None
            vals = _listed(text)
            if c and vals is not None and c["dim"] == spec["by"] and len(vals) < spec["min"]:
                return True
        return False

    def proven(k, S):
        if k in S["facts"]:
            return True
        if witnessed(k, S):
            return True
        if k in fngroups and too_few_by_list(fngroups[k], S["lists"]):
            return True
        fc = fcells.get(k)
        if fc and fc["cells"] and set(fc["cells"]) <= S["cells"]:
            if fc["stat"] in DERIVABLE:
                return True
            if fc["stat"] == "n" and table is not None and table.schema.get("layout") == "wide":
                rows = {inv[c][0] for c in fc["cells"] if c in inv}
                mcols = [c["name"] for c in table.schema["columns"] if c["kind"] == "measure"]
                return all((i, m) in S["nulls"] or table.cells.get((i, m)) in S["cells"] for i in rows for m in mcols)
        cd = fconds.get(k)
        return bool(cd) and (absent_by_list(cd, S["lists"]) or absent_by_groupby(cd, S["groupbys"]) or absent_by_listing(cd, S["listings"]))

    dec = hidden["decisive"]
    proof_observed = any(all(proven(x, O) for x in alt) for alt in dec)
    proof_cited = any(all(proven(x, C) for x in alt) for alt in dec)
    ok_v = verdict == hidden["verdict"]
    return {"verdict": verdict, "verdict_correct": ok_v, "proof_observed": proof_observed, "proof_cited": proof_cited,
            "citations_valid": cites_valid, "strict": int(ok_v and proof_cited and cites_valid), "verdict_accuracy": int(ok_v),
            "cost": cost, "n_actions": n_actions, "n_invalid": n_invalid, "no_verdict": final is None}


# ---------------- reply parsing (shared by every system) ----------------
def parse_action(text):
    """The last top-level JSON object in the visible reply (fences and think blocks removed); None if there is none."""
    s = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    s = s.replace("```json", "```")
    dec = json.JSONDecoder()
    found = None
    i = 0
    while i < len(s):
        j = s.find("{", i)
        if j < 0:
            break
        try:
            o, end = dec.raw_decode(s, j)
            if isinstance(o, dict) and "action" in o:
                found = o
            i = end
        except json.JSONDecodeError:
            i = j + 1
    return found
