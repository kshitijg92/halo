"""V3 v2-family oracle routes (W4): candidate action plans for a claim, replayed through the FROZEN engine (engine.py, byte-identical
copy of assay_lab/v2/code/engine.py), with citations found by probing the frozen scorer itself (no hand reasoning about fact keys).
A candidate is kept only if its verdict turn scores strict = 1."""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grammar as G  # noqa: E402
import wording as W  # noqa: E402
from engine import Env, Table, score_trajectory, fmt, MAX_ACTIONS  # noqa: E402

CAP = MAX_ACTIONS - 1
TOKEN_CAP = 2800


def table_of(hidden):
    t = hidden["table"]
    return Table(t["schema"], t["rows"], {(i, c): v for i, c, v in t["cells"]})


def dumps(o):
    return json.dumps(o, ensure_ascii=False)


# ------------------------------------------------------------------ action constructors
def S(schema, cond, measure, extra=None):
    mk, mv = G.measure_arg(schema, measure)
    return {"action": "analysis", "name": "summarize", "args": {"where": G.where_of(schema, {**cond, **(extra or {})}), mk: mv}}


def Sc(schema, cond, col):
    return {"action": "analysis", "name": "summarize", "args": {"where": G.where_of(schema, cond), "column": col}}


def R(schema, cond):
    return {"action": "inspect", "target": "rows", "args": {"where": G.where_of(schema, cond)}}


def SCHEMA():
    return {"action": "inspect", "target": "schema"}


def GB(schema, cond, by_dim, col):
    return {"action": "analysis", "name": "groupby", "args": {"where": G.where_of(schema, cond), "by": G.colname(schema, by_dim)["name"],
                                                             "column": col}}


def CMP(schema, ca, cola, cb, colb):
    return {"action": "control", "name": "compare", "args": {"a": {"where": G.where_of(schema, ca), "column": cola},
                                                             "b": {"where": G.where_of(schema, cb), "column": colb}}}


def wide(schema):
    return schema.get("layout") == "wide"


def mcol(schema, measure):
    return G.measure_cols(schema, measure)[0]


# ------------------------------------------------------------------ per-atom routes
def atom_routes(spec, schema, src):
    """-> list of (tag, [actions]) that may prove this atom (the replay decides)."""
    op = spec["op"]
    c = spec.get("cond", {})
    out = []
    keydims = [d for d in c if d not in ("imaging",)]
    if op in ("LEVEL", "REPLICATE"):
        m = spec["measure"]
        out.append(("summarize", [S(schema, c, m)]))
        out.append(("rows", [R(schema, c)]))
        if not wide(schema):
            for d in keydims:
                rest = {k: v for k, v in c.items() if k != d}
                out.append((f"groupby:{d}", [GB(schema, rest, d, mcol(schema, m))]))
        return out
    if op == "CTRL_RATIO":
        ctl = spec["control"]
        if ctl["kind"] == "column":
            ca, cb = c, c
        else:
            ca, cb = c, ctl["cond"]
        A, B = mcol(schema, spec["measure"]), mcol(schema, ctl["measure"])
        out.append(("compare", [CMP(schema, ca, A, cb, B)]))
        out.append(("compare_rev", [CMP(schema, cb, B, ca, A)]))
        out.append(("two_summarize", [Sc(schema, ca, A), Sc(schema, cb, B)]))
        if ctl["kind"] == "column":
            out.append(("rows", [R(schema, c)]))
            for d in keydims:
                rest = {k: v for k, v in c.items() if k != d}
                out.append((f"two_groupby:{d}", [GB(schema, rest, d, A), GB(schema, rest, d, B)]))
        else:   # CP: one groupby over treatments on the plate gives the compound and the DMSO wells
            rest = {k: v for k, v in c.items() if k != "pert"}
            out.append(("groupby:pert", [GB(schema, rest, "pert", A)]))
        return out
    if op == "TREND":
        m = mcol(schema, "GR")
        out.append(("groupby:dose", [GB(schema, c, "dose", m)]))
        return out
    if op in ("CONSISTENCY", "AT_LEAST_K"):
        m = mcol(schema, "GR")
        out.append((f"groupby:{spec['by']}", [GB(schema, c, spec["by"], m)]))
        return out
    raise KeyError(op)


def per_group_routes(spec, schema, table_recs):
    """Multi-summarize compositions for held-out operators: one summarize per dose / group (at most CAP)."""
    op = spec["op"]
    out = []
    if op not in ("TREND", "CONSISTENCY", "AT_LEAST_K"):
        return out
    m = mcol(schema, "GR")
    if op == "TREND":
        ds = sorted({G.sig(r["dose"], 3) for r in G.sel(table_recs, spec["cond"]) if spec["lo"] * 0.99 <= r["dose"] <= spec["hi"] * 1.01})
        if 2 <= len(ds) <= CAP:
            out.append(("per_dose_summarize", [Sc(schema, {**spec["cond"], "dose": d}, m) for d in ds]))
    elif op in ("CONSISTENCY", "AT_LEAST_K"):
        if op == "AT_LEAST_K":
            gs = list(spec["groups"])
        else:
            gs = sorted({r[spec["by"]] for r in table_recs if r.get(spec["by"]) is not None})
        if 2 <= len(gs) <= CAP:
            out.append(("per_group_summarize", [Sc(schema, {**spec["cond"], spec["by"]: g}, m) for g in gs]))
    return out


def claim_routes(spec, schema, src, table_recs, rng, max_combo=24):
    if spec["op"] in ("AND", "OR"):
        r1 = atom_routes(spec["parts"][0], schema, src)
        r2 = atom_routes(spec["parts"][1], schema, src)
        combos = list(itertools.product(r1, r2))
        rng.shuffle(combos)
        out = []
        for (t1, a1), (t2, a2) in combos[:max_combo]:
            acts = list(a1)
            for a in a2:
                if a not in acts:
                    acts.append(a)
            if len(acts) <= CAP:
                out.append((f"{t1}+{t2}", acts))
        return out
    out = atom_routes(spec, schema, src)
    out += per_group_routes(spec, schema, table_recs)
    return out


def with_prefixes(routes, spec, schema, rng):
    """Orientation variants: inspect schema first, or look at the target rows first (non-decisive steps inside the budget)."""
    out = []
    focus = spec["parts"][0]["cond"] if spec["op"] in ("AND", "OR") else spec.get("cond", {})
    for tag, acts in routes:
        out.append((tag, acts))
        if len(acts) + 1 <= CAP:
            out.append(("schema>" + tag, [SCHEMA()] + acts))
            ra = R(schema, focus)
            if ra not in acts:
                out.append(("look>" + tag, [ra] + acts))
        if len(acts) + 2 <= CAP and rng.random() < 0.5:
            out.append(("schema>look>" + tag, [SCHEMA(), R(schema, focus)] + acts))
    return out


# ------------------------------------------------------------------ replay and citations
def run(public, hidden, table, actions):
    env = Env(public, table)
    for a in actions:
        obs, done, info = env.step(a)
        if info.get("invalid") or done:
            return None
    return env


def disp(v):
    """A field value as the model sees it (engine fmt), parsed back to JSON (int, float, null or the shown string)."""
    s = fmt(v)
    try:
        return json.loads(s)
    except ValueError:
        return s


def _vstep(verdict, ev):
    a = {"action": "verdict", "verdict": verdict, "evidence": ev, "note": W.NOTE.get(verdict, "")}
    return {"action": a, "kind": "verdict"}


def _proves(env, hidden, table, ev, x):
    h = dict(hidden)
    h["decisive"] = [[x]]
    sc = score_trajectory(env.trajectory + [_vstep(hidden["verdict"], ev)], h, table)
    return sc["proof_cited"] and sc["citations_valid"]


def cite(env, hidden, table):
    """Evidence list proving one decisive alternative, or None."""
    obs = [s for s in env.trajectory if s["kind"] == "action"]
    facts = {}
    for s in obs:
        for f, fk in s["facts"].items():
            for x in (fk if isinstance(fk, list) else [fk]):
                facts.setdefault(x, (s["ref"], f, s["fields"][f]))
    inv = {cid: ic for ic, cid in table.cells.items()}
    probe_fields = []
    for s in obs:
        for f in s["fields"]:
            if f.startswith("values[") or f in ("n_groups", "n_matching_rows"):
                probe_fields.append([{"ref": s["ref"], "field": f, "value": disp(s["fields"][f])}])

    def cell_cites(x):
        fc = hidden["fact_cells"].get(x)
        if not fc:
            return []
        rows = {}
        for cid in fc["cells"]:
            if cid not in inv:
                return []
            i, col = inv[cid]
            rows.setdefault(i, set()).add(col)
        out = []
        for s in obs:
            ri = s.get("row_idx") or []
            if not s.get("rows") or not set(rows) <= set(ri):
                continue
            ev = []
            if table.schema.get("layout") == "wide":
                mcols = [c["name"] for c in table.schema["columns"] if c["kind"] == "measure"]
                for i in sorted(rows, key=ri.index):
                    for m in mcols:
                        ev.append({"ref": s["ref"], "field": m, "value": disp(table.rows[i].get(m))})
            else:
                cols = sorted({c for cs in rows.values() for c in cs})
                for col in cols:
                    vals = [disp(table.rows[i][col]) for i in sorted(rows, key=ri.index) if col in rows[i]]
                    ev.append({"ref": s["ref"], "field": col, "value": vals if len(vals) > 1 else vals[0]})
            out.append(ev)
        return out

    for alt in hidden["decisive"]:
        ev, ok = [], True
        for x in alt:
            if x in facts:
                ref, f, v = facts[x]
                e = [{"ref": ref, "field": f, "value": disp(v)}]
            else:
                e = next((c for c in probe_fields + cell_cites(x) if _proves(env, hidden, table, c, x)), None)
            if e is None:
                ok = False
                break
            for y in e:
                if y not in ev:
                    ev.append(y)
        if ok:
            return ev
    return None


def finish_route(public, hidden, table, actions):
    """-> (trajectory actions incl. verdict, messages) if strict, else None."""
    env = run(public, hidden, table, actions)
    if env is None:
        return None
    ev = cite(env, hidden, table)
    if ev is None:
        return None
    verdict = {"action": "verdict", "verdict": hidden["verdict"], "evidence": ev, "note": W.NOTE[hidden["verdict"]]}
    env2 = Env(public, table)
    msgs = [{"role": "user", "content": public["prompt"]}]
    for a in actions:
        obs, done, info = env2.step(a)
        msgs += [{"role": "assistant", "content": dumps(a)}, {"role": "user", "content": obs}]
    env2.step(verdict)
    sc = score_trajectory(env2.trajectory, hidden, table)
    if sc["strict"] != 1:
        return None
    msgs.append({"role": "assistant", "content": dumps(verdict)})
    return list(actions) + [verdict], msgs, sc


def est_tokens(msgs):
    return sum(len(m["content"]) for m in msgs) / 3.5


def replay_strict(public, hidden, trajectory):
    """Independent re-run of a stored trajectory through the frozen engine and scorer -> score dict."""
    table = table_of(hidden)
    env = Env(public, table)
    for a in trajectory:
        env.step(a)
    return score_trajectory(env.trajectory, hidden, table)


def features(actions):
    names = []
    for a in actions:
        if a["action"] == "inspect":
            names.append(a["target"])
        else:
            names.append(a["name"])
    return {"inspect": any(n in ("schema", "rows") for n in names), "schema": "schema" in names, "rows": "rows" in names,
            "groupby": "groupby" in names, "compare": "compare" in names, "multi_summarize": names.count("summarize") >= 2,
            "summarize": "summarize" in names, "n_actions": len(names), "shape": ">".join(names)}
