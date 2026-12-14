"""Fit diagnosis, step 3: independent re-derivation of every TRAINING label (growth, v2, kill train files), from the stored table and the
structured spec, without the generators. v2 operators reuse the second implementation in assay_lab/v2/code/verify_independent.py
(atom/values; imported read-only, its file loaders are not called). Kill M1 (protocol + amendments), M3 (QC gate), M4 (raw rows, GR from
counts) and growth are re-implemented here from the rule text in the prompts.
Writes fitdiag/labels.json. Run: python3 -I -B assay_lab/v3/fitdiag/labels.py"""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v2/code")
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import verify_independent as VI  # noqa: E402  (atom, values, eq; read-only)

V3 = Path("/workspace/participant/halo-assay-investigator/assay_lab/v3")
STAT = {"mean": statistics.fmean, "median": statistics.median}
SWAP = {"supported": "refuted", "refuted": "supported", "unresolved": "unresolved"}


def rows_dicts(t):
    names = [c["name"] for c in t["schema"]["columns"]]
    return [r if isinstance(r, dict) else dict(zip(names, r)) for r in t["rows"]]


def vals(schema, rows, cond, m):
    return VI.values(schema, rows, cond, m)


# ---------------- kill M1 ----------------
def in_scope(a, cond):
    k = a["kind"]
    if k == "agents":
        return cond["agent"].lower() in [x.lower() for x in a["vals"]]
    if k == "lines":
        return cond["line"].lower() in [x.lower() for x in a["vals"]]
    if k == "above":
        return cond["dose"] >= a["vals"] * 0.99
    if k == "below":
        return cond["dose"] < a["vals"] * 0.99
    raise KeyError(k)


def m1(h, schema, rows):
    cond = h["cond"]
    P = dict(h["base_params"])
    qc = None
    for a in h["amendments"]:
        if in_scope(a, cond):
            if a["param"] == "qc":
                qc = a
            else:
                P[a["param"]] = a["value"]
    term = h["term"]
    GR, cnt, ctrl, t0 = (vals(schema, rows, cond, m) for m in ("GR", "count", "ctrl", "t0"))
    info = {"eff_match": P == h["effective_params"]}
    if qc is not None:
        if not ctrl or not t0:
            return "unresolved", info
        q = statistics.fmean(ctrl) / statistics.fmean(t0)
        info["qc_q"] = q
        if q < qc["T"]:
            return "unresolved", info
    if term in ("potent", "inactive"):
        if len(GR) < P["min_call"]:
            return "unresolved", info
        x = STAT[P["stat"]](GR)
        held = x <= P["T_pot"] if term == "potent" else x >= P["T_inact"]
        info["x"] = x
    elif term == "inhibitory":
        if len(cnt) < P["min_call"] or not ctrl:
            return "unresolved", info
        x = statistics.fmean(cnt) / statistics.fmean(ctrl)
        held = x <= P["P_inhib"]
        info["x"] = x
    elif term == "cytotoxic":
        if len(cnt) < P["min_call"] or not t0:
            return "unresolved", info
        x = statistics.fmean(cnt) / statistics.fmean(t0)
        held = x < P["c_tox"]
        info["x"] = x
    elif term == "reproducible":
        if len(GR) < P["min_rep"]:
            return "unresolved", info
        x = max(GR) - min(GR)
        held = x <= P["delta"]
        info["x"] = x
    else:
        raise KeyError(term)
    v = "supported" if held else "refuted"
    return (SWAP[v] if h["negated"] else v), info


# ---------------- kill M3 ----------------
def m3(h, schema, rows):
    cond = h["spec"]["cond"]
    ctrl, t0 = vals(schema, rows, cond, "ctrl"), vals(schema, rows, cond, "t0")
    qc = h["qc"]
    T = {"ratio": qc["value"], "percent": 1 + qc["value"] / 100, "doublings": 2 ** qc["value"]}[qc["form"]]
    info = {"qc_T_match": abs(T - qc["T"]) < 1e-6 * max(1, T)}
    if not ctrl or not t0:
        return "unresolved", info
    q = statistics.fmean(ctrl) / statistics.fmean(t0)
    info["qc_q"] = q
    if q < T:
        return "unresolved", info
    return VI.atom("m3", schema, rows, h["spec"]), info


# ---------------- kill M4 ----------------
def gr_rows(schema, rows, cond):
    kc = VI.key_cols(schema)
    out = []
    names = {c["dim"]: c["name"] for c in schema["columns"] if c["kind"] == "measure"}
    for r in rows:
        if all(VI.eq(r[kc[d]["name"]], v, kc[d]) for d, v in cond.items()):
            if "GR" in names:
                if r.get(names["GR"]) is not None:
                    out.append(float(r[names["GR"]]))
            else:
                x, x0, xc = r.get(names["count"]), r.get(names["t0"]), r.get(names["ctrl"])
                if None not in (x, x0, xc):
                    out.append(2 ** (math.log2(x / x0) / math.log2(xc / x0)) - 1)
    return out


def m4(h, schema, rows):
    s = h["spec"]
    kc = VI.key_cols(schema)
    n_cond = sum(all(VI.eq(r[kc[d]["name"]], v, kc[d]) for d, v in s["cond"].items()) for r in rows)
    if n_cond < h.get("min_rows", 2):
        return "unresolved", {"n": n_cond}
    if s["op"] == "GR_COUNTS" or (s["op"] == "LEVEL" and s["measure"] == "GR"):
        v = gr_rows(schema, rows, s["cond"])
        x = STAT[s.get("stat", "mean")](v)
        info = {"x": x, "stat_value_match": h.get("stat_value") is None or abs(x - h["stat_value"]) <= 1e-3 * max(1, abs(x))}
        return ("supported" if VI.CMP[s["cmp"]](x, s["T"]) else "refuted"), info
    return VI.atom("m4", schema, rows, s), {}


# ---------------- growth ----------------
def growth(ep):
    h, pub = ep["hidden"], ep["public"]
    tab = pub["description"]["table"]
    hdr = tab[0]
    row = next(dict(zip(hdr, r)) for r in tab[1:] if dict(zip(hdr, r))["ref"] == h["target"])
    e = row["endpoint"]
    c = h["controls"][h["target"]]
    loss = None if c["time_zero"] is None or e is None else e < c["time_zero"]
    half = None if c["vehicle"] is None or e is None else 2 * e <= c["vehicle"]
    rule = h["rule"]
    def tv(x):
        return {True: "supported", False: "refuted", None: "unresolved"}[x]
    if rule == "loss":
        v = tv(loss)
    elif rule == "half":
        v = tv(half)
    elif rule == "both":
        v = "refuted" if False in (loss, half) else ("supported" if loss and half else "unresolved")
    elif rule == "either":
        v = "supported" if True in (loss, half) else ("refuted" if loss is False and half is False else "unresolved")
    else:
        raise KeyError(rule)
    m = {}
    if loss is not None:
        m["loss_rel"] = (e - c["time_zero"]) / c["time_zero"]
    if half is not None:
        m["half_rel"] = (2 * e - c["vehicle"]) / c["vehicle"]
    return v, m


out = {"growth": {}, "v2": {}, "kill": {}}
summary = {}
g_eps = [json.loads(l) for l in open(V3 / "wording/rendered/growth_train.jsonl")]
for ep in g_eps:
    v, m = growth(ep)
    out["growth"][ep["episode_id"]] = {"type": ep["hidden"]["rule"], "stored": ep["hidden"]["verdict"], "recomputed": v, **m}
for ep in map(json.loads, open(V3 / "v2/train.jsonl")):
    h = ep["hidden"]
    t = h["table"]
    v = VI.atom(ep["episode_id"], t["schema"], rows_dicts(t), h["spec"])
    out["v2"][ep["episode_id"]] = {"type": ep["axes"]["claim_type"], "stored": h["verdict"], "recomputed": v, "margin_ratio": h.get("margin_ratio")}
for ep in map(json.loads, open(V3 / "kill/train.jsonl")):
    h = ep["hidden"]
    t = ep["table"]
    schema, rows = t["schema"], rows_dicts(t)
    mech = ep["axes"]["mechanic"]
    if mech == "M1":
        v, info = m1(h, schema, rows)
    elif mech == "M2":
        v, info = VI.atom("m2", schema, rows, h["spec"]), {}
    elif mech == "M3":
        v, info = m3(h, schema, rows)
    else:
        v, info = m4(h, schema, rows)
    out["kill"][ep["episode_id"]] = {"type": mech, "sub": h.get("subtype"), "stored": h["verdict"], "recomputed": v, **info}
for fam, d in out.items():
    mism = {k: x for k, x in d.items() if x["stored"] != x["recomputed"]}
    flags = Counter()
    for x in d.values():
        for k in ("eff_match", "qc_T_match", "stat_value_match"):
            if k in x and not x[k]:
                flags[k + "_false"] += 1
    summary[fam] = {"n": len(d), "mismatches": len(mism), "mismatch_by_type": dict(Counter(x["type"] for x in mism.values())),
                    "mismatch_examples": dict(list(mism.items())[:8]), "flags": dict(flags)}
(V3 / "fitdiag/labels.json").write_text(json.dumps({"summary": summary, "per_episode": out}, indent=1))
print(json.dumps(summary, indent=1)[:4000])
