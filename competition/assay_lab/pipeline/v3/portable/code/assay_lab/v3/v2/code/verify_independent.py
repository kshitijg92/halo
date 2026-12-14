"""Independent re-derivation of every reference verdict (second implementation; does not import grammar.py or gen.py).
Reads the RENDERED table of each item (what the runner serves) and the structured spec in the hidden file, re-implements filtering,
statistics, every operator and the three-valued composition, and compares with the stored verdict. Also reports the distance of every
decisive statistic from its threshold relative to the citation tolerance (1% / 0.005).
Usage: python3 -I verify_independent.py train|test -> out/verify_independent_<split>.json
[V3 W4 copy, patched: reads V3 episode files (hidden["table"] rows/schema, hidden["spec"]); usage: python3 -I -B verify_independent.py EPISODES.jsonl;
the re-implementation below (filtering, statistics, operators, composition) is unchanged.]"""
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))  # PORTABLE (path)
import guard  # noqa: E402

guard.install()
V2 = Path(__file__).resolve().parents[1]
TABLES = {}


def load(path):
    eps = [json.loads(l) for l in open(path)]
    for e in eps:
        TABLES[e["public"]["case_id"]] = e["hidden"]["table"]
    return {e["public"]["case_id"]: e["public"] for e in eps}, {e["public"]["case_id"]: e["hidden"] for e in eps}


def rows_of(cid):
    t = TABLES[cid]
    return t["schema"], t["rows"]


def key_cols(schema):
    return {c["dim"]: c for c in schema["columns"] if c["kind"] == "key"}


def meas_cols(schema, m):
    return [c["name"] for c in schema["columns"] if c["kind"] == "measure" and c["dim"] == m]


def eq(rendered, canon, c):
    if c.get("numeric"):
        target = float(canon) * c.get("scale", 1.0)
        return abs(float(rendered) - target) <= 0.01 * abs(target) + 1e-12
    return str(rendered).lower() == str(canon).lower()


def values(schema, rows, cond, measure):
    kc = key_cols(schema)
    out = []
    for r in rows:
        if all(eq(r[kc[d]["name"]], v, kc[d]) for d, v in cond.items()):
            for m in meas_cols(schema, measure):
                if r.get(m) is not None:
                    out.append(float(r[m]))
    return out


CMP = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b}
STAT = {"mean": statistics.fmean, "median": statistics.median}
TIGHT = []   # (case, what, distance in tolerance units)


def tol(v):
    return max(0.005, 0.01 * abs(v))


def atom(cid, schema, rows, s):
    op = s["op"]
    if op in ("AND", "OR"):
        vs = [atom(cid, schema, rows, p) for p in s["parts"]]
        if op == "AND":
            return "refuted" if "refuted" in vs else ("supported" if all(v == "supported" for v in vs) else "unresolved")
        return "supported" if "supported" in vs else ("refuted" if all(v == "refuted" for v in vs) else "unresolved")
    if op == "LEVEL":
        v = values(schema, rows, s["cond"], s["measure"])
        if not v:
            return "unresolved"
        x = STAT[s["stat"]](v)
        TIGHT.append((cid, "level", abs(x - s["T"]) / tol(s["T"])))
        return "supported" if CMP[s["cmp"]](x, s["T"]) else "refuted"
    if op == "CTRL_RATIO":
        a = values(schema, rows, s["cond"], s["measure"])
        c = s["control"]
        b = values(schema, rows, s["cond"] if c["kind"] == "column" else c["cond"], c["measure"])
        if not a or not b:
            return "unresolved"
        r = STAT[s["stat"]](a) / STAT[s["stat"]](b)
        TIGHT.append((cid, "ratio", abs(r - s["T"]) / tol(s["T"])))
        return "supported" if CMP[s["cmp"]](r, s["T"]) else "refuted"
    if op == "REPLICATE":
        v = values(schema, rows, s["cond"], s["measure"])
        if len(v) < s["min_n"]:
            return "unresolved"
        rg = max(v) - min(v)
        TIGHT.append((cid, "replicate", abs(rg - s["delta"]) / tol(s["delta"])))
        return "supported" if rg <= s["delta"] else "refuted"
    if op == "TREND":
        kc = key_cols(schema)
        dc = kc["dose"]
        ds = sorted({float(r[dc["name"]]) / dc.get("scale", 1.0) for r in rows
                     if all(eq(r[kc[d]["name"]], v, kc[d]) for d, v in s["cond"].items())})
        ds = [d for d in ds if s["lo"] * 0.99 <= d <= s["hi"] * 1.01]
        if len(ds) < 3:
            return "unresolved"
        groups = [values(schema, rows, {**s["cond"], "dose": d}, s["measure"]) for d in ds]
        if any(len(g) < s["min_n"] for g in groups):
            return "unresolved"
        m = [statistics.fmean(g) for g in groups]
        ups = [m[i + 1] - m[i] for i in range(len(m) - 1)]
        for u in ups:
            TIGHT.append((cid, "trend", abs(u - s["eps"]) / tol(s["eps"])))
        return "supported" if all(u <= s["eps"] for u in ups) else "refuted"
    if op in ("CONSISTENCY", "AT_LEAST_K"):
        kc = key_cols(schema)
        bc = kc[s["by"]]
        groups = sorted({r[bc["name"]] for r in rows if all(eq(r[kc[d]["name"]], v, kc[d]) for d, v in s["cond"].items())})
        vals = {g: values(schema, rows, {**s["cond"], s["by"]: g}, s["measure"]) for g in groups}
        vals = {g: v for g, v in vals.items() if v}
        res = {}
        if op == "AT_LEAST_K":
            vals = {g: v for g, v in vals.items() if g in s["groups"]}
        for g, v in vals.items():
            x = STAT[s["stat"]](v)
            TIGHT.append((cid, op.lower(), abs(x - s["T"]) / tol(s["T"])))
            res[g] = CMP[s["cmp"]](x, s["T"])
        if op == "CONSISTENCY":
            if len(res) < s["min_groups"]:
                return "unresolved"
            return "supported" if all(res.values()) else "refuted"
        parts = [("supported" if res[g] else "refuted") if g in res else "unresolved" for g in s["groups"]]
        n, k = len(parts), s["k"]
        if parts.count("supported") >= k:
            return "supported"
        if parts.count("refuted") > n - k:
            return "refuted"
        return "unresolved"
    raise KeyError(op)


def main(split):
    pub, hid = load(split)
    split = Path(split).stem
    mism = []
    for cid, h in hid.items():
        schema, rows = rows_of(cid)
        v = atom(cid, schema, rows, h["spec"])
        if v != h["verdict"]:
            mism.append({"case_id": cid, "stored": h["verdict"], "recomputed": v})
    tight = sorted(TIGHT, key=lambda x: x[2])[:10]
    out = {"split": split, "n": len(hid), "mismatches": mism, "min_distance_in_tolerance_units": tight[:10]}
    (V2 / "out").mkdir(exist_ok=True)
    (V2 / "out" / f"verify_independent_{split}.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({"split": split, "n": len(hid), "mismatches": len(mism), "closest": tight[:5]}, indent=0))


if __name__ == "__main__":
    main(sys.argv[1])
