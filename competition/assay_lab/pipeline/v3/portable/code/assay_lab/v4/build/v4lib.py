"""V4 data library: note-first targets for the v2 and kill families (lever 1 of assay_lab/v3/fitdiag/FIT_DIAGNOSIS.md §5).

Every v2/kill assistant turn becomes {"note": <short check>, **action}; the verdict turn is {"note", "action", "verdict", "evidence"}
(the old formulaic trailing note is dropped). Notes are built from the episode's OWN observations: a number in a note is either a value
an earlier observation showed (formatted exactly as the env formats it, engine.fmt) or the result of a stated operation on such values
("= x"); thresholds come from the claim, the protocol or the table description. The truth value a note states is recomputed here from
the stored table (vendored second implementation, below) and must equal the stored gold verdict, part by part; anything the builder
cannot ground in the observations falls back to a short generic note (counted).

Paths resolve from this file's location (assay_lab/v4/build/ -> assay_lab), so the same code runs in the repo and in a relocated
portable work tree. Imports the frozen env/scorer through assay_lab/v3/envs (sha-pinned there). Stdlib + tokenizers only."""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import statistics  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]          # assay_lab
ROOT = LAB.parent              # project (or work-tree) root
V3 = LAB / "v3"
if str(V3 / "envs") not in sys.path:
    sys.path.insert(0, str(V3 / "envs"))
import _common as C  # noqa: E402  (installs the V3 path guard)
import _engine as EN  # noqa: E402  (frozen engine.py / kengine.py, sha-pinned)

E = EN.E
FAM = {"v2": EN.Fam("v2"), "kill": EN.Fam("kill")}
STAT = {"mean": statistics.fmean, "median": statistics.median}
CMP = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b}
SWAP = {"supported": "refuted", "refuted": "supported", "unresolved": "unresolved"}
TRUTH = {"supported": "true", "refuted": "false", "unresolved": "unknown"}
TOKDIR = ROOT / "day1_tests/assay_v2/hf/qwen3-8b"
TOK_SHA = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"

_TK = None


def tokenizer():
    global _TK
    if _TK is None:
        import hashlib
        from tokenizers import Tokenizer
        p = TOKDIR / "tokenizer.json"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == TOK_SHA, "tokenizer.json sha256"
        _TK = Tokenizer.from_file(str(p))
    return _TK


def ntok_target(s):
    """tokens the model must generate for this reply: the text plus <|im_end|> (the eval's max_new_tokens counts both)."""
    return len(tokenizer().encode(s + "<|im_end|>", add_special_tokens=False).ids)


def ntok_row(msgs):
    """Halo's row length: chat.jinja render (string level, checked against HF in v3/train/tokens.py), no special tokens added."""
    return len(tokenizer().encode(C.chat_jinja_render(msgs), add_special_tokens=False).ids)


def f(x):
    """the env's own number format (engine.fmt: 4 significant digits, %.6g)."""
    return str(x) if isinstance(x, int) and not isinstance(x, bool) else E.fmt(float(x))


def ft(x):
    """a threshold as written in specs (no rounding beyond %.6g)."""
    return f"{float(x):.6g}"


# ------------------------------------------------------------------ vendored second implementation (from v2/code/verify_independent.py)
def key_cols(schema):
    return {c["dim"]: c for c in schema["columns"] if c["kind"] == "key"}


def meas_cols(schema, m):
    return [c["name"] for c in schema["columns"] if c["kind"] == "measure" and c["dim"] == m]


def eq(rendered, canon, c):
    if c.get("numeric"):
        target = float(canon) * c.get("scale", 1.0)
        return rendered is not None and abs(float(rendered) - target) <= 0.01 * abs(target) + 1e-12
    return str(rendered).lower() == str(canon).lower()


def match_idx(schema, rows, cond):
    kc = key_cols(schema)
    return [i for i, r in enumerate(rows) if all(d in kc and eq(r.get(kc[d]["name"]), v, kc[d]) for d, v in cond.items())]


def cells_of(schema, rows, cond, measure):
    """[(row index, column name, value)] of the non-null measure cells of the rows matching cond."""
    out = []
    for i in match_idx(schema, rows, cond):
        for m in meas_cols(schema, measure):
            if rows[i].get(m) is not None:
                out.append((i, m, float(rows[i][m])))
    return out


def vals(schema, rows, cond, measure):
    return [v for _, _, v in cells_of(schema, rows, cond, measure)]


def atom_verdict(schema, rows, s):
    op = s["op"]
    if op in ("AND", "OR"):
        vs = [atom_verdict(schema, rows, p) for p in s["parts"]]
        if op == "AND":
            return "refuted" if "refuted" in vs else ("supported" if all(v == "supported" for v in vs) else "unresolved")
        return "supported" if "supported" in vs else ("refuted" if all(v == "refuted" for v in vs) else "unresolved")
    if op == "LEVEL":
        v = vals(schema, rows, s["cond"], s["measure"])
        return "unresolved" if not v else ("supported" if CMP[s["cmp"]](STAT[s["stat"]](v), s["T"]) else "refuted")
    if op == "CTRL_RATIO":
        a = vals(schema, rows, s["cond"], s["measure"])
        c = s["control"]
        b = vals(schema, rows, s["cond"] if c["kind"] == "column" else c["cond"], c["measure"])
        if not a or not b:
            return "unresolved"
        return "supported" if CMP[s["cmp"]](STAT[s["stat"]](a) / STAT[s["stat"]](b), s["T"]) else "refuted"
    if op == "REPLICATE":
        v = vals(schema, rows, s["cond"], s["measure"])
        if len(v) < s["min_n"]:
            return "unresolved"
        return "supported" if max(v) - min(v) <= s["delta"] else "refuted"
    if op == "GR_COUNTS":
        g = gr_counts(schema, rows, s["cond"])
        if not g:
            return "unresolved"
        return "supported" if CMP[s["cmp"]](statistics.fmean(g), s["T"]) else "refuted"
    raise KeyError(op)


def gr_counts(schema, rows, cond):
    names = {c["dim"]: c["name"] for c in schema["columns"] if c["kind"] == "measure"}
    out = []
    for i in match_idx(schema, rows, cond):
        r = rows[i]
        x, x0, xc = r.get(names.get("count")), r.get(names.get("t0")), r.get(names.get("ctrl"))
        if None not in (x, x0, xc):
            out.append(2 ** (math.log2(x / x0) / math.log2(xc / x0)) - 1)
    return out


# ------------------------------------------------------------------ what the trajectory observed
class Obs:
    """What the episode's observations showed, keyed like the scorer: fact id (engine.cell_key / pair_key over cell ids) -> value,
    plus the table cells shown in `rows` results."""

    def __init__(self, fam, ep, traj):
        self.fam = fam
        self.table = FAM[fam].table(ep)
        self.schema = self.table.schema
        self.rows = self.table.rows
        self.facts = {}
        self.cells = set()
        for o in traj:
            if o.get("kind") != "action":
                continue
            fl = o.get("fields") or {}
            for k, fid in (o.get("facts") or {}).items():
                if isinstance(fid, str) and fl.get(k) is not None:
                    self.facts.setdefault(fid, fl[k])
            ri = o.get("row_idx") or []
            for j, r in enumerate(o.get("rows") or []):
                if j < len(ri):
                    for col, v in r.items():
                        if v is not None:
                            self.cells.add((ri[j], col))

    def ids(self, cells):
        return [self.table.cells[(i, m)] for i, m, _ in cells]

    def stat(self, kind, cells, x):
        """the observed value of `kind` (mean/median/range/min/max/n) over exactly these cells; it must equal x at the env's precision."""
        if not cells:
            return None
        v = self.facts.get(E.cell_key(kind, self.ids(cells)))
        if v is None:
            return None
        if kind != "n" and not same(v, x):
            raise NoNote(f"observed {kind} {v} != recomputed {x}")
        return v

    def ratio(self, stat, a, b, r):
        """observed compare ratio of cells a over cells b: ('direct', v) if shown as a/b, ('reversed', v) if shown as b/a."""
        ia, ib = self.ids(a), self.ids(b)
        v = self.facts.get(E.pair_key(f"ratio_{stat}", ia, ib))
        if v is not None:
            if not same(v, r):
                raise NoNote("observed ratio != recomputed")
            return "direct", v
        v = self.facts.get(E.pair_key(f"ratio_{stat}", ib, ia))
        if v is not None:
            if not same(v, 1 / r):
                raise NoNote("observed reversed ratio != recomputed")
            return "reversed", v
        return None

    def shown(self, cells):
        return bool(cells) and all((i, m) in self.cells for i, m, _ in cells)


def _isnum(s):
    try:
        float(s)
        return True
    except (TypeError, ValueError):
        return False


def same(v, x):
    return v is not None and x is not None and abs(float(v) - E.sig(float(x), 4)) <= 1e-9 * max(1.0, abs(float(x)))


class NoNote(Exception):
    """the builder cannot ground this note in the observations; the caller falls back."""


# ------------------------------------------------------------------ part notes
def part_note(O, s):
    """(text, verdict) for one atom part; text uses observed values (or a stated computation over shown cells)."""
    op = s["op"]
    sch, rows = O.schema, O.rows
    v = atom_verdict(sch, rows, s)
    if op == "LEVEL":
        cs = cells_of(sch, rows, s["cond"], s["measure"])
        if not cs:
            return "no rows", v
        x = STAT[s["stat"]]([c[2] for c in cs])
        got = O.stat(s["stat"], cs, x)
        if got is not None:
            disp = f"{s['stat']} {f(got)}"
            shown_x = float(got)
        elif O.shown(cs):
            disp = f"{s['stat']} of {len(cs)} values = {f(x)}"
            shown_x = E.sig(x, 4)
        else:
            raise NoNote("LEVEL value not observed")
        return f"{disp} {s['cmp']} {ft(s['T'])}? {yn(s['cmp'], shown_x, s['T'], v)}", v
    if op == "CTRL_RATIO":
        a = cells_of(sch, rows, s["cond"], s["measure"])
        c = s["control"]
        cb = s["cond"] if c["kind"] == "column" else c["cond"]
        b = cells_of(sch, rows, cb, c["measure"])
        if not a or not b:
            return "no rows", v
        sa, sb = STAT[s["stat"]]([x[2] for x in a]), STAT[s["stat"]]([x[2] for x in b])
        r = sa / sb
        hit = O.ratio(s["stat"], a, b, r)
        if hit and hit[0] == "direct":
            disp, rx = f"ratio {f(hit[1])}", float(hit[1])
        elif hit:
            rx = E.sig(1 / float(hit[1]), 4)
            disp = f"ratio 1/{f(hit[1])} = {f(rx)}"
        else:
            ga = O.stat(s["stat"], a, sa)
            gb = O.stat(s["stat"], b, sb)
            if ga is not None and gb is not None:
                rx = E.sig(float(ga) / float(gb), 4)
                disp = f"ratio {f(ga)}/{f(gb)} = {f(rx)}"
            elif O.shown(a) and O.shown(b):
                rx = E.sig(r, 4)
                disp = f"ratio of {s['stat']}s = {f(rx)}"
            else:
                raise NoNote("ratio not observed")
        return f"{disp} {s['cmp']} {ft(s['T'])}? {yn(s['cmp'], rx, s['T'], v)}", v
    if op == "REPLICATE":
        cs = cells_of(sch, rows, s["cond"], s["measure"])
        n = len(cs)
        if n < s["min_n"]:
            if n == 0:
                return "no rows", v
            gn = O.stat("n", cs, n)
            if gn is None and not O.shown(cs):
                raise NoNote("replicate n not observed")
            return f"n {n} < {s['min_n']}", v
        xs = [x[2] for x in cs]
        rg = max(xs) - min(xs)
        got = O.stat("range", cs, rg)
        if got is not None:
            disp, rx = f"range {f(got)}", float(got)
        else:
            gmin, gmax = O.stat("min", cs, min(xs)), O.stat("max", cs, max(xs))
            if gmin is not None and gmax is not None:
                rx = E.sig(float(gmax) - float(gmin), 4)
                disp = f"range {f(gmax)}-{f(gmin)} = {f(rx)}"
            elif O.shown(cs):
                rx = E.sig(rg, 4)
                disp = f"range of {n} values = {f(rx)}"
            else:
                raise NoNote("range not observed")
        return f"n {n} >= {s['min_n']}; {disp} <= {ft(s['delta'])}? {yn('<=', rx, s['delta'], v)}", v
    if op == "GR_COUNTS":
        names = {c["dim"]: c["name"] for c in sch["columns"] if c["kind"] == "measure"}
        idx = match_idx(sch, rows, s["cond"])
        cs = [(i, names[m], rows[i][names[m]]) for i in idx for m in ("count", "t0", "ctrl") if rows[i].get(names[m]) is not None]
        g = gr_counts(sch, rows, s["cond"])
        if not g:
            return "no rows", v
        if not O.shown(cs):
            raise NoNote("counts not observed")
        x = E.sig(statistics.fmean(g), 4)
        return (f"GR per row = {', '.join(f(y) for y in g)}; mean = {f(x)} {s['cmp']} {ft(s['T'])}? "
                f"{yn(s['cmp'], x, s['T'], v)}"), v
    raise NoNote(f"op {op}")


def yn(cmp, shown, T, verdict):
    """'yes'/'no' for the comparison on the SHOWN value; it must agree with the gold part verdict (else the note would mislead)."""
    ok = CMP[cmp](float(shown), float(T))
    want = verdict == "supported"
    if ok != want:
        raise NoNote("shown value disagrees with the gold comparison (precision)")
    return "yes" if ok else "no"


def spec_note(O, s, gold, compact=False):
    """note for a v2-style spec (atom or AND/OR) ending in '-> <gold>'."""
    if s["op"] not in ("AND", "OR"):
        t, v = part_note(O, s)
        if v != gold:
            raise NoNote("part verdict != gold")
        return f"{t} -> {gold}"
    bits, vs = [], []
    for i, p in enumerate(s["parts"]):
        pv = atom_verdict(O.schema, O.rows, p)
        vs.append(pv)
        decisive = (s["op"] == "AND" and pv == "refuted") or (s["op"] == "OR" and pv == "supported")
        try:
            t, _ = part_note(O, p)
            bits.append((i, f"part {i + 1}: {t} -> {TRUTH[pv]}", decisive))
        except NoNote:
            bits.append((i, None, decisive))
    comb = atom_verdict(O.schema, O.rows, s)
    if comb != gold:
        raise NoNote("combined verdict != gold")
    dec = [b for b in bits if b[2]]
    if dec:   # one decisive part settles it: AND with a false part, OR with a true part
        keep = [b for b in dec if b[1] is not None][:1]
        if not keep:
            raise NoNote("decisive part not observed")
        others = [] if compact else [b for b in bits if not b[2] and b[1] is not None]
        use = sorted(keep + others)
    else:     # every part is needed (AND true, OR false, or unknown)
        if any(b[1] is None for b in bits):
            raise NoNote("a needed part is not observed")
        use = bits
    txt = "; ".join(b[1] for b in use)
    if len(use) < len(bits):
        txt += "; " + "; ".join(f"part {i + 1}: not needed" for i, _, _ in bits if all(u[0] != i for u in use))
    return f"{txt}; {s['op']} -> {gold}"


TERM_RULE = {"potent": lambda P: (f"{P['stat']} GR", "<=", P["T_pot"]), "inactive": lambda P: (f"{P['stat']} GR", ">=", P["T_inact"]),
             "inhibitory": lambda P: ("count/ctrl", "<=", P["P_inhib"]), "cytotoxic": lambda P: ("count/t0", "<", P["c_tox"]),
             "reproducible": lambda P: ("GR range", "<=", P["delta"])}


def qc_text(O, cond, T, Tdisp):
    """'QC ctrl/t0 <q> >= <T>? yes|no' from the observed ctrl-vs-t0 compare (or the two observed means)."""
    ctrl, t0 = cells_of(O.schema, O.rows, cond, "ctrl"), cells_of(O.schema, O.rows, cond, "t0")
    if not ctrl or not t0:
        raise NoNote("QC rows missing")
    mc, m0 = statistics.fmean([c[2] for c in ctrl]), statistics.fmean([c[2] for c in t0])
    q = mc / m0
    hit = O.ratio("mean", ctrl, t0, q)
    if hit and hit[0] == "direct":
        disp, qx = f(hit[1]), float(hit[1])
    elif hit:
        qx = E.sig(1 / float(hit[1]), 4)
        disp = f"1/{f(hit[1])} = {f(qx)}"
    else:
        ga, gb = O.stat("mean", ctrl, mc), O.stat("mean", t0, m0)
        if ga is not None and gb is not None:
            qx = E.sig(float(ga) / float(gb), 4)
            disp = f"{f(ga)}/{f(gb)} = {f(qx)}"
        elif O.shown(ctrl) and O.shown(t0):
            qx = E.sig(q, 4)
            disp = f"mean ctrl/mean t0 = {f(qx)}"
        else:
            raise NoNote("QC not observed")
    ok_true = q >= T
    if (qx >= T) != ok_true:
        raise NoNote("QC display precision")
    return f"QC ctrl/t0 {disp} >= {Tdisp}? {'yes' if ok_true else 'no'}", ok_true


def m1_note(O, ep, old_note):
    h = ep["hidden"]
    cond, term, P = h["cond"], h["term"], h["effective_params"]
    m = re.search(r"(amendment A\d+ applies|no amendment applies)", old_note or "")
    head = m.group(1) if m else ("amendment applies" if h.get("applied_amendment") is not None else "no amendment applies")
    parts = [head]
    qa = next((a for a in h.get("amendments") or [] if a.get("param") == "qc" and _in_scope(a, cond)), None)
    if qa is not None:
        t, ok = qc_text(O, cond, qa["T"], ft(qa["T"]))
        parts.append(t)
        if not ok:
            if h["verdict"] != "unresolved":
                raise NoNote("M1 QC fail but gold not unresolved")
            return "; ".join(parts) + " -> QC fails -> unresolved"
    lab, cmp, T = TERM_RULE[term](P)
    GR, cnt = cells_of(O.schema, O.rows, cond, "GR"), cells_of(O.schema, O.rows, cond, "count")
    need = P["min_rep"] if term == "reproducible" else P["min_call"]
    base = GR if term in ("potent", "inactive", "reproducible") else cnt
    rule = f"{term} means {lab} {cmp} {ft(T)}" + (f" with n >= {need}" if term == "reproducible" else "")
    if len(base) < need:
        if h["verdict"] != "unresolved":
            raise NoNote("M1 floor but gold not unresolved")
        if not base:
            return "; ".join(parts + [rule, "no rows"]) + " -> unresolved"
        gn = O.stat("n", base, len(base))
        if gn is None and not O.shown(base):
            raise NoNote("M1 n not observed")
        return "; ".join(parts + [rule, f"n {len(base)} < {need}"]) + " -> unresolved"
    if term in ("potent", "inactive"):
        sp = {"op": "LEVEL", "cond": cond, "measure": "GR", "stat": P["stat"], "cmp": cmp, "T": T}
    elif term == "inhibitory":
        sp = {"op": "CTRL_RATIO", "cond": cond, "measure": "count", "control": {"kind": "column", "measure": "ctrl"}, "stat": "mean",
              "cmp": cmp, "T": T}
    elif term == "cytotoxic":
        sp = {"op": "CTRL_RATIO", "cond": cond, "measure": "count", "control": {"kind": "column", "measure": "t0"}, "stat": "mean",
              "cmp": cmp, "T": T}
    else:
        sp = {"op": "REPLICATE", "cond": cond, "measure": "GR", "delta": T, "min_n": need}
    t, pv = part_note(O, sp)
    held = pv == "supported"
    v = "supported" if held else "refuted"
    v = SWAP[v] if h["negated"] else v
    if v != h["verdict"]:
        raise NoNote("M1 recomputed verdict != gold")
    t = re.sub(r"^n \d+ >= \d+; ", "", t)
    return "; ".join(parts + [rule, f"{t} -> {term if held else 'not ' + term}",
                              f"claim {'negated' if h['negated'] else 'direct'}"]) + f" -> {h['verdict']}"


def _in_scope(a, cond):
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


def m3_note(O, ep):
    h = ep["hidden"]
    q = h["qc"]
    cond = h["spec"]["cond"]
    Tdisp = {"ratio": ft(q["T"]), "percent": f"1+{ft(q['value'])}/100 = {ft(q['T'])}",
             "doublings": f"2^{ft(q['value'])} = {f(q['T'])}"}[q["form"]]
    if q.get("q") is None:
        if h["verdict"] != "unresolved":
            raise NoNote("M3 no rows but gold not unresolved")
        return "no rows for the condition -> unresolved"
    t, ok = qc_text(O, cond, q["T"], Tdisp)
    if not ok:
        if h["verdict"] != "unresolved":
            raise NoNote("M3 QC fail but gold not unresolved")
        return t + " -> QC fails -> unresolved"
    return t + "; " + spec_note(O, h["spec"], h["verdict"])


def m4_note(O, ep):
    h = ep["hidden"]
    s = h["spec"]
    n = len(match_idx(O.schema, O.rows, s["cond"]))
    m = h.get("min_rows", 2)
    if n == 0:
        if h["verdict"] != "unresolved":
            raise NoNote("M4 no rows but gold not unresolved")
        return "no rows for the condition -> unresolved"
    if n < m:
        if h["verdict"] != "unresolved":
            raise NoNote("M4 floor but gold not unresolved")
        cs = [(i, None, None) for i in match_idx(O.schema, O.rows, s["cond"])]
        if not any(i in {c[0] for c in O.cells} for i, _, _ in cs):
            raise NoNote("M4 floor rows not observed")
        return f"{n} rows < minimum {m} -> unresolved"
    return spec_note(O, s, h["verdict"])


def verdict_note(fam, ep, traj, old_note, compact=False):
    """the computed check for the verdict turn; raises NoNote when it cannot be grounded. compact: AND/OR notes keep only the decisive
    part (used when the full note would push the turn over the token ceiling)."""
    O = Obs(fam, ep, traj)
    h = ep["hidden"]
    if fam == "v2":
        return spec_note(O, h["spec"], h["verdict"], compact)
    mech = ep["axes"]["mechanic"]
    if mech == "M1":
        return m1_note(O, ep, old_note)
    if mech == "M3":
        return m3_note(O, ep)
    if mech == "M4":
        return m4_note(O, ep)
    return spec_note(O, h["spec"], h["verdict"], compact)


def fallback_note(verdict):
    return f"checked the cited values against the claim's rule -> {verdict}"


# ------------------------------------------------------------------ non-verdict notes
def step_name(a):
    k = a.get("action")
    args = a.get("args") or {}
    if k == "inspect":
        t = a.get("target")
        return f"protocol section {args.get('section')}" if t == "protocol" else ("schema" if t == "schema" else "rows")
    if k == "analysis":
        n = a.get("name")
        if n == "groupby":
            return f"groupby {args.get('by')}"
        col = args.get("columns") if args.get("columns") is not None else args.get("column")
        return f"summarize {'+'.join(col) if isinstance(col, list) else col}"
    if k == "control":
        return f"compare {(args.get('a') or {}).get('column')} vs {(args.get('b') or {}).get('column')}"
    return str(k)


def qc_step_note(fam, ep, prev_obs_entry, nxt):
    """after a ctrl-vs-t0 compare in a QC episode: the written QC check; else just the next step."""
    if fam == "kill":
        h = ep["hidden"]
        mech = ep["axes"]["mechanic"]
        q = h.get("qc") if mech == "M3" else None
        T = Tdisp = None
        cond = None
        if mech == "M3" and q and q.get("q") is not None:
            T, cond = q["T"], h["spec"]["cond"]
            Tdisp = {"ratio": ft(q["T"]), "percent": f"1+{ft(q['value'])}/100 = {ft(q['T'])}",
                     "doublings": f"2^{ft(q['value'])} = {f(q['T'])}"}[q["form"]]
        elif mech == "M1":
            qa = next((a for a in h.get("amendments") or [] if a.get("param") == "qc" and _in_scope(a, h["cond"])), None)
            if qa is not None:
                T, Tdisp, cond = qa["T"], ft(qa["T"]), h["cond"]
        a = (prev_obs_entry or {}).get("action") or {}
        if T is not None and a.get("name") == "compare":
            cols = {(a.get("args") or {}).get(s, {}).get("column") for s in ("a", "b")}
            O = Obs(fam, ep, [prev_obs_entry])
            try:
                dims = {O.table.col(c)["dim"] for c in cols if c}
            except Exception:  # noqa: BLE001
                dims = set()
            if dims == {"ctrl", "t0"}:
                try:
                    t, ok = qc_text(O, cond, T, Tdisp)
                    return f"{t}; {'next: ' + nxt if ok else 'QC fails, stop'}"
                except NoNote:
                    pass
    return f"next: {nxt}"


def note_first(note, action):
    """{"note": ..., **action} with the verdict turn ordered note, action, verdict, evidence (the old trailing note dropped)."""
    a = C.canon_engine_action(action)
    if a.get("action") == "verdict":
        return {"note": note, "action": "verdict", "verdict": a["verdict"], "evidence": a.get("evidence", [])}
    return {"note": note, **a}


def dumps(o):
    return json.dumps(o, ensure_ascii=False)
