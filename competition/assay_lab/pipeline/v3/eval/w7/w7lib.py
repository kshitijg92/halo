"""W7 shared helpers: held-out set labels, bootstrap cluster ids, render ordering, JSON dump style.
Used for the open sets (build_open.py) and, in memory only, for the sealed renders (seal_render.py). Prints nothing.

Set label -> axes.heldout_set (W8a's interface, 18:3x PST):
  growth  GH-L / GH-X, as W1 wrote them (kept)
  cp      CH-P
  v2      VH:<ops>:<source> from W4's axes.cell (<ops>_<source>, ops trainops|heldoutops, source brca|center1)
  kill    MH:<mechanic> from W5's axes.mechanic (M1|M2|M3|M4)
Cluster id -> hidden.cluster (the only field envs/_common.cluster_id reads before its fallback):
  growth  W1's own hidden.cluster, kept: GH-L = the cell line, GH-X = the HMS center-1 plate
  cp      the plate barcodes of the PAIR: union of cp_barcode units over every member of the pair_key (both renders), '+'-joined
  v2/kill the cell line(s) the claim names: every cond.line inside claim_spec.semantics (AND/OR/M2 parts included), sorted, '+'-joined;
          a claim that names no line (cross-line operators, center-1 TREND) falls back to the episode's cell_line units
Renders: every train_wording episode first, then every eval_wording episode, input order kept within each render (run_v3_eval.waves
splits at a repeated case_id, so this gives exactly 2 waves)."""
import json

DUMP_STYLES = {
    "compact": dict(ensure_ascii=False, separators=(",", ":"), allow_nan=False),
    "default": dict(ensure_ascii=False),
    "compact_sorted": dict(ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False),
    "default_sorted": dict(ensure_ascii=False, sort_keys=True),
    "ascii_compact": dict(separators=(",", ":"), allow_nan=False),
    "ascii_default": dict(),
}
RENDERS = ("train_wording", "eval_wording")


def detect_style(line: str) -> str:
    """First style that round-trips the line; sorted styles are tried first, so a sort_keys file (v2) stays sorted after keys are added."""
    ep = json.loads(line)
    for name in ("compact_sorted", "default_sorted", "compact", "default", "ascii_compact", "ascii_default"):
        kw = DUMP_STYLES[name]
        if json.dumps(ep, **kw) == line:
            return name
    raise ValueError("no dump style round-trips the first line")


def heldout_set(fam, ep):
    ax = ep["axes"]
    if fam == "growth":
        v = ax.get("heldout_set")
        if v not in ("GH-L", "GH-X"):
            raise ValueError("growth episode without GH-L/GH-X")
        return v
    if fam == "cp":
        return "CH-P"
    if fam == "v2":
        ops, _, src = ax["cell"].partition("_")
        if ops not in ("trainops", "heldoutops") or src not in ("brca", "center1"):
            raise ValueError("unexpected v2 cell")
        return f"VH:{ops}:{src}"
    if fam == "kill":
        m = ax["mechanic"]
        if m not in ("M1", "M2", "M3", "M4"):
            raise ValueError("unexpected kill mechanic")
        return f"MH:{m}"
    raise ValueError(fam)


def _cond_lines(o, out):
    if isinstance(o, dict):
        c = o.get("cond")
        if isinstance(c, dict) and isinstance(c.get("line"), str):
            out.add(c["line"])
        for v in o.values():
            _cond_lines(v, out)
    elif isinstance(o, list):
        for v in o:
            _cond_lines(v, out)
    return out


def cluster_rule(fam, ep, pair_barcodes=None):
    """-> (cluster id, rule tag)."""
    if fam == "growth":
        c = (ep.get("hidden") or {}).get("cluster")
        if not c:
            raise ValueError("growth episode without hidden.cluster")
        return c, ("line" if ep["axes"]["heldout_set"] == "GH-L" else "plate")
    if fam == "cp":
        return "+".join(sorted(pair_barcodes[ep["pair_key"]])), "pair_plates"
    lines = _cond_lines((ep.get("claim_spec") or {}).get("semantics"), set())
    if lines:
        return "+".join(sorted(lines)), "claim_lines"
    units = {u["value"] for u in ep["units"] if u.get("type") == "cell_line"}
    if not units:
        raise ValueError("episode without cell_line units")
    return "+".join(sorted(units)), "unit_lines"


def label_and_order(fam, eps):
    """Sets axes.heldout_set and hidden.cluster in place; returns (ordered episodes, rule-tag counts). Asserts: both renders per case,
    one cluster per case (and per pair for cp), every label non-null."""
    from collections import Counter, defaultdict
    pair_bc = defaultdict(set)
    if fam == "cp":
        for ep in eps:
            pair_bc[ep["pair_key"]].update(u["value"] for u in ep["units"] if u.get("type") == "cp_barcode")
    tags = Counter()
    for ep in eps:
        if ep.get("render") not in RENDERS:
            raise ValueError("episode render is not train_wording/eval_wording")
        ep["axes"]["heldout_set"] = heldout_set(fam, ep)
        c, tag = cluster_rule(fam, ep, pair_bc)
        if fam != "growth":
            ep["hidden"]["cluster"] = c
        tags[tag] += 1
    by_case = defaultdict(list)
    for ep in eps:
        by_case[ep["public"]["case_id"]].append(ep)
    for cid, grp in by_case.items():
        if sorted(e["render"] for e in grp) != sorted(RENDERS):
            raise ValueError("a case does not have exactly one train_wording and one eval_wording render")
        if len({e["hidden"]["cluster"] for e in grp}) != 1 or len({e["axes"]["heldout_set"] for e in grp}) != 1:
            raise ValueError("cluster or set label differs across the renders of one case")
        if len({e["pair_key"] for e in grp}) != 1:
            raise ValueError("pair_key differs across renders")
    if fam == "cp":
        by_pair = defaultdict(set)
        for ep in eps:
            by_pair[ep["pair_key"]].add(ep["hidden"]["cluster"])
        if any(len(v) != 1 for v in by_pair.values()):
            raise ValueError("cp pair split across clusters")
    ordered = [e for r in RENDERS for e in eps if e["render"] == r]
    return ordered, tags
