"""V3 v2 tool-menu family generator (W4). Episodes for the frozen v2 engine (inspect / rows / summarize / groupby / compare + verdict).

Usage (run with the agentenv venv python, which has transformers for the exact-token length gate):
  PY=~/agentenv-posttraining-lab/.venv/bin/python
  $PY -I -B assay_lab/v3/v2/gen.py --split train   --out assay_lab/v3/v2/train.jsonl
  $PY -I -B assay_lab/v3/v2/gen.py --split ho_open --out assay_lab/v3/v2/ho_open.jsonl
  $PY -I -B assay_lab/v3/v2/gen.py --split ho_sealed --dry-run          (builds in memory; prints counts only)
Length gate: every episode's exact Halo SFT row (W8a's envs/v2_adapter.sft_rows + train/tokens.Halo, read-only) must be <= 3,000 tokens;
over-long routes are rejected best-first and replaced by the next-ranked strict route, else the attempt is redrawn (never truncated).
Deterministic: same seed -> same bytes (every set is sorted before iteration; per-item RNGs derive from sha256(seed/split/item/attempt)).

Sources (labels from ledger/units.json): train = BRCA train lines (LSP), multi-center Centers 2-5, CP train plates (JUMP-MOA Stain3,
train-partition compounds); ho_open / ho_sealed = BRCA GH-L lines of that split and HMS center-1 scientist A (open) / B (sealed; C has no
usable wells after the BRCA overlap filter). Held-out operators (TREND, CONSISTENCY, AT_LEAST_K) are generated for ho_* splits only.
The table lives in hidden["table"] (the runner needs it; the model only sees action results).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

V3 = Path(str(__import__("pathlib").Path(__file__).resolve().parents[1]))  # PORTABLE (path)
sys.path.insert(0, str(V3))
import guard  # noqa: E402

guard.install()
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code"))
import grammar as G  # noqa: E402
import wording as W  # noqa: E402
import gen as L  # noqa: E402
import routes as RT  # noqa: E402
from engine import BUDGET, MAX_ACTIONS  # noqa: E402
from prompt import first_prompt  # noqa: E402


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


AXES = _mod("v3_axes", V3 / "contract/axes.py")
LEDGER = _mod("v3_ledger", V3 / "ledger/ledger.py")
FAMILY, GENNAME = "v2", "w4_v2gen"
ENGINE_SHA = hashlib.sha256((HERE / "code/engine.py").read_bytes()).hexdigest()
FROZEN_ENGINE_SHA = "9113fca06832c91aec5903380bc8ec1420370def3e67b085c54ee6497c1f25f9"
ENV = f"v2_engine@{ENGINE_SHA[:12]}"
SEEDS = {"train": 4101, "ho_open": 4102, "ho_sealed": 4103}
VERDICTS = ("supported", "refuted", "unresolved")

TRAIN_PLAN = [("LEVEL", None, "brca", 150), ("LEVEL", None, "mc", 50), ("LEVEL", None, "cp", 50),
              ("REPLICATE", None, "brca", 150), ("REPLICATE", None, "mc", 50), ("REPLICATE", None, "cp", 50),
              ("AND", None, "brca", 150), ("AND", None, "mc", 50), ("AND", None, "cp", 50),
              ("OR", None, "brca", 150), ("OR", None, "mc", 50), ("OR", None, "cp", 50),
              ("CTRL_RATIO", "vehicle", "brca", 140), ("CTRL_RATIO", "vehicle", "mc", 60),
              ("CTRL_RATIO", "netloss", "brca", 140), ("CTRL_RATIO", "netloss", "mc", 60),
              ("CTRL_RATIO", "cpneg", "cp", 200)]
HO_PLAN = {
    "trainops_brca": [("LEVEL", None, "brca", 40), ("CTRL_RATIO", "vehicle", "brca", 20), ("CTRL_RATIO", "netloss", "brca", 20),
                      ("REPLICATE", None, "brca", 40), ("AND", None, "brca", 40), ("OR", None, "brca", 40)],
    "heldoutops_brca": [("TREND", None, "brca", 67), ("CONSISTENCY", None, "brca", 67), ("AT_LEAST_K", None, "brca", 66)],
    "trainops_center1": [("LEVEL", None, "center1", 15), ("CTRL_RATIO", "vehicle", "center1", 8), ("CTRL_RATIO", "netloss", "center1", 7),
                         ("REPLICATE", None, "center1", 15), ("AND", None, "center1", 15), ("OR", None, "center1", 15)],
    # center-1 TREND: supported/unresolved only -- every MCF10A dose curve of a scientist is monotone even on a single plate (largest
    # rise between neighbouring concentrations 0.033 GR), so no refuted TREND clears the margin; CONSISTENCY / AT_LEAST_K fill the cell.
    "heldoutops_center1": [("TREND", None, "center1", 12, ("supported", "unresolved")), ("CONSISTENCY", None, "center1", 19),
                           ("AT_LEAST_K", None, "center1", 19)],
}
NK_PLAN = [(2, 1), (2, 2), (3, 1), (3, 2), (4, 1), (4, 2), (4, 3)]
PARAM_PLAN = {"AT_LEAST_K": {"nk": NK_PLAN},
              "TREND": {"eps": [0.02, 0.05, 0.08, 0.1], "min_n": {"brca": [2, 3], "center1": [3, 4]}},
              "CONSISTENCY": {"min_groups": [2, 3]},
              # single-atom train-operator claims: comparison direction / net-loss side / CP activity side planned the same way
              "LEVEL": {"dir": ["below", "above"]},
              "CTRL_RATIO.vehicle": {"dir": ["below", "above"]},
              "CTRL_RATIO.netloss": {"loss": [True, False]},
              "CTRL_RATIO.cpneg": {"dir": ["below", "above"], "active": [True, False]},
              # AND/OR: the comparison direction of each part (net-loss side and CP activity side follow it)
              "AND": {"part_dirs": [("below", "below"), ("below", "above"), ("above", "below"), ("above", "above")]},
              "OR": {"part_dirs": [("below", "below"), ("below", "above"), ("above", "below"), ("above", "above")]}}


def plan_key(it):
    return it["op"] if not it["form"] else f"{it['op']}.{it['form']}"
TARGETS = {"inspect": 0.33, "groupby": 0.28, "rows": 0.17, "multi_summarize": 0.16}
LEN_TARGETS = {1: 0.22, 2: 0.34, 3: 0.26, 4: 0.18}
PART_PATTERNS = {("AND", "supported"): [["supported", "supported"]],
                 ("AND", "refuted"): [["supported", "refuted"], ["refuted", "refuted"], ["unresolved", "refuted"]],
                 ("AND", "unresolved"): [["supported", "unresolved"], ["unresolved", "unresolved"]],
                 ("OR", "supported"): [["refuted", "supported"], ["unresolved", "supported"], ["supported", "supported"]],
                 ("OR", "refuted"): [["refuted", "refuted"]],
                 ("OR", "unresolved"): [["refuted", "unresolved"], ["unresolved", "unresolved"]]}


def code_sha():
    # PORTABLE (sha): the pinned original's value, so generator.code_sha256 and the pinned episode files stay byte-identical; see portable/CODE_MAP.json
    return "385f00c23b367cc35b89dfbe796dce2d3b57249dbf7df5a521880346c93c9714"


def item_rng(seed, split, i, attempt):
    return random.Random(int(hashlib.sha256(f"{seed}/{split}/{i}/{attempt}".encode()).hexdigest(), 16) % (2 ** 63))


def expand(plan_cells, seed, split):
    """[(cell, op, form, src, verdict, schema_pref)] with verdicts balanced within each (cell, op, form, src)."""
    rng = random.Random(seed * 7 + 1)
    items = []
    for cell, cells in plan_cells:
        for entry in cells:
            op, form, src, n = entry[:4]
            vs = entry[4] if len(entry) > 4 else VERDICTS
            start = rng.randrange(len(vs))
            for j in range(n):
                v = vs[(start + j) % len(vs)]
                items.append({"cell": cell, "op": op, "form": form, "src": src, "verdict": v, "ho_schema": None})
    # Held-out-operator parameters (AT_LEAST_K n/k, TREND eps/min_n, CONSISTENCY min_groups) are planned per item from one cycle per
    # (cell, src, op) with the same start for every verdict, so they carry no verdict signal (a retry loop that redraws them would).
    strata = {}
    for it in items:
        if plan_key(it) in PARAM_PLAN:
            strata.setdefault((it["cell"], it["src"], plan_key(it), it["verdict"]), []).append(it)
    for key in sorted(strata, key=str):
        cell, src, op, _v = key
        stride = 1
        for name in sorted(PARAM_PLAN[op]):
            lst = PARAM_PLAN[op][name]
            lst = lst[src] if isinstance(lst, dict) else lst
            off = hash_int(f"{seed}/param/{cell}/{src}/{op}/{name}") % len(lst)
            for j, it in enumerate(strata[key]):
                it.setdefault("params", {})[name] = lst[(off + j // stride) % len(lst)]
            stride *= len(lst)
    # held-out schema variant: half of each BRCA ho (cell, op, verdict) stratum
    if split != "train":
        strata = {}
        for it in items:
            if it["src"] == "brca":
                strata.setdefault((it["cell"], it["op"], it["form"], it["verdict"]), []).append(it)
        for k in sorted(strata, key=str):
            for j, it in enumerate(strata[k]):
                it["ho_schema"] = (j % 2 == 0) if (hash_int(f"{seed}/{k}") % 2) else (j % 2 == 1)
    order = sorted(range(len(items)), key=lambda i: hashlib.sha256(f"{seed}/{split}/order/{i}".encode()).hexdigest())
    return [items[i] for i in order]


def hash_int(s):
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


# ------------------------------------------------------------------ schema / column order
def choose_schema(it, split, rng):
    src, op = it["src"], it["op"]
    if src == "mc":
        return "mc_long"
    if src == "cp":
        return "cp_long"
    if src == "center1":
        return "center1_long"
    if split != "train" and it["ho_schema"]:
        return "brca_long_ho"
    if op in ("CTRL_RATIO", "TREND", "CONSISTENCY", "AT_LEAST_K"):
        return "brca_long"
    return "brca_wide" if rng.random() < 0.4 else "brca_long"


def permuted_schema(sn, want_class, rng):
    base = G.SCHEMAS[sn]
    cols = [dict(c) for c in base["columns"]]
    for _ in range(200):
        rng.shuffle(cols)
        order = [c["name"] for c in cols]
        if AXES.generic_order_class(sn, order) == want_class:
            return {**{k: v for k, v in base.items() if k != "columns"}, "columns": [dict(c) for c in cols]}, order
    raise L.Retry("no column order")


# ------------------------------------------------------------------ one item
def make_atom(op, form, v, src, sk, rng, avoid, params=None):
    if src_is_cp(src):
        return L.cp_atom(op, v, src, sk, rng, avoid, params=params)
    return L.growth_atom(op, form, v, src, sk, rng, avoid, params=params)


def src_is_cp(src):
    return isinstance(src, L.CPSrc)


def part_ops(it, schema, rng):
    if it["src"] == "cp":
        return ["LEVEL", "REPLICATE", "CTRL_RATIO"], [None, None, "cpneg"]
    if schema["layout"] == "wide":
        return ["LEVEL", "REPLICATE"], [None, None]
    return ["LEVEL", "REPLICATE", "CTRL_RATIO", "CTRL_RATIO"], [None, None, "vehicle", "netloss"]


def build_item(it, srcs, split, rng):
    op, form, v = it["op"], it["form"], it["verdict"]
    src = srcs[it["src"]]
    sname = it["src"]
    heldout = op in G.HELDOUT_OPS
    if sname == "cp":
        sk = L.cp_skeleton(src, rng)
    else:
        if heldout and op != "TREND":
            n_groups = rng.randint(max(3, it.get("params", {}).get("nk", (0, 0))[0]), 5)
            n_agents = rng.randint(1, 2)
        elif op == "TREND":
            n_groups, n_agents = rng.randint(1, 3), rng.randint(1, 3)
        else:
            n_groups = rng.randint(2, 3) if sname != "mc" else rng.randint(2, 4)
            n_agents = rng.randint(2, 3)
        sk = L.growth_skeleton(src, rng, n_groups, n_agents)
    sn = choose_schema(it, split, rng)
    want = "train" if split == "train" else "heldout"
    schema, order = permuted_schema(sn, want, rng)
    mentioned = {}
    atoms = []
    if op in ("AND", "OR"):
        pv = rng.choice(PART_PATTERNS[(op, v)])
        pv = rng.sample(pv, 2)
        ops, forms = part_ops(it, schema, rng)
        pd = (it.get("params") or {}).get("part_dirs")
        for j in range(2):
            k = rng.randrange(len(ops))
            prm = {"dir": pd[j], "loss": pd[j] == "below", "active": pd[j] == "above"} if pd else None
            a = make_atom(ops[k], forms[k], pv[j], src, sk, rng, [p for at in atoms for p in at["protect"]], params=prm)
            atoms.append(a)
        spec = {"op": op, "parts": [a["spec"] for a in atoms]}
    elif heldout:
        atoms.append(L.heldout_atom(op, v, src, sk, rng, params=it.get("params")))
        spec = atoms[0]["spec"]
    else:
        f = "ratio" if form == "vehicle" else form
        atoms.append(make_atom(op, f if op == "CTRL_RATIO" else None, v, src, sk, rng, [], params=it.get("params")))
        spec = atoms[0]["spec"]
    # mentioned groups/agents (for swaps)
    for a in atoms:
        c = a["spec"].get("cond", {})
        for d in ("line", "site", "plate", "agent", "pert"):
            if d in c:
                mentioned.setdefault(d, set()).add(c[d])
    for a in atoms:
        if heldout:
            L.apply_heldout_edit(a, sk, rng)
        elif sname == "cp":
            L.apply_cp_edit(a, src, sk, rng, mentioned)
        else:
            L.apply_edit(a, src, sk, rng, mentioned)
    protect = [p for a in atoms for p in a["protect"]]
    if sname != "cp":
        sk["recs"] = L.noise(sk["recs"], src, rng, lambda c: (L.overlaps(c, p) for p in protect))
        L.renumber(sk["recs"], src)
        if sn == "brca_wide":
            sk["recs"] = [r for r in sk["recs"] if r["rep"] <= 4]
    recs = sk["recs"]
    if not recs:
        raise L.Retry("empty table")
    ctx = ({"extra": {"imaging": "original"}, "margin_abs": {"activity": 0.1}, "ratio_margin": 0.08} if sname == "cp" else
           {"extra": {}, "margin_abs": {"GR": 0.05}, "ratio_margin": 0.05})
    G.reset_reg()
    try:
        verdict, alts, _, m = G.evaluate(spec, recs, schema, ctx)
    except (G.Unresolvable, ZeroDivisionError, ValueError) as e:
        raise L.Retry(str(e))
    if verdict != v or m < 1.0:
        raise L.Retry("verdict/margin")
    if op in ("AND", "OR"):   # part verdicts must be the planned ones (keeps the composition patterns honest)
        for a, pvv in zip(atoms, pv):
            G.reset_reg()
            if G.evaluate(a["spec"], recs, schema, ctx)[0] != pvv:
                raise L.Retry("part verdict")
        G.reset_reg()
        verdict, alts, _, m = G.evaluate(spec, recs, schema, ctx)
    if len(G.ops_in(spec)) and any(o in G.HELDOUT_OPS for o in G.ops_in(spec)) and split == "train":
        raise AssertionError("held-out operator in train")
    used = {x for a in alts for x in a}
    hidden_facts = {k: {kk: vv for kk, vv in G.REG[k].items() if kk in used} for k in ("fact_cells", "fact_conds", "fact_ngroups", "fact_witness")}
    rows, cells = G.render(schema, recs, order)
    strings = []
    desc = L.description(schema, sname, spec, strings)
    render_tree, claim = L.claim_text(spec, sname, rng)
    return {"spec": spec, "verdict": verdict, "alts": alts, "facts": hidden_facts, "margin": m, "schema": schema, "sn": sn, "order": order,
            "rows": rows, "cells": cells, "recs": recs, "claim": claim, "render": render_tree, "desc": desc, "strings": strings, "ctx": ctx,
            "src": sname, "atoms": atoms}


def frames_in(node):
    out = [node["string_id"]]
    for p in node.get("parts", []):
        out += frames_in(p)
    return out


def units_of(b, srcs, split):
    sname, spec, recs = b["src"], b["spec"], b["recs"]
    u = []
    conds = [p.get("cond", {}) for p in (spec["parts"] if spec["op"] in ("AND", "OR") else [spec])]
    if spec["op"] == "AT_LEAST_K":
        conds += [{**spec["cond"], spec["by"]: g} for g in spec["groups"]]
    if sname == "brca":
        u.append({"type": "lab", "value": "brca_lsp"})
        lines = sorted({r["line"] for r in recs} | {c["line"] for c in conds if "line" in c})
        u += [{"type": "cell_line", "value": l, "lab": "brca_lsp"} for l in lines]
        agents = sorted({r["agent"] for r in recs} | {c["agent"] for c in conds if "agent" in c})
        u += [{"type": "compound", "value": a} for a in agents]
    elif sname == "mc":
        src = srcs["mc"]
        sites = sorted({r["site"] for r in recs} | {c["site"] for c in conds if "site" in c})
        raw = {r["site"]: (r["lab"], r["line_raw"]) for r in src.recs}
        for s in sites:
            u.append({"type": "lab", "value": raw[s][0]})
            u.append({"type": "cell_line", "value": raw[s][1], "lab": raw[s][0]})
        agents = sorted({r["agent"] for r in recs} | {c["agent"] for c in conds if "agent" in c})
        u += [{"type": "compound", "value": a} for a in agents]
    elif sname == "center1":
        labs = sorted({r["lab"] for r in recs})
        for lab in labs:
            u.append({"type": "lab", "value": lab})
            u.append({"type": "cell_line", "value": "MCF10A", "lab": lab})
        agents = sorted({r["agent"] for r in recs} | {c["agent"] for c in conds if "agent" in c})
        u += [{"type": "compound", "value": a} for a in agents]
    else:
        cp = srcs["cp"]
        u.append({"type": "lab", "value": "jump_moa_stain3"})
        plates = sorted({r["plate"] for r in recs} | {c["plate"] for c in conds if "plate" in c})
        u += [{"type": "cp_barcode", "value": p} for p in plates]
        perts = sorted({r["pert"] for r in recs if r["role"] == "treatment"} | {c["pert"] for c in conds if "pert" in c})
        u += [{"type": "compound", "value": cp.broad[p], "lab": "jump_moa_stain3"} for p in perts]
    u += [{"type": "operator", "value": o} for o in sorted(set(G.ops_in(spec)))]
    return u


class Controller:
    def __init__(self):
        self.n = 0
        self.c = Counter()
        self.lens = Counter()

    def score(self, f, rng):
        s = 0.0
        for k, t in TARGETS.items():
            if f[k]:
                s += t * (self.n + 1) - self.c[k]
        s += 0.6 * (LEN_TARGETS.get(f["n_actions"], 0) * (self.n + 1) - self.lens[f["n_actions"]])
        return s + rng.uniform(0, 0.8)

    def add(self, f):
        self.n += 1
        for k in TARGETS:
            self.c[k] += bool(f[k])
        self.lens[f["n_actions"]] += 1


EXACT_CAP = 3000
STATS = Counter()


class ExactTokens:
    """Exact length of the episode's Halo SFT row: envs/v2_adapter.sft_rows (multiturn, chat.jinja, every observation included) tokenised by
    train/tokens.Halo (pinned Qwen3 tokenizer). W8a's files, imported read-only; needs the agentenv venv (transformers)."""

    def __init__(self):
        sys.path.insert(0, str(V3 / "envs"))
        sys.path.insert(0, str(V3 / "train"))
        import v2_adapter
        import tokens
        self.A, self.H = v2_adapter, tokens.Halo()

    def __call__(self, ep):
        rows = self.A.sft_rows(ep, "multiturn")
        assert len(rows) == 1
        return len(self.H.encode(rows[0][1]["messages"])[1])


GATE = None


def episode(it, i, srcs, split, seed, ctl, csha, max_attempts=80):
    if it["op"] in G.HELDOUT_OPS:
        max_attempts = 240
    for attempt in range(max_attempts):
        rng = item_rng(seed, split, i, attempt)
        try:
            b = build_item(it, srcs, split, rng)
        except L.Retry:
            continue
        eid = AXES.episode_id(FAMILY, GENNAME, seed, f"{split}/{i}")
        public = {"case_id": eid, "split": split, "schema": b["sn"], "claim": b["claim"], "description": b["desc"], "budget": BUDGET,
                  "max_actions": MAX_ACTIONS}
        public["prompt"] = first_prompt(b["claim"], b["desc"])
        ops = G.ops_in(b["spec"])
        hidden = {"case_id": eid, "verdict": b["verdict"], "decisive": b["alts"], **b["facts"], "spec": b["spec"],
                  "margin_ratio": round(b["margin"], 3), "ops": ops, "heldout_op": any(o in G.HELDOUT_OPS for o in ops), "source": b["src"],
                  "schema": b["sn"], "n_rows": len(b["rows"]), "ctx": b["ctx"],
                  "table": {"schema": b["schema"], "rows": b["rows"], "cells": [[ii, c, v] for (ii, c), v in b["cells"].items()],
                            "rids": [r["rid"] for r in b["recs"]]}}
        table = RT.table_of(hidden)
        cands = RT.with_prefixes(RT.claim_routes(b["spec"], b["schema"], b["src"], b["recs"], rng), b["spec"], b["schema"], rng)
        good = []
        seen = set()
        for tag, acts in cands:
            key = RT.dumps(acts)
            if key in seen:
                continue
            seen.add(key)
            res = RT.finish_route(public, hidden, table, acts)
            if res is None:
                continue
            traj, msgs, sc = res
            tok = RT.est_tokens(msgs)
            if tok > RT.TOKEN_CAP:
                continue
            good.append((tag, traj, msgs, sc, tok))
        if not good:
            continue
        ranked = [g for _, _, g in sorted(((-ctl.score(RT.features(g[1][:-1]), rng), n, g) for n, g in enumerate(good)), key=lambda x: (x[0], x[1]))]
        for rank, best in enumerate(ranked):
            ep = make_ep(it, b, best, eid, public, hidden, srcs, split, seed, csha)
            n_tok = GATE(ep)
            if n_tok > EXACT_CAP:
                STATS["routes_rejected_exact_tokens"] += 1
                continue
            if rank:
                STATS["episodes_route_replaced"] += 1
            ep["axes"]["exact_tokens_row"] = n_tok
            ctl.add(RT.features(best[1][:-1]))
            return ep
        STATS["attempts_replaced_exact_tokens"] += 1
    return None


def make_ep(it, b, best, eid, public, hidden, srcs, split, seed, csha):
        tag, traj, msgs, sc, tok = best
        f = RT.features(traj[:-1])
        hidden = dict(hidden, oracle_actions=traj[:-1])
        cell_name = it["cell"]
        ep = {
            "episode_id": eid, "family": FAMILY, "env": ENV, "split": split, "units": units_of(b, srcs, split),
            "public": public, "hidden": hidden,
            "claim_spec": {"claim_type": "AND" if b["spec"]["op"] == "AND" else "OR" if b["spec"]["op"] == "OR" else L.claim_type(b["spec"], b["src"]),
                           "semantics": b["spec"], "slots": b["render"]["parts"][0]["slots"],
                           "frame_key": [W.FRAMES[x]["frame_key"] for x in frames_in(b["render"])][1:]},
            "claim_render": b["render"],
            "axes": {"claim_type": None, "operator": b["spec"]["op"], "verdict": b["verdict"], "schema_id": b["sn"], "column_order": b["order"],
                     "column_order_class": AXES.generic_order_class(b["sn"], b["order"]), "n_rows": len(b["rows"]), "plan_shape": f["shape"],
                     "n_actions": f["n_actions"], "nulls": sum(1 for r in b["rows"] for c in b["schema"]["columns"] if c["kind"] == "measure" and r.get(c["name"]) is None),
                     "wording_pool": "train" if any(W.FRAMES[x]["pool"] == "train" for x in frames_in(b["render"])) else "frozen",
                     "source": b["src"], "cell": cell_name, "route": tag, "est_tokens_max_row": round(tok, 1),
                     "part_claim_types": [L.claim_type(p, b["src"]) for p in b["spec"]["parts"]] if b["spec"]["op"] in ("AND", "OR") else None,
                     "heldout_schema": G.SCHEMA_SPLIT.get(b["sn"]) == "heldout"},
            "trajectory": traj,
            "oracle": {"strict": True, "verdict_accuracy": True, "proof_cited": bool(sc["proof_cited"]), "citations_valid": bool(sc["citations_valid"]),
                       "n_actions": sc["n_actions"], "scorer": f"assay_lab/v2/code/engine.py@{FROZEN_ENGINE_SHA[:12]} score_trajectory (byte-identical copy)"},
            "generator": {"name": "assay_lab/v3/v2/gen.py", "seed": seed, "code_sha256": csha},
            "render": "placeholder",
            "pair_key": eid if split == "train" else f"v2ho/{eid}",
            "strings": sorted(set(b["strings"] + frames_in(b["render"]) + [f"v2:frozen:note:{b['verdict']}"] +
                                  [f"v2:frozen:prompt:{n}" for n in ("PREAMBLE", "MENU", "FORMAT")])),
        }
        ep["axes"]["claim_type"] = ep["claim_spec"]["claim_type"]
        return ep


def plan_for(split):
    if split == "train":
        return [("train", TRAIN_PLAN)]
    return [(k, v) for k, v in HO_PLAN.items()]


def build(split, seed):
    assert ENGINE_SHA == FROZEN_ENGINE_SHA, "engine.py copy differs from the frozen v2 engine"
    units = json.loads((V3 / "ledger/units.json").read_text())
    srcs = L.load_sources(split, units)
    items = expand(plan_for(split), seed, split)
    global GATE
    GATE = GATE or ExactTokens()
    W.RULE_MODE = "train" if split == "train" else "frozen"
    ctl = Controller()
    csha = code_sha()
    eps, short = [], Counter()
    for i, it in enumerate(items):
        ep = episode(it, i, srcs, split, seed, ctl, csha)
        if ep is None:
            short[(it["cell"], it["op"], it["form"], it["src"], it["verdict"])] += 1
            continue
        eps.append(ep)
    return eps, short


def counts_only(eps, short):
    viol = sum(1 for e in eps if LEDGER.check_episode(e))
    strict = 0
    for e in eps:
        strict += RT.replay_strict(e["public"], e["hidden"], e["trajectory"])["strict"]
    return {"episodes": len(eps), "strict": strict, "ledger_violations": viol,
            "verdict_mix": dict(sorted(Counter(e["axes"]["verdict"] for e in eps).items())),
            "per_cell": dict(sorted(Counter(e["axes"]["cell"] for e in eps).items())),
            "shortfall": sum(short.values()),
            "max_exact_tokens": max(e["axes"]["exact_tokens_row"] for e in eps), "length_gate": dict(sorted(STATS.items()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "ho_open", "ho_sealed"])
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    seed = a.seed if a.seed is not None else SEEDS[a.split]
    t0 = time.time()
    if a.split == "ho_sealed" and not a.dry_run:
        if not a.out or not str(Path(a.out).resolve()).startswith(str(V3 / "sealed") + "/"):
            sys.exit("ho_sealed writes only into assay_lab/v3/sealed/ (W7's seal step); use --dry-run otherwise")
    eps, short = build(a.split, seed)
    if a.dry_run:
        c = counts_only(eps, short)
        c["seconds"] = round(time.time() - t0, 1)
        print(json.dumps({"split": a.split, "seed": seed, **c}))
        return
    if not a.out:
        sys.exit("--out required unless --dry-run")
    with open(a.out, "w") as f:
        for e in eps:
            f.write(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"split": a.split, "seed": seed, "episodes": len(eps), "shortfall": {"|".join(map(str, k)): n for k, n in sorted(short.items(), key=str)},
                      "max_exact_tokens": max(e["axes"]["exact_tokens_row"] for e in eps), "length_gate": dict(sorted(STATS.items())),
                      "seconds": round(time.time() - t0, 1), "sha256": hashlib.sha256(Path(a.out).read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
