"""W2 re-render of claim wording for V3 episode files (used by W7 and W8).

  train mode   : every split=train episode gets its claim wording reassigned, by a hash of episode_id, to train-usable
                 registry strings of the same spec key:
                   growth: frozen ~15%, agent frames ~35%, Nebius train pool ~50%
                   others: agent/frozen ~50%, Nebius train pool ~50%
                 Updates public.claim (and any --also path that embeds it, e.g. public.prompt for v2 and kill),
                 claim_render, axes.wording_pool, render="train_wording" (and axes.frame_id when the builder stores a
                 copy of the string id there). Nothing else changes.
  heldout mode : every ho_* episode is emitted twice, render=train_wording (same mixture as train mode) and
                 render=eval_wording (W2 eval pool only). Both keep the episode's pair_key; episode_id becomes
                 sha256("<episode_id>/<render>")[:24]. (cp pairs share a pair_key, so group by (pair_key, render).)

Structure handled per family:
  growth, cp      one frame {string_id, slots}
  v2              a tree: WRAP "{c}." over a clause frame, or over an AND/OR frame whose slots c1, c2 are clauses
  kill            one standalone frame, or a list [composite {P1..Pn}, part frames with "fills"]; polarity (pos/neg)
                  and direction (ge/lt/le/gt) tags must match, and a composite that starts with {P1} needs an
                  init-capable first part.
A swap must keep the frame's meaningful slots (slotgroups.py merges alternative forms such as {Tpct}/{X}) and may use
only slot values the episode has; a chosen bucket without any such string falls back to the next bucket (counted);
nothing renders with a missing slot (fails loudly). Error messages never print episode content.

Usage (from assay_lab/v3):
  python3 -I -B wording/rerender.py --mode train   --in growth/train.jsonl --out wording/rendered/growth_train.jsonl
  python3 -I -B wording/rerender.py --mode heldout --in v2/ho_open.jsonl   --out wording/rendered/v2_ho_open.jsonl --also public.prompt
  python3 -I -B wording/rerender.py --mode train --in kill/train.jsonl --out wording/rendered/kill_train.jsonl \
          --also public.prompt,strings_render[].slots.claim [--keep-original ids.txt]
--also: v2 needs public.prompt; kill needs public.prompt,strings_render[].slots.claim; growth and cp need none.
--keep-original: deterministic fallback (e.g. rows over the token limit) - listed episodes keep the builder's wording.
Same inputs give byte-identical outputs (all choices are sha256 hashes of episode_id).
"""
import argparse
import copy
import hashlib
import json
import sys
from collections import Counter

sys.dont_write_bytecode = True
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))  # PORTABLE (path)
import guard  # noqa: E402

guard.install()
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]) + "/strings")  # PORTABLE (path)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]) + "/wording")  # PORTABLE (path)
from pathlib import Path  # noqa: E402

import registry  # noqa: E402
import slotgroups as SG  # noqa: E402

V3 = Path(str(__import__("pathlib").Path(__file__).resolve().parents[1]))  # PORTABLE (path)
SHARES = {"growth": (("frozen", 0.15), ("agent", 0.35), ("nebius", 0.50)),
          "other": (("agent_frozen", 0.50), ("nebius", 0.50))}
TAG_CLASSES = ({"pos", "neg"}, {"ge", "lt", "le", "gt"})
NAME_SLOTS = {"A", "L", "S", "P", "pert", "plate", "D", "T", "Tp", "Tpct", "X", "Tx", "k", "n"}
DUMP_STYLES = {
    "compact": dict(ensure_ascii=False, separators=(",", ":"), allow_nan=False),
    "default": dict(ensure_ascii=False),
    "compact_sorted": dict(ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False),
    "default_sorted": dict(ensure_ascii=False, sort_keys=True),
    "ascii_compact": dict(separators=(",", ":"), allow_nan=False),
    "ascii_default": dict(),
}


sys.path.append(str(V3 / "gate"))  # appended: wording modules keep priority  PORTABLE (path)
sys.path.append(str(V3.parents[1] / "assay_lab/rigor_kit"))  # PORTABLE (path)
import textnorm as TN  # noqa: E402
from halo_rigor.checks import leakage  # noqa: E402


def _sh(text):
    toks = leakage.tokens(TN.normalise(text))
    return " ".join(toks), leakage.shingles(toks, 5)


def near(a, b, threshold=0.5):
    """The gate's G1b pair test without template removal (stricter): same normalised tokens, or either text has
    >= threshold of its word 5-grams inside the other, or Jaccard >= threshold. Slots and numbers count as nothing."""
    (ka, sa), (kb, sb) = _sh(a), _sh(b)
    if ka == kb:
        return True
    if not sa or not sb:
        return False
    i = len(sa & sb)
    return i / len(sa) >= threshold or i / len(sb) >= threshold or i / len(sa | sb) >= threshold


class RenderError(Exception):
    pass


def u01(*parts) -> float:
    return int(hashlib.sha256("/".join(parts).encode()).hexdigest()[:15], 16) / 16 ** 15


def pick(*parts, n):
    return int(hashlib.sha256("/".join(parts).encode()).hexdigest()[:15], 16) % n


def cap(s):
    return s[:1].upper() + s[1:]


# ---------------------------------------------------------------------------------------------------------------
class Lib:
    """Registry strings grouped by (family, spec key), with tags."""

    def __init__(self):
        self.reg = registry.load()
        self.key = {}   # builder frame id -> spec key (v2, kill)
        self.tags = {}  # string id -> set of tags
        for fam in ("v2", "kill"):
            p = V3 / fam / "slot_spec.json"
            if not p.exists():  # PORTABLE (loud): the original skipped a missing slot_spec silently, which changes the wording pools
                raise SystemExit(f"rerender: required {fam}/slot_spec.json is missing ({p})")
            for k, v in json.loads(p.read_text()).items():
                if not isinstance(v, dict):
                    continue
                for fid in v.get("frames_in_use") or []:
                    self.key[fid] = k
                for fid in (v.get("frames") or {}):
                    self.key[fid] = k
                for fid, ts in (v.get("tags") or {}).items():
                    self.tags[fid] = set(ts)
        self.b = {}
        for e in sorted(self.reg.values(), key=lambda e: e["id"]):
            if e.get("kind") != "claim_frame":
                continue
            fam = e["family"]
            if e["author"].startswith("nebius:"):
                k = e["claim_type"]
                self.tags[e["id"]] = set(e.get("tags") or [])
            elif fam in ("v2", "kill"):
                k = self.key.get(e["id"])
                if k is None:  # not a train-usable builder frame (e.g. v2-test frozen wording)
                    continue
            else:
                k = e["claim_type"]
            d = self.b.setdefault((fam, k), {"frozen": [], "agent": [], "agent_frozen": [], "nebius": [], "eval": []})
            if e["author"].startswith("nebius:"):
                d["eval" if e["pool"] == "eval" else "nebius"].append(e)
            elif e["author"].startswith("agent-code:") and e["pool"] in ("train", "frozen"):
                d["frozen" if e["pool"] == "frozen" else "agent"].append(e)
                d["agent_frozen"].append(e)

    def key_of(self, fam, sid):
        if sid not in self.reg:
            raise RenderError(f"unknown string_id {sid}")
        e = self.reg[sid]
        if fam in ("v2", "kill") and not e["author"].startswith("nebius:"):
            if sid not in self.key:
                raise RenderError(f"string {sid} is not in the {fam} slot_spec frame lists")
            return self.key[sid]
        return e["claim_type"]

    def cls_tags(self, sid):
        t = self.tags.get(sid, set())
        return {frozenset(t & c) for c in TAG_CLASSES}

    def init_ok(self, e):
        t = self.tags.get(e["id"])
        if t is not None and ("init" in t or "init1" in t):
            return True
        txt = e["text"]
        if txt[:1].isupper():
            return True
        if txt.startswith("{"):
            return txt[1:txt.index("}")] in NAME_SLOTS
        return False

    def starts_p1(self, e):
        return e["text"].startswith("{P1}")


def compatible(lib, fam, key, orig_id, available, bucket, need_init=False):
    """Strings of one bucket that can replace frame orig_id: same spec key, same meaningful slot set (alternative forms
    merged, redundant slots ignored), only slots the episode has values for, same polarity/direction tags, and able to
    open a sentence when need_init."""
    want = SG.collapse(fam, key, registry.slots_of(lib.reg[orig_id]["text"]))
    want_tags = lib.cls_tags(orig_id)
    return [e for e in lib.b.get((fam, key), {}).get(bucket, [])
            if SG.collapse(fam, key, registry.slots_of(e["text"])) == want
            and registry.slots_of(e["text"]) <= set(available)
            and lib.cls_tags(e["id"]) == want_tags
            and (not need_init or lib.init_ok(e))]


def candidates(lib, fam, key, salt, render_kind, orig_id, available, need_init=False, stats=None):
    """Compatible strings in preference order: buckets in the hashed order (train mode) or the eval pool (eval mode);
    within a bucket, a hash-chosen start and then the rest in rotation. Returns [(bucket_rank, bucket, entry)]."""
    d = lib.b.get((fam, key))
    if d is None:
        raise RenderError(f"no registry strings for ({fam}, {key})")
    if render_kind == "eval_wording":
        order = ["eval"]
    else:
        shares = SHARES["growth" if fam == "growth" else "other"]
        u = u01("w2-bucket", salt)
        acc, first = 0.0, shares[-1][0]
        for name, s_ in shares:
            acc += s_
            if u < acc:
                first = name
                break
        order = [first] + [n for n, _ in shares if n != first]
    want = SG.collapse(fam, key, registry.slots_of(lib.reg[orig_id]["text"]))
    out = []
    for i, name in enumerate(order):
        ok = compatible(lib, fam, key, orig_id, available, name, need_init)
        if not ok:
            if stats is not None and d[name] and not out:
                stats[f"no_compatible_string_in_bucket:{name}"] += 1
            continue
        k = pick("w2-string", render_kind, salt, n=len(ok))
        out += [(i, name, e) for e in ok[k:] + ok[:k]]
    if not out:
        raise RenderError(f"no compatible {render_kind} string for ({fam}, {key}) with slots {sorted(want)}"
                          + (" and an init-capable start" if need_init else ""))
    return out


def count(stats, render_kind, rank, name):
    if stats is not None:
        stats[f"{render_kind}:{name}"] += 1
        stats["fallback"] += rank > 0


def choose(lib, fam, key, salt, render_kind, orig_id, available, need_init=False, stats=None):
    rank, name, e = candidates(lib, fam, key, salt, render_kind, orig_id, available, need_init, stats)[0]
    count(stats, render_kind, rank, name)
    return e


# ---------------------------------------------------------------------------------------------------------------
def render_cr(lib, fam, cr):
    """Text of a claim_render in any of the three shapes."""
    if isinstance(cr, list):
        return registry.render(lib.reg[cr[0]["string_id"]], cr[0]["slots"])
    return registry.render(lib.reg[cr["string_id"]], cr["slots"])


def check_original(lib, fam, cr, claim):
    if isinstance(cr, list):
        head = render_cr(lib, fam, cr) == claim
        return head and all(registry.render(lib.reg[p["string_id"]], p["slots"]) == cr[0]["slots"][p["fills"]]
                            for p in cr[1:])
    if render_cr(lib, fam, cr) != claim:
        return False

    def tree_ok(n):
        wrap = fam == "v2" and lib.key_of(fam, n["string_id"]) == "WRAP"
        for p in n.get("parts") or []:
            t = registry.render(lib.reg[p["string_id"]], p["slots"])
            if t not in n["slots"].values() and not (wrap and cap(t) in n["slots"].values()):
                return False
            if not tree_ok(p):
                return False
        return True
    return tree_ok(cr)


def new_tree(lib, fam, node, salt, rk, stats, used):
    """v2 (and flat) trees. Returns (new node, rendered text). Only WRAP ("{c}.") capitalises its child; inside AND/OR
    a clause keeps its own first letter."""
    sid = node["string_id"]
    parts = node.get("parts") or []
    if parts:
        key = lib.key_of(fam, sid)
        wrap = key == "WRAP"
        fill = {}
        for j, p in enumerate(parts):
            t = registry.render(lib.reg[p["string_id"]], p["slots"])
            slot = next((k for k, v in node["slots"].items() if v == t and k not in fill.values()), None)
            if slot is None and wrap:
                slot = next((k for k, v in node["slots"].items() if v == cap(t) and k not in fill.values()), None)
            if slot is None:
                raise RenderError("a part does not fill any slot of its parent")
            fill[j] = slot
        new_parts, slots = [], dict(node["slots"])
        for j, p in enumerate(parts):
            np_, t = new_tree(lib, fam, p, f"{salt}/{j}", rk, stats, used)
            new_parts.append(np_)
            slots[fill[j]] = cap(t) if wrap else t
        if wrap:
            e = lib.reg[sid]
        else:
            e = choose(lib, fam, key, salt, rk, sid, slots, stats=stats)
            slots = {k: v for k, v in slots.items() if k in registry.slots_of(e["text"])}
        used.append(e)
        out = {k: node[k] for k in node}
        out["string_id"], out["slots"], out["parts"] = e["id"], slots, new_parts
        return out, registry.render(e, slots)
    key = lib.key_of(fam, sid)
    e = choose(lib, fam, key, salt, rk, sid, node["slots"], stats=stats)
    used.append(e)
    slots = {k: node["slots"][k] for k in sorted(registry.slots_of(e["text"]))} \
        if set(node["slots"]) == registry.slots_of(lib.reg[sid]["text"]) else dict(node["slots"])
    out = {k: node[k] for k in node}
    out["string_id"], out["slots"] = e["id"], slots
    return out, registry.render(e, slots)


def lead_slot(text):
    """The slot a frame starts with ('P2' for '{P2} and ...'), or None."""
    return text[1:text.index("}")] if text.startswith("{") and "}" in text else None


def new_list(lib, fam, cr, salt, rk, stats, used):
    """kill composite: [comp {P1..Pn}, part frames with fills]. The clause that fills the composite's leading slot must
    be able to open a sentence (init); composites are tried in preference order until every part has a string."""
    comp = cr[0]
    last = None
    for rank, name, ce in candidates(lib, fam, lib.key_of(fam, comp["string_id"]), salt + "/comp", rk,
                                     comp["string_id"], comp["slots"]):
        lead = lead_slot(ce["text"])
        try:
            picks = []
            for j, p in enumerate(cr[1:]):
                picks.append(candidates(lib, fam, lib.key_of(fam, p["string_id"]), f"{salt}/{j}", rk, p["string_id"],
                                        p["slots"], need_init=(p["fills"] == lead))[0])
        except RenderError as ex:
            last = ex
            if stats is not None:
                stats["composite_retry"] += 1
            continue
        count(stats, rk, rank, name)
        used.append(ce)
        out, texts = [None], {}
        for p, (prank, pname, e) in zip(cr[1:], picks):
            count(stats, rk, prank, pname)
            used.append(e)
            sl = {k: p["slots"][k] for k in sorted(registry.slots_of(e["text"]))}
            texts[p["fills"]] = registry.render(e, sl)
            q = {k: p[k] for k in p}
            q["string_id"], q["slots"] = e["id"], sl
            out.append(q)
        out[0] = {k: comp[k] for k in comp}
        out[0]["string_id"], out[0]["slots"] = ce["id"], {k: texts[k] for k in sorted(texts)}
        return out, registry.render(ce, out[0]["slots"])
    raise RenderError(f"no composite/part combination renders: {last}")


def leaves(d, path):
    """(container, key) for every string leaf at a dotted path; a segment ending in [] iterates a list."""
    out = [(None, d)]
    segs = path.split(".")
    conts = [d]
    for i, seg in enumerate(segs):
        last = i == len(segs) - 1
        is_list = seg.endswith("[]")
        k = seg[:-2] if is_list else seg
        nxt = []
        for c in conts:
            if not isinstance(c, dict) or k not in c:
                continue
            if is_list:
                nxt += [x for x in c[k] if isinstance(x, (dict, list))]
            elif last:
                out.append((c, k))
            else:
                nxt.append(c[k])
        conts = nxt
    return [(c, k) for c, k in out[1:] if isinstance(c[k], str)]


def also_apply(out, path, old, new):
    hits = 0
    for c, k in leaves(out, path):
        n = c[k].count(old)
        if n > 1:
            raise RenderError(f"--also path {path}: old claim occurs {n} times in one field (need exactly 1)")
        if n == 1:
            c[k] = c[k].replace(old, new)
            hits += 1
    if hits == 0:
        raise RenderError(f"--also path {path}: old claim not found")


def also_restore(back, src, path):
    a, b = leaves(back, path), leaves(src, path)
    if len(a) != len(b):
        raise RenderError(f"--also path {path}: structure changed")
    for (ca, ka), (cb, kb) in zip(a, b):
        ca[ka] = cb[kb]


def detect_style(line):
    ep = json.loads(line)
    for name, kw in DUMP_STYLES.items():
        if json.dumps(ep, **kw) == line:
            return name
    raise RenderError("input line does not round-trip under any known json.dumps style; refusing (byte identity)")


def _walk_strings(x, path, fn):
    if isinstance(x, str):
        fn(path, x)
    elif isinstance(x, dict):
        for k, v in x.items():
            _walk_strings(v, f"{path}.{k}" if path else k, fn)
    elif isinstance(x, list):
        for v in x:
            _walk_strings(v, f"{path}[]", fn)


def constant_string_paths(eps):
    """String fields whose value is identical in every record of the file (frozen env text such as growth's
    measurement_rule). A short claim that happens to be a substring of such text is not an embedded claim."""
    vals, counts = {}, {}
    for ep in eps:
        _walk_strings(ep, "", lambda p, v: (vals.setdefault(p, set()).add(v),
                                            counts.__setitem__(p, counts.get(p, 0) + 1)))
    return {p for p, vs in vals.items() if len(vs) == 1 and counts.get(p) == len(eps)}


def count_elsewhere(ep, old, also, constant_paths):
    n = 0

    def fn(path, v):
        nonlocal n
        if path not in ("public.claim",) and not path.startswith("claim_render") and not path.startswith("claim_spec") \
                and path not in also and path not in constant_paths and old in v:
            n += 1
    _walk_strings(ep, "", fn)
    return n


def rerender(ep, lib, render_kind, also, constant_paths, stats, new_eid=None, retry=0):
    fam = ep["family"]
    cr = ep["claim_render"]
    old = ep["public"]["claim"]
    if not check_original(lib, fam, cr, old):
        raise RenderError(f"original claim_render does not reproduce public.claim (episode {ep['episode_id']})")
    if count_elsewhere(ep, old, also, constant_paths):
        raise RenderError(f"old claim text also appears outside public.claim in episode {ep['episode_id']}; "
                          "name the path with --also if it must be re-rendered too")
    used = []
    salt = ep["episode_id"] + ("" if render_kind == "train_wording" else "/eval") + (f"/retry{retry}" if retry else "")
    if isinstance(cr, list):
        new_cr, new_text = new_list(lib, fam, cr, salt, render_kind, stats, used)
    else:
        new_cr, new_text = new_tree(lib, fam, cr, salt, render_kind, stats, used)
    if fam == "kill" and new_text[:1].islower() and old[:1].isupper():
        raise RenderError("new claim starts lowercase where the original did not")
    out = copy.deepcopy(ep)
    out["public"]["claim"] = new_text
    for p in also:
        also_apply(out, p, old, new_text)
    out["claim_render"] = new_cr
    pools = {e["pool"] for e in used}
    out["axes"]["wording_pool"] = "eval" if render_kind == "eval_wording" else ("train" if "train" in pools else "frozen")
    if not isinstance(cr, list) and out["axes"].get("frame_id") == cr["string_id"]:
        out["axes"]["frame_id"] = new_cr["string_id"]
    out["render"] = render_kind
    if new_eid:
        out["episode_id"] = new_eid
    # byte identity of everything else
    back = copy.deepcopy(out)
    back["public"]["claim"] = ep["public"]["claim"]
    for p in also:
        also_restore(back, ep, p)
    back["claim_render"], back["axes"]["wording_pool"] = ep["claim_render"], ep["axes"]["wording_pool"]
    if "frame_id" in ep["axes"]:
        back["axes"]["frame_id"] = ep["axes"]["frame_id"]
    back["render"], back["episode_id"] = ep["render"], ep["episode_id"]
    if json.dumps(back, ensure_ascii=False) != json.dumps(ep, ensure_ascii=False):
        raise RenderError("a field other than the claim fields changed")
    if not check_original(lib, fam, out["claim_render"], out["public"]["claim"]):
        raise RenderError("new claim_render does not reproduce the new claim")
    if render_kind == "train_wording" and any(e["pool"] == "eval" for e in used):
        raise RenderError("train render used an eval string")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("train", "heldout"), required=True)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--also", default="", help="comma-separated dotted paths that embed the claim (e.g. public.prompt)")
    ap.add_argument("--keep-original", default=None,
                    help="file of episode_ids (one per line) whose claim keeps the builder's own wording: in train mode "
                         "the line is copied unchanged; in heldout mode its train_wording copy keeps the builder's claim "
                         "fields (new episode_id, render=train_wording) while its eval_wording copy is re-rendered")
    ap.add_argument("--eval-retry", default=None,
                    help="JSON written by g1b_fixup.py to move a render off a cross-episode near-duplicate the gate "
                         "found: {source episode_id: first retry index of its eval render, 'train:'+source episode_id: "
                         "retry index of its train_wording render}. Use it in both modes.")
    a = ap.parse_args()
    inp, outp = Path(a.inp).resolve(), Path(a.out).resolve()
    builder_dirs = [str(V3 / f) + "/" for f in ("growth", "cp", "v2", "kill")]
    if outp == inp or any(str(outp).startswith(d) for d in builder_dirs):
        raise SystemExit("--out must be a new file outside the builders' folders (default place: assay_lab/v3/wording/rendered/)")
    retry_start, accepted = {}, {}
    if a.eval_retry:
        retry_start = json.loads(Path(a.eval_retry).read_text())
    keep = set()
    if a.keep_original:
        keep = {x.strip() for x in Path(a.keep_original).read_text().splitlines() if x.strip() and not x.startswith("#")}
    also = [p for p in a.also.split(",") if p]
    lib = Lib()
    lines = [l for l in inp.read_text().splitlines() if l.strip()]
    style = detect_style(lines[0])
    kw = DUMP_STYLES[style]
    eps_all = [json.loads(l) for l in lines]
    const = constant_string_paths(eps_all)
    out_lines, stats = [], Counter()
    for i, (line, ep) in enumerate(zip(lines, eps_all), 1):
        if json.dumps(ep, **kw) != line:
            raise SystemExit(f"line {i}: does not round-trip under style {style}")
        try:
            if a.mode == "train":
                if ep["split"] != "train":
                    raise RenderError(f"train mode got split {ep['split']}")
                if ep["episode_id"] in keep:
                    out_lines.append(line)
                    stats["kept_original_wording"] += 1
                else:
                    out_lines.append(json.dumps(rerender(ep, lib, "train_wording", also, const, stats,
                                                        retry=retry_start.get("train:" + ep["episode_id"], 0)), **kw))
            else:
                if ep["split"] not in ("ho_open", "ho_sealed"):
                    raise RenderError(f"heldout mode got split {ep['split']}")
                nid = hashlib.sha256(f"{ep['episode_id']}/train_wording".encode()).hexdigest()[:24]
                if ep["episode_id"] in keep:
                    tr = copy.deepcopy(ep)
                    tr["episode_id"], tr["render"] = nid, "train_wording"
                    stats["kept_original_wording"] += 1
                else:
                    tr = rerender(ep, lib, "train_wording", also, const, stats, new_eid=nid,
                                  retry=retry_start.get("train:" + ep["episode_id"], 0))
                out_lines.append(json.dumps(tr, **kw))
                # eval wording: the first deterministic retry (from --eval-retry's start, default 0) whose claim is not
                # a near-duplicate of this episode's builder claim or its train_wording claim
                nid = hashlib.sha256(f"{ep['episode_id']}/eval_wording".encode()).hexdigest()[:24]
                k0 = retry_start.get(ep["episode_id"], 0)
                for k in range(k0, k0 + 40):
                    st = Counter()
                    ev = rerender(ep, lib, "eval_wording", also, const, st, new_eid=nid, retry=k)
                    if not (near(ev["public"]["claim"], ep["public"]["claim"]) or
                            near(ev["public"]["claim"], tr["public"]["claim"])):
                        break
                    stats["eval_retry_near_own_train_claim"] += 1
                else:
                    raise RenderError("no eval wording within 40 retries is distinct from the episode's train wording")
                stats.update(st)
                accepted[ep["episode_id"]] = k
                out_lines.append(json.dumps(ev, **kw))
        except (RenderError, KeyError, ValueError) as ex:
            raise SystemExit(f"line {i}: {type(ex).__name__}: {ex}")
    ids = [json.loads(l)["episode_id"] for l in out_lines]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate episode_id in output")
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text("".join(l + "\n" for l in out_lines))
    if a.mode == "heldout":  # which retry each eval render used (input to g1b_fixup.py)
        side = Path(__file__).resolve().parent / "eval_retry_used"
        side.mkdir(exist_ok=True)
        (side / (outp.stem + ".json")).write_text(json.dumps(accepted, sort_keys=True))
    missing = keep - {e["episode_id"] for e in eps_all}
    if missing:
        print(json.dumps({"keep_original_ids_not_in_input": len(missing)}), file=sys.stderr)
    print(json.dumps({"in": str(inp), "out": str(outp), "mode": a.mode, "records_in": len(lines),
                      "records_out": len(out_lines), "json_style": style, "strings_chosen": dict(sorted(stats.items())),
                      "embedding_check_ignored_constant_paths": sorted(p for p in const if p.startswith("public"))}))


if __name__ == "__main__":
    main()
