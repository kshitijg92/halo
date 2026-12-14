"""Independent check of wording/rendered/*.jsonl against the builder's source file (counts only, no content printed).

  python3 -I -B wording/verify_rendered.py SOURCE.jsonl RENDERED.jsonl [--also public.prompt,strings_render[].slots.claim]

Checks: every record's claim_render re-renders public.claim through strings/registry.py (nested v2 trees and kill part
lists included); every field outside the claim fields is identical to the source episode; train records keep their
episode_id; held-out records come in train_wording/eval_wording pairs sharing pair_key, with distinct episode_ids;
eval wording only in held-out records; strings used come from the registry with the right pool.
"""
import json
import sys
from collections import Counter

sys.dont_write_bytecode = True
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3")
import guard  # noqa: E402

guard.install()
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3/strings")
import registry  # noqa: E402

CLAIM_PATHS = ("claim_render", "render", "episode_id")


def cap(s):
    return s[:1].upper() + s[1:]


def render_tree(reg, node):
    """v2 tree: {string_id, slots, parts?}; a part fills its parent's slot (first letter's case may differ)."""
    return registry.render(reg[node["string_id"]], node["slots"])


def check_tree(reg, node):
    """A part's text fills a slot of its parent exactly; only the v2 WRAP frame ("{c}.") capitalises its child."""
    ok = True
    wrap = reg[node["string_id"]]["text"] == "{c}."
    for p in node.get("parts") or []:
        txt = render_tree(reg, p)
        if txt not in node["slots"].values() and not (wrap and cap(txt) in node["slots"].values()):
            ok = False
        ok = ok and check_tree(reg, p)
    return ok


def claim_ok(reg, ep):
    cr = ep["claim_render"]
    if isinstance(cr, dict):
        return render_tree(reg, cr) == ep["public"]["claim"] and check_tree(reg, cr)
    head = registry.render(reg[cr[0]["string_id"]], cr[0]["slots"]) == ep["public"]["claim"]
    return head and all(registry.render(reg[p["string_id"]], p["slots"]) == cr[0]["slots"][p["fills"]] for p in cr[1:])


def _strings(x):
    if isinstance(x, str):
        return [x]
    if isinstance(x, dict):
        return [s for v in x.values() for s in _strings(v)]
    if isinstance(x, list):
        return [s for v in x for s in _strings(v)]
    return []


def leaf_texts(reg, cr):
    if isinstance(cr, list):
        return [registry.render(reg[p["string_id"]], p["slots"]) for p in cr[1:]]
    out = []
    for p in cr.get("parts") or []:
        out.append(registry.render(reg[p["string_id"]], p["slots"]))
        out += leaf_texts(reg, p)
    return out


def string_ids(cr):
    if isinstance(cr, list):
        return [x["string_id"] for x in cr]
    out = [cr["string_id"]]
    for p in cr.get("parts") or []:
        out += string_ids(p)
    return out


def _leaves(d, path):
    """(container, key) for every string leaf at a dotted path; a segment ending in [] iterates a list."""
    conts, out = [d], []
    segs = path.split(".")
    for i, seg in enumerate(segs):
        last, is_list = i == len(segs) - 1, seg.endswith("[]")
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
    return [(c, k) for c, k in out if isinstance(c[k], str)]


def _swap(e, old, new, also):
    """Replace the old claim by the new one only in the --also paths (the fields that embed the claim)."""
    for path in also:
        for c, k in _leaves(e, path):
            c[k] = c[k].replace(old, new)
    return e


def strip(ep, swap=None):
    """Episode minus the claim fields. With swap=(old, new), the source's other fields get the old claim text replaced
    by the new one first (v2 and kill prompts, kill strings_render), so the comparison is 'identical up to the claim'."""
    e = json.loads(json.dumps(ep))
    e["public"].pop("claim", None)
    for k in CLAIM_PATHS:
        e.pop(k, None)
    e["axes"].pop("wording_pool", None)
    e["axes"].pop("frame_id", None)
    if swap:
        e = _swap(e, swap[0], swap[1], ALSO)
    return json.dumps(e, sort_keys=True, ensure_ascii=False)


def main(src, out):
    reg = registry.load()
    S = {json.loads(l)["episode_id"]: json.loads(l) for l in open(src) if l.strip()}
    R = [json.loads(l) for l in open(out) if l.strip()]
    c = Counter()
    by_pair = {}
    for ep in R:
        c["records"] += 1
        c["claim_renders_ok"] += claim_ok(reg, ep)
        pools = {reg[s]["pool"] for s in string_ids(ep["claim_render"])}
        if ep["render"] == "eval_wording":
            c["eval_render"] += 1
            c["eval_render_in_train_split"] += ep["split"] == "train"
        else:
            c["train_render_uses_eval_string"] += "eval" in pools
        if ep["split"] == "train":
            srcep = S.get(ep["episode_id"])
        else:
            by_pair.setdefault(ep["pair_key"], []).append(ep)
            srcep = DERIVED.get(ep["episode_id"])
            c["ho_pair_key_kept"] += srcep is not None and srcep["pair_key"] == ep["pair_key"]
            c["ho_render_matches_id"] += srcep is not None and DERIVED_KIND[ep["episode_id"]] == ep["render"]
        if srcep is None:
            c["no_source_episode"] += 1
            continue
        c["other_fields_identical"] += strip(ep) == strip(srcep, (srcep["public"]["claim"], ep["public"]["claim"]))
        c["claim_changed"] += ep["public"]["claim"] != srcep["public"]["claim"]
        if ep["render"] == "eval_wording":
            # no original claim wording survives in what the model sees: original string ids, the original claim and
            # every original leaf clause are absent from public and strings_render (claim_spec keeps them by design)
            seen = "\n".join(_strings([ep["public"], ep.get("strings_render")]))
            # text that the source carries outside its claim fields (frozen rule text, e.g. growth's measurement_rule)
            # is environment text, not leaked claim wording
            bg = json.loads(json.dumps(srcep))
            bg["public"].pop("claim", None)
            for path in ALSO:
                for cc, kk in _leaves(bg, path):
                    cc[kk] = ""
            bg = "\n".join(_strings([bg["public"], bg.get("strings_render")]))
            old_ids = [i for i in string_ids(srcep["claim_render"]) if reg[i]["text"] != "{c}."]
            old_texts = [t for t in [srcep["public"]["claim"]] + leaf_texts(reg, srcep["claim_render"]) if len(t) >= 12]
            c["eval_render_leaks_original_wording"] += any(x in seen and x not in bg for x in old_ids + old_texts)
    for pk, eps in by_pair.items():
        c["ho_pair_keys"] += 1
        r = Counter(e["render"] for e in eps)
        c["ho_pair_keys_ok"] += r["train_wording"] == r["eval_wording"] >= 1 and len({e["episode_id"] for e in eps}) == len(eps)
    print(json.dumps(dict(sorted(c.items()))))
    bad = c["records"] - c["claim_renders_ok"] + c["records"] - c["other_fields_identical"] + c["no_source_episode"] + \
        c["eval_render_leaks_original_wording"] + \
        c["eval_render_in_train_split"] + c["train_render_uses_eval_string"] + (c["ho_pair_keys"] - c["ho_pair_keys_ok"])
    return 1 if bad else 0


DERIVED, DERIVED_KIND = {}, {}
ALSO = []

if __name__ == "__main__":
    import hashlib
    for line in open(sys.argv[1]):
        if line.strip():
            e = json.loads(line)
            for rk in ("train_wording", "eval_wording"):
                nid = hashlib.sha256(f"{e['episode_id']}/{rk}".encode()).hexdigest()[:24]
                DERIVED[nid], DERIVED_KIND[nid] = e, rk
    for a in sys.argv[3:]:
        if a.startswith("--also="):
            ALSO.extend(x for x in a.split("=", 1)[1].split(",") if x)
    sys.exit(main(sys.argv[1], sys.argv[2]))
