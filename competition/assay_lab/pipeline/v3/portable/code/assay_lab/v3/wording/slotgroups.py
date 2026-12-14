"""Slot groups per (family, spec key): alternative forms of one value (one_of) and redundant slots (optional).
Derived from the builders' own frames (which use one form, or omit the redundant count). Shared by pipeline.py
(prompts and prechecks) and rerender.py (meaning-preserving swaps)."""
import fnmatch

RULES = [
    ("cp", "*", {"one_of": [{"T", "Tp"}], "optional": set()}),
    ("v2", "CTRL_RATIO.vehicle/*", {"one_of": [{"Tpct", "X"}], "optional": set()}),
    ("v2", "AT_LEAST_K/*", {"one_of": [], "optional": {"n"}}),
    ("kill", "atom:ratio", {"one_of": [{"P", "X"}], "optional": set()}),
    ("kill", "M2:kofn", {"one_of": [], "optional": {"n"}}),
    ("kill", "M4:pooled", {"one_of": [], "optional": {"n"}}),
]


def groups(family, key):
    key = key.split("@")[0].split("#")[0]  # generation-type suffixes: #<tag> (polarity/direction), @<variant>
    for fam, pat, g in RULES:
        if fam == family and fnmatch.fnmatchcase(key, pat):
            return g
    return {"one_of": [], "optional": set()}


def ok_slot_set(family, key, all_slots, used):
    g = groups(family, key)
    alt = set().union(*g["one_of"]) if g["one_of"] else set()
    req = set(all_slots) - alt - g["optional"]
    if not req <= used or not used <= set(all_slots):
        return False
    return all(len(used & grp) == 1 for grp in g["one_of"])


def collapse(family, key, used):
    g = groups(family, key)
    out = set(used) - g["optional"]
    for grp in g["one_of"]:
        if out & grp:
            out = (out - grp) | {"|".join(sorted(grp))}
    return out
