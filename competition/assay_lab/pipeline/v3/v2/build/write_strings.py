"""Write strings/registry.d/v2.jsonl (all W4 strings) and v2/slot_spec.json (for W2's wording re-render).
Usage: python3 -I -B v2/build/write_strings.py [EPISODES.jsonl ...]   (episode files supply one example rendering per frame key)"""
import json
import sys
from collections import Counter
from pathlib import Path

V3 = Path("/workspace/participant/halo-assay-investigator/assay_lab/v3")
sys.path.insert(0, str(V3))
import guard  # noqa: E402

guard.install()
sys.dont_write_bytecode = True
sys.path.insert(0, str(V3 / "v2/code"))
sys.path.insert(0, str(V3 / "strings"))
import grammar as G  # noqa: E402
import prompt as P  # noqa: E402
import wording as W  # noqa: E402
import registry as REG  # noqa: E402

SLOT_MEANING = {
    "A": "drug name as in the table", "L": "cell line as in the table (MCF10A for center-1 tables)", "D": "claimed concentration with unit (µM or nM; may differ from the table's unit)",
    "S": "testing site (Center 2..5)", "P": "masked compound id (CMP-xxxxx)", "plate": "plate barcode", "st": "statistic: mean or median",
    "cw": "comparison word from the frozen lexicon for cmp (<: below/under/less than; <=: at most/no more than; >: above/over/greater than; >=: at least)",
    "T": "threshold", "word": "term word (potent/inactive/growth-suppressive/tolerated/phenotypically active/phenotypically silent), defined in the case's rules",
    "Tpct": "100 x T (percent of the control count)", "X": "100 x (1 - T) (percent reduction)", "Tx": "ratio threshold (times the negative-control activity)",
    "dl": "replicate tolerance (largest minus smallest)", "lo": "low end of the concentration range (with unit)", "hi": "high end of the concentration range (with unit)",
    "k": "minimum number of named groups", "n": "number of named groups", "gl": "named groups, 'a, b and c'", "c1": "first clause", "c2": "second clause",
    "c": "the whole claim clause, first letter capitalised",
}
SEMANTICS = {
    "LEVEL": "stat(st) over every measured value of the condition (drug A, concentration D, and line L / site S / plate) compared with T by cmp (the word cw). supported iff the comparison holds; refuted iff it fails; unresolved iff the table has no measured value for the condition.",
    "LEVEL_TERM": "as LEVEL, with the comparison and threshold given by the term word; the case's rules spell out the term's stat, cmp and T.",
    "CTRL_RATIO.vehicle": "r = mean(end-of-treatment count) / mean(vehicle-control count) over the condition's rows. le: r <= Tpct/100 (= 1 - X/100); gt: r > Tpct/100. unresolved iff the condition has no rows.",
    "CTRL_RATIO.netloss": "r = mean(end-of-treatment count) / mean(time-zero count) over the condition's rows. lt1: r < 1 (net loss); ge1: r >= 1 (no net loss). unresolved iff the condition has no rows.",
    "CTRL_RATIO.cpneg": "r = stat(activity of P's wells on the plate, original imaging run) / stat(activity of the negative-control wells, same plate and run). ge: r >= Tx; lt: r < Tx. unresolved iff P has no wells on that plate (or the plate is absent).",
    "REPLICATE": "range (max - min) of the condition's replicate values <= dl -> supported, > dl -> refuted; unresolved iff fewer than min_n replicate values (min_n is stated in the rules; 0 values included).",
    "TREND": "means at each tested concentration of drug A (line L; center-1: all plates pooled) within [lo, hi], in increasing order; supported iff no mean exceeds the previous one by more than eps (rules); refuted otherwise; unresolved iff some concentration in range has fewer than min_n values.",
    "CONSISTENCY": "per-group stat(st) at (A, D), groups = cell lines (BRCA) or plates (center-1) that tested it; unresolved iff fewer than min_groups groups (rules); supported iff every group's value satisfies cmp T; refuted otherwise.",
    "AT_LEAST_K": "for each of the n named groups gl: supported/refuted by its stat(st) at (A, D) vs cmp T, unsettled if the group did not test it. supported iff >= k parts supported; refuted iff > n - k parts refuted; unresolved otherwise.",
    "AND": "Kleene AND of clauses c1, c2: supported iff both supported; refuted iff either refuted; unresolved otherwise.",
    "OR": "Kleene OR of clauses c1, c2: supported iff either supported; refuted iff both refuted; unresolved otherwise.",
    "WRAP": "claim = c + '.'",
}


def walk(node, out):
    out.append(node)
    for p in node.get("parts", []):
        walk(p, out)


def main(paths):
    extra_desc = {sn: "new V3 schema (held-out variant / held-out lab); used only in ho_* episodes" for sn, sp in G.SCHEMA_SPLIT.items() if sp == "heldout"}
    entries = W.registry_entries(G.SCHEMAS, P, extra_desc)
    caps = Counter((e["claim_type"], e["pool"]) for e in entries if e["kind"] == "claim_frame" and e["pool"] == "train")
    assert max(caps.values()) <= 12, caps
    p = REG.write_entries("v2", entries)
    # slot spec
    examples = {}
    for path in paths:
        for line in open(path):
            e = json.loads(line)
            nodes = []
            walk(e["claim_render"], nodes)
            for n in nodes:
                fk = W.FRAMES[n["string_id"]]["frame_key"]
                if fk not in examples:
                    examples[fk] = {"string_id": n["string_id"], "slots": n["slots"], "text": REG.render(W.FRAMES[n["string_id"]], n["slots"])}
    spec = {}
    for fk in sorted(W.BY_KEY) + ["WRAP"]:
        ids = W.BY_KEY.get(fk, [W.WRAP])
        usable = [i for i in ids if i == W.WRAP or i in W.usable_frames(fk)]
        if not usable:
            continue
        ct = fk.split("/")[0]
        slots = sorted({f for i in usable for f in REG.slots_of(W.FRAMES[i]["text"])})
        spec[fk] = {"claim_type": W.claim_type_of(ct) if ct != "WRAP" else "WRAP", "slots": slots,
                    "slot_meaning": {s: SLOT_MEANING[s] for s in slots}, "semantics": SEMANTICS[ct],
                    "frames_in_use": usable, "example": examples.get(fk, {}).get("text"),
                    "example_slots": examples.get(fk, {}).get("slots"),
                    "note": "held-out operator (ho_* only)" if ct in G.HELDOUT_OPS else ("center-1 train-operator claims reuse the /brca frames with L = MCF10A" if fk.endswith("/brca") else "")}
    (V3 / "v2/slot_spec.json").write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({"registry": str(p), "entries": len(entries), "by_kind_pool": {f"{k}|{q}": n for (k, q), n in sorted(Counter((e["kind"], e["pool"]) for e in entries).items())},
                      "train_frame_caps": {f"{k}": n for (k, _), n in sorted(caps.items())}, "slot_spec_keys": len(spec),
                      "examples_found": len(examples)}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
