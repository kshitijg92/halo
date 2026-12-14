"""corpus2: build the cell-line lexicon from the Cellosaurus text file (downloaded once from the official Expasy FTP distribution,
CC BY 4.0; URL and sha256 in search/cellosaurus_download.json). The file is untrusted data, parsed as data only.

Output lexicon/cell_lexicon.json: {alnum-uppercase key: entry} where entry is the most-referenced Cellosaurus entry (by RX count)
among all entries (any category) that carry that key as their ID or a synonym:
  {"id", "ac", "cat", "rx", "cancer": cat == "Cancer cell line", "ledger": <ledger line or null>, "spell": [spellings]}.
Ledger routing (conservative): a KEY is a ledger key if (a) it contains the alnum key of an alias of the 7 ledger-excluded lines
(aliases.EXCLUDED_LINES; the methods_dev/pool.py rule, e.g. MCF7ADR, A549TAXOL), or (b) ANY Cellosaurus entry carrying the key is
one of the 7 ledger lines or descends from one (HI chain, any depth; e.g. 'LCC2' = MCF7/LCC2).
Run: python3 -I -B code/build_lexicon.py"""
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/casestudy/code")
import csguard  # noqa: E402

csguard.install()
from aliases import EXCLUDED_LINES  # noqa: E402

C2 = HERE.parent
SRC = C2 / "downloads/cellosaurus/cellosaurus.txt"
OUT = C2 / "lexicon"


def alnum(s):
    return re.sub(r"[^A-Z0-9]", "", (s or "").upper())


LEDGER_ALIAS = {alnum(a): ln for ln, als in EXCLUDED_LINES.items() for a in als + [ln.split("/")[0]]}
# the 7 ledger lines' Cellosaurus IDs (exact)
LEDGER_IDS = {"MCF-7": "MCF7", "A-549": "A549/ATCC", "MDA-MB-231": "MDA-MB-231/ATCC", "T-47D": "T-47D", "Hs 578T": "HS 578T",
              "BT-549": "BT-549", "MDA-MB-468": "MDA-MB-468"}


def parse():
    ents, cur = [], None
    with open(SRC, encoding="utf-8", errors="replace") as f:
        started = False
        for line in f:
            if line.startswith("ID   "):
                started = True
                cur = {"id": line[5:].rstrip("\n"), "sy": [], "hi": [], "rx": 0, "cat": "", "ac": "", "ox": []}
                continue
            if not started or cur is None:
                continue
            tag, val = line[:2], line[5:].rstrip("\n")
            if tag == "AC":
                cur["ac"] = val.strip()
            elif tag == "SY":
                cur["sy"] += [s.strip() for s in val.split(";") if s.strip()]
            elif tag == "RX":
                cur["rx"] += 1
            elif tag == "CA":
                cur["cat"] = val.strip()
            elif tag == "HI":
                cur["hi"].append(val.split("!")[0].strip())
            elif tag == "OX":
                m = re.search(r"! (.+)$", val)
                cur["ox"].append(m.group(1) if m else val)
            elif line.startswith("//"):
                ents.append(cur)
                cur = None
    return ents


def main():
    ents = parse()
    by_ac = {e["ac"]: e for e in ents}
    led_root = {}
    for e in ents:
        if e["id"] in LEDGER_IDS:
            led_root[e["ac"]] = LEDGER_IDS[e["id"]]
    assert len(led_root) == 7, led_root

    def ledger_of(e, depth=0):
        """Entry-level: the ledger root itself or a Cellosaurus descendant (HI chain). The alias-substring rule is applied to
        each KEY below (text rule), not to an entry's other synonyms (NCI/ADR-RES carries the historical synonym 'MCF-7/AdrR'
        but descends from OVCAR-8)."""
        if e["ac"] in led_root:
            return led_root[e["ac"]]
        if depth < 12:
            for p in e["hi"]:
                if p in by_ac:
                    r = ledger_of(by_ac[p], depth + 1)
                    if r:
                        return r
        return None

    led = {e["ac"]: ledger_of(e) for e in ents}
    led_by_rule = {"root": sum(e["ac"] in led_root for e in ents),
                   "descendant": sum(bool(led[e["ac"]]) and e["ac"] not in led_root for e in ents)}
    keymap = defaultdict(list)
    for e in ents:
        for nm in dict.fromkeys([e["id"]] + e["sy"]):
            k = alnum(nm)
            if len(k) >= 2:
                keymap[k].append((e, nm))
    lex = {}
    for k, lst in keymap.items():
        best = max(lst, key=lambda x: (x[0]["rx"], x[0]["cat"] == "Cancer cell line", x[0]["ac"]))[0]
        ledgers = sorted({led[e["ac"]] for e, _ in lst if led[e["ac"]]} | {ln for a, ln in LEDGER_ALIAS.items() if a in k})
        # spellings of THIS key across entries (case-sensitive surface forms) and of the chosen entry
        lex[k] = {"id": best["id"], "ac": best["ac"], "cat": best["cat"], "rx": best["rx"],
                  "cancer": best["cat"] == "Cancer cell line", "ledger": ledgers[0] if ledgers else None,
                  "spell": sorted({nm for _, nm in lst})[:12],
                  "n_entries": len({e["ac"] for e, _ in lst}),
                  "species": (best["ox"] or [""])[0][:60]}
    OUT.mkdir(exist_ok=True)
    (OUT / "cell_lexicon.json").write_text(json.dumps(lex, ensure_ascii=False, sort_keys=True))
    # synonyms per chosen entry (for candidate lists in extraction requests): ID + up to 6 synonyms
    syn = {}
    for e in ents:
        if e["cat"] == "Cancer cell line":
            syn[e["ac"]] = [e["id"]] + e["sy"][:6]
    (OUT / "cancer_synonyms.json").write_text(json.dumps(syn, ensure_ascii=False, sort_keys=True))
    st = {"source": str(SRC.relative_to(C2)), "source_sha256": hashlib.sha256(SRC.read_bytes()).hexdigest(),
          "entries": len(ents), "cancer_entries": sum(e["cat"] == "Cancer cell line" for e in ents),
          "keys": len(lex), "cancer_keys": sum(v["cancer"] and not v["ledger"] for v in lex.values()),
          "ledger_entries": sum(bool(v) for v in led.values()), "ledger_entries_by_rule": led_by_rule,
          "ledger_keys": sum(bool(v["ledger"]) for v in lex.values()),
          "ledger_keys_alias_substring": sum(any(a in k for a in LEDGER_ALIAS) for k in lex),
          "ledger_roots": {v: k for k, v in led_root.items()},
          "lexicon_sha256": hashlib.sha256((OUT / "cell_lexicon.json").read_bytes()).hexdigest()}
    (OUT / "lexicon_stats.json").write_text(json.dumps(st, indent=1) + "\n")
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
