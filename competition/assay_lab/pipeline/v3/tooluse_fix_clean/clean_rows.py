"""V3Tc step 1 (local, CPU, stdlib only): drop rehearsal rows whose functions overlap the tool-use eval by name or by description.

Input : assay_lab/v3/tooluse_fix/rows/tooluse_rehearsal.jsonl (sha 0ccde9cb..., 1,993 rows) and its line-aligned .meta.jsonl (read only).
Output: rows/tooluse_rehearsal_clean.jsonl + rows/tooluse_rehearsal_clean.jsonl.meta.jsonl (kept lines byte-identical, original order;
        each kept meta line is the original meta line byte-identical, so its "row" field is the ORIGINAL row index),
        rows/CLEAN_REPORT.json (counts, category shares, matched function NAMES only, recheck). No eval question text is written anywhere.

Functions of a row = every function declared in its tools block (system message, JSON lines between <tools> and </tools>) plus every
function name in an assistant <tool_call> block.
Eval functions = every function offered in any item of main 600 / holdout 380, the item files loaded exactly as
tooluse_fix/eval/gen_tooluse_v3t.py loads them (same paths, sha256 pins and counts; JSON lines).
  Name rule : nname(n) = re.sub(r"[^a-z0-9]", "", n.lower().split(".")[-1]); drop if any row function's nname equals the nname of any
              eval function (either set).
  Desc rule : tokens(d) = set of lowercase [a-z0-9]+ tokens of d after removing BFCL's sentence
              " Note that the provided function is in Python 3 syntax." (A2.3); overlap = |A&B| / min(|A|,|B|), only for pairs where
              both sides have >= 6 tokens; drop if any DECLARED row function has overlap >= 0.8 with any eval function, whatever the names.
Stop rule (brief): more than 400 rows dropped -> write the report, no rows file, exit 3. Fewer than the rebuild lane's 115 -> exit 4.
Cross-check: the 125 rows overlap/overlap_sets.py counts for A2.1's rule (A2.1 says 115) must all be dropped.
Run: python3 -I -B clean_rows.py"""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = Path("/workspace/participant/halo-assay-investigator")
SRC = ROOT / "assay_lab/v3/tooluse_fix/rows/tooluse_rehearsal.jsonl"
SRC_SHA = "0ccde9cbacaa0592cf0c00bfb7b3bc3cf247aad537804ec4707e8f4eb7556f6e"
TU = ROOT / "assay_lab/regress/tooluse"
ITEMS = {"main": (TU / "items/bfcl_tooluse.jsonl", "2f2abf27abd52b9465375c7f52c03ed1647d8785ad22176d71300277d1389f68", 600),
         "holdout": (TU / "holdout/bfcl_tooluse_holdout.jsonl", "a8c2f11eb7e42e5a9807511c8d75bc3d3e9e8087927a6f505a7b40013e9f1ae5", 380)}
NOTE = " Note that the provided function is in Python 3 syntax."
DESC_T, MIN_TOK = 0.8, 6
CATS = ["simple", "multiple", "parallel", "parallel_multiple", "irrelevance"]
MIN_DROP, MAX_DROP = 115, 400
OUT = HERE / "rows/tooluse_rehearsal_clean.jsonl"


def sha_b(b):
    return hashlib.sha256(b).hexdigest()


def nname(n):
    return re.sub(r"[^a-z0-9]", "", n.lower().split(".")[-1])


def tokens(d):
    return set(re.findall(r"[a-z0-9]+", (d or "").replace(NOTE, "").lower()))


def overlap(A, B):
    if len(A) < MIN_TOK or len(B) < MIN_TOK:
        return 0.0
    return len(A & B) / min(len(A), len(B))


def load_items(s):
    """As gen_tooluse_v3t.py: read bytes, check sha256, JSON lines, check count (and unique ids)."""
    path, want, n = ITEMS[s]
    b = path.read_bytes()
    assert sha_b(b) == want, f"{s} items sha256"
    items = [json.loads(x) for x in b.decode().splitlines() if x.strip()]
    assert len(items) == n == len({it["id"] for it in items}), s
    return items


def fn_obj(f):
    """A tools-block entry: BFCL style {"name", "description", ...} or OpenAI style {"type": "function", "function": {...}}."""
    if "name" not in f and isinstance(f.get("function"), dict):
        f = f["function"]
    assert isinstance(f.get("name"), str), f"tools entry without a name: {list(f)}"
    return f


def row_functions(line):
    r = json.loads(line)
    sysm = [m["content"] for m in r["messages"] if m["role"] == "system"]
    assert len(sysm) == 1
    s = sysm[0]
    a, z = s.index("<tools>\n") + len("<tools>\n"), s.index("\n</tools>")
    declared = [fn_obj(json.loads(x)) for x in s[a:z].split("\n") if x.strip()]
    declared = [(f["name"], f.get("description", "") or "") for f in declared]
    called, bad = [], 0
    for m in r["messages"]:
        if m["role"] == "assistant":
            for blk in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", m["content"], re.S):
                try:
                    called.append(json.loads(blk)["name"])
                except Exception:  # noqa: BLE001
                    bad += 1
    return declared, called, bad


def eval_index():
    names, descs = {}, {}            # nname -> sets it occurs in; desc token frozenset -> (set, function name)
    for s in ITEMS:
        for it in load_items(s):
            for f in it["functions"]:
                names.setdefault(nname(f["name"]), set()).add(s)
                T = frozenset(tokens(f.get("description", "")))
                if len(T) >= MIN_TOK:
                    descs.setdefault(T, set()).add((s, f["name"]))
    return names, descs


def classify(lines, ev_names, ev_descs):
    inv = {}
    for T in ev_descs:
        for t in T:
            inv.setdefault(t, []).append(T)
    res = []
    for line in lines:
        declared, called, bad = row_functions(line)
        name_hits = sorted({n for n, _ in declared} | set(called), key=str)
        name_hits = [n for n in name_hits if nname(n) in ev_names]
        desc_hits = []
        for n, d in declared:
            A = tokens(d)
            if len(A) < MIN_TOK:
                continue
            cand = {T for t in A for T in inv.get(t, ())}       # any pair with overlap > 0 shares a token
            best = max((overlap(A, set(T)) for T in cand), default=0.0)
            if best >= DESC_T:
                hit = [x for T in cand if overlap(A, set(T)) >= DESC_T for x in ev_descs[T]]
                desc_hits.append({"row_function": n, "max_overlap": round(best, 4),
                                  "eval_functions": sorted({fn for _, fn in hit}), "eval_sets": sorted({s for s, _ in hit})})
        res.append({"name_hits": name_hits, "desc_hits": desc_hits, "unparseable_calls": bad,
                    "name_sets": sorted({s for n in name_hits for s in ev_names[nname(n)]})})
    return res


def shares(cats):
    c = Counter(cats)
    n = sum(c.values())
    return {k: {"rows": c.get(k, 0), "share": round(c.get(k, 0) / n, 4) if n else None} for k in CATS} | {"total": n}


def main():
    b = SRC.read_bytes()
    assert sha_b(b) == SRC_SHA, "rehearsal rows sha256"
    lines = b.decode().split("\n")
    assert lines[-1] == ""
    lines = lines[:-1]
    mb = Path(str(SRC) + ".meta.jsonl").read_bytes().decode().split("\n")
    assert mb[-1] == ""
    mlines = mb[:-1]
    assert len(lines) == len(mlines) == 1993
    metas = [json.loads(x) for x in mlines]
    assert [m["row"] for m in metas] == list(range(len(lines)))
    ev_names, ev_descs = eval_index()
    res = classify(lines, ev_names, ev_descs)
    by_name = {i for i, r in enumerate(res) if r["name_hits"]}
    by_desc = {i for i, r in enumerate(res) if r["desc_hits"]}
    drop = by_name | by_desc
    keep = [i for i in range(len(lines)) if i not in drop]
    rep = {"tool": str(Path(__file__).relative_to(ROOT)), "tool_sha256": sha_b(Path(__file__).read_bytes()),
           "date": subprocess.run(["date"], capture_output=True, text=True).stdout.strip(),
           "source": str(SRC.relative_to(ROOT)), "source_sha256": SRC_SHA, "source_rows": len(lines),
           "eval_items": {s: {"file": str(p.relative_to(ROOT)), "sha256": h, "n": n} for s, (p, h, n) in ITEMS.items()},
           "rules": {"name": 're.sub(r"[^a-z0-9]", "", name.lower().split(".")[-1]) of any declared or assistant-called row function equals '
                             "that of any function offered in main 600 or holdout 380",
                     "description": f"any declared row function's description has |A&B|/min(|A|,|B|) >= {DESC_T} with any eval function's "
                                    f"description; lowercase [a-z0-9]+ tokens, BFCL Python-3 sentence removed, both sides >= {MIN_TOK} tokens"},
           "n_eval_function_names_normalised": len(ev_names), "n_eval_descriptions_ge6_tokens": len(ev_descs),
           "dropped": {"name_rule": len(by_name), "description_rule": len(by_desc), "both": len(by_name & by_desc),
                       "name_only": len(by_name - by_desc), "description_only": len(by_desc - by_name), "total": len(drop)},
           "dropped_by_name_rule_by_set": dict(Counter("+".join(res[i]["name_sets"]) for i in by_name)),
           "kept_rows": len(keep), "unparseable_assistant_calls_total": sum(r["unparseable_calls"] for r in res),
           "categories_before": shares([m["category"] for m in metas]),
           "categories_after": shares([metas[i]["category"] for i in keep]),
           "categories_dropped": shares([metas[i]["category"] for i in sorted(drop)]),
           "matched_function_names": dict(sorted(Counter(n for i in by_name for n in res[i]["name_hits"]).items())),
           "desc_matches": [{"row": i, **h} for i in sorted(by_desc) for h in res[i]["desc_hits"]],
           "dropped_rows": [{"row": i, "category": metas[i]["category"], "item_id": metas[i]["item_id"], "name": i in by_name,
                             "description": i in by_desc} for i in sorted(drop)],
           "note": "function names and counts only; no eval question text"}
    rp = HERE / "rows/CLEAN_REPORT.json"
    rp.parent.mkdir(parents=True, exist_ok=True)
    if len(drop) > MAX_DROP:
        rep["status"] = f"STOPPED: {len(drop)} rows would be dropped (> {MAX_DROP}); no rows file written"
        rp.write_text(json.dumps(rep, indent=1) + "\n")
        print(rep["status"])
        return 3
    if len(drop) < MIN_DROP:
        rep["status"] = f"STOPPED: only {len(drop)} rows dropped (< the rebuild lane's {MIN_DROP})"
        rp.write_text(json.dumps(rep, indent=1) + "\n")
        print(rep["status"])
        return 4
    data = "".join(lines[i] + "\n" for i in keep)
    mdata = "".join(mlines[i] + "\n" for i in keep)
    OUT.write_text(data)
    Path(str(OUT) + ".meta.jsonl").write_text(mdata)
    # recheck the written file from disk, with the same rules
    back = OUT.read_bytes().decode().split("\n")[:-1]
    assert back == [lines[i] for i in keep]
    rr = classify(back, ev_names, ev_descs)
    rep["recheck"] = {"file": str(OUT.relative_to(ROOT)), "rows": len(back), "name_hits": sum(bool(r["name_hits"]) for r in rr),
                      "description_hits": sum(bool(r["desc_hits"]) for r in rr),
                      "kept_lines_byte_identical_and_in_order": True}
    assert rep["recheck"]["name_hits"] == 0 and rep["recheck"]["description_hits"] == 0
    # cross-check: the rebuild lane's 115 rows (namespaced declared schema whose last segment, lowercased, equals an eval norm) are all dropped
    a23 = {n.lower().split(".")[-1] for s in ITEMS for it in load_items(s) for f in it["functions"] for n in [f["name"]]}
    reb = {i for i, line in enumerate(lines) for n, _ in row_functions(line)[0] if "." in n and n.lower().split(".")[-1] in a23}
    rep["rebuild_lane_rows"] = {"n": len(reb), "all_dropped": reb <= drop,
                                "note": "A2.1 reports 115 rows; overlap/overlap_sets.py's reproduction of that count (A2.3 norm, namespaced "
                                        "declared schemas) gives 125 rows (OVERLAP_SETS.json rebuild_lane_comparison.got.rows); the "
                                        "rebuild lane's exact 115 rule is not recorded. Asserted: these 125 are all dropped and the total "
                                        f"is >= {MIN_DROP}."}
    assert len(reb) == 125 and reb <= drop and len(drop) >= MIN_DROP, (len(reb), len(reb - drop))
    rep["status"] = "OK"
    rep["output"] = {"rows_file": str(OUT.relative_to(ROOT)), "rows_sha256": sha_b(OUT.read_bytes()), "rows": len(keep),
                     "meta_file": str(OUT.relative_to(ROOT)) + ".meta.jsonl", "meta_sha256": sha_b(Path(str(OUT) + ".meta.jsonl").read_bytes())}
    rp.write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: rep[k] for k in ("dropped", "dropped_by_name_rule_by_set", "kept_rows", "categories_before", "categories_after",
                                          "recheck", "rebuild_lane_rows", "output")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
