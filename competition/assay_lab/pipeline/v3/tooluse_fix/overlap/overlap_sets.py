"""V3T amendment A2.3: build F_R, O_name, O_desc and C per eval set (CPU, stdlib only).

Definitions (AMENDMENT_V3T_A2.md A2.3, applied as written):
  norm(name)  = name.lower() then the last '.'-separated segment.
  F_R         = norm of every function declared in any row's tools block (system message, JSON lines between <tools> and </tools>)
                plus norm of every assistant tool call name (<tool_call> JSON blocks), over rows/tooluse_rehearsal.jsonl.
  O_name      = eval items (main 600, holdout 380, loaded as eval/gen_tooluse_v3t.py loads them, sha-checked) where any offered
                function's norm is in F_R.
  O_desc      = items in O_name with at least one same-name pair (eval function, rehearsal declared function) whose description
                token overlap |A&B| / min(|A|,|B|) >= 0.5; tokens = lowercase [a-z0-9]+ after removing BFCL's sentence
                " Note that the provided function is in Python 3 syntax." (removed from both sides). An empty token set gives overlap 0.
  C           = the complement of O_name in each set.
Also reports the rebuild lane's counts (A2.1) for comparison: rehearsal tools-block schemas whose name contains '.' and whose norm
equals the norm of a function in main / holdout. Model outputs are not read here.
Usage: <agentenv python> -I -B overlap_sets.py   (writes overlap/OVERLAP_SETS.json)"""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
TF = HERE.parent
ROWS = TF / "rows/tooluse_rehearsal.jsonl"
ROWS_SHA_PREFIX = "0ccde9cb"
TU = Path("/workspace/participant/halo-assay-investigator/assay_lab/regress/tooluse")
ITEMS = {"main": (TU / "items/bfcl_tooluse.jsonl", "2f2abf27abd52b9465375c7f52c03ed1647d8785ad22176d71300277d1389f68", 600),
         "holdout": (TU / "holdout/bfcl_tooluse_holdout.jsonl", "a8c2f11eb7e42e5a9807511c8d75bc3d3e9e8087927a6f505a7b40013e9f1ae5", 380)}
NOTE = " Note that the provided function is in Python 3 syntax."
CATS = ["simple", "multiple", "parallel", "parallel_multiple", "irrelevance"]


def norm(n):
    return n.lower().split(".")[-1]


def tokens(desc):
    return set(re.findall(r"[a-z0-9]+", (desc or "").replace(NOTE, "").lower()))


def overlap(a, b):
    A, B = tokens(a), tokens(b)
    return len(A & B) / min(len(A), len(B)) if A and B else 0.0


def load_items(s):
    path, sha, n = ITEMS[s]
    b = path.read_bytes()
    assert hashlib.sha256(b).hexdigest() == sha, f"{s} items sha256"
    items = [json.loads(x) for x in b.decode().splitlines() if x.strip()]
    assert len(items) == n == len({it["id"] for it in items}), s
    return items


def parse_rows():
    b = ROWS.read_bytes()
    sha = hashlib.sha256(b).hexdigest()
    assert sha.startswith(ROWS_SHA_PREFIX), sha
    rows = [json.loads(x) for x in b.decode().splitlines() if x.strip()]
    declared, called = [], []          # declared: (row_idx, name, description); called: (row_idx, name)
    for i, r in enumerate(rows):
        sysm = [m["content"] for m in r["messages"] if m["role"] == "system"]
        assert len(sysm) == 1, i
        s = sysm[0]
        a, z = s.index("<tools>\n") + len("<tools>\n"), s.index("\n</tools>")
        for line in s[a:z].split("\n"):
            if line.strip():
                f = json.loads(line)
                declared.append((i, f["name"], f.get("description", "")))
        for m in r["messages"]:
            if m["role"] == "assistant":
                for blk in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", m["content"], re.S):
                    try:
                        called.append((i, json.loads(blk)["name"]))
                    except Exception:  # noqa: BLE001
                        called.append((i, None))
    return sha, rows, declared, called


def main():
    sha, rows, declared, called = parse_rows()
    bad_calls = sum(n is None for _, n in called)
    F_R = {norm(n) for _, n, _ in declared} | {norm(n) for _, n in called if n is not None}
    by_norm = {}
    for i, n, d in declared:
        by_norm.setdefault(norm(n), []).append((i, n, d))
    out = {"amendment": "AMENDMENT_V3T_A2.md A2.3", "rows_file": str(ROWS), "rows_sha256": sha, "n_rows": len(rows),
           "n_declared_schemas": len(declared), "n_assistant_tool_calls": len(called), "assistant_tool_calls_unparseable": bad_calls,
           "F_R_size": len(F_R), "token_overlap_rule": "|A&B|/min(|A|,|B|) over lowercase [a-z0-9]+ after removing BFCL note; empty -> 0",
           "sets": {}}
    eval_norms = {}
    for s in ITEMS:
        items = load_items(s)
        eval_norms[s] = {norm(f["name"]) for it in items for f in it["functions"]}
        O_name, O_desc, C, matched, pairs = [], [], [], set(), []
        for it in items:
            hit = [f for f in it["functions"] if norm(f["name"]) in F_R]
            if not hit:
                C.append(it["id"])
                continue
            O_name.append(it["id"])
            desc_hit = False
            for f in hit:
                matched.add(norm(f["name"]))
                for (ri, rn, rd) in by_norm.get(norm(f["name"]), []):
                    ov = overlap(f.get("description", ""), rd)
                    if ov >= 0.5:
                        desc_hit = True
            if desc_hit:
                O_desc.append(it["id"])
        cat = {it["id"]: it["category"] for it in items}
        cnt = lambda ids: {c: sum(cat[i] == c for i in ids) for c in CATS} | {"total": len(ids)}  # noqa: E731
        # matched-name detail: name -> declared-only / call-only provenance and best description overlap
        detail = {}
        for n in sorted(matched):
            efs = {f["name"]: f.get("description", "") for it in items for f in it["functions"] if norm(f["name"]) == n}
            decl = by_norm.get(n, [])
            detail[n] = {"eval_names": sorted(efs), "n_rehearsal_schemas": len(decl),
                         "n_rehearsal_rows_declaring": len({i for i, _, _ in decl}),
                         "in_assistant_calls": any(nm is not None and norm(nm) == n for _, nm in called),
                         "rehearsal_names": sorted({rn for _, rn, _ in decl}),
                         "max_desc_overlap": round(max([overlap(ed, rd) for ed in efs.values() for _, _, rd in decl] or [0.0]), 4)}
        out["sets"][s] = {"n_items": len(items), "O_name": {"counts": cnt(O_name), "ids": O_name},
                          "O_desc": {"counts": cnt(O_desc), "ids": O_desc}, "C": {"counts": cnt(C), "ids": C},
                          "matched_names": detail}
        assert set(O_name) | set(C) == {it["id"] for it in items} and not set(O_name) & set(C) and set(O_desc) <= set(O_name)
    # identical-description cases: rehearsal declared schema whose description equals (raw, or after removing the note) that of a
    # same-norm eval function in either set
    ident = []
    evalf = {s: [(it["id"], f) for it in load_items(s) for f in it["functions"]] for s in ITEMS}
    for i, n, d in declared:
        for s in ITEMS:
            for iid, f in evalf[s]:
                ed = f.get("description", "")
                if norm(f["name"]) == norm(n) and (d == ed or d.replace(NOTE, "").strip() == ed.replace(NOTE, "").strip()):
                    ident.append({"row": i, "rehearsal_name": n, "set": s, "eval_item": iid, "eval_name": f["name"],
                                  "identical_raw": d == ed})
    keyset = {(x["row"], x["rehearsal_name"], x["set"], x["eval_name"]) for x in ident}
    out["identical_description_cases"] = {"n_schema_matches": len({(r, n) for r, n, _, _ in keyset}),
                                          "n_rows": len({r for r, _, _, _ in keyset}), "matches": ident}
    # rebuild lane's counts (A2.1): namespaced declared schemas whose norm equals a main / holdout eval norm
    ns = [(i, n, d) for i, n, d in declared if "." in n and (norm(n) in eval_norms["main"] or norm(n) in eval_norms["holdout"])]
    m_only = sum(norm(n) in eval_norms["main"] and norm(n) not in eval_norms["holdout"] for _, n, _ in ns)
    h_only = sum(norm(n) in eval_norms["holdout"] and norm(n) not in eval_norms["main"] for _, n, _ in ns)
    both = sum(norm(n) in eval_norms["main"] and norm(n) in eval_norms["holdout"] for _, n, _ in ns)
    ev_desc = {}
    for s in ITEMS:
        for _, f in evalf[s]:
            ev_desc.setdefault(norm(f["name"]), []).append(f.get("description", ""))
    half = sum(any(overlap(ed, d) >= 0.5 for ed in ev_desc[norm(n)]) for _, n, d in ns)
    non_ns = [(i, n) for i, n, _ in declared if "." not in n and (norm(n) in eval_norms["main"] or norm(n) in eval_norms["holdout"])]
    out["rebuild_lane_comparison"] = {
        "expected": {"schemas": 119, "rows": 115, "main_only": 58, "holdout_only": 19, "both": 42, "desc_overlap_ge_half": 44,
                     "identical_desc_schemas": 2, "identical_desc_rows": 2},
        "got": {"schemas": len(ns), "rows": len({i for i, _, _ in ns}), "main_only": m_only, "holdout_only": h_only, "both": both,
                "desc_overlap_ge_half": half, "identical_desc_schemas": out["identical_description_cases"]["n_schema_matches"],
                "identical_desc_rows": out["identical_description_cases"]["n_rows"]},
        "non_namespaced_declared_matches": len(non_ns),
        "call_only_names_in_F_R_matching_eval": sorted((({norm(n) for _, n in called if n is not None} - {norm(n) for _, n, _ in declared})
                                                        & (eval_norms["main"] | eval_norms["holdout"])))}
    out["rebuild_lane_comparison"]["match"] = out["rebuild_lane_comparison"]["expected"] == out["rebuild_lane_comparison"]["got"]
    (HERE / "OVERLAP_SETS.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"F_R_size": len(F_R), "calls_unparseable": bad_calls, "rebuild": out["rebuild_lane_comparison"],
                      **{s: {k: out["sets"][s][k]["counts"] for k in ("O_name", "O_desc", "C")} for s in ITEMS}}, indent=1))


if __name__ == "__main__":
    main()
