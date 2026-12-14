"""GH-I wording pool: pick 24 sentences per intent from the checked, deduplicated gpt-oss-120b candidates.

Eligible: no surface issue, both blind translations match the intent on the frozen-semantics grid (semantic_pass), and MiniLM
cosine <= 0.95 to every V3 training claim (dedup_pass). Selection is deterministic: round-robin over the 6 style briefs in
sha256 order, skipping a sentence whose word-set Jaccard with an already picked sentence of the same intent is > 0.6
(lexical variety). Output: wording_pool_indep.jsonl (96 rows) + work/wording/pool_report.json.

Lane review veto (removal only, applied before selection): any sentence using "within" for the half comparison is dropped.
"within half of V" / "within the lower half of V" can be read as "within +/-50% of V"; the blind checkers rejected 5 of the 7
"within" candidates and passed 2, so those 2 passes are treated as checker luck. No sentence was added or edited by hand.
"""
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
IN = HERE / "work/wording/deduped.jsonl"
OUT = HERE / "wording_pool_indep.jsonl"
REP = HERE / "work/wording/pool_report.json"
INTENTS = ("loss", "half", "both", "either")
N = 24
JACC = 0.6
VETO = [(re.compile(r"\bwithin\b", re.I), "within_half_ambiguous")]


def words(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def jacc(a, b):
    return len(a & b) / max(1, len(a | b))


def H(*p):
    return int(hashlib.sha256("|".join(("ghi-pool-v1",) + p).encode()).hexdigest(), 16)


def main():
    rows = [json.loads(x) for x in IN.read_text().splitlines() if x.strip()]
    elig0 = [r for r in rows if not r["surface_issues"] and r["semantic_pass"] and r["dedup_pass"]]
    vetoed = [{"cand_id": r["cand_id"], "intent": r["intent"], "why": name, "text": r["text"]}
              for r in elig0 for rx, name in VETO if rx.search(r["text"])]
    vset = {v["cand_id"] for v in vetoed}
    elig = [r for r in elig0 if r["cand_id"] not in vset]
    out, rep = [], {"candidates": len(rows), "eligible_before_veto_by_intent": dict(Counter(r["intent"] for r in elig0)),
                    "review_veto": vetoed, "eligible_by_intent": dict(Counter(r["intent"] for r in elig)),
                    "skipped_lexical": Counter()}
    for intent in INTENTS:
        by_style = defaultdict(list)
        for r in elig:
            if r["intent"] == intent:
                by_style[r["style"]].append(r)
        for st in by_style:
            by_style[st].sort(key=lambda r: H(r["cand_id"]))
        styles = sorted(by_style, key=lambda s: H("style", intent, s))
        picked, ws = [], []
        while len(picked) < N and any(by_style.values()):
            for st in styles:
                if len(picked) >= N:
                    break
                while by_style[st]:
                    r = by_style[st].pop(0)
                    w = words(r["text"])
                    if any(jacc(w, x) > JACC for x in ws):
                        rep["skipped_lexical"][intent] += 1
                        continue
                    picked.append(r)
                    ws.append(w)
                    break
        assert len(picked) == N, (intent, len(picked))
        for r in picked:
            out.append({"string_id": f"ghi:{intent}:{r['cand_id'].split(':')[1]}", "intent": intent, "text": r["text"],
                        "style": r["style"], "generator": "nebius:" + r["generator"], "gen_req_id": r["req_id"],
                        "author": "nebius:" + r["generator"], "pool": "indep",
                        "check_t1_qwen3_30b_expr": r["t1"].get("form"), "check_t2_deepseek_v41flash": r["t2"].get("form"),
                        "semantic_pass": True, "minilm": r["minilm"]})
    out.sort(key=lambda e: e["string_id"])
    OUT.write_text("".join(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n" for e in out))
    rep["skipped_lexical"] = dict(rep["skipped_lexical"])
    rep["picked_by_intent_style"] = {i: dict(Counter(e["style"] for e in out if e["intent"] == i)) for i in INTENTS}
    rep["max_cos_v3_train_picked"] = max(e["minilm"]["max_cos_v3_train"] for e in out)
    rep["max_cos_v3_heldout_growth_wording_picked"] = max(e["minilm"]["max_cos_v3_heldout_growth_wording"] for e in out)
    rep["max_cos_protected_dev_picked"] = max(e["minilm"]["max_cos_protected_dev"] for e in out)
    rep["out_sha256"] = hashlib.sha256(OUT.read_bytes()).hexdigest()
    REP.write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
