"""Fit diagnosis, step 5: does a 'compute before verdict' verdict format survive the frozen parser and scorer, and what does it cost in tokens?

For every v2 and kill TRAINING episode: replay the oracle trajectory with its final verdict rewritten as
  {"action": "verdict", "evidence": [...], "note": "<explicit computation>", "verdict": "..."}
(key order changed; the note is an explicit computation built from the stored table and the structured spec), score it with the frozen
family scorer (adapter score_replies) and require strict == 1; count Qwen3 tokens of the old and new verdict targets against the eval's
max_new_tokens = 400 and the row length against 3,072.
Run: ~/agentenv-posttraining-lab/.venv/bin/python -I -B assay_lab/v3/fitdiag/reorder_check.py  -> fitdiag/reorder_check.json"""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3/envs")
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v2/code")
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import kill_adapter as KA  # noqa: E402
import v2_adapter as VA  # noqa: E402
import verify_independent as VI  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

V3 = Path("/workspace/participant/halo-assay-investigator/assay_lab/v3")
TOK = Path("/workspace/participant/halo-assay-investigator/day1_tests/assay_v2/hf/qwen3-8b/tokenizer.json")
assert hashlib.sha256(TOK.read_bytes()).hexdigest().startswith("aeb13307")
tk = Tokenizer.from_file(str(TOK))
STAT = {"mean": statistics.fmean, "median": statistics.median}
LAB = json.load(open(V3 / "fitdiag/labels.json"))["per_episode"]["kill"]
import _common as C  # noqa: E402  (string-level chat.jinja render, checked against HF in train/tokens.py)


def ntok(s):
    return len(tk.encode(s + "<|im_end|>", add_special_tokens=False).ids)


def g(x):
    return f"{x:.4g}"


def rows_dicts(t):
    names = [c["name"] for c in t["schema"]["columns"]]
    return [r if isinstance(r, dict) else dict(zip(names, r)) for r in t["rows"]]


def part_note(schema, rows, s):
    op = s["op"]
    if op in ("AND", "OR"):
        subs = [part_note(schema, rows, p) for p in s["parts"]]
        return "; ".join(f"part {i + 1}: {x}" for i, x in enumerate(subs)) + f"; {op} -> {VI.atom('n', schema, rows, s)}"
    v = VI.atom("n", schema, rows, s)
    if op == "LEVEL":
        x = VI.values(schema, rows, s["cond"], s["measure"])
        return f"{s['stat']} {g(STAT[s['stat']](x))} {s['cmp']} {s['T']}? -> {v}" if x else "no rows -> unresolved"
    if op == "CTRL_RATIO":
        a = VI.values(schema, rows, s["cond"], s["measure"])
        c = s["control"]
        b = VI.values(schema, rows, s["cond"] if c["kind"] == "column" else c["cond"], c["measure"])
        if not a or not b:
            return "no rows -> unresolved"
        ma, mb = STAT[s["stat"]](a), STAT[s["stat"]](b)
        return f"ratio {g(ma)}/{g(mb)} = {g(ma / mb)} {s['cmp']} {s['T']}? -> {v}"
    if op == "REPLICATE":
        x = VI.values(schema, rows, s["cond"], s["measure"])
        if len(x) < s["min_n"]:
            return f"n {len(x)} < {s['min_n']} -> unresolved"
        return f"range {g(max(x))} - {g(min(x))} = {g(max(x) - min(x))} <= {s['delta']}? -> {v}"
    return f"{op} -> {v}"


def kill_note(ep, schema, rows):
    h = ep["hidden"]
    mech = ep["axes"]["mechanic"]
    if mech == "M1":
        P = h["effective_params"]
        thr = {"potent": f"{P['stat']} GR <= {P['T_pot']}", "inactive": f"{P['stat']} GR >= {P['T_inact']}",
               "inhibitory": f"count/ctrl <= {P['P_inhib']}", "cytotoxic": f"count/t0 < {P['c_tox']}",
               "reproducible": f"GR range <= {P['delta']} with n >= {P['min_rep']}"}[h["term"]]
        q = h.get("qc")
        qs = f"QC ctrl/t0 {g(q['q'])} >= {g(q['T'])}? {'pass' if q['pass'] else 'fail'}; " if q else ""
        x = LAB.get(ep["episode_id"], {}).get("x")
        xs = f"value {g(x)}" if x is not None else "no call possible"
        return (f"{'amendment A' + str(h['applied_amendment'] + 1) if h.get('applied_amendment') is not None else 'no amendment'}: "
                f"{qs}rule {thr}; {xs}; claim {'negated' if h['negated'] else 'direct'} -> {h['verdict']}")
    if mech == "M3":
        q = h["qc"]
        if q.get("q") is None:
            return "no rows for the condition -> unresolved"
        return f"QC ctrl/t0 {g(q['q'])} >= {g(q['T'])}? {'pass' if q['q'] >= q['T'] else 'fail'}; " + (
            part_note(schema, rows, h["spec"]) if q["q"] >= q["T"] else "-> unresolved")
    if mech == "M4":
        sv = h.get("stat_value")
        return f"computed statistic {g(sv)} vs {h['spec'].get('T')} -> {h['verdict']}" if sv is not None else f"-> {h['verdict']}"
    return part_note(schema, rows, h["spec"])


out = defaultdict(lambda: {"n": 0, "strict_old": 0, "strict_new": 0, "old_over_400": 0, "new_over_400": 0, "added_tokens": [],
                           "row_over_3072_new": 0})
examples = []
for fam, AD, path in (("v2", VA, V3 / "v2/train.jsonl"), ("kill", KA, V3 / "kill/train.jsonl")):
    for ep in map(json.loads, open(path)):
        st, sc = AD.decision_states(ep)
        old = [s["target"] for s in st]
        fin = json.loads(old[-1])
        t = ep["hidden"]["table"] if fam == "v2" else ep["table"]
        schema, rows = t["schema"], rows_dicts(t)
        note = part_note(schema, rows, ep["hidden"]["spec"]) if fam == "v2" else kill_note(ep, schema, rows)
        new_fin = {"action": "verdict", "evidence": fin.get("evidence", []), "note": note, "verdict": fin["verdict"]}
        new = old[:-1] + [json.dumps(new_fin, ensure_ascii=False)]
        sc_new = AD.score_replies(ep, new)
        k = f"{fam}|{ep['axes'].get('mechanic') or ep['axes']['claim_type']}"
        o = out[k]
        o["n"] += 1
        o["strict_old"] += int(sc["strict"])
        o["strict_new"] += int(sc_new["strict"])
        to, tn = ntok(old[-1]), ntok(new[-1])
        o["old_over_400"] += to > 400
        o["new_over_400"] += tn > 400
        o["added_tokens"].append(tn - to)
        msgs = st[-1]["eval_messages"] + [{"role": "assistant", "content": new[-1]}]
        msgs = [dict(m) for m in msgs]
        k_ = 0
        for m in msgs:   # rebuild the row's assistant turns with the new targets (only the last one changes)
            if m["role"] == "assistant":
                m["content"] = new[k_]
                k_ += 1
        row_tok = len(tk.encode(C.chat_jinja_render(msgs), add_special_tokens=False).ids)
        o["row_over_3072_new"] += row_tok > 3072
        o.setdefault("row_max_new", 0)
        o["row_max_new"] = max(o["row_max_new"], row_tok)
        if len(examples) < 6 and k in ("v2|CTRL_RATIO.vehicle", "v2|OR", "kill|M1", "kill|M3", "kill|M2") and not any(e["type"] == k for e in examples):
            examples.append({"type": k, "episode_id": ep["episode_id"], "new_verdict_target": new[-1][-420:]})
summ = {}
for k, o in sorted(out.items()):
    a = sorted(o.pop("added_tokens"))
    summ[k] = {**o, "added_tokens_mean": round(sum(a) / len(a), 1), "added_tokens_max": a[-1]}
res = {"summary": summ, "examples": examples,
       "note": "row lengths grow by the added verdict tokens only; max kill/v2 row before = 2,988 tokens (TOKENS.json), so rows near 2,950+ "
               "need the per-row check at render time"}
(V3 / "fitdiag/reorder_check.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1)[:5000])
