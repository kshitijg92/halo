"""Fit diagnosis, step 6: a compute key BEFORE "action" on every turn (non-verdict turns too), so stop/continue and route choices can follow
a written check. Non-verdict turns get {"note": "<check of the last observation / plan>", **action}; the verdict turn gets the
compute-first form of reorder_check.py with the note moved first. Replayed through the frozen scorers on every v2/kill training trajectory.
Run: ~/agentenv-posttraining-lab/.venv/bin/python -I -B assay_lab/v3/fitdiag/note_first_check.py -> fitdiag/note_first_check.json"""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3/fitdiag")
import json
import re
from collections import defaultdict
import reorder_check as RC  # noqa: E402  (reuses its notes, tokenizer and adapters; its module-level run writes reorder_check.json again)

out = defaultdict(lambda: {"n": 0, "strict": 0, "added_tokens_per_episode": [], "max_turn_tokens": 0, "row_over_3072": 0, "row_max": 0})
for fam, AD, path in (("v2", RC.VA, RC.V3 / "v2/train.jsonl"), ("kill", RC.KA, RC.V3 / "kill/train.jsonl")):
    for ep in map(json.loads, open(path)):
        st, sc = AD.decision_states(ep)
        old = [s["target"] for s in st]
        t = ep["hidden"]["table"] if fam == "v2" else ep["table"]
        schema, rows = t["schema"], RC.rows_dicts(t)
        vnote = RC.part_note(schema, rows, ep["hidden"]["spec"]) if fam == "v2" else RC.kill_note(ep, schema, rows)
        new = []
        for k, s in enumerate(st):
            a = json.loads(s["target"])
            if a.get("action") == "verdict":
                new.append(json.dumps({"note": vnote, "action": "verdict", "evidence": a.get("evidence", []), "verdict": a["verdict"]},
                                      ensure_ascii=False))
                continue
            if k == 0:
                note = "plan: " + (a.get("name") or a.get("target")) + " for the part the budget allows"
            else:
                prev = st[k - 1]["observation"]
                m = re.search(r"ratio_mean: ([-0-9.e+]+)", prev)
                q = (ep["hidden"].get("qc") or {}) if fam == "kill" else {}
                if m and q.get("T") is not None and "cell_count__ctrl:vs:" in prev:
                    note = f"QC {m.group(1)} >= {RC.g(q['T'])}? {'pass' if float(m.group(1)) >= q['T'] else 'fail'}; next: measurement"
                else:
                    note = "last observation recorded; next: " + (a.get("name") or a.get("target"))
            new.append(json.dumps({"note": note, **a}, ensure_ascii=False))
        r = AD.score_replies(ep, new)
        key = f"{fam}|{ep['axes'].get('mechanic') or ep['axes']['claim_type']}"
        o = out[key]
        o["n"] += 1
        o["strict"] += int(r["strict"])
        o["added_tokens_per_episode"].append(sum(RC.ntok(x) for x in new) - sum(RC.ntok(x) for x in old))
        o["max_turn_tokens"] = max(o["max_turn_tokens"], max(RC.ntok(x) for x in new))
        msgs = [dict(m) for m in st[-1]["eval_messages"]] + [{"role": "assistant", "content": new[-1]}]
        j = 0
        for m in msgs:
            if m["role"] == "assistant":
                m["content"] = new[j]
                j += 1
        n_row = len(RC.tk.encode(RC.C.chat_jinja_render(msgs), add_special_tokens=False).ids)
        o["row_over_3072"] += n_row > 3072
        o["row_max"] = max(o["row_max"], n_row)
summ = {}
for k, o in sorted(out.items()):
    a = sorted(o.pop("added_tokens_per_episode"))
    summ[k] = {**o, "added_tokens_mean": round(sum(a) / len(a), 1), "added_tokens_max": a[-1]}
(RC.V3 / "fitdiag/note_first_check.json").write_text(json.dumps(summ, indent=1))
for k, v in summ.items():
    print(k, v)
