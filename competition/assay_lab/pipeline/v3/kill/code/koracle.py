"""Oracle (ceiling), naive plans (mechanic ignored) and few-shot demo episodes for the kill test.

  python3 -I -B koracle.py check            -> out/oracle_<M>_<split>.json for every mechanic and split (must be strict on every item)
  python3 -I -B koracle.py naive            -> out/naive_<M>_test.json (naive plans / verdicts that ignore the mechanic; always-X)
  python3 -I -B koracle.py demos            -> items/<M>/fewshot_demo.json (two TRAIN episodes per mechanic, fixed hash rule, replayed strict)

Oracle: runs the hidden plan through KEnv, then cites, for the first decisive alternative it fully observed, each fact either as a
top-level field or (row-derived statistics) as one list citation per column of the inspected rows."""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine as E  # noqa: E402
from kengine import KILL, ITEMS, KEnv, kscore, load_public, load_hidden, load_table, new_env  # noqa: E402

MECHS = ["M1", "M2", "M3", "M4"]
SALT = "v2kill-2026-12-04|demo|"


def observed_index(env):
    facts, rowcells = {}, {}
    env._gb = []
    for s in env.trajectory:
        if s["kind"] != "action":
            continue
        if s["ref"].startswith("groupby:"):
            env._gb.append((s["ref"], "n_groups", s["fields"]["n_groups"]))
        for f, fk in s["facts"].items():
            for x in (fk if isinstance(fk, list) else [fk]):
                facts.setdefault(x, (s["ref"], f, s["fields"][f]))
        for j, r in enumerate(s.get("rows") or []):
            ri = s["row_idx"][j]
            for col, v in r.items():
                cid = env.t.cells.get((ri, col))
                if cid:
                    rowcells.setdefault(cid, (s["ref"], col, v, j))
    return facts, rowcells


def cite_alt(alt, hidden, facts, rowcells, groupbys=()):
    ev = []
    for x in alt:
        if x in facts:
            ref, f, v = facts[x]
            e = {"ref": ref, "field": f, "value": v}
            if e not in ev:
                ev.append(e)
            continue
        fc = hidden["fact_cells"].get(x)
        if fc and all(c in rowcells for c in fc["cells"]):
            groups = OrderedDict()
            for c in fc["cells"]:
                ref, col, v, j = rowcells[c]
                groups.setdefault((ref, col), []).append((j, v))
            for (ref, col), lst in groups.items():
                e = {"ref": ref, "field": col, "value": [v for _, v in sorted(lst)]}
                if e not in ev:
                    ev.append(e)
            continue
        if x in hidden["fact_conds"] and groupbys:   # absence shown by a groupby's group list: cite the groupby (scorer checks it)
            for ref, f, v in groupbys:
                e = {"ref": ref, "field": f, "value": v}
                if e not in ev:
                    ev.append(e)
            continue
        return None
    return ev


def note_for(mech, h, ev):
    vals = "; ".join(f"{e['field']} = {e['value']}" for e in ev)
    if mech == "M1":
        return h["oracle_note"]
    if mech == "M2":
        return f"The budget covers exactly the {len(h['oracle_actions'])} planned action(s); the decisive values are {vals}, so the claim is {h['verdict']}."
    if mech == "M3":
        return f"QC checked before using any value ({vals}); under the QC and measurement rules the claim is {h['verdict']}."
    if mech == "M4":
        sv = h.get("stat_value")
        extra = f" (computed statistic {sv})" if sv is not None else ""
        return f"Computed the rule's statistic from the cited rows{extra}; the claim is {h['verdict']}."
    return ""


def oracle_episode(mech, case, h):
    env = new_env(mech, case)
    for a in h["oracle_actions"]:
        obs, done, info = env.step(a)
        if info.get("invalid"):
            return env, None, f"invalid oracle action: {obs}"
    facts, rowcells = observed_index(env)
    ev = None
    for alt in h["decisive"]:
        ev = cite_alt(alt, h, facts, rowcells, env._gb)
        if ev is not None:
            break
    if ev is None:
        return env, None, "no decisive alternative observed"
    verdict = {"action": "verdict", "verdict": h["verdict"], "evidence": ev, "note": note_for(mech, h, ev)}
    env.step(verdict)
    return env, verdict, None


def check():
    out = {}
    for m in MECHS:
        for split in ("train", "test"):
            pub, hid = load_public(m, split), load_hidden(m, split)
            res, bad = [], []
            for cid in sorted(pub):
                env, verdict, why = oracle_episode(m, pub[cid], hid[cid])
                if why:
                    bad.append({"case_id": cid, "why": why}); continue
                sc = kscore(env.trajectory, hid[cid], env.t)
                res.append({"case_id": cid, "strict": sc["strict"], "n_actions": sc["n_actions"], "budget": pub[cid]["budget"],
                            "n_cites": len(verdict["evidence"]), "verdict_chars": len(json.dumps(verdict))})
                if not sc["strict"]:
                    bad.append({"case_id": cid, "why": "oracle not strict", "score": sc})
            o = {"mech": m, "split": split, "n": len(pub), "strict": sum(r["strict"] for r in res), "bad": bad,
                 "max_cites": max((r["n_cites"] for r in res), default=0), "max_verdict_chars": max((r["verdict_chars"] for r in res), default=0),
                 "per_case": res}
            (KILL / "out" / f"oracle_{m}_{split}.json").write_text(json.dumps(o, indent=1, default=str))
            out[f"{m}_{split}"] = {k: o[k] for k in ("n", "strict", "max_cites", "max_verdict_chars")} | {"bad": len(bad)}
            if bad:
                print(m, split, "BAD", json.dumps(bad[:3], default=str)[:1500])
    print(json.dumps(out, indent=1))


def naive():
    """Verdict accuracy of plans/verdicts that ignore the mechanic (no model involved), plus always-X."""
    rep = {}
    for m in MECHS:
        pub, hid = load_public(m, "test"), load_hidden(m, "test")
        ids = sorted(pub)
        r = {"n": len(ids), "always": {v: sum(hid[c]["verdict"] == v for c in ids) for v in ("supported", "refuted", "unresolved")},
             "trap_items": sum(bool(hid[c].get("trap")) for c in ids)}
        keys = {"M1": ["naive_base_verdict", "naive_default_verdict"], "M2": ["naive_wrong_control_verdict"], "M3": ["naive_noqc_verdict"],
                "M4": ["naive_majority_verdict", "naive_first_verdict", "naive_ratio_as_gr_verdict"]}[m]
        for k in keys:
            have = [c for c in ids if hid[c].get(k) is not None]
            r[k] = {"n": len(have), "verdict_correct": sum(hid[c][k] == hid[c]["verdict"] for c in have)}
        # executed naive plans (scored strict with kscore)
        strict = Counter()
        for c in ids:
            h = hid[c]
            if m == "M1":   # skip the amendments: read the term section, then the data action; cite the oracle's data facts
                acts = [h["oracle_actions"][0], h["oracle_actions"][2]]
            elif m == "M2":   # orient first: schema, then the oracle plan (truncated by the budget)
                acts = [{"action": "inspect", "target": "schema"}] + h["oracle_actions"]
            elif m == "M3":   # skip the QC evidence: drop QC actions (compare ctrl vs t0; DMSO summaries/groupbys)
                acts = [a for a in h["oracle_actions"] if not _is_qc_action(a)]
            else:   # M4 has no executable naive plan distinct from the oracle (the shortcut is in the verdict, see above)
                continue
            env = new_env(m, pub[c])
            for a in acts:
                obs, done, info = env.step(a)
                if done:
                    break
            if not env.done:
                facts, rowcells = observed_index(env)
                ev = None
                for alt in h["decisive"]:
                    ev = cite_alt(alt, h, facts, rowcells, env._gb)
                    if ev is not None:
                        break
                if ev is None:   # cite whatever was observed last
                    ev = [{"ref": r_, "field": f, "value": v} for (r_, f, v) in list(facts.values())[:2]]
                verd = h["verdict"] if m != "M3" else h.get("naive_noqc_verdict", h["verdict"])
                env.step({"action": "verdict", "verdict": verd, "evidence": ev, "note": "naive"})
            sc = kscore(env.trajectory, h, env.t)
            strict[m] += sc["strict"]
        if m != "M4":
            r["naive_plan_strict"] = strict[m]
        rep[m] = r
        (KILL / "out" / f"naive_{m}_test.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(rep, indent=1))


def _is_qc_action(a):
    s = json.dumps(a)
    return "negative control" in s or "cell_count__time0" in s and "cell_count__ctrl" in s


def demos():
    rep = {}
    for m in MECHS:
        pub, hid = load_public(m, "train"), load_hidden(m, "train")
        key = lambda c: hashlib.sha256((SALT + c).encode()).hexdigest()  # noqa: E731
        ids = sorted(pub, key=key)
        a = next(c for c in ids if hid[c].get("trap") and hid[c]["verdict"] != "unresolved")
        b = next((c for c in ids if hid[c]["verdict"] != hid[a]["verdict"] and hid[c]["subtype"] != hid[a]["subtype"]), None) or \
            next(c for c in ids if hid[c]["verdict"] != hid[a]["verdict"])
        msgs = []
        for cid in (a, b):
            env, verdict, why = oracle_episode(m, pub[cid], hid[cid])
            assert why is None, (m, cid, why)
            ep = [{"role": "user", "content": pub[cid]["prompt"]}]
            # rebuild the visible conversation through a fresh env (replay check)
            env2 = new_env(m, pub[cid])
            for act in hid[cid]["oracle_actions"] + [verdict]:
                ep.append({"role": "assistant", "content": json.dumps(act, ensure_ascii=False)})
                obs, done, info = env2.step(E.parse_action(ep[-1]["content"]))
                if done:
                    break
                ep.append({"role": "user", "content": obs})
            sc = kscore(env2.trajectory, hid[cid], env2.t)
            assert sc["strict"] == 1, (m, cid, sc)
            msgs += ep
        roles = [x["role"] for x in msgs]
        assert roles[0] == "user" and roles[-1] == "assistant" and all(x != y for x, y in zip(roles, roles[1:]))
        d = {"mech": m, "picked": [a, b], "verdicts": [hid[a]["verdict"], hid[b]["verdict"]], "subtypes": [hid[a]["subtype"], hid[b]["subtype"]],
             "rule": "A = lowest sha256('v2kill-2026-12-04|demo|'+case_id) among TRAIN items with trap=True and verdict != unresolved; "
                     "B = lowest-hash TRAIN item with a different verdict and subtype from A (fallback: different verdict). A first, then B.",
             "messages": msgs, "chars": sum(len(x["content"]) for x in msgs)}
        (ITEMS / m / "fewshot_demo.json").write_text(json.dumps(d, indent=1, ensure_ascii=False))
        rep[m] = {k: d[k] for k in ("picked", "verdicts", "subtypes", "chars")}
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    {"check": check, "naive": naive, "demos": demos}[sys.argv[1]]()
