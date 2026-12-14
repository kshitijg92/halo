"""Headroom kill test: extensions of the frozen v2 pilot engine (engine.py here is a byte-identical copy of v2/code/engine.py).

Nothing in engine.py is edited. This module adds, per case (from the public item):
  budget / max_actions   per-item inspection budget and action cap (the pilot used 4 / 5 for every item);
  mode "raw"             (M4) the runner has no analysis or control actions: only inspect schema and inspect rows;
  rows_shown             rows shown by inspect rows (pilot 12; M4 30);
  protocol               (M1) a protocol document read section by section with
                         {"action": "inspect", "target": "protocol", "args": {"section": "3"}} (cost 1).
Scoring (kscore) = the frozen engine.score_trajectory plus, for M1 only, the rule-observed condition: every governing protocol section
listed in the hidden item must have been read in the episode (otherwise the proof counts as unobserved). Citations of protocol sections
are accepted as valid and ignored for proof (so quoting the protocol is never a citation error).
One derived statistic is added to engine.DERIVABLE in this process only: "gr_mean" (M4: mean over replicate rows of the GR value computed
from the row's cell_count, cell_count__ctrl and cell_count__time0)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import engine as E

E.DERIVABLE = set(E.DERIVABLE) | {"gr_mean"}

KILL = Path(__file__).resolve().parents[1]
ITEMS = KILL / "items"


def sec_id(x):
    s = str(x if x is not None else "").strip().lower()
    for p in ("section", "sec", "§", "s"):
        if s.startswith(p):
            s = s[len(p):].strip()
    s = s.rstrip(".").strip()
    return s


class KEnv(E.Env):
    def __init__(self, case, table, protocol=None):
        super().__init__(case, table)
        self.left = int(case["budget"])
        self.cap = int(case["max_actions"]) - 1
        self.mode = case.get("mode")
        self.rows_shown = int(case.get("rows_shown", E.ROWS_SHOWN))
        self.protocol = protocol if protocol is not None else case.get("protocol")

    def run(self, a):
        if isinstance(a, dict) and a.get("action") == "inspect" and a.get("target") == "protocol":
            if not self.protocol:
                raise ValueError("this case has no protocol document")
            args = a.get("args") or {}
            if not isinstance(args, dict):
                raise ValueError("args must be an object")
            sid = sec_id(args.get("section"))
            secs = {s["id"]: s for s in self.protocol["sections"]}
            if sid not in secs:
                raise ValueError(f"unknown protocol section {args.get('section')!r}; sections: {', '.join(secs)}")
            s = secs[sid]
            return f"protocol:{sid}", "protocol", {"section": sid, "title": s["title"], "text": s["text"]}, {"text": f"protocol|{sid}"}, None
        if self.mode == "raw" and isinstance(a, dict) and a.get("action") in ("analysis", "control"):
            raise ValueError("this runner has no analysis or control actions; valid actions: inspect schema, inspect rows, verdict")
        if isinstance(a, dict) and a.get("action") == "inspect" and a.get("target") == "rows":
            args = a.get("args") or {}
            if not isinstance(args, dict):
                raise ValueError("args must be an object")
            t = self.t
            idx, canon = t.where(args.get("where"))
            f = {"n_matching_rows": len(idx)}
            facts = {}
            if not idx:
                facts["n_matching_rows"] = E.cond_key(canon)
            elif t.schema.get("layout", "long") == "long":
                ks = []
                for c in t.schema["columns"]:
                    if c["kind"] == "measure":
                        _, cells, nnull = t.measure_cells(idx, [c])
                        if cells and not nnull:
                            ks.append(E.cell_key("n", cells))
                facts["n_matching_rows"] = ks
            self._row_idx = idx[:self.rows_shown]
            return f"rows:{E.wref(args.get('where'))}", "rows", f, facts, [t.rows[i] for i in idx[:self.rows_shown]]
        return super().run(a)

    def step(self, action):
        """engine.Env.step with the per-case row count in the rendered header (otherwise identical)."""
        if self.done:
            raise RuntimeError("episode is over")
        if isinstance(action, dict) and action.get("action") == "verdict":
            self.final = action; self.done = True
            self.trajectory.append({"action": action, "kind": "verdict"})
            return "verdict recorded", True, {"cost": 0, "invalid": False}
        if self.n_actions >= self.cap or self.left <= 0:
            self.done = True
            self.trajectory.append({"action": action, "kind": "no_verdict"})
            return "no actions or budget left; episode ended without a verdict", True, {"cost": 0, "invalid": True}
        self._row_idx = None
        try:
            ref, name, fields, facts, rows = self.run(action)
            cost = 1
            self.left -= cost; invalid = False
        except (ValueError, TypeError, KeyError) as e:
            ref, name, fields, facts, rows, cost, invalid = "error", str((action or {}).get("name") or (action or {}).get("target") or (action or {}).get("action")) if isinstance(action, dict) else "invalid", {"error": str(e)}, {}, None, 0, True
            self.n_invalid += 1
        self.n_actions += 1
        obs = krender(ref, name, fields, rows, cost, self.left, max(0, self.cap - self.n_actions), self.rows_shown)
        if self.n_actions >= self.cap or self.left <= 0:
            obs += "\nNo actions remain: this is your free verdict turn; reply with your verdict JSON."
        self.trajectory.append({"action": action, "kind": "invalid" if invalid else "action", "ref": ref, "fields": fields, "facts": facts,
                                "rows": rows, "row_idx": self._row_idx if not invalid else None, "cost": cost})
        return obs, False, {"cost": cost, "invalid": invalid, "ref": ref}


def krender(ref, name, fields, rows, cost, left, actions_left, rows_shown):
    lines = [f"ref: {ref}", f"action: {name} (cost {cost}); budget left: {left}; actions left: {actions_left}"]
    if "error" in fields:
        lines.append(f"error: {fields['error']}")
        return "\n".join(lines)
    for k, v in fields.items():
        lines.append(f"{k}: {E.fmt(v)}")
    if rows is not None and rows:
        cols = list(rows[0])
        lines.append(f"table (first {min(len(rows), rows_shown)} matching rows):")
        lines.append(" | ".join(cols))
        for r in rows:
            lines.append(" | ".join(E.fmt(r.get(c)) for c in cols))
    return "\n".join(lines)


def kscore(traj, hidden, table):
    """Frozen scorer + M1 rule-observed condition; protocol citations are valid and ignored for proof."""
    prot_refs = {E.norm_ref(s["ref"]) for s in traj if s["kind"] == "action" and str(s.get("ref", "")).startswith("protocol:")}
    t2 = copy.deepcopy(traj)
    n_prot_cites = 0
    for s in t2:
        if s["kind"] == "verdict" and isinstance(s["action"], dict) and isinstance(s["action"].get("evidence"), list):
            keep = []
            for e in s["action"]["evidence"]:
                if isinstance(e, dict) and E.norm_ref(e.get("ref")) in prot_refs:
                    n_prot_cites += 1
                    continue
                keep.append(e)
            s["action"]["evidence"] = keep
    sc = E.score_trajectory(t2, hidden, table)
    gov = hidden.get("governing_sections") or []
    read = {r.split(":", 1)[1] for r in prot_refs}
    sc["rule_observed"] = all(g in read for g in gov)
    sc["protocol_sections_read"] = sorted(read)
    sc["protocol_citations"] = n_prot_cites
    if gov and not sc["rule_observed"]:
        sc["proof_observed"] = False
        sc["proof_cited"] = False
        sc["strict"] = 0
    return sc


# ---------------------------------------------------------------- item loading and the shared episode loop
def load_public(mech, split):
    assert "final" not in split
    return {json.loads(l)["case_id"]: json.loads(l) for l in open(ITEMS / mech / f"{split}_public.jsonl")}


def load_hidden(mech, split):
    return {json.loads(l)["case_id"]: json.loads(l) for l in open(ITEMS / mech / f"{split}_hidden.jsonl")}


def load_table(mech, case_id):
    t = json.loads((ITEMS / mech / "tables" / f"{case_id}.json").read_text())
    cells = {(i, c): v for i, c, v in t["cells"]}
    return E.Table(t["schema"], t["rows"], cells)


def new_env(mech, case):
    return KEnv(case, load_table(mech, case["case_id"]))


def run_episode(mech, case, gen, hidden=None):
    """gen(messages, turn_index) -> reply text or {"text": ..., meta}. Same loop as v2/code/cases.py with KEnv and kscore."""
    env = new_env(mech, case)
    msgs = [{"role": "user", "content": case["prompt"]}]
    turns = []
    while True:
        out = gen(msgs, len(turns))
        raw = out if isinstance(out, str) else out["text"]
        meta = {} if isinstance(out, str) else {k: v for k, v in out.items() if k != "text"}
        visible = (raw or "").strip()
        act = E.parse_action(visible)
        obs, done, info = env.step(act)
        turns.append({"visible": visible, "action": act, "observation": obs, "invalid": bool(info.get("invalid")), **meta})
        if done:
            break
        msgs += [{"role": "assistant", "content": visible}, {"role": "user", "content": obs}]
    rec = {"case_id": case["case_id"], "mech": mech, "turns": turns,
           "trajectory": [{k: v for k, v in s.items() if k != "rows"} for s in env.trajectory]}
    if hidden is not None:
        rec["score"] = kscore(env.trajectory, hidden, env.t)
    return rec
