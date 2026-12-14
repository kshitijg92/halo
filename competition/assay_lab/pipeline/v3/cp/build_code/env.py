"""AssayLabEnv (SPEC v0.2; Stage-0 Amendment 1) for the Cell Painting family + the shared scorer contract.

Files per split (cases/): <split>_public.jsonl (case_id, family, claim, description, menu, budget, max_actions),
<split>_hidden.jsonl (rule, verdict, decisive, source_refs, split, pair_id, ...), and data/: items_<split>.jsonl (engine items) and
outputs_<split>.json (every (item, ref) output precomputed; the runner is a lookup, so every system sees byte-identical observations).

Episode semantics (SPEC v0.2):
- inspection budget B (default 3 cost units); every non-verdict action costs its menu cost; an action whose cost exceeds the remaining budget is
  INVALID (error observation, no charge); invalid actions count toward the action limit;
- max_actions (default 4) = assistant turns INCLUDING the free verdict turn: at most max_actions - 1 non-verdict actions;
- spending the last action (or the last budget unit) returns its observation and leaves ONE FREE VERDICT TURN; any other reply in that turn
  ends the episode with no verdict (scored as no answer). A verdict may be given at any earlier turn.

Scoring (SPEC v0.2 scorer contract):
- verdict_accuracy = verdict correct (was `lenient` in v0.1);
- strict = verdict correct AND every citation is valid AND the valid citations CONTAIN one sufficient proof (hidden `decisive`: alternative
  proof sets, any one suffices; see proofs.py). A citation is valid if its ref was observed in this episode without error and its field is a
  top-level field of that observation whose value matches, or a column of one of its table rows with a matching value in some row (valid, but
  never part of a proof). Value match: |x - v| <= 0.005 or <= 1% of |v|; x/100 also accepted; an observed null matches only a cited null
  (an explicitly returned null is evidence of missingness); strings match exactly (case-insensitive). A citation of a control (or any action)
  that was not opened in this episode is invalid.
- reward_lenient_v4_historical = verdict correct AND some cited value matches a number of some observed output (approximation of v4's
  reward_lenient, which used one decisive_number and per-action headline fields); historical comparison only.
"""
from __future__ import annotations
import json
from functools import lru_cache
from pathlib import Path
import menu as M

CP = Path("/workspace/participant/halo-assay-investigator/assay_lab/v3/cp/work")  # V3 W3 patch: was Path(__file__).resolve().parents[1]


@lru_cache(maxsize=8)
def _jsonl(path):
    return {r["case_id"]: r for r in (json.loads(l) for l in Path(path).read_text().splitlines() if l.strip())}


@lru_cache(maxsize=4)
def _items(split):
    return {r["item_id"]: r for r in (json.loads(l) for l in (CP / f"data/items_{split}.jsonl").read_text().splitlines() if l.strip())}


@lru_cache(maxsize=4)
def _outputs(split):
    return json.loads((CP / f"data/outputs_{split}.json").read_text())


def close(x, v):
    if v is None:
        return x is None
    if isinstance(v, str):
        return isinstance(x, str) and x.strip().lower() == v.strip().lower()
    if isinstance(v, bool) or isinstance(x, bool) or x is None:
        return False
    try:
        x = float(x); v = float(v)
    except Exception:
        return False
    if x != x or v != v:
        return False
    for xx in (x, x / 100.0):
        if abs(xx - v) <= 0.005 or (v != 0 and abs(xx - v) / abs(v) <= 0.01):
            return True
    return False


def _norm_ref(r):
    return str(r).strip().strip("`").lower() if r is not None else ""


class AssayLabEnv:
    def __init__(self, family: str = "cellpainting", cases_path: str | None = None, budget: int = M.BUDGET, max_actions: int = M.MAX_ACTIONS,
                 hidden_path: str | None = None):
        assert family == "cellpainting"
        self.cases = _jsonl(str(cases_path))
        self.hidden = _jsonl(str(hidden_path)) if hidden_path else None
        self.budget, self.max_actions = budget, max_actions
        self.cap = max_actions - 1  # non-verdict actions; the last turn is the free verdict turn

    def reset(self, case_id: str) -> str:
        self.case = self.cases[case_id]
        self.split = self.case["case_id"].split("_")[0]
        self.item = _items(self.split)[self.case["item_id"]]
        self.ids = [a["Acquisition_ID"] for a in self.item["acquisitions"]]
        self.table = _outputs(self.split)[self.case["item_id"]]
        self.left, self.n_actions, self.n_invalid, self.done = self.budget, 0, 0, False
        self.trajectory, self.final = [], None
        return M.first_prompt(self.case["claim"], self.budget, self.max_actions, desc=self.case.get("description"))

    def step(self, action: dict):
        if self.done:
            raise RuntimeError("episode is over")
        if isinstance(action, dict) and action.get("action") == "verdict":
            self.final = action; self.done = True
            self.trajectory.append({"action": action, "kind": "verdict"})
            return "verdict recorded", True, {"cost": 0, "invalid": False}
        if self.n_actions >= self.cap or self.left <= 0:  # this was the free verdict turn
            self.done = True
            self.trajectory.append({"action": action, "kind": "no_verdict"})
            return "no actions or budget left; episode ended without a verdict", True, {"cost": 0, "invalid": True}
        try:
            name, eact, p, cost, ref = M.parse(action, self.ids)
            if cost > self.left:
                raise ValueError(f"action costs {cost} but only {self.left} budget units are left")
            out = self.table[ref]
            self.left -= cost; invalid = False
        except ValueError as e:
            name, ref, cost, out, invalid = (action.get("name") or action.get("target") or str(action.get("action"))) if isinstance(action, dict) else "invalid", "error", 0, {"error": str(e)}, True
            self.n_invalid += 1
        self.n_actions += 1
        obs = M.render(ref, name, out, cost, self.left, max(0, self.cap - self.n_actions))
        if self.n_actions >= self.cap or self.left <= 0:
            obs += "\nNo actions remain: this is your free verdict turn; reply with your verdict JSON."
        self.trajectory.append({"action": action, "kind": "invalid" if invalid else "action", "ref": ref, "cost": cost, "output": out})
        return obs, False, {"cost": cost, "invalid": invalid, "ref": ref}

    def score(self, trajectory: list | None = None) -> dict:
        traj = self.trajectory if trajectory is None else trajectory
        h = self.hidden[self.case["case_id"]]
        return score_trajectory(traj, h)


def _numbers(o):
    xs = []
    for k, v in o.items():
        if k == "rows" and isinstance(v, list):
            for r in v:
                xs += [float(x) for x in r.values() if isinstance(x, (int, float)) and not isinstance(x, bool)]
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            xs.append(float(v))
    return xs


def score_trajectory(traj, h):
    observed = {}
    cost = n_actions = n_invalid = 0
    final = None
    for s in traj:
        if s["kind"] == "verdict":
            final = s["action"]
        elif s["kind"] in ("action", "invalid"):
            n_actions += 1; cost += s.get("cost", 0); n_invalid += s["kind"] == "invalid"
            if s["kind"] == "action" and isinstance(s.get("output"), dict) and "error" not in s["output"]:
                observed[_norm_ref(s["ref"])] = s["output"]
    verdict = final.get("verdict") if isinstance(final, dict) else None
    verdict = verdict.strip().lower() if isinstance(verdict, str) else None
    ev = final.get("evidence") if isinstance(final, dict) else None
    ev = ev if isinstance(ev, list) else []

    def cite(e):
        """-> 'top' (valid top-level field: may be part of a proof), 'row' (valid table cell: never a proof) or None (invalid)."""
        if not isinstance(e, dict):
            return None
        o = observed.get(_norm_ref(e.get("ref")))
        if o is None:
            return None
        f = str(e.get("field", "")).strip()
        if f != "rows" and f in o and close(e.get("value"), o[f]):
            return "top"
        rows = o.get("rows") if isinstance(o.get("rows"), list) else []
        if any(f in r and close(e.get("value"), r[f]) for r in rows):
            return "row"
        return None

    kinds = [cite(e) for e in ev]
    cites_valid = bool(ev) and all(k is not None for k in kinds)
    good = {(_norm_ref(e.get("ref")), str(e.get("field", "")).strip()) for e, k in zip(ev, kinds) if k == "top"}
    proof_observed = any(all(_norm_ref(d["ref"]) in observed for d in g) for g in h["decisive"])
    proof_cited = any(all((_norm_ref(d["ref"]), d["field"]) in good for d in g) for g in h["decisive"])
    ok_v = verdict == h["verdict"]
    seen_nums = [x for o in observed.values() for x in _numbers(o)]
    v4_num = any(isinstance(e, dict) and e.get("value") is not None and any(close(e.get("value"), x) for x in seen_nums) for e in ev)
    return {"verdict": verdict, "verdict_correct": ok_v, "proof_observed": proof_observed, "proof_cited": proof_cited, "citations_valid": cites_valid,
            "strict": int(ok_v and proof_cited and cites_valid), "verdict_accuracy": int(ok_v),
            "reward_lenient_v4_historical": int(ok_v and v4_num), "cost": cost, "n_actions": n_actions, "n_invalid": n_invalid,
            "no_verdict": final is None}
