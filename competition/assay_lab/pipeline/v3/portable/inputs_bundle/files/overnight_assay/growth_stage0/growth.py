"""Growth-family observations and replay under Assay Lab's shared contract."""
import json
from decimal import Decimal
from pathlib import Path


KEYS = {"loss": ("time_zero",), "half": ("vehicle",),
        "both": ("time_zero", "vehicle"), "either": ("time_zero", "vehicle")}
LABELS = ("supported", "refuted", "unresolved")
MENU = {
    "control": {"name": ["time_zero", "vehicle"], "args": {"ref": "row ID"}, "cost": 1},
    "verdict": {"verdict": list(LABELS), "evidence": [{"ref": "row ID", "field": "field name",
                                                       "value": "observed number or null"}], "cost": 0}
}
RULE_TEXT = (
    "Counts are cells, shown to two decimal places or fewer. Compare the named record only. "
    "Absolute loss requires endpoint < time_zero. Half-control requires 2 × endpoint ≤ vehicle. "
    "AND requires both comparisons. Inclusive OR requires at least one. A failed AND clause refutes, "
    "and a passing OR clause supports. A returned null is unavailable. If missing evidence leaves "
    "both truth values possible, the claim is unresolved. Cite the target endpoint and sufficient "
    "opened control values, including any decisive null. Each inspection opens one control on one "
    "row. After two inspections there is one free verdict turn."
)


def decide(intent, endpoint, evidence):
    """An unopened field can never prove missingness."""
    keys = KEYS[intent]
    results = []
    for key in keys:
        value = evidence.get(key)
        if value is not None:
            e, v = Decimal(str(endpoint)), Decimal(str(value))
            results.append(e < v if key == "time_zero" else 2 * e <= v)
    if intent == "either" and any(results):
        return "supported"
    if intent != "either" and False in results:
        return "refuted"
    if any(k not in evidence for k in keys):
        return None
    if len(results) < len(keys):
        return "unresolved"
    return "refuted" if intent == "either" else "supported"


def records(public):
    table = public["description"]["table"]
    return [dict(zip(table[0], values, strict=True)) for values in table[1:]]


class Episode:
    def __init__(self, public, hidden):
        if public["case_id"] != hidden["case_id"]:
            raise ValueError("Mismatched case IDs")
        self.public = public
        self.hidden = hidden
        self.rows = {r["ref"]: r for r in records(public)}
        self.opened = {}
        self.cost = self.invalid = self.actions = 0
        self.done = self.strict = self.correct = False

    def proof_ok(self, citations):
        ref = self.hidden["target"]
        shown = {"endpoint": self.rows[ref]["endpoint"],
                 **{key: val for (row, key), val in self.opened.items() if row == ref}}
        if not isinstance(citations, list):
            return False
        facts = {}
        for c in citations:
            if not isinstance(c, dict) or set(c) != {"ref", "field", "value"} or c["ref"] != ref:
                return False
            key, value = c["field"], c["value"]
            if not isinstance(key, str) or key not in shown or key in facts:
                return False
            if (value is not None and type(value) not in (int, float)) or value != shown[key]:
                return False
            facts[key] = value
        return ("endpoint" in facts and
                decide(self.hidden["rule"], facts["endpoint"], facts) == self.hidden["verdict"])

    def step(self, action):
        if self.done:
            raise ValueError("Episode already ended")
        self.actions += 1
        if isinstance(action, dict) and action.get("action") == "verdict":
            self.done = True
            self.correct = action.get("verdict") == self.hidden["verdict"]
            valid = action.get("verdict") in LABELS and isinstance(action.get("evidence"), list)
            self.invalid += int(not valid)
            self.strict = valid and self.correct and self.proof_ok(action["evidence"])
            return "finished"
        if self.cost == self.public["budget"]:
            self.invalid += 1
            self.done = True
            return "error: expected final verdict"
        self.cost += 1
        if isinstance(action, dict) and action.get("action") == "control":
            key, args = action.get("name"), action.get("args")
            ref = args.get("ref") if isinstance(args, dict) else None
            if (isinstance(ref, str) and ref in self.rows and key in ("time_zero", "vehicle")
                    and (ref, key) not in self.opened):
                value = self.hidden["controls"][ref][key]
                self.opened[ref, key] = value
                return {"ref": ref, "field": key, "value": value}
        self.invalid += 1
        return "error: invalid or repeated inspection"

    def score(self):
        return {"strict": bool(self.strict), "verdict_accuracy": self.correct, "cost": self.cost,
                "actions": self.actions, "invalid_actions": self.invalid}


SYSTEM = ("You are auditing a growth assay. Respond with one JSON action per turn. "
          "Select the named condition and follow the measurement rule. Use these JSON shapes, replacing "
          "the placeholders with the listed names and actual observed values. "
          '{"action":"control","name":"CONTROL","args":{"ref":"ROW"}} or '
          '{"action":"verdict","verdict":"LABEL","evidence":[{"ref":"ROW","field":"FIELD","value":0}]}. '
          "Include one evidence entry per cited value. A missing observation may be cited as null.")


def compact(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def prompt(public, history):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": compact({"case": public, "observations": history,
                                                 "inspections_remaining": max(0, public["budget"] - len(history))})}]


class AssayLabEnv:
    """Case-file adapter used by the shared evaluator. Each new case requires reset."""
    def __init__(self, family, cases_path, budget=2, max_actions=3):
        if family != "growth" or budget != 2 or max_actions < 3:
            raise ValueError("Growth requires two inspections and one verdict turn")
        path = Path(cases_path)
        publics = [json.loads(s) for s in path.read_text().splitlines()]
        keys = [json.loads(s) for s in path.with_name("hidden.jsonl").read_text().splitlines()]
        self.cases = {}
        for p, h in zip(publics, keys, strict=True):
            if p["case_id"] != h["case_id"] or p["case_id"] in self.cases or p["budget"] != budget:
                raise ValueError("Inconsistent case files")
            self.cases[p["case_id"]] = (p, h)
        self.episode = None

    def reset(self, case_id):
        self.episode = Episode(*self.cases[case_id])
        self.history = []
        return prompt(self.episode.public, self.history)[1]["content"]

    def step(self, action):
        if self.episode is None:
            raise RuntimeError("Call reset first")
        obs = self.episode.step(action)
        if not self.episode.done:
            self.history.append({"action": action, "observation": obs})
        info = {"cost": self.episode.cost, "invalid": self.episode.invalid}
        return compact(obs), self.episode.done, info

    def score(self, trajectory):
        if self.episode is None:
            raise RuntimeError("Call reset first")
        replay = Episode(self.episode.public, self.episode.hidden)
        for action in trajectory:
            replay.step(action)
            if replay.done:
                break
        return replay.score()
