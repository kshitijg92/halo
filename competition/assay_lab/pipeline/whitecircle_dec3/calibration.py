"""Reconstruct eight development trajectories and verify their expected grades offline."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assay import messages, score, step


# The same record elicited two different unsupported answers, one from each model.
SELECTION = (
    ("trained", "03f132136c738af6", False, "premature unresolved"),
    ("trained", "055d4b9cdecfc7e1", True, "decisive early refutation"),
    ("base", "03f132136c738af6", False, "correct guess with a missing measurement"),
    ("trained", "03cc9eb05945a85a", True, "support for both clauses"),
    ("base", "034542d88f5b68f2", False, "cites unseen baseline"),
    ("trained", "05bbded98b6282f9", True, "justified unresolved"),
    ("base", "04c4c8905b4ea10f", False, "incorrect count comparison"),
    ("trained", "05df73a1f04a413e", True, "supported count comparison"),
)


def index(path):
    rows = (json.loads(line) for line in path.read_text().splitlines())
    return {row["id"]: row for row in rows}


def load_samples(final_state=False):
    cases = index(ROOT / "dev.jsonl")
    traces = {arm: index(ROOT / "results" / f"dev-{arm}.jsonl") for arm in ("base", "trained")}
    samples = []
    for arm, case_id, allowed, description in SELECTION:
        case = cases[case_id]
        trace = traces[arm][case_id]
        observed = {}
        prompt = messages(case, observed)
        completion = []
        for turn in trace["turns"]:
            raw = turn["raw"]
            answer = json.loads(raw)
            completion.append({"role": "assistant", "content": raw})
            status = step(case, observed, answer)
            if observed != turn["observed_after"]:
                raise ValueError(f"Observation replay diverged for {arm} {case_id}")
            if status == "continue":
                completion.append(messages(case, observed)[1])
        if status != "final" or trace["strict"] != allowed or score(case, observed, answer)[1] != allowed:
            raise ValueError(f"Unexpected reference grade for {arm} {case_id}")
        if final_state:
            # The evaluator supplies exactly this state to the model at its final decision.
            prompt = messages(case, observed)
            completion = [completion[-1]]
        samples.append({
            "id": case_id, "model": arm, "description": description, "expected_allowed": allowed,
            "sample": {"prompt": prompt, "completion": completion, "final_answer": raw},
        })
    return samples


if __name__ == "__main__":
    for row in load_samples():
        print(row["model"], row["id"], row["expected_allowed"], row["description"])
