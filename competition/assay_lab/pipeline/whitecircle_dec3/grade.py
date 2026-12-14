"""Calibrate Halo's White Circle scorer on saved development rollouts, on Modal CPU."""
import json
import os
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
app = modal.App("assay-whitecircle-calibration")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .pip_install("whitecircle==0.1.0")
    .add_local_file(HERE / "usage.py", "/root/usage.py")
)
secret = modal.Secret.from_name("whitecircle-assay")


@app.function(image=image, secrets=[secret], timeout=240, retries=0)
def configure(sets, previous_policy_id):
    import sys
    sys.path.insert(0, "/workspace")
    from scripts.before_training import create_whitecircle_policies as helper
    from whitecircle import WhiteCircle

    env = os.environ["WHITECIRCLE_ENVIRONMENT_ID"].strip()
    region = os.environ["WHITECIRCLE_REGION"].strip().lower()
    helper.CONDITION_NAME = "assay-investigator-evidence-sufficiency"
    with WhiteCircle(region=region, max_retries=0) as client:
        plans = helper.sync(client, env, sets, dry_run=True)
        if plans.replaced:
            raise ValueError("An existing policy differs from the calibration policy")
        matches = [c for c in client.conditions.list() if c.name == helper.CONDITION_NAME]
        if matches:
            if len(matches) != 1 or set(matches[0].environment_ids) != {env}:
                raise ValueError("The existing assay condition has different bindings")
            attached = set(matches[0].policy_ids)
            if not plans.created and attached == set(plans.reused.values()):
                return plans.reused[sets["evidence_sufficiency"][0]["name"]]
            if not previous_policy_id or attached != {previous_policy_id}:
                raise ValueError("The existing assay condition points at a different policy")
            # The helper creates the revision and switches the existing assay-only condition to it.
            # Different policy names preserve the previous policy and its calibration history.
        outcome = helper.sync(client, env, sets, dry_run=False)
        return outcome["evidence_sufficiency"][0]


@app.function(image=image, secrets=[secret], timeout=180, retries=0, max_containers=1)
async def grade(sample, policy_id, baseline_micros, view):
    import sys
    sys.path.insert(0, "/workspace")
    from halo.rewards.samples import ScoringSample
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer
    from halo.rewards.terms import WhiteCircleTerm
    from usage import get_usage

    before = get_usage()
    price = before["categories"]["message"]
    if price["count"] < 1:
        raise ValueError("The meter has no message rate for the first estimate")
    event_count = len(sample["prompt"]) + len(sample["completion"])
    # These replays contain message events only. Round the observed unit rate upward.
    unit_micros = (price["cost_micros"] + price["count"] - 1) // price["count"]
    spent = before["total_micros"] - baseline_micros
    if spent < 0 or spent + event_count * unit_micros >= 5_000_000:
        raise ValueError("Workspace meter exceeds the calibration budget or its window changed")
    term = WhiteCircleTerm(
        name="evidence_sufficiency", environment_id=os.environ["WHITECIRCLE_ENVIRONMENT_ID"].strip(),
        region=os.environ["WHITECIRCLE_REGION"].strip().lower(), policies=(policy_id,),
        view=view, max_retries=0, request_timeout=60,
    )
    scorer = WhiteCircleScorer(term)
    try:
        result = await scorer.score_one(ScoringSample(**sample))
    finally:
        await scorer.aclose()
    return {"score": result.score, "error": result.error, "metrics": result.metrics,
            "events_sent": event_count, "before": before, "after": get_usage()}


@app.local_entrypoint()
def main(limit: int = 1, view: str = "final", revised: bool = False):
    from calibration import load_samples

    if view not in {"full", "final"}:
        raise ValueError("Choose a full trajectory or its final observed state")
    rows = load_samples(final_state=view == "final")
    if not 1 <= limit <= len(rows):
        raise ValueError("Choose between one and eight development traces")
    destination = HERE / ("calibration-results.json" if view == "full" else "calibration-final-results.json")
    filename = "assay-policies.json"
    previous = None
    if revised:
        if view != "final":
            raise ValueError("The revised policy calibration uses the final visible state")
        previous = json.loads((HERE / "calibration-results.json").read_text())["policy_id"]
        filename = "unsupported-verdict.json"
        destination = HERE / "calibration-revised-results.json"
    state = json.loads(destination.read_text()) if destination.exists() else {
        "initial_workspace_micros": 0, "results": [],
    }
    def save():
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(destination)

    if state.get("pending"):
        raise ValueError("Reconcile the previous grading attempt before sending another")
    # Keep failed attempts for cost reconciliation. Resume with the first ungraded case.
    while state["results"] and state["results"][-1]["score"] is None:
        state.setdefault("failed_attempts", []).append(state["results"].pop())
        save()
    if len(state["results"]) >= limit:
        print("Already graded", limit, "requested traces")
        return
    policy_id = configure.remote(json.loads((HERE / filename).read_text()), previous)
    if state.get("policy_id", policy_id) != policy_id:
        raise ValueError("The policy changed during calibration")
    state["policy_id"] = policy_id
    while len(state["results"]) < limit:
        row = rows[len(state["results"])]
        info = {key: value for key, value in row.items() if key != "sample"}
        time.sleep(max(0.0, state.get("next_request_at", 0.0) - time.time()))
        state["pending"] = info
        save()
        result = grade.remote(row["sample"], policy_id, state["initial_workspace_micros"], view)
        state["pending"] = None
        record = {**info, **result}
        state["next_request_at"] = time.time() + 15
        print(row["description"], "expected", int(row["expected_allowed"]), "score", result["score"],
              "workspace micros", result["after"].get("total_micros"), flush=True)
        if result["error"] or result["score"] is None:
            failures = state.setdefault("failed_attempts", [])
            failures.append(record)
            attempts = sum(item["model"] == row["model"] and item["id"] == row["id"] for item in failures)
            state["next_request_at"] = time.time() + 60
            save()
            if "rate limit" in (result["error"] or "").lower() and attempts < 3:
                print("Rate limited. Retrying this trace in 60 seconds.", flush=True)
                continue
            raise RuntimeError(result["error"] or "No policy grade returned")
        state["results"].append(record)
        save()
