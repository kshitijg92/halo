"""G0 replay adapter, growth family. Replays each episode's trajectory through the FROZEN growth Episode
(overnight_assay/growth_stage0/growth.py, imported read-only with -B) and checks it with an independent verdict
implementation (verdict3 below: Fraction arithmetic, written for this gate, shares no code with growth.decide).

Usage: python3 -I -B gate/replay_growth.py --out gate/work/growth.json FILE=train FILE=ho_open"""
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

common.setup()
G0DIR = common.ROOT / "overnight_assay/growth_stage0"
sys.path.insert(0, str(G0DIR))
import growth as G  # noqa: E402  (frozen; read-only)

ENV_FILE = G0DIR / "growth.py"
ENV_SHA = common.file_sha(ENV_FILE)
KEYS2 = {"loss": ["time_zero"], "half": ["vehicle"], "both": ["time_zero", "vehicle"], "either": ["time_zero", "vehicle"]}


def _clause(key, e, v):
    e, v = Fraction(str(e)), Fraction(str(v))
    return e < v if key == "time_zero" else 2 * e <= v


def verdict3(intent, endpoint, facts):
    """Independent three-valued verdict. facts: {key: value|None}; a key absent from facts was never opened.
    -> supported | refuted | unresolved | None (the facts do not settle it: an unopened control could still flip it)."""
    vals = {}
    for k in KEYS2[intent]:
        if k not in facts:
            vals[k] = "unopened"
        elif facts[k] is None:
            vals[k] = None
        else:
            vals[k] = _clause(k, endpoint, facts[k])
    vs = list(vals.values())
    if intent == "either":  # inclusive OR
        if any(v is True for v in vs):
            return "supported"
        if all(v is False for v in vs):
            return "refuted"
    else:  # single clause or AND
        if any(v is False for v in vs):
            return "refuted"
        if all(v is True for v in vs):
            return "supported"
    if any(v == "unopened" for v in vs):
        return None
    return "unresolved"


def second_check(ep, opened):
    pub, hid = ep["public"], ep["hidden"]
    rows = {r["ref"]: r for r in G.records(pub)}
    tgt = hid["target"]
    endpoint = rows[tgt]["endpoint"]
    full = verdict3(hid["rule"], endpoint, hid["controls"][tgt])
    final = ep["trajectory"][-1]
    ev = [e for e in final.get("evidence", []) if isinstance(e, dict)]
    cited = {e["field"]: e["value"] for e in ev if e.get("ref") == tgt and e.get("field") != "endpoint"}
    end_cited = [e["value"] for e in ev if e.get("ref") == tgt and e.get("field") == "endpoint"]
    why = []
    if full != hid["verdict"]:
        why.append(f"full-information verdict {full} != hidden {hid['verdict']}")
    if final.get("verdict") != hid["verdict"]:
        why.append("trajectory verdict != hidden verdict")
    if end_cited != [endpoint]:
        why.append("target endpoint not cited exactly once with its table value")
    for k, v in cited.items():
        if (tgt, k) not in opened or opened[(tgt, k)] != v:
            why.append(f"cited {k} not opened with that value")
    if verdict3(hid["rule"], endpoint, cited) != hid["verdict"]:
        why.append("cited facts do not imply the verdict")
    if ep.get("axes", {}).get("verdict") != hid["verdict"]:
        why.append("axes.verdict != hidden verdict")
    return {"available": True, "agree": not why, "why": why[:3]}


def replay(ep):
    pub, hid = ep["public"], ep["hidden"]
    E = G.Episode(pub, hid)
    history, states, opened = [], [], {}
    for a in ep["trajectory"]:
        faithful = G.prompt(pub, history)
        simple = [{"role": "user", "content": common.compact({"case": common.strip_ids(pub), "observations": history})}]
        obs = E.step(a)
        valid = not (isinstance(obs, str) and obs.startswith("error"))
        states.append({"faithful": faithful, "simple": simple, "target": a, "valid": valid})
        if isinstance(obs, dict) and "ref" in obs:
            opened[(obs["ref"], obs["field"])] = obs["value"]
        if E.done:
            break
        history.append({"action": a, "observation": obs})
    sc = E.score()
    env_ok = str(ep.get("env", "")).split("@")[-1] and ENV_SHA.startswith(str(ep.get("env", "")).split("@")[-1])
    return {"strict": sc["strict"] and E.done, "verdict_ok": bool(sc["verdict_accuracy"]) and ep["axes"]["verdict"] == hid["verdict"],
            "replay_verdict": ep["trajectory"][-1].get("verdict"), "score": dict(sc, env_sha_match=bool(env_ok)),
            "second": second_check(ep, opened), "states": states}


def menu():
    return [f"control:{n}" for n in G.MENU["control"]["name"]] + ["verdict"]


if __name__ == "__main__":
    common.replay_cli("growth", lambda files: (replay, {"env_file": str(ENV_FILE), "env_sha256": ENV_SHA}), menu)
