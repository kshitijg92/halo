"""G0 replay adapter, v2 operator family. Steps each trajectory through the frozen v2 engine's Env (assay_lab/v2/code/engine.py,
or W4's copy in v3/v2/code if it exists) and scores with engine.score_trajectory. Second verdict: v2's independent
re-derivation verify_independent.atom (does not import grammar.py or gen.py), imported read-only.

Usage: python3 -I -B gate/replay_v2.py --out gate/work/v2.json FILE=train FILE=ho_open"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

common.setup()
FROZEN = common.LAB / "v2/code"
CODE = FROZEN  # always the frozen engine and verify_independent; W4's copy is only compared byte-for-byte
COPY = common.V3 / "v2/code" if (common.V3 / "v2/code/engine.py").is_file() else None
sys.path.insert(0, str(CODE))
import engine as E  # noqa: E402

try:
    import verify_independent as VI  # noqa: E402
except Exception:  # pragma: no cover
    VI = None

FROZEN_ENV_SHA = common.file_sha(FROZEN / "engine.py")
ENV_SHA = common.file_sha(COPY / "engine.py") if COPY else FROZEN_ENV_SHA
MENU = ["inspect:schema", "inspect:rows", "analysis:summarize", "analysis:groupby", "control:compare", "verdict"]


def make_table(t):
    return common.engine_table(E, t)


def second_check(ep, t):
    hid = ep["hidden"]
    if VI is None or "spec" not in hid:
        return {"available": False, "why": ["no spec / no independent verifier"]}
    try:
        v = VI.atom(ep["public"]["case_id"], t["schema"], t["rows"], hid["spec"])
    except Exception as e:
        return {"available": True, "agree": False, "why": [f"verify_independent raised {type(e).__name__}: {str(e)[:120]}"]}
    why = []
    if v != hid["verdict"]:
        why.append(f"independent verdict {v} != hidden {hid['verdict']}")
    if ep["trajectory"][-1].get("verdict") != hid["verdict"]:
        why.append("trajectory verdict != hidden verdict")
    if ep.get("axes", {}).get("verdict") != hid["verdict"]:
        why.append("axes.verdict != hidden verdict")
    return {"available": True, "agree": not why, "why": why}


def run(ep, env, prompt_text, score_fn):
    pub, hid = ep["public"], ep["hidden"]
    msgs = [{"role": "user", "content": prompt_text}]
    hist, states = [], []
    for a in ep["trajectory"]:
        simple = [{"role": "user", "content": common.compact({"case": common.strip_ids(pub), "history": hist})}]
        st = {"faithful": list(msgs), "simple": simple, "target": a, "valid": True}
        obs, done, info = env.step(a)
        st["valid"] = not info.get("invalid")
        states.append(st)
        if done:
            break
        msgs = msgs + [{"role": "assistant", "content": json.dumps(a, ensure_ascii=False)}, {"role": "user", "content": obs}]
        hist.append({"action": a, "observation": obs})
    sc = score_fn(env.trajectory, hid, env.t)
    return sc, states, env.done


def replay(ep):
    pub, hid = ep["public"], ep["hidden"]
    t = common.find_table(ep, "v2")
    env = E.Env(pub, make_table(t))
    sc, states, done = run(ep, env, pub["prompt"], E.score_trajectory)
    tag = str(ep.get("env", "")).split("@")[-1]
    env_ok = bool(tag) and (ENV_SHA.startswith(tag) or FROZEN_ENV_SHA.startswith(tag))
    rows_txt = "\n".join(" | ".join(E.fmt(r.get(c["name"])) for c in t["schema"]["columns"]) for r in t["rows"][:200])
    return {"strict": bool(sc["strict"]) and done, "verdict_ok": bool(sc["verdict_accuracy"]) and ep["axes"]["verdict"] == hid["verdict"],
            "replay_verdict": sc["verdict"], "score": dict(sc, env_sha_match=env_ok), "second": second_check(ep, t),
            "states": states, "item_extra": rows_txt}


if __name__ == "__main__":
    common.replay_cli("v2", lambda files: (replay, {"env_file": str(CODE / "engine.py"), "env_sha256": FROZEN_ENV_SHA,
                                                     "builder_copy": str(COPY) if COPY else None, "builder_copy_sha256": ENV_SHA,
                                                     "independent_verifier": bool(VI)}),
                      lambda: list(MENU))
