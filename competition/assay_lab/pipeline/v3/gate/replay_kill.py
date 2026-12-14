"""G0 replay adapter, kill family (M1, M2, M4, M3-growth-QC). Steps each trajectory through the frozen kill engine's KEnv
(assay_lab/v2/kill/code/kengine.py, or W5's copy in v3/kill/code if it exists) and scores with kscore (frozen scorer +
M1 rule-observed condition). Second verdict: no independent implementation exists for the kill mechanics; if an
episode's hidden carries a v2-style `spec`, v2's verify_independent.atom re-derives the base claim and its agreement is reported
(base_atom_agree, not gated: the mechanic can change the label on purpose).

Usage: python3 -I -B gate/replay_kill.py --out gate/work/kill.json FILE=train FILE=ho_open"""
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

common.setup()
FROZEN = common.LAB / "v2/kill/code"
CODE = FROZEN  # always the frozen kengine/engine; W5's copy is only compared byte-for-byte
COPY = common.V3 / "kill/code" if (common.V3 / "kill/code/kengine.py").is_file() else None
sys.path.insert(0, str(CODE))
import kengine as K  # noqa: E402

E = K.E
FROZEN_ENV_SHA = common.file_sha(FROZEN / "kengine.py")
ENV_SHA = common.file_sha(COPY / "kengine.py") if COPY else FROZEN_ENV_SHA
MENU = ["inspect:schema", "inspect:rows", "inspect:protocol", "analysis:summarize", "analysis:groupby", "control:compare", "verdict"]
VI = None
_vi = common.LAB / "v2/code/verify_independent.py"
if _vi.is_file():
    spec = importlib.util.spec_from_file_location("v2_verify_independent", _vi)
    VI = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(VI)


def second_check(ep, t):
    hid = ep["hidden"]
    if VI is None or "spec" not in hid:
        return {"available": False, "why": ["kill mechanics have no independent verifier"]}
    # v2's atom re-derives only the BASE operator claim; the kill mechanic (QC, protocol amendment, budget) can change the label
    # on purpose, so this is reported, not gated: available=False keeps it out of G0's agreement test.
    try:
        v = VI.atom(ep["public"]["case_id"], t["schema"], t["rows"], hid["spec"])
    except Exception as e:
        return {"available": False, "why": ["kill mechanics have no independent verifier"], "base_atom": f"raised {type(e).__name__}"}
    return {"available": False, "why": ["kill mechanics have no independent verifier"], "base_atom": v, "base_atom_agree": v == hid["verdict"]}


def replay(ep):
    pub, hid = ep["public"], ep["hidden"]
    t = common.find_table(ep, "kill")
    tab = common.engine_table(E, t)
    t = dict(t, rows=tab.rows)  # rows as dicts for the row text below and the second check
    env = K.KEnv(pub, tab)
    msgs = [{"role": "user", "content": pub["prompt"]}]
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
    sc = K.kscore(env.trajectory, hid, env.t)
    tag = str(ep.get("env", "")).split("@")[-1]
    env_ok = bool(tag) and (ENV_SHA.startswith(tag) or FROZEN_ENV_SHA.startswith(tag))
    rows_txt = "\n".join(" | ".join(E.fmt(r.get(c["name"])) for c in t["schema"]["columns"]) for r in t["rows"][:200])
    return {"strict": bool(sc["strict"]) and env.done, "verdict_ok": bool(sc["verdict_accuracy"]) and ep["axes"]["verdict"] == hid["verdict"],
            "replay_verdict": sc["verdict"], "score": dict(sc, env_sha_match=env_ok, mech=pub.get("mech") or hid.get("mech")),
            "second": second_check(ep, t), "states": states, "item_extra": rows_txt}


if __name__ == "__main__":
    common.replay_cli("kill", lambda files: (replay, {"env_file": str(CODE / "kengine.py"), "env_sha256": FROZEN_ENV_SHA,
                                                       "builder_copy": str(COPY) if COPY else None, "builder_copy_sha256": ENV_SHA}), lambda: list(MENU))
