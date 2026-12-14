"""[V3 W4 copy of assay_lab/v2/code/cases.py, patched: cases come from V3 episode files (one JSON episode per line) and the table from
hidden["table"]; the episode loop (run_episode) is unchanged.]
Load cases and build environments; one episode loop shared by every system."""
from __future__ import annotations

import json
from pathlib import Path

from engine import Env, Table, parse_action, score_trajectory

V2 = Path(__file__).resolve().parents[1]


def load_episodes(path):
    assert "sealed" not in str(path) and "final" not in Path(path).name
    return [json.loads(l) for l in open(path)]


def load_split(path):
    return {e["public"]["case_id"]: e["public"] for e in load_episodes(path)}


def load_hidden(path):
    return {e["public"]["case_id"]: e["hidden"] for e in load_episodes(path)}


def table_of(hidden):
    t = hidden["table"]
    return Table(t["schema"], t["rows"], {(i, c): v for i, c, v in t["cells"]})


def new_env(case, hidden):
    return Env(case, table_of(hidden))


def run_episode(case, gen, hidden):
    """gen(messages, turn_index) -> visible reply text. Returns a record with turns, trajectory and score."""
    env = new_env(case, hidden)
    msgs = [{"role": "user", "content": case["prompt"]}]
    turns = []
    while True:
        out = gen(msgs, len(turns))
        raw = out if isinstance(out, str) else out["text"]
        meta = {} if isinstance(out, str) else {k: v for k, v in out.items() if k != "text"}
        visible = (raw or "").strip()
        act = parse_action(visible)
        obs, done, info = env.step(act)
        turns.append({"visible": visible, "action": act, "observation": obs, "invalid": bool(info.get("invalid")), **meta})
        if done:
            break
        msgs += [{"role": "assistant", "content": visible}, {"role": "user", "content": obs}]
    rec = {"case_id": case["case_id"], "turns": turns,
           "trajectory": [{k: v for k, v in s.items() if k != "rows"} for s in env.trajectory]}
    rec["score"] = score_trajectory(env.trajectory, hidden, env.t)
    return rec
