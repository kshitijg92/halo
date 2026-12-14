"""Cell Painting family under budget A: the frozen environment and strict scorer (envs/cellpainting/env.py) driven by the
episode loop of the frozen base runner: Qwen3's own template with enable_thinking=False, greedy, 400 new tokens per turn,
the first JSON object with an "action" key as the action. A unit (a matched x/y pair, or pair x paraphrase style) is
strict only when both of its members are.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

from .paths import check_envs

check_envs()
import env as cp_env  # noqa: E402  (frozen; envs/cellpainting)
import menu  # noqa: E402  (frozen; envs/cellpainting)

MAX_NEW = 400
_DECODER = json.JSONDecoder()


def parse_action(text: str):
    """The first JSON object with an "action" key; an object with only "verdict" reads as a verdict; else None."""
    s = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    i = s.find("{")
    while i != -1:
        try:
            o, end = _DECODER.raw_decode(s, i)
        except ValueError:
            i = s.find("{", i + 1)
            continue
        if isinstance(o, dict):
            if "action" in o:
                return o
            if "verdict" in o:
                return dict(o, action="verdict")
        i = s.find("{", end)
    return None


def unit_cases(hidden: Path, split: str, limit: int | None = None) -> tuple:
    """Cases in unit order (sorted units, members sorted), and case -> unit. Refuses a case of another split."""
    units = defaultdict(list)
    for line in hidden.read_text().splitlines():
        if line.strip():
            h = json.loads(line)
            units[(h["pair_id"], h.get("paraphrase_style") or "")].append(h["case_id"])
    order = sorted(units)[:limit] if limit else sorted(units)
    cases = [c for u in order for c in sorted(units[u])]
    foreign = [c for c in cases if not c.startswith(split + "_")]
    if foreign:
        raise SystemExit(f"{hidden.name} holds cases of another split than {split!r}: {foreign[:3]}")
    return cases, {c: u for u in order for c in units[u]}


class Episode:
    def __init__(self, public: Path, hidden: Path, cid: str):
        self.cid = cid
        self.env = cp_env.AssayLabEnv(cases_path=str(public), hidden_path=str(hidden))
        self.msgs = [{"role": "user", "content": self.env.reset(cid)}]
        self.turns, self.done, self.score = [], False, None


def run_set(engine, tok, data_root: Path, public: Path, hidden: Path, split: str, limit: int | None = None) -> tuple:
    """-> (one record per case, batching state). Items and precomputed outputs are read from data_root/cellpainting/data."""
    cp_env.CP = data_root / "cellpainting"
    cases, unit_of = unit_cases(hidden, split, limit)
    eps = [Episode(public, hidden, c) for c in cases]
    state = engine.new_state()
    turn = 0
    while live := [e for e in eps if not e.done]:
        turn += 1
        texts = [tok.apply_chat_template(e.msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False) for e in live]
        out = engine.generate(texts, MAX_NEW, state, keys=[(e.cid, turn) for e in live])
        for e, g in zip(live, out, strict=True):
            visible = g["raw"].strip()
            act = parse_action(visible)
            rec = dict(g, visible=visible, action=act, parse_reply_agrees=menu.parse_reply(visible) == act, parsed=act is not None, turn=turn)
            obs, done, info = e.env.step(act)
            rec.update(observation=obs, invalid=bool(info.get("invalid")) if isinstance(info, dict) else None)
            e.turns.append(rec)
            if done:
                e.done, e.score = True, e.env.score()
            else:
                e.msgs += [{"role": "assistant", "content": visible}, {"role": "user", "content": obs}]
    records = [{"case_id": e.cid, "unit": list(unit_of[e.cid]), "turns": e.turns, "trajectory": e.env.trajectory, "score": e.score,
                "new_tokens": sum(t["new_tokens"] for t in e.turns)} for e in eps]
    return records, state


def score_set(records: list) -> dict:
    units = defaultdict(list)
    for r in records:
        units[tuple(r["unit"])].append(r["score"]["strict"])
    odd = [u for u, v in units.items() if len(v) != 2]
    if odd:
        raise SystemExit(f"units without exactly two members: {odd[:3]}")
    strict = sum(int(all(v)) for v in units.values())
    return {"strict": strict, "n": len(units), "rate": round(strict / len(units), 4),
            "member_strict": sum(int(r["score"]["strict"]) for r in records), "members": len(records),
            "member_verdict_accuracy": sum(int(r["score"]["verdict_accuracy"]) for r in records)}
