"""Growth family under budget A: the frozen episode loop (envs/growth/model_dev.run_batch, strict json.loads parser) and
scorer (envs/growth/growth.py), rendered with envs/growth/chat.jinja (empty think block), greedy, 128 new tokens per turn.
Each case allows two control inspections and one free verdict turn; strict = right verdict proven by cited observations.
"""
from __future__ import annotations

import json
from pathlib import Path

from .paths import GROWTH_DIR, check_envs

check_envs()
import model_dev  # noqa: E402  (frozen; envs/growth)
from growth import AssayLabEnv  # noqa: E402  (frozen; envs/growth)

MAX_NEW = 128


def run_layout(engine, tok, path: Path, limit: int | None = None) -> tuple:
    """-> (per-case rows as model_dev.run_batch returns them, per-generation log, batching state)."""
    env = AssayLabEnv("growth", path)
    cases = list(env.cases.values())[:limit] if limit else list(env.cases.values())
    template = (GROWTH_DIR / "chat.jinja").read_text()
    state = engine.new_state()
    gens = []

    def generate(batch):
        users = [json.loads(m[1]["content"]) for m in batch]
        texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, chat_template=template) for m in batch]
        out = engine.generate(texts, MAX_NEW, state, keys=[(u["case"]["case_id"], len(u["observations"])) for u in users])
        for u, g in zip(users, out, strict=True):
            gens.append({"case_id": u["case"]["case_id"], "n_observations": len(u["observations"]), **g})
        return [g["raw"] for g in out]

    rows = model_dev.run_batch(cases, generate)
    return rows, gens, state


def score_layout(rows: list) -> dict:
    n = len(rows)
    strict = sum(int(r["strict"]) for r in rows)
    actions = sum(r["actions"] for r in rows)
    return {"strict": strict, "n": n, "rate": round(strict / n, 4), "verdict_accuracy": sum(int(r["verdict_accuracy"]) for r in rows),
            "invalid_action_rate": round(sum(r["invalid_actions"] for r in rows) / max(1, actions), 4)}
