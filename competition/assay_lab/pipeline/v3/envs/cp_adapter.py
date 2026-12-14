"""V3 Cell Painting adapter (W8): episode -> eval-rollout chat, SFT rows, strict scoring, through the FROZEN CP env.

Reuses W3's cp/sft_render.py (imported read-only, not re-implemented): frozen_env (the sha-pinned env.py/menu.py, data root
assay_lab/v3/cp/work, where W3's items_v3tr / outputs_v3tr live), states (cp_runner / run_base message logic), row_of (single-turn row whose
chat.jinja render == the Qwen3 eval prompt + target + <|im_end|>\\n, asserted per row), target_text (reply-format compact JSON).

Eval chat (run_base.run, driven by run_cp_eval.py / cp_runner.py): msgs = [user: env.reset(case_id)] (no system message); each turn the
Qwen3-8B HF template (enable_thinking=False) renders msgs + generation prompt; reply visible text = decoded new tokens stripped; action =
run_base.parse_action(visible); env.step(action); a non-final turn appends [assistant: visible, user: observation].
SFT row (cellpainting/sft/executor_variant/sft_singleturn.jsonl format and granularity): one row per decision, [user: U, assistant: target],
U = the eval prompt between '<|im_start|>user\\n' and '<|im_end|>\\n<|im_start|>assistant\\n<think>...' with earlier turns embedded as
literal role markers (they carry no think block, so Halo's loss marker matches only the target turn).
run_base.parse_action is loaded from the sha-pinned run_base.py source (ast) so this module stays torch-free.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C  # noqa: E402

C.check_pins("assay_lab/cellpainting/code/env.py", "assay_lab/cellpainting/code/menu.py", "assay_lab/cellpainting/code/run_base.py")
import ast  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402

FAMILY = "cp"
TEMPLATE = "qwen3"               # eval render: Qwen3-8B HF template, enable_thinking=False
ROW_FORMAT = "single_turn_per_decision (CP executor_variant sft_singleturn.jsonl; history embedded with literal role markers)"
W3 = C.w3_render()
_FE = {}


def frozen_env(data_root=None):
    root = Path(data_root) if data_root else C.CP_WORK
    if str(root) not in _FE:
        _FE[str(root)] = W3.frozen_env(root)
    return _FE[str(root)]


def _parse_action():
    """run_base.parse_action (and its module-level _DEC), compiled from the pinned run_base.py source; run_base itself imports torch."""
    src = (C.CP_CODE / "run_base.py").read_text()
    tree = ast.parse(src)
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name == "parse_action")
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "_DEC" for t in n.targets))]
    assert len(keep) == 2, "run_base.parse_action/_DEC not found"
    ns = {"re": re, "json": json}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(C.CP_CODE / "run_base.py"), "exec"), ns)
    return ns["parse_action"]


parse_action = _parse_action()


def target_text(action: dict) -> str:
    return W3.target_text(action)


def new_env(ep, data_root=None):
    """A frozen AssayLabEnv holding only this episode's public and hidden records (W3's _env_for), data from data_root (default cp/work)."""
    return W3._env_for(frozen_env(data_root), ep["public"], ep["hidden"])


def decision_states(ep, data_root=None):
    """-> ([{"k", "eval_messages", "target", "observation"}], score). eval_messages = run_base's msgs before decision k."""
    targets = [target_text(a) for a in ep["trajectory"]]
    st, sc = W3.states(frozen_env(data_root), ep["public"], ep["hidden"], targets)
    out = []
    for k, (msgs, t) in enumerate(st):
        out.append({"k": k, "eval_messages": msgs, "target": t, "observation": None})
    if len(out) != len(targets):
        raise ValueError(f"{ep['episode_id']}: episode ended at decision {len(out) - 1} of {len(targets)}")
    return out, sc


def sft_rows(ep, data_root=None):
    st, sc = decision_states(ep, data_root)
    if sc["strict"] != 1:
        raise ValueError(f"{ep['episode_id']}: oracle replay not strict: {sc}")
    rows = []
    for s in st:
        single, eprompt, _full = W3.row_of(s["eval_messages"], s["target"])
        row = {"messages": single}
        meta = {"turn": s["k"], "turns_in_row": [s["k"]], "n_decisions": len(st), "eval_prompt_sha256": C.text_sha(eprompt)}
        rows.append((json.dumps(row, ensure_ascii=False), row, meta))
    return rows


def rollout(eps, generate, data_root=None):
    """Torch-free mirror of run_base.run's per-episode logic (used for score_replies and CPU checks; the GPU runner drives run_base.run
    itself). generate(list of message lists) -> list of visible replies (already stripped)."""
    live = []
    for ep in eps:
        env = new_env(ep, data_root)
        live.append({"ep": ep, "env": env, "msgs": [{"role": "user", "content": env.reset(ep["public"]["case_id"])}], "turns": [],
                     "done": False})
    while any(not s["done"] for s in live):
        cur = [s for s in live if not s["done"]]
        outs = generate([s["msgs"] for s in cur])
        for s, vis in zip(cur, outs, strict=True):
            vis = (vis or "").strip()
            act = parse_action(vis)
            obs, done, info = s["env"].step(act)
            s["turns"].append({"visible": vis, "action": act, "observation": obs, "invalid": bool(info.get("invalid"))})
            if done:
                s["done"] = True
            else:
                s["msgs"] += [{"role": "assistant", "content": vis}, {"role": "user", "content": obs}]
    return [{"case_id": s["ep"]["public"]["case_id"], "turns": s["turns"], "score": s["env"].score()} for s in live]


def score_replies(ep, replies, data_root=None):
    it = iter(replies)
    return rollout([ep], lambda ps: [next(it, "") for _ in ps], data_root)[0]["score"]


def cluster(ep):
    return C.cluster_id(ep)
