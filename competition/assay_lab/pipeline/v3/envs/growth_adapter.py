"""V3 growth adapter (W8): episode -> eval-rollout chat, SFT rows, and strict scoring, all through the FROZEN growth env.

Frozen code, imported read-only with bytecode off (sha-pinned): overnight_assay/growth_stage0/growth.py (Episode, prompt, compact, SYSTEM)
and model_dev.py (run_batch: the eval rollout loop that run_growth_eval.py / run_growth_base.py drive, and JM-R's G4 parity loop).

Eval chat (model_dev.run_batch): every decision is a FRESH [system=growth.SYSTEM, user=compact({case, observations, inspections_remaining})]
prompt (history inside the user JSON), rendered with overnight_assay/chat.jinja + generation prompt; the reply is parsed with json.loads and
stepped through growth.Episode; a non-final step appends {"action": parsed reply, "observation": obs} to the history.
SFT row (JM's jm_growth.jsonl format and granularity): one row per decision, growth.compact({"messages": prompt(public, history) +
[{"role": "assistant", "content": growth.compact(action)}]}), the action in JM's key order (canon_growth_action).
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C  # noqa: E402  (installs the guard)

C.check_pins("overnight_assay/growth_stage0/growth.py", "overnight_assay/growth_stage0/model_dev.py")
if str(C.G) not in sys.path:
    sys.path.insert(0, str(C.G))
import json  # noqa: E402
import growth  # noqa: E402
import model_dev  # noqa: E402

FAMILY = "growth"
TEMPLATE = "chat.jinja"          # eval render: overnight_assay/chat.jinja, add_generation_prompt=True
ROW_FORMAT = "single_turn_per_decision (JM jm_growth.jsonl)"


def target_text(action: dict) -> str:
    return growth.compact(C.canon_growth_action(action))


def decision_states(ep):
    """Roll the episode's oracle trajectory through growth.Episode exactly as model_dev.run_batch does.
    -> ([{"k", "eval_messages", "target", "observation"}], score)"""
    pub, hid = ep["public"], ep["hidden"]
    e = growth.Episode(pub, hid)
    history, out = [], []
    for k, a in enumerate(ep["trajectory"]):
        msgs = growth.prompt(pub, history)
        t = target_text(a)
        act = json.loads(t)              # = run_batch's parser on the reply
        obs = e.step(act)
        out.append({"k": k, "eval_messages": msgs, "target": t, "observation": obs})
        if not e.done:
            history.append({"action": act, "observation": obs})
        elif k != len(ep["trajectory"]) - 1:
            raise ValueError(f"{ep['episode_id']}: episode ended at decision {k} of {len(ep['trajectory'])}")
    return out, e.score()


def sft_rows(ep):
    """-> [(row_line_text, row_dict, meta)] one per decision; raises unless the replay is strict."""
    st, sc = decision_states(ep)
    if not sc["strict"]:
        raise ValueError(f"{ep['episode_id']}: oracle replay not strict: {sc}")
    rows = []
    for s in st:
        row = {"messages": s["eval_messages"] + [{"role": "assistant", "content": s["target"]}]}
        meta = {"turn": s["k"], "turns_in_row": [s["k"]], "n_decisions": len(st),
                "eval_prompt_sha256": C.text_sha(C.chat_jinja_render(s["eval_messages"], add_generation_prompt=True))}
        rows.append((growth.compact(row), row, meta))
    return rows


def rollout(cases_or_eps, generate):
    """The frozen eval loop: model_dev.run_batch([(public, hidden), ...], generate). generate(list of [system, user] message lists) ->
    list of reply strings. -> run_batch's records (case_id, turns, strict, verdict_accuracy, cost, actions, invalid_actions)."""
    cases = [(e["public"], e["hidden"]) if isinstance(e, dict) and "public" in e else e for e in cases_or_eps]
    return model_dev.run_batch(cases, generate)


def score_replies(ep, replies):
    """Score a model-generated reply sequence strictly through the frozen loop + scorer (model_dev.run_batch with a scripted generator)."""
    it = iter(replies)

    def gen(prompts):
        return [next(it, "") for _ in prompts]
    return rollout([ep], gen)[0]


def scripted_generator(eps, seen=None):
    """A scripted 'model' for run_batch: answers each prompt with the oracle target for that (case, decision). Optionally records prompts."""
    tgt = {}
    for ep in eps:
        st, _ = decision_states(ep)
        for s in st:
            tgt[(ep["public"]["case_id"], s["k"])] = s["target"]

    def gen(prompts):
        outs = []
        for m in prompts:
            u = json.loads(m[1]["content"])
            key = (u["case"]["case_id"], len(u["observations"]))
            if seen is not None:
                seen.setdefault(key[0], []).append(m)
            outs.append(tgt[key])
        return outs
    return gen


def cluster(ep):
    return C.cluster_id(ep)
