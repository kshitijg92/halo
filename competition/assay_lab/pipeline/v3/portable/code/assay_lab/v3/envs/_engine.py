"""Shared adapter logic for the two v2-engine families (W8): v2 (assay_lab/v2/code/engine.py: Env, parse_action, score_trajectory) and
kill (assay_lab/v2/kill/code/kengine.py: KEnv, kscore; it imports the same engine.py). Both imported read-only, sha-pinned.

Eval chat = the loop of assay_lab/modal/eval_v2sft.py run_split (the V2-SFT evaluation runner; the V3 runner calls run_split itself):
  msgs = [user: public.prompt]; each turn chat.jinja renders msgs + generation prompt (tok.apply_chat_template(msgs, chat_template=chat.jinja,
  add_generation_prompt=True)); visible = decoded new tokens (skip_special_tokens) stripped; action = engine.parse_action(visible);
  env.step(action); a non-final turn appends [assistant: visible, user: observation]. Kill: the same loop with KEnv / kscore (no trained-model
  kill loop exists; modal_qwen_kill.py is a base-only Modal app under the Qwen3 template).
SFT rows, default 'multiturn' (assay_lab/v2/sft/make_v2sft.py's shape): ONE row per episode, [user: prompt, assistant: a1, user: obs1, ...,
  assistant: verdict]. Under chat.jinja every assistant turn renders as '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n<target><|im_end|>',
  so (a) the context of turn k is byte-identical to eval_v2sft's prompt at turn k, and (b) Halo's completion-only collator (all assistant spans,
  the recipe has no train_on_last_assistant_only) trains each target exactly once. A per-decision row under chat.jinja would re-train its
  earlier turns; the alternative 'perdecision_qwen3' (CP-style single-turn rows) is only valid with a Qwen3-template eval and is rendered
  here for token accounting only.
Target serialisation: json.dumps(canon_engine_action(a), ensure_ascii=False) (the prompt's reply format: action, target|name, args, verdict,
  evidence[ref, field, value], note; default separators, as make_v2sft.py).
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C  # noqa: E402

C.check_pins("assay_lab/v2/code/engine.py", "assay_lab/v2/kill/code/kengine.py", "assay_lab/v2/kill/code/engine.py",
             "assay_lab/modal/eval_v2sft.py")
import json  # noqa: E402

for p in (str(C.KILL_CODE), str(C.V2_CODE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import engine as E  # noqa: E402
import kengine as K  # noqa: E402
assert C.file_sha(E.__file__) == C.PINS["assay_lab/v2/code/engine.py"] and K.E is E

TEMPLATE = "chat.jinja"
ROW_FORMATS = ("multiturn", "perdecision_qwen3")


class Fam:
    def __init__(self, family):
        assert family in ("v2", "kill")
        self.family = family
        self.Env = E.Env if family == "v2" else K.KEnv
        self.score_fn = E.score_trajectory if family == "v2" else K.kscore
        self.parse_action = E.parse_action

    # ---- tables ----
    def table_obj(self, ep):
        t = ep["hidden"].get("table") if self.family == "v2" else ep.get("table")
        if t is None:
            t = ep.get("table") or ep["hidden"].get("table")
        return t

    def table(self, ep):
        """engine.Table from the stored table. Two stored forms (data-format rule as v3/gate/common.py:engine_table): {schema, rows (dicts),
        cells [[i, col, fact]]} (v2) and {schema, rows (lists in schema column order), rids} (kill), whose fact ids are '<rid>|<dim>' on every
        non-null measure cell."""
        t = self.table_obj(ep)
        names = [c["name"] for c in t["schema"]["columns"]]
        rows = [r if isinstance(r, dict) else dict(zip(names, r)) for r in t["rows"]]
        if "cells" in t:
            cells = {(i, c): v for i, c, v in t["cells"]}
        else:
            cells = {(i, c["name"]): f"{rid}|{c['dim']}" for i, (rid, r) in enumerate(zip(t["rids"], rows))
                     for c in t["schema"]["columns"] if c["kind"] == "measure" and r[c["name"]] is not None}
        return E.Table(t["schema"], rows, cells)

    def new_env(self, ep):
        return self.Env(ep["public"], self.table(ep))

    # ---- rendering ----
    def target_text(self, a):
        return json.dumps(C.canon_engine_action(a), ensure_ascii=False)

    def decision_states(self, ep):
        env = self.new_env(ep)
        msgs = [{"role": "user", "content": ep["public"]["prompt"]}]
        out = []
        traj = ep["trajectory"]
        for k, a in enumerate(traj):
            t = self.target_text(a)
            act = self.parse_action(t)                       # = the eval's parser on the visible reply
            if act != C.canon_engine_action(a):
                raise ValueError(f"{ep['episode_id']}: parse_action(target) != action at decision {k}")
            obs, done, info = env.step(act)
            if info.get("invalid"):
                raise ValueError(f"{ep['episode_id']}: invalid oracle action at decision {k}: {obs[:200]}")
            out.append({"k": k, "eval_messages": [dict(m) for m in msgs], "target": t, "observation": obs})
            if done:
                if k != len(traj) - 1:
                    raise ValueError(f"{ep['episode_id']}: episode ended at decision {k} of {len(traj)}")
                break
            msgs += [{"role": "assistant", "content": t}, {"role": "user", "content": obs}]
        sc = self.score_fn(env.trajectory, ep["hidden"], env.t)
        return out, sc

    def sft_rows(self, ep, fmt="multiturn"):
        st, sc = self.decision_states(ep)
        if sc["strict"] != 1:
            raise ValueError(f"{ep['episode_id']}: oracle replay not strict: {sc}")
        rows = []
        if fmt == "multiturn":
            last = st[-1]
            msgs = last["eval_messages"] + [{"role": "assistant", "content": last["target"]}]
            full = C.chat_jinja_render(msgs)
            for s in st:  # per-turn context identity with the eval prompt, asserted here (string level)
                ev = C.chat_jinja_render(s["eval_messages"], add_generation_prompt=True)
                assert full.startswith(ev + s["target"] + C.END), (ep["episode_id"], s["k"])
            assert full.count(C.GEN_PROMPT) == len(st)
            meta = {"turn": None, "turns_in_row": [s["k"] for s in st], "n_decisions": len(st),
                    "eval_prompt_sha256": [C.text_sha(C.chat_jinja_render(s["eval_messages"], add_generation_prompt=True)) for s in st]}
            row = {"messages": msgs}
            rows.append((json.dumps(row, ensure_ascii=False), row, meta))
        elif fmt == "perdecision_qwen3":
            W3 = C.w3_render()
            for s in st:
                single, eprompt, _ = W3.row_of(s["eval_messages"], s["target"])
                row = {"messages": single}
                meta = {"turn": s["k"], "turns_in_row": [s["k"]], "n_decisions": len(st), "eval_prompt_sha256": C.text_sha(eprompt)}
                rows.append((json.dumps(row, ensure_ascii=False), row, meta))
        else:
            raise ValueError(fmt)
        return rows

    # ---- eval loop (torch-free mirror of eval_v2sft.run_split, for scoring replies on CPU) ----
    def rollout(self, eps, generate):
        st = [{"ep": ep, "env": self.new_env(ep), "msgs": [{"role": "user", "content": ep["public"]["prompt"]}], "turns": [], "done": False}
              for ep in eps]
        while not all(s["done"] for s in st):
            live = [s for s in st if not s["done"]]
            outs = generate([s["msgs"] for s in live])
            for s, vis in zip(live, outs, strict=True):
                vis = (vis or "").strip()
                act = self.parse_action(vis)
                obs, done, info = s["env"].step(act)
                s["turns"].append({"visible": vis, "action": act, "observation": obs, "invalid": bool(info.get("invalid"))})
                if done:
                    s["done"] = True
                else:
                    s["msgs"] += [{"role": "assistant", "content": vis}, {"role": "user", "content": obs}]
        return [{"case_id": s["ep"]["public"]["case_id"], "turns": s["turns"],
                 "score": self.score_fn(s["env"].trajectory, s["ep"]["hidden"], s["env"].t)} for s in st]

    def score_replies(self, ep, replies):
        it = iter(replies)
        return self.rollout([ep], lambda ps: [next(it, "") for _ in ps])[0]["score"]

    def cluster(self, ep):
        return C.cluster_id(ep)
