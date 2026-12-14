"""V3 CP SFT render (W3, gate G6). Stdlib + the frozen CP env (sha-pinned copy the shipped eval imports). episode -> training rows, one per
decision state, each rendered EXACTLY as the shipped eval presents that state.

EVAL SIDE: submission/halo/competition/assay_lab/assay_eval/cp_runner.py (run_set), at the message level:
  msgs = [{"role": "user", "content": env.reset(case_id)}]        no system message; reset() = menu.first_prompt(claim, 3, 4, desc)
  every turn: text = Qwen3 tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
              (Qwen3-8B's own template, sha a55ee1b1..., pinned in assay_eval/paths.py)
              reply -> visible = decode(new ids, skip_special_tokens=True).strip(); action = first JSON object with an "action" key
              msgs += [{"role": "assistant", "content": visible}, {"role": "user", "content": observation}]
  On a user/assistant-only list the Qwen3 template writes '<|im_start|>{role}\n{content}<|im_end|>\n' per message; earlier assistant
  replies get NO think block (they come before the last user query); the generation prompt is '<|im_start|>assistant\n<think>\n\n</think>\n\n'.
  (run_base.py, which the old SFT export used for its identity check, builds the identical message list.)
TRAINING SIDE (Halo, JM recipe overnight_assay/recipe.yaml): chat_template overnight_assay/chat.jinja with force_chat_template,
  train_on_completions_only, assistant_message_template '<|im_start|>assistant\n<think>\n\n</think>\n\n'. chat.jinja writes
  '<think>\n\n</think>\n\n' before EVERY assistant message, so a multi-turn row would (a) add 19 characters per earlier reply versus the eval
  prompt and (b) match the loss marker on every earlier reply.
ROW (single-turn, the format of cellpainting/sft/executor_variant): {"messages": [{"role": "user", "content": U}, {"role": "assistant",
  "content": target}]} where U = eval_prompt between the leading '<|im_start|>user\n' and the trailing '<|im_end|>\n' + generation prompt,
  i.e. the earlier turns embedded with their literal role markers. Then chat.jinja(row) == eval_prompt + target + '<|im_end|>\n' (string
  identity, asserted for every row here). The embedded replies have no think block, so the loss marker matches only the target turn.
  Token identity also needs the tokenizer to map the literal '<|im_start|>'/'<|im_end|>' inside U to the special tokens (HF default
  split_special_tokens=False); W8 checks it token by token. ASSUMPTION: in the eval, earlier replies are byte-identical to the compact-JSON
  targets (the model emits the target string; cp_runner keeps visible.strip()).

Usage:
  python -I -B sft_render.py render EPISODES.jsonl OUT_ROWS.jsonl [--data-root DIR] [--dedupe]     (writes OUT_ROWS + OUT_ROWS.meta.jsonl)
  python -I -B sft_render.py old-parity [--out JSON]       re-renders cellpainting/sft/executor_variant through cp_runner's message logic
  python -I -B sft_render.py hf-check EPISODES.jsonl [--n N] needs transformers (tokenizer venv): string + token checks vs the HF templates
"""
import sys
sys.dont_write_bytecode = True
V3 = str(__import__("pathlib").Path(__file__).resolve().parents[1])  # PORTABLE (path)
sys.path.insert(0, V3)
import guard  # noqa: E402
guard.install()

import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(V3).parents[1]  # PORTABLE (path)
FROZEN_DIR = ROOT / "submission/halo/competition/assay_lab/envs/cellpainting"
PIN = {"env.py": "510dc8cee1a15976e62ba3ac0e176c7267c090880041f0edf36a31e2aa092c13",
       "menu.py": "15784624c2223376328f80dde8fdbea16967b65e5d1841f65c30dbbb35982a0d"}
CHAT_JINJA = ROOT / "overnight_assay/chat.jinja"
CHAT_JINJA_SHA = "ff1dfe032d83b7d60d8cd1c57845c29146134e79ec76cda22b502b04593bd553"
QWEN_DIR = ROOT / "day1_tests/assay_v2/hf/qwen3-8b"
QWEN3_TEMPLATE_SHA = "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8"
WORK = Path(V3) / "cp/work"
OLD = ROOT / "assay_lab/cellpainting"
GEN = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
USER0 = "<|im_start|>user\n"
END = "<|im_end|>\n"
CHARS_PER_TOKEN = 3.5


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cj(o):
    return json.dumps(o, separators=(",", ":"), ensure_ascii=False)


def canon_action(a: dict) -> dict:
    """Reply-format key order (menu.ACTION_FORMAT; the old SFT targets): action, target | name, args | verdict, evidence[ref, field, value]."""
    if a.get("action") == "verdict":
        out = {"action": "verdict", "verdict": a["verdict"],
               "evidence": [{"ref": e["ref"], "field": e["field"], "value": e["value"]} for e in a["evidence"]]}
        if "note" in a:
            out["note"] = a["note"]
        return out
    if a.get("action") == "inspect":
        return {"action": "inspect", "target": a["target"]}
    out = {"action": a["action"], "name": a["name"], "args": {}}
    for k in ("acquisition_a", "acquisition_b", "acquisition"):
        if k in a.get("args", {}):
            out["args"][k] = a["args"][k]
    assert set(out["args"]) == set(a.get("args", {})), a
    return out


def target_text(a: dict) -> str:
    return cj(canon_action(a))


def frozen_env(data_root: Path):
    for f, want in PIN.items():
        assert _sha(FROZEN_DIR / f) == want, f"frozen {f} changed"
    if "menu" in sys.modules:
        assert _sha(sys.modules["menu"].__file__) == PIN["menu.py"]
    elif str(FROZEN_DIR) not in sys.path:
        sys.path.insert(0, str(FROZEN_DIR))
    spec = importlib.util.spec_from_file_location("cp_env_frozen_render", FROZEN_DIR / "env.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert _sha(mod.M.__file__) == PIN["menu.py"]
    mod.CP = Path(data_root)  # = cp_runner: cp_env.CP = data_root / "cellpainting"
    return mod


# ---------------- templates (string level) ----------------
def qwen3_render(msgs, add_generation_prompt=True, enable_thinking=False):
    """Qwen3-8B chat template (sha a55ee1b1...) for string user/assistant messages, no system/tools: a line-by-line port of its logic."""
    last_q = len(msgs) - 1
    for i in range(len(msgs) - 1, -1, -1):
        c = msgs[i]["content"]
        if msgs[i]["role"] == "user" and not (c.startswith("<tool_response>") and c.endswith("</tool_response>")):
            last_q = i
            break
    out = []
    for i, m in enumerate(msgs):
        role, content = m["role"], m["content"]
        assert role in ("user", "assistant") and isinstance(content, str)
        if role == "user":
            out.append(f"<|im_start|>user\n{content}<|im_end|>\n")
            continue
        reasoning = ""
        if "</think>" in content:
            reasoning = content.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
            content = content.split("</think>")[-1].lstrip("\n")
        if i > last_q and (i == len(msgs) - 1 or reasoning):
            out.append("<|im_start|>assistant\n<think>\n" + reasoning.strip("\n") + "\n</think>\n\n" + content.lstrip("\n"))
        else:
            out.append("<|im_start|>assistant\n" + content)
        out.append("<|im_end|>\n")
    if add_generation_prompt:
        out.append("<|im_start|>assistant\n")
        if enable_thinking is False:
            out.append("<think>\n\n</think>\n\n")
    return "".join(out)


def chat_jinja_render(msgs, add_generation_prompt=False):
    """overnight_assay/chat.jinja (Halo's forced template in the JM recipe), string level."""
    out = []
    for m in msgs:
        out.append(f"<|im_start|>{m['role']}\n")
        if m["role"] == "assistant":
            out.append("<think>\n\n</think>\n\n")
        out.append(m["content"] + "<|im_end|>\n")
    if add_generation_prompt:
        out.append(GEN)
    return "".join(out)


# ---------------- replay ----------------
def _env_for(FE, public, hidden):
    env = FE.AssayLabEnv.__new__(FE.AssayLabEnv)
    env.cases, env.hidden = {public["case_id"]: public}, {public["case_id"]: hidden}
    env.budget, env.max_actions = public["budget"], public["max_actions"]
    env.cap = env.max_actions - 1
    return env


def states(FE, public, hidden, targets):
    """cp_runner's message list before each decision, given the target strings (earlier replies = earlier targets).
    -> [(msgs_k, target_k)], final score."""
    env = _env_for(FE, public, hidden)
    msgs = [{"role": "user", "content": env.reset(public["case_id"])}]  # the frozen reset(): reads items/outputs by case-id prefix
    out = []
    for k, t in enumerate(targets):
        out.append(([dict(m) for m in msgs], t))
        visible = t.strip()
        act = json.loads(visible)
        obs, done, info = env.step(act)
        assert not info.get("invalid"), (public["case_id"], k, obs)
        if done:
            assert k == len(targets) - 1
            break
        msgs += [{"role": "assistant", "content": visible}, {"role": "user", "content": obs}]
    return out, env.score()


def row_of(msgs, target):
    ep = qwen3_render(msgs, add_generation_prompt=True, enable_thinking=False)
    assert ep.startswith(USER0) and ep.endswith(END + GEN)
    U = ep[len(USER0):-len(END + GEN)]
    single = [{"role": "user", "content": U}, {"role": "assistant", "content": target}]
    # parity: Halo's forced chat.jinja on the single-turn row reproduces the eval prompt + target exactly
    assert chat_jinja_render(single[:1], add_generation_prompt=True) == ep
    full = chat_jinja_render(single)
    assert full == ep + target + END
    return single, ep, full


def episode_rows(ep, FE):
    targets = [target_text(a) for a in ep["trajectory"]]
    st, sc = states(FE, ep["public"], ep["hidden"], targets)
    assert sc["strict"] == 1, (ep["public"]["case_id"], sc)
    rows, meta = [], []
    for k, (msgs, t) in enumerate(st):
        single, eprompt, full = row_of(msgs, t)
        rows.append({"messages": single})
        meta.append({"episode_id": ep["episode_id"], "case_id": ep["public"]["case_id"], "pair_key": ep["pair_key"], "decision": k,
                     "n_decisions": len(st), "target_action": (json.loads(t).get("target") or json.loads(t).get("name") or json.loads(t)["action"]),
                     "chars": len(full), "tokens_est": round(len(full) / CHARS_PER_TOKEN),
                     "eval_prompt_sha256": hashlib.sha256(eprompt.encode()).hexdigest(),
                     "row_key": hashlib.sha256((single[0]["content"] + "\x00" + t).encode()).hexdigest()})
    return rows, meta


def render(episodes_path, out_path, data_root=WORK, dedupe=False):
    FE = frozen_env(data_root)
    eps = [json.loads(l) for l in open(episodes_path) if l.strip()]
    R, MT, seen, dup = [], [], set(), 0
    for ep in eps:
        rows, meta = episode_rows(ep, FE)
        for r, m in zip(rows, meta):
            if m["row_key"] in seen:
                dup += 1
                if dedupe:
                    continue
            seen.add(m["row_key"])
            R.append(r); MT.append(m)
    if out_path:
        with open(out_path, "w") as f:
            for r in R:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(str(out_path) + ".meta.jsonl", "w") as f:
            for m in MT:
                f.write(json.dumps(m) + "\n")
    return R, MT, {"episodes": len(eps), "rows": len(R), "duplicate_rows_seen": dup, "dedupe": dedupe}


# ---------------- old SFT rows (cellpainting/sft/executor_variant) ----------------
def old_parity():
    """Re-render every old executor_variant row through cp_runner's message logic and compare at the string level."""
    FE = frozen_env(OLD)
    pub = {json.loads(l)["case_id"]: json.loads(l) for l in open(OLD / "cases/train_public.jsonl")}
    hid = {json.loads(l)["case_id"]: json.loads(l) for l in open(OLD / "cases/train_hidden.jsonl")}
    d = OLD / "sft/executor_variant"
    single = [json.loads(l) for l in open(d / "sft_singleturn.jsonl")]
    multi = [json.loads(l) for l in open(d / "sft_multiturn.jsonl")]
    meta = [json.loads(l) for l in open(d / "rows_meta.jsonl")]
    by = {}
    for i, m in enumerate(meta):
        by.setdefault(m["case_id"], []).append(i)
    c = Counter()
    first_diff = {}
    for cid, idx in by.items():
        idx = sorted(idx, key=lambda i: meta[i]["decision"])
        targets = [single[i]["messages"][-1]["content"] for i in idx]
        st, sc = states(FE, pub[cid], hid[cid], targets)
        c["episodes_strict"] += sc["strict"]
        for (msgs, t), i in zip(st, idx):
            ep = qwen3_render(msgs)
            S = single[i]["messages"]; MM = multi[i]["messages"]
            c["rows"] += 1
            c["single_chat_jinja_prompt_equals_eval"] += chat_jinja_render(S[:1], True) == ep
            c["single_chat_jinja_full_equals_eval_plus_target"] += chat_jinja_render(S) == ep + t + END
            c["single_sha_matches_rows_meta"] += hashlib.sha256(ep.encode()).hexdigest() == meta[i]["eval_prompt_sha256"]
            c["multi_messages_equal_cp_runner_messages"] += MM[:-1] == msgs
            c["multi_qwen3_prompt_equals_eval"] += qwen3_render(MM[:-1]) == ep
            ok = chat_jinja_render(MM[:-1], True) == ep
            c["multi_chat_jinja_prompt_equals_eval"] += ok
            if not ok and "multi_chat_jinja" not in first_diff:
                a, b = chat_jinja_render(MM[:-1], True), ep
                first_diff["multi_chat_jinja"] = {"case_id": cid, "decision": meta[i]["decision"], "len_chat_jinja": len(a), "len_eval": len(b)}
            c["multi_rows_with_history"] += len(MM) > 2
            c["multi_loss_marker_occurrences_gt1"] += chat_jinja_render(MM).count(GEN) > 1
    return {"rows": c["rows"], "checks": dict(c), "first_difference": first_diff,
            "eval_reference": "submission/halo/competition/assay_lab/assay_eval/cp_runner.py run_set (Qwen3 template, enable_thinking=False)",
            "training_reference": "overnight_assay/recipe.yaml: chat.jinja forced, train_on_completions_only, marker <|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n"}


# ---------------- HF cross-check (tokenizer venv only) ----------------
def hf_check(episodes_path, n=None, data_root=WORK):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(QWEN_DIR))
    assert hashlib.sha256(tok.chat_template.encode()).hexdigest() == QWEN3_TEMPLATE_SHA
    assert _sha(CHAT_JINJA) == CHAT_JINJA_SHA
    chat = CHAT_JINJA.read_text()
    FE = frozen_env(data_root)
    eps = [json.loads(l) for l in open(episodes_path) if l.strip()]
    if n:
        eps = sorted(eps, key=lambda e: hashlib.sha256(("hfcheck|" + e["episode_id"]).encode()).hexdigest())[:n]
    c = Counter()
    for ep in eps:
        targets = [target_text(a) for a in ep["trajectory"]]
        st, _ = states(FE, ep["public"], ep["hidden"], targets)
        for msgs, t in st:
            ev = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            single, mine, full = row_of(msgs, t)
            c["rows"] += 1
            c["my_qwen3_render_equals_hf"] += mine == ev
            p = tok.apply_chat_template(single[:1], tokenize=False, add_generation_prompt=True, chat_template=chat)
            f = tok.apply_chat_template(single, tokenize=False, chat_template=chat)
            c["hf_chat_jinja_prompt_equals_eval"] += p == ev
            c["hf_chat_jinja_full_equals_eval_plus_target"] += f == ev + t + END
            ids_full = tok(f, add_special_tokens=False)["input_ids"]
            ids_eval = tok(ev, add_special_tokens=False)["input_ids"]
            c["token_ids_full_equal_eval_plus_target"] += ids_full == ids_eval + tok(t + END, add_special_tokens=False)["input_ids"]
            c["max_tokens"] = max(c["max_tokens"], len(ids_full))
            c["rows_over_2800"] += len(ids_full) > 2800
            c["rows_over_3072"] += len(ids_full) > 3072
    return dict(c)


def main():
    a = sys.argv[1:]
    if not a:
        raise SystemExit(__doc__)
    if a[0] == "render":
        dr = Path(a[a.index("--data-root") + 1]) if "--data-root" in a else WORK
        _, MT, info = render(a[1], a[2], dr, dedupe="--dedupe" in a)
        toks = sorted(m["tokens_est"] for m in MT)
        info["tokens_est"] = {"max": toks[-1], "p95": toks[int(0.95 * len(toks))], "median": toks[len(toks) // 2], "min": toks[0],
                              "rows_over_2800": sum(t > 2800 for t in toks)}
        print(json.dumps(info, indent=1))
    elif a[0] == "old-parity":
        r = old_parity()
        if "--out" in a:
            Path(a[a.index("--out") + 1]).write_text(json.dumps(r, indent=1))
        print(json.dumps(r, indent=1))
    elif a[0] == "hf-check":
        n = int(a[a.index("--n") + 1]) if "--n" in a else None
        print(json.dumps(hf_check(a[1], n), indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
