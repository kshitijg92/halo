"""Generation runner for any student model on the Methods prompt files (GPU, vLLM). Nothing here was run in this lane.

The output keeps run_gen.py's schema, so exec_dev.py / exec_methods.py / build_prompts_dev.py p2 / make_grpo.py read it unchanged:
{id, task, episode_id, attempt, visible, raw, think_closed, new_tokens, finish, prompt_tokens} (+ think_chars; exec_dev.py
reads id, task, episode_id, attempt, visible, think_closed, finish, new_tokens, prompt_tokens and an optional budget_stop). With --n K > 1 each
record yields K rows; the id gets a "|s<k>" suffix and a `sample` field is added (make_grpo's stage-2 sampling).
Differences from pilots/v2b/run_gen.py, which is pinned to Qwen3-8B (its template, its <|im_end|> ids, run_think_v2's BASE):
  - model, tokenizer and chat template are the student's own (--model; --chat-template overrides the template)
  - stop = the model's generation_config eos (vLLM's default), never Qwen ids
  - --system FILE adds a fixed system message (Ministral 3: its hub template otherwise injects a date-stamped default)
  - --thinking on|off is passed as enable_thinking only when the template mentions it
  - the visible reply is the text after the last end-of-reasoning marker the student uses (THINK_END); an opened, unclosed block
    gives an empty visible reply, and a reply with no marker is used whole (run_gen.py's rule A1, generalised)
Decoding defaults = methods_dev's base arm: temperature 0.6, top_p 0.95, top_k 20, 16,384 new tokens per record, one sample.
Usage: python -u -I -B run_gen_student.py --model /vol/M --label L --out DIR --prompts F --seed S [--thinking on|off] [--system FILE]
         [--chat-template FILE] [--n 1] [--tp 1] [--max-model-len 32768] [--max-new 16384] [--limit N] [--trust-remote-code]
         [--mamba-ssm-cache-dtype float32] [--tokenizer-mode auto] [--config-format auto] [--load-format auto]
       python3 -I -B run_gen_student.py selftest      (CPU, fake engine and tokenizer)"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

THINK_START = ("<think>", "[THINK]", "<|channel>")
THINK_END = ("</think>", "[/THINK]", "<channel|>")   # Qwen3 / Nemotron, Magistral-style, Gemma 4 (the Gemma marker is UNVERIFIED)
CHUNK = 300


def visible_part(text, opened_by_prompt=False):
    """(visible, think_closed, think_chars): after the last end marker; '' if a block opened and never closed, including a block
    the generation prompt opened (Nemotron's template ends on '<think>', so the reply has no start marker); else the whole text."""
    ends = [(text.rfind(m), m) for m in THINK_END if m in text]
    if ends:
        pos, m = max(ends)
        return text[pos + len(m):].strip(), True, pos
    if opened_by_prompt or any(m in text for m in THINK_START):
        return "", False, len(text)
    return text.strip(), None, 0


def render_prompts(tok, recs, thinking, system, chat_template=None):
    tpl = chat_template or getattr(tok, "chat_template", None) or ""
    kw = {"enable_thinking": thinking == "on"} if "enable_thinking" in tpl else {}
    out, opens = [], []
    for r in recs:
        msgs = list(r["messages"])
        if system is not None and not (msgs and msgs[0]["role"] == "system"):
            msgs = [{"role": "system", "content": system}] + msgs
        text = tok.apply_chat_template(msgs, chat_template=chat_template, tokenize=False, add_generation_prompt=True, **kw)
        out.append(tok(text, add_special_tokens=False)["input_ids"])
        opens.append(text.rstrip().endswith(THINK_START))
    return out, kw, opens


def rows_for(rec, outputs, prompt_ids, tok, n, opened_by_prompt=False):
    rows = []
    for k, c in enumerate(outputs):
        raw = tok.decode(list(c.token_ids), skip_special_tokens=False)
        vis, closed, tchars = visible_part(raw, opened_by_prompt)
        for sp_tok in getattr(tok, "all_special_tokens", []):   # eos/pad text left in the visible part (run_gen.py drops eos ids)
            if sp_tok and sp_tok not in THINK_END:
                vis = vis.replace(sp_tok, "")
        vis = vis.strip()
        row = {"id": rec["id"] + (f"|s{k}" if n > 1 else ""), "task": rec["task"], "episode_id": rec["episode_id"],
               "attempt": rec.get("attempt", 1), "visible": vis, "raw": raw, "think_closed": closed, "think_chars": tchars,
               "new_tokens": len(c.token_ids), "finish": c.finish_reason, "prompt_tokens": len(prompt_ids),
               "prompt_opens_think": opened_by_prompt}
        if n > 1:
            row["sample"] = k
        rows.append(row)
    return rows


def generate(llm, sampling_cls, tokens_prompt_cls, tok, recs, ids_p, a, out_path, log=print, opens=None):
    opens = opens or [False] * len(recs)
    sp = [sampling_cls(n=a.n, temperature=a.temperature, top_p=a.top_p, top_k=a.top_k,
                       max_tokens=max(1, min(a.max_new, a.max_model_len - len(p)))) for p in ids_p]
    n_len, t1 = 0, time.time()
    with open(out_path, "w") as f:
        for c0 in range(0, len(recs), CHUNK):
            outs = llm.generate([tokens_prompt_cls(prompt_token_ids=p) for p in ids_p[c0:c0 + CHUNK]], sp[c0:c0 + CHUNK], use_tqdm=False)
            for r, o, p, op in zip(recs[c0:c0 + CHUNK], outs, ids_p[c0:c0 + CHUNK], opens[c0:c0 + CHUNK]):
                for row in rows_for(r, o.outputs, p, tok, a.n, op):
                    n_len += row["finish"] == "length"
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            log("PROGRESS", json.dumps({"done": min(c0 + CHUNK, len(recs)), "of": len(recs), "finish_length": n_len,
                                        "seconds": round(time.time() - t1, 1)}))
    return {"n_records": len(recs), "n_rows": len(recs) * a.n, "finish_length": n_len, "seconds": round(time.time() - t1, 1)}


def parse_args(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--thinking", choices=["on", "off"], default="on")
    ap.add_argument("--system")
    ap.add_argument("--chat-template")
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--max-new", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--mamba-ssm-cache-dtype")
    ap.add_argument("--tokenizer-mode", default="auto")
    ap.add_argument("--config-format", default="auto")
    ap.add_argument("--load-format", default="auto")
    return ap.parse_args(argv)


def main():
    a = parse_args(sys.argv[1:])
    recs = [json.loads(x) for x in Path(a.prompts).read_text().splitlines() if x.strip()]
    recs = recs[:a.limit] if a.limit else recs
    system = Path(a.system).read_text() if a.system else None
    chat_template = Path(a.chat_template).read_text() if a.chat_template else None
    Path(a.out).mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer  # noqa: PLC0415  (GPU container only)
    import vllm  # noqa: PLC0415
    from vllm import LLM, SamplingParams  # noqa: PLC0415
    from vllm.inputs import TokensPrompt  # noqa: PLC0415
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=a.trust_remote_code)
    t0 = time.time()
    kw = dict(model=a.model, tokenizer=a.model, dtype="bfloat16", seed=a.seed, max_model_len=a.max_model_len, gpu_memory_utilization=0.90,
              enable_prefix_caching=True, tensor_parallel_size=a.tp, trust_remote_code=a.trust_remote_code, tokenizer_mode=a.tokenizer_mode,
              config_format=a.config_format, load_format=a.load_format)
    if a.mamba_ssm_cache_dtype:
        kw["mamba_ssm_cache_dtype"] = a.mamba_ssm_cache_dtype
    llm = LLM(**kw)
    ids_p, tkw, opens = render_prompts(tok, recs, a.thinking, system, chat_template)
    meta = {"label": a.label, "model": a.model, "seed": a.seed, "n_records": len(recs), "n_samples": a.n, "engine": f"vllm {vllm.__version__}",
            "load_s": round(time.time() - t0, 1), "template_kwargs": tkw, "system_sha256": hashlib.sha256(system.encode()).hexdigest() if system else None,
            "chat_template_sha256": hashlib.sha256(chat_template.encode()).hexdigest() if chat_template else "model's own",
            "decoding": {"temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k, "max_new": a.max_new},
            "prompts_sha256": hashlib.sha256(Path(a.prompts).read_bytes()).hexdigest(),
            "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "argv": sys.argv}
    (Path(a.out) / f"{a.label}__meta.json").write_text(json.dumps(meta, indent=1))
    print("META", json.dumps(meta), flush=True)
    summ = generate(llm, SamplingParams, TokensPrompt, tok, recs, ids_p, a, Path(a.out) / f"{a.label}__gen.jsonl",
                    log=lambda *x: print(*x, flush=True), opens=opens)
    summ["prompts_opening_think"] = sum(opens)
    summ.update(label=a.label, time=datetime.datetime.now().astimezone().isoformat(timespec="seconds"))
    (Path(a.out) / f"{a.label}__gen.summary.json").write_text(json.dumps(summ, indent=1))
    (Path(a.out) / f"{a.label}__gen.done").write_text("ok\n")
    print("SUMMARY", json.dumps(summ), flush=True)


def selftest():
    class Tok:
        chat_template = "{{ messages }} {% if enable_thinking %}{% endif %}"
        all_special_tokens = ["<eos>"]

        def apply_chat_template(self, msgs, chat_template=None, tokenize=False, add_generation_prompt=True, **kw):
            self.last_kw = kw
            return "|".join(m["role"] + ":" + m["content"] for m in msgs) + "|assistant:"

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [ord(ch) for ch in text]}

        def decode(self, ids, skip_special_tokens=False):
            s = "".join(chr(i) for i in ids)
            return s.replace("<eos>", "") if skip_special_tokens else s

    class Out:
        def __init__(self, text, finish="stop"):
            self.token_ids, self.finish_reason = [ord(ch) for ch in text], finish

    class Res:
        def __init__(self, outs):
            self.outputs = outs

    class SP:
        def __init__(self, **kw):
            self.kw = kw

    class TP:
        def __init__(self, prompt_token_ids):
            self.ids = prompt_token_ids

    replies = ["<think>reason</think>\n{\"a\": 1}<eos>", "<think>never closed", "{\"plain\": true}", "[THINK]r[/THINK]{\"m\": 2}"]

    class LLM:
        def generate(self, prompts, sps, use_tqdm=False):
            return [Res([Out(replies[(i + k) % len(replies)], "length" if (i + k) % len(replies) == 1 else "stop") for k in range(sp.kw["n"])])
                    for i, sp in enumerate(sps)]

    assert visible_part("<think>x</think> ans") == ("ans", True, 8)
    assert visible_part("<think>x") == ("", False, 8)
    assert visible_part("ans") == ("ans", None, 0)
    assert visible_part("[THINK]a[/THINK]b</think>c")[0] == "c"   # the last marker wins
    tok = Tok()
    recs = [{"id": f"scope_extract|e{i}|1", "task": "scope_extract", "episode_id": f"e{i}", "attempt": 1,
             "messages": [{"role": "user", "content": f"claim {i}"}]} for i in range(4)]
    ids_p, kw, opens = render_prompts(tok, recs, "off", "SYS")
    assert opens == [False] * 4
    assert kw == {"enable_thinking": False} and tok.last_kw == kw
    assert "".join(chr(i) for i in ids_p[0]).startswith("system:SYS|user:claim 0")
    out_dir = Path(__file__).resolve().parent / "_selftest_out"
    out_dir.mkdir(exist_ok=True)
    try:
        for n in (1, 3):
            a = parse_args(["--model", "m", "--label", "t", "--out", str(out_dir), "--prompts", "p", "--seed", "1", "--n", str(n),
                            "--max-model-len", "60"])
            p = out_dir / f"gen_n{n}.jsonl"
            summ = generate(LLM(), SP, TP, tok, recs, ids_p, a, p, log=lambda *x: None)
            rows = [json.loads(x) for x in p.read_text().splitlines()]
            assert len(rows) == 4 * n and summ["n_rows"] == 4 * n
            assert {"id", "task", "episode_id", "attempt", "visible", "raw", "think_closed", "new_tokens", "finish", "prompt_tokens"} <= set(rows[0])
            assert rows[0]["visible"] == '{"a": 1}' and rows[0]["think_closed"] is True
            assert (rows[1]["visible"], rows[1]["think_closed"]) == ("", False) if n == 1 else True
            if n > 1:
                assert rows[0]["id"].endswith("|s0") and rows[2]["id"].endswith("|s2") and rows[2]["sample"] == 2
        # a template whose generation prompt opens <think> (Nemotron): an unclosed reply has no marker and must give ''
        class OpenTok(Tok):
            def apply_chat_template(self, msgs, **kw):
                return super().apply_chat_template(msgs, **kw) + "<think>\n"
        ids_o, _, opens_o = render_prompts(OpenTok(), recs, "on", None)
        assert opens_o == [True] * 4
        assert visible_part("long reasoning, cut", True) == ("", False, 19) and visible_part("r</think>ans", True)[:2] == ("ans", True)
        a1 = parse_args(["--model", "m", "--label", "t", "--out", str(out_dir), "--prompts", "p", "--seed", "1", "--max-model-len", "60"])
        replies[:] = ["reasoning only, never closed", "r</think>{\"b\": 2}"]
        summ = generate(LLM(), SP, TP, OpenTok(), recs, ids_o, a1, out_dir / "gen_open.jsonl", log=lambda *x: None, opens=opens_o)
        rows = [json.loads(x) for x in (out_dir / "gen_open.jsonl").read_text().splitlines()]
        assert (rows[0]["visible"], rows[0]["think_closed"], rows[0]["prompt_opens_think"]) == ("", False, True), rows[0]
        assert (rows[1]["visible"], rows[1]["think_closed"]) == ('{"b": 2}', True), rows[1]
        caps = [SP(n=1, max_tokens=max(1, min(16384, 60 - len(q)))).kw["max_tokens"] for q in ids_p]
        assert all(c >= 1 for c in caps)
    finally:
        for f in out_dir.glob("*"):
            f.unlink()
        out_dir.rmdir()
    print(json.dumps({"selftest": "pass", "checks": ["visible_part", "system message", "enable_thinking only when templated",
                                                     "schema", "n>1 ids", "prompt-opened think block", "length cap"]}))


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
    else:
        main()
