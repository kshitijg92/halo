"""Methods family (proposed for run_eval.py): the Methods reader on the Methods-scope test and the counterfactual binding test.
Mirrors cp_runner.py: run_set(engine, tok, ...) generates and parses; methods_scorer.score_set(records, labels) scores.
Per claim: the frozen extract (or bind) prompt, rendered with the model's own chat template; one greedy generation (budget:
MAX_NEW[thinking]); the visible reply is the text after the last end-of-thinking marker; parse_m.parse_extract (bind: plus the
"experiment" object) reads the seven fields; rule_m.decide gives the verdict. An unreadable reply is 'invalid' (scored wrong).
No retry round: the eval is single-shot. Labels are never read here (methods_scorer.py takes them by path).
Engine interface (as engine_hf / engine_vllm / engine_vllm_server): new_state() and generate(texts, max_new, state, keys) ->
[{raw, new_tokens, stop, prompt_tokens, batch_size}]."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

VENDOR = Path(__file__).resolve().parent / "vendor"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))
import parse_m as PM  # noqa: E402  (vendored, equivalence-tested against gateA_methods/parse_m.py)
import rule_m as RM  # noqa: E402  (byte-identical copy of gateA_methods/rule_m.py)

PROMPTS = {"extract": VENDOR / "prompt_extract.txt", "bind": VENDOR / "prompt_bind.txt"}
MAX_NEW = {"off": 1024, "on": 4096}       # answer-only students: 1,024 (the extract JSON is ~200-600 tokens); thinking: 4,096
THINK_END = ("</think>", "[/THINK]", "<channel|>")  # Qwen3 / Nemotron, Mistral reasoning, Gemma 4: verify per student
THINK_START = ("<think>", "[THINK]", "<|channel>")


def render_user(fmt: str, inp: dict) -> str:
    """The frozen prompt with CLAIM and PAPER filled last (as gateA_methods/build_prompts.render, so paper text cannot inject a
    placeholder)."""
    t = PROMPTS[fmt].read_text(encoding="utf-8")
    assert t.count("{{CLAIM}}") == 1 and t.count("{{PAPER}}") == 1 and "{{RUBRIC}}" not in t
    t = t.replace("{{CLAIM}}", "\u0000CLAIM\u0000").replace("{{PAPER}}", "\u0000PAPER\u0000")
    return t.replace("\u0000CLAIM\u0000", inp["claim_text"]).replace("\u0000PAPER\u0000", inp["paper_text"])


def render_chat(tok, user: str, thinking: str, system: str | None = None) -> str:
    """The model's own chat template. enable_thinking is passed only to templates that read it (Qwen3, Nemotron); a fixed
    system message is used for templates that otherwise insert a dated default (Ministral 3)."""
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    kw = {"enable_thinking": thinking == "on"} if "enable_thinking" in (tok.chat_template or "") else {}
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)


def prompt_opens_think(text: str) -> bool:
    """True when the rendered generation prompt itself opens the reasoning block (Nemotron's template ends on '<think>')."""
    return text.rstrip().endswith(THINK_START)


def visible_part(raw: str, opened_by_prompt: bool = False) -> tuple:
    """(visible text, thinking closed?) : text after the last end-of-thinking marker; an opened, unclosed block -> '' (also
    when the prompt opened it, so the reply carries no start marker)."""
    cut = max((raw.rfind(m) + len(m), m) for m in THINK_END if m in raw) if any(m in raw for m in THINK_END) else None
    if cut:
        return raw[cut[0]:].strip(), True
    if opened_by_prompt or any(m in raw for m in THINK_START):
        return "", False
    return raw.strip(), None


def parse(fmt: str, visible: str):
    k = PM.parse_extract(visible)
    if k[0] != "ok":
        return k
    d = k[1]
    if fmt == "bind":
        exp = None
        for o in reversed(PM.json_objects(visible)):
            if isinstance(o.get("experiment"), dict):
                e = o["experiment"]
                exp = {x: (e.get(x) if isinstance(e.get(x), str) else json.dumps(e.get(x), ensure_ascii=False)) for x in ("location", "assay", "quote")}
                break
        d["_experiment"] = exp
    return ("ok", d)


def line_drug(claim_text: str) -> tuple:
    ln = re.search(r"cell line as written: (.+?)\s+->", claim_text or "")
    dr = re.search(r"drug as written: (.+?)\s+->", claim_text or "")
    return (ln.group(1).strip() if ln else None), (dr.group(1).strip() if dr else None)


def _alnum(s):
    return re.sub(r"[^A-Z0-9]", "", (s or "").upper())


def read_inputs(path: Path, limit: int | None = None) -> list:
    rows = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    ids = [r["episode_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit(f"{path} has duplicate episode_id")
    return rows[:limit] if limit else rows


def run_set(engine, tok, inputs_path: Path, fmt: str = "extract", thinking: str = "off", system: str | None = None,
            limit: int | None = None) -> tuple:
    """-> (one record per claim, batching state)."""
    assert fmt in PROMPTS and thinking in MAX_NEW
    inputs = read_inputs(inputs_path, limit)
    texts = [render_chat(tok, render_user(fmt, r), thinking, system) for r in inputs]
    state = engine.new_state()
    outs = engine.generate(texts, MAX_NEW[thinking], state, keys=[(r["episode_id"], fmt) for r in inputs])
    records = []
    for r, g, text_in in zip(inputs, outs, texts, strict=True):
        visible, closed = visible_part(g["raw"], prompt_opens_think(text_in))
        kind, d = parse(fmt, visible)
        text = r["claim_text"] + "\n" + r["paper_text"]
        rec = {"episode_id": r["episode_id"], "paper": r.get("paper"), "pair_id": r.get("pair_id"), "variant": r.get("variant"),
               "format": fmt, "thinking": thinking, "think_closed": closed, "parse": kind, **{k: g[k] for k in ("new_tokens", "stop", "prompt_tokens")},
               "visible": visible}
        if kind != "ok":
            rec.update(pred="invalid", reasons=[], fields=None)
        else:
            scope, reasons = RM.decide(d)
            qv = {f: PM.quote_verbatim(d["_quotes"].get(f, ""), text) for f in PM.FIELDS}
            stated = {f: d[f] != "not stated" for f in PM.FIELDS}
            rec.update(pred=scope, reasons=reasons, fields={f: d[f] for f in PM.FIELDS}, quotes=d["_quotes"], quote_verbatim=qv, stated=stated)
            if fmt == "bind":
                e = d.get("_experiment")
                ln, dr = line_drug(r["claim_text"])
                eq = (e or {}).get("quote", "")
                rec["experiment"] = e
                rec["experiment_quote_verbatim"] = PM.quote_verbatim(eq, text) if e else None
                rec["experiment_names_line_drug"] = bool(e and ln and dr and _alnum(ln) in _alnum(eq) and _alnum(dr) in _alnum(eq))
        records.append(rec)
    return records, state
