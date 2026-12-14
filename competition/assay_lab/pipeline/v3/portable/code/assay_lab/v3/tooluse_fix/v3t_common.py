"""Shared V3T helpers (local, CPU): the native Qwen3 tools render, the system-block slice and the chat.jinja row render.

How a rehearsal row reaches Halo unchanged (V3's recipe is not touched): Halo renders every row with overnight_assay/chat.jinja
(force_chat_template, conversation_field messages, no tools_field), which writes '<|im_start|>{role}\\n' + content + '<|im_end|>\\n' per
message and puts the empty think block in front of assistant content. Qwen3's native template with tools=functions and no system
message writes '<|im_start|>system\\n' + TOOLS_BLOCK + '<|im_end|>\\n' and then the user turn the same way. So a row
  [{"role": "system", "content": TOOLS_BLOCK}, {"role": "user", "content": query}, {"role": "assistant", "content": target}]
renders under chat.jinja to exactly native_prompt + target + '<|im_end|>\\n', where TOOLS_BLOCK is sliced out of the native render (not
rebuilt by hand). check_item() asserts this for every item."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # PORTABLE (path): <root>/assay_lab/v3/tooluse_fix/v3t_common.py
TOKDIR = ROOT / "day1_tests/assay_v2/hf/qwen3-8b"
CHAT_JINJA = ROOT / "overnight_assay/chat.jinja"
TOK_SHA = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"      # = v3/train/tokens.py TOK_SHA
TOKCFG_SHA = "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101"   # = v3/train/tokens.py TOKCFG_SHA
THINK_OFF = "<think>\n\n</think>\n\n"
GEN_PROMPT = "<|im_start|>assistant\n" + THINK_OFF   # chat.jinja's generation prompt = Halo's assistant_message_template
SYS_OPEN = "<|im_start|>system\n"
END = "<|im_end|>\n"


def sha_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_tok():
    from transformers import AutoTokenizer
    assert sha_file(TOKDIR / "tokenizer.json") == TOK_SHA and sha_file(TOKDIR / "tokenizer_config.json") == TOKCFG_SHA
    tok = AutoTokenizer.from_pretrained(str(TOKDIR))
    assert tok("", add_special_tokens=True)["input_ids"] == []
    return tok


def native_prompt(tok, item):
    return tok.apply_chat_template(item["messages"], tools=item["functions"], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def chat_jinja_render(msgs, add_generation_prompt=False):
    """String-level overnight_assay/chat.jinja (same as assay_lab/v3/envs/_common.py; checked against the jinja render per item)."""
    out = []
    for m in msgs:
        out.append(f"<|im_start|>{m['role']}\n")
        if m["role"] == "assistant":
            out.append(THINK_OFF)
        out.append(m["content"] + END)
    if add_generation_prompt:
        out.append(GEN_PROMPT)
    return "".join(out)


def tools_block(native, query):
    """Slice the system content out of the native render and check the rest of the prompt is the plain user turn."""
    assert native.startswith(SYS_OPEN), "native render does not open with a system turn"
    user_part = "<|im_start|>user\n" + query + END + GEN_PROMPT
    assert native.endswith(END + user_part), "native render does not end with the plain user turn + generation prompt"
    block = native[len(SYS_OPEN):len(native) - len(END + user_part)]
    assert block.startswith("# Tools\n\n") and "<tools>" in block and block.endswith("</tool_call>")
    return block


def row_messages(block, query, target=None):
    msgs = [{"role": "system", "content": block}, {"role": "user", "content": query}]
    if target is not None:
        msgs.append({"role": "assistant", "content": target})
    return msgs


def check_item(tok, chat_template, item):
    """Return (native_prompt, tools_block). Asserts chat.jinja(system=block, user=query) + generation prompt == native prompt, both at
    string level and through the HF jinja render with chat.jinja."""
    q = item["messages"][0]["content"]
    assert [m["role"] for m in item["messages"]] == ["user"]
    native = native_prompt(tok, item)
    block = tools_block(native, q)
    msgs = row_messages(block, q)
    assert chat_jinja_render(msgs, add_generation_prompt=True) == native
    assert tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, chat_template=chat_template) == native
    for f in item["functions"]:
        assert f["name"] in block
    return native, block


def halo():
    """V3's validated reproduction of Halo 1.3.0's row tokenisation and completion-only labels (assay_lab/v3/train/tokens.py Halo class:
    chat.jinja render, tokenizer(text, add_special_tokens=False), spans from each marker GEN_PROMPT to the first <|im_end|>, marker
    included; validated on 32/32 examples of Halo's in-container collator dump of JM's rows)."""
    import sys
    sys.path.insert(0, str(ROOT / "assay_lab/v3/train"))
    import tokens
    return tokens.Halo()


def roundtrip(H, item, target):
    """Training row for one kept item and the proof that its training tokens are the eval prompt tokens + base's own generated tokens +
    <|im_end|> (+ the template's trailing newline, which carries no loss), with loss exactly on marker + generated tokens + <|im_end|>.
    Returns (row_messages, report dict); report["ok"] is False with a reason when any equality fails."""
    tok = H.tok
    q = item["messages"][0]["content"]
    native = target["prompt_text"]          # the container's render: the prompt the target was generated under (authoritative)
    rep = {"ok": False, "local_render_equal": native_prompt(tok, item) == native}   # cross-check only
    if sha_text(native) != target["prompt_sha256"]:
        rep["reason"] = "prompt_text_sha_mismatch"
        return None, rep
    block = tools_block(native, q)
    msgs = row_messages(block, q, target["raw"])
    text, ids = H.encode(msgs)
    if text != native + target["raw"] + END or text != chat_jinja_render(msgs):
        rep["reason"] = "render_differs"
        return None, rep
    p_ids = tok(native, add_special_tokens=False)["input_ids"]
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    nl = tok("\n", add_special_tokens=False)["input_ids"]
    if len(p_ids) != target["n_prompt"]:
        rep["reason"] = "prompt_token_count_differs_from_generation"
        return None, rep
    if target["eos_id"] != im_end:
        rep["reason"] = "eos_not_im_end"
        return None, rep
    if ids != p_ids + list(target["gen_ids"]) + [im_end] + nl:
        rep["reason"] = "retokenised_ids_differ_from_prompt_plus_generated"
        return None, rep
    lab, spans = H.labels(ids)
    m = len(H.marker)
    trained = [x for x in lab if x != -100]
    if len(spans) != 1 or spans[0] != (len(p_ids) - m, len(p_ids) + len(target["gen_ids"])) \
            or trained != H.marker + list(target["gen_ids"]) + [im_end] or p_ids[-m:] != H.marker:
        rep["reason"] = "label_span_differs"
        return None, rep
    rep.update(ok=True, row_tokens=len(ids), trained_tokens=len(trained), prompt_tokens=len(p_ids))
    return msgs, rep
