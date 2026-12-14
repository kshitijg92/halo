"""Mechanics probe inside the Halo image (no dev data): transformers version, apply_chat_template return types, Qwen3 chat-template hash,
the CP single-turn row identity check from cellpainting/sft/README.md (row index 2 -> 2,092 tokens, six <|im_start|>, six <|im_end|>,
sha256(json.dumps(ids)) = c04bbb25...), the compat shim, and growth/CP/joint token-length preflight under chat.jinja."""
import hashlib, json, sys
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/modal")
import transformers
from transformers import AutoTokenizer

R = "/workspace/participant/halo-assay-investigator"
tok = AutoTokenizer.from_pretrained("/vol/qwen3-8b")
out = {"transformers": transformers.__version__}
out["qwen_template_sha"] = hashlib.sha256(tok.chat_template.encode()).hexdigest()
msgs = [{"role": "user", "content": "hi"}]
r = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)
out["act_tokenize_true_type"] = type(r).__name__
out["act_len_raw"] = len(r)
from compat import _compat  # noqa: E402
t2 = _compat(AutoTokenizer.from_pretrained("/vol/qwen3-8b"))
r2 = t2.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)
out["shim_type"], out["shim_len"] = type(r2).__name__, len(r2)
out["shim_text_same"] = t2.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False) == \
    tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
chat = open(f"{R}/overnight_assay/chat.jinja").read()
ct = AutoTokenizer.from_pretrained("/vol/qwen3-8b"); ct.chat_template = chat
rows = [json.loads(l) for l in open(f"{R}/assay_lab/cellpainting/sft/sft_singleturn.jsonl")]
text = ct.apply_chat_template(rows[2]["messages"], tokenize=False)
ids = ct(text, add_special_tokens=False)["input_ids"]
out["cp_row2"] = {"n": len(ids), "im_start": ids.count(151644), "im_end": ids.count(151645),
                  "sha_ok": hashlib.sha256(json.dumps(ids).encode()).hexdigest() == "c04bbb254bcbb1806f0af4589f4e6201e690471f81f5478dc757942794fa8b56"}


def lens(path):
    L = []
    for l in open(path):
        m = json.loads(l)["messages"]
        L.append(len(ct(ct.apply_chat_template(m, tokenize=False), add_special_tokens=False)["input_ids"]))
    return {"rows": len(L), "max": max(L), "over_1024": sum(x > 1024 for x in L), "over_3072": sum(x > 3072 for x in L)}
out["growth_len"] = lens(f"{R}/overnight_assay/growth_stage0/train/sft.jsonl")
out["cp_len"] = lens(f"{R}/assay_lab/cellpainting/sft/sft_singleturn.jsonl")
print("PROBE", json.dumps(out), flush=True)
