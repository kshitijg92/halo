"""Shared helpers: JSONL I/O, the canonical JSON form of a prompt and its sha256, fixed constants. Stdlib only.

Canonical JSON of a prompt (used for every prompt hash in data/, open and NC alike):
    json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
where messages is the chat list sent to /v1/chat/completions, e.g. [{"role": "user", "content": "..."}]."""
import hashlib
import json
from pathlib import Path

UA = "batch-client/1.0"
OPEN_LICENCES = ("cc-by", "cc0")
LABEL_WORD = {"in_scope": "yes", "out_of_scope": "no"}           # matches_reference_conditions
WORD_LABEL = {v: k for k, v in LABEL_WORD.items()}
DATA_FILES = ("claims.jsonl", "prompts_open.jsonl", "nc_claims.jsonl")
# decoding of the one-time test (TEST_PROTOCOL.md section 1, r3's run-3 val spec)
DECODING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": 16384}
MAX_MODEL_LEN = 32768                                              # run_gen_student.py default; offline cap = min(16384, 32768 - prompt)
B, BOOT_SEED = 10000, 20261208                                     # score_run1.py / score_test.py


def read_jsonl(p):
    """Split on '\n' only (str.splitlines would also split inside a JSON string holding a raw U+2028 / U+2029 / U+0085)."""
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").split("\n") if x.strip()]


def write_jsonl(p, rows, ascii=False):
    """ascii=True escapes every non-ASCII character, so the vendored common_m.read (str.splitlines) can read the file back
    whatever a model reply contains; run_eval.py uses it for every file the vendored code reads."""
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=ascii) + "\n")


def canon_json(messages):
    return json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def prompt_sha(messages):
    return hashlib.sha256(canon_json(messages)).hexdigest()


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
