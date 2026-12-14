"""Shared helpers for the V3 family adapters (W8). Stdlib only, so the adapters and the SFT renderer run on system python3 -I -B.

- installs the V3 path guard (v3/guard.py) before anything reads data;
- sha256 pins of the frozen code every adapter imports read-only (asserted at import time by the adapter that uses it);
- chat-template renderers at the string level: overnight_assay/chat.jinja (Halo's forced template, the growth/v2/kill eval template)
  and the Qwen3-8B HF template (CP eval), the latter taken from W3's cp/sft_render.py (imported, not re-implemented);
- canonical action serialisation (one serializer per family, used for both SFT targets and the eval history);
- cluster ids for the cluster bootstrap, row de-duplication keys, sha helpers.
"""
import sys
sys.dont_write_bytecode = True
V3 = str(__import__("pathlib").Path(__file__).resolve().parents[1])  # PORTABLE (path)
if V3 not in sys.path:
    sys.path.insert(0, V3)
import guard  # noqa: E402
guard.install()

import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(V3).parents[1]  # PORTABLE (path)
LAB = ROOT / "assay_lab"
V3P = Path(V3)
G = ROOT / "overnight_assay/growth_stage0"
CHAT_JINJA = ROOT / "overnight_assay/chat.jinja"
CP_CODE = LAB / "cellpainting/code"
CP_WORK = V3P / "cp/work"
V2_CODE = LAB / "v2/code"
KILL_CODE = LAB / "v2/kill/code"
TOKDIR = ROOT / "day1_tests/assay_v2/hf/qwen3-8b"

# Frozen code (read-only imports). Every adapter asserts the pins of the files it imports.
PINS = {
    "overnight_assay/growth_stage0/growth.py": "1ab33e1ea8bb504f1bdf8c916fea2924f05e7526d6d425b648318980fc8b2235",
    "overnight_assay/growth_stage0/model_dev.py": "29fbb86dc846860c30ce7ba667d204ceb1286c3706a7e91550d49215074e7278",
    "overnight_assay/chat.jinja": "ff1dfe032d83b7d60d8cd1c57845c29146134e79ec76cda22b502b04593bd553",
    "assay_lab/cellpainting/code/env.py": "510dc8cee1a15976e62ba3ac0e176c7267c090880041f0edf36a31e2aa092c13",
    "assay_lab/cellpainting/code/menu.py": "15784624c2223376328f80dde8fdbea16967b65e5d1841f65c30dbbb35982a0d",
    "assay_lab/cellpainting/code/run_base.py": "7bd82059db169616331e7a27b1b3ae2400d8b3bbd3953eeed2525bda4fc4a64d",
    "assay_lab/eval/growth_base/run_growth_base.py": "90491169aacbc87f58fb13dc39c9568f1b4447ffb23392f59db6eaa381a365b1",
    "assay_lab/eval/runner/loaders.py": "81e9afb9e27833d73873253c0521a4451e078504f90e41147aef3ad013688dab",
    "assay_lab/modal/compat.py": "1e212d2c66a3101693b67fdab1a562640a81c64e48c3e48beb547f2ab412bbe1",
    "assay_lab/modal/eval_v2sft.py": "68d3bba0dc6b946e45c5f7dddfa5e27ad2dbcfcfd1d675a5e4d015a2ed447788",
    "assay_lab/v2/code/engine.py": "9113fca06832c91aec5903380bc8ec1420370def3e67b085c54ee6497c1f25f9",
    "assay_lab/v2/kill/code/kengine.py": "0d200c63ebe24748a3110597b9e9264dc4cafb881ae719edaab3e876acb8346e",
    "assay_lab/v2/kill/code/engine.py": "9113fca06832c91aec5903380bc8ec1420370def3e67b085c54ee6497c1f25f9",
}
# W3's CP renderer is a builder file (may be revised by W3): its sha is recorded in every output, not asserted.
CP_SFT_RENDER = V3P / "cp/sft_render.py"

GEN_PROMPT = "<|im_start|>assistant\n<think>\n\n</think>\n\n"   # = chat.jinja's generation prompt = Halo's assistant_message_template
END = "<|im_end|>\n"


def file_sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def text_sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def check_pins(*rels):
    for rel in rels:
        got = file_sha(ROOT / rel)
        assert got == PINS[rel], f"frozen file changed: {rel} {got[:12]} != {PINS[rel][:12]}"


def compact(o) -> str:
    return json.dumps(o, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def load_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


# ---------------- templates (string level) ----------------
def chat_jinja_render(msgs, add_generation_prompt=False) -> str:
    """overnight_assay/chat.jinja, string level (checked against the jinja2/HF render in train/tokens.py)."""
    out = []
    for m in msgs:
        out.append(f"<|im_start|>{m['role']}\n")
        if m["role"] == "assistant":
            out.append("<think>\n\n</think>\n\n")
        out.append(m["content"] + END)
    if add_generation_prompt:
        out.append(GEN_PROMPT)
    return "".join(out)


_W3 = None


def w3_render():
    """W3's cp/sft_render.py (Qwen3 template port, cp_runner message logic, single-turn row construction), imported read-only."""
    global _W3
    if _W3 is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("v3_cp_sft_render", CP_SFT_RENDER)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _W3 = mod
    return _W3


def qwen3_render(msgs, add_generation_prompt=True) -> str:
    """Qwen3-8B's own chat template (enable_thinking=False) for user/assistant string messages: W3's port (checked against HF in tokens.py)."""
    return w3_render().qwen3_render(msgs, add_generation_prompt=add_generation_prompt, enable_thinking=False)


# ---------------- canonical actions ----------------
_ACT_ORDER = ["action", "target", "name", "args", "verdict", "evidence", "note"]
_ARG_ORDER = ["where", "by", "column", "a", "b", "section", "ref", "acquisition_a", "acquisition_b", "acquisition"]
_EV_ORDER = ["ref", "field", "value"]


def _ordered(d: dict, order) -> dict:
    keys = [k for k in order if k in d] + [k for k in d if k not in order]
    return {k: d[k] for k in keys}


def canon_engine_action(a: dict) -> dict:
    """v2/kill reply-format key order (the prompt's own menu and reply format): action, target|name, args, verdict, evidence[ref, field,
    value], note; args: where, by, column, a/b {where, column}, section. Filter contents keep the builder's order."""
    a = _ordered(a, _ACT_ORDER)
    if isinstance(a.get("args"), dict):
        args = _ordered(a["args"], _ARG_ORDER)
        for side in ("a", "b"):
            if isinstance(args.get(side), dict):
                args[side] = _ordered(args[side], _ARG_ORDER)
        a["args"] = args
    if isinstance(a.get("evidence"), list):
        a["evidence"] = [_ordered(e, _EV_ORDER) if isinstance(e, dict) else e for e in a["evidence"]]
    return a


def canon_growth_action(a: dict) -> dict:
    """growth: the key order of JM's targets (baselines.next_action): control {action, name, args{ref}}; verdict {action, verdict,
    evidence[{ref, field, value}]}."""
    return canon_engine_action(a)


# ---------------- clusters, keys ----------------
def cluster_id(ep) -> str:
    """Cluster for the cluster bootstrap. hidden.cluster when the builder set one (growth); CP: the physical plates (sorted cp_barcode
    units); v2/kill: hidden.cluster if present, else the sorted cell lines the episode touches (lab-qualified)."""
    h = ep.get("hidden") or {}
    if h.get("cluster"):
        return f"{ep['family']}:{h['cluster']}"
    units = ep.get("units") or []
    if ep["family"] == "cp":
        bc = sorted({u["value"] for u in units if u.get("type") == "cp_barcode"})
        return "cp:" + "+".join(bc)
    lines = sorted({f"{u.get('lab', '')}/{u['value']}" for u in units if u.get("type") == "cell_line"})
    return f"{ep['family']}:" + "+".join(lines)


def row_key(messages) -> str:
    """Exact-duplicate key of one training row: every message's role and content (prompt and target together)."""
    return text_sha("\x1e".join(m["role"] + "\x1f" + m["content"] for m in messages))


def string_ids(ep) -> list:
    """Registry string ids the episode's rendering uses (claim_render, plus v2 'strings' / kill 'strings_render' lists)."""
    out = []

    def walk(cr):
        if isinstance(cr, dict):
            if "string_id" in cr:
                out.append(cr["string_id"])
            for v in cr.get("parts", []) if isinstance(cr.get("parts"), list) else []:
                walk(v)
        elif isinstance(cr, list):
            for v in cr:
                walk(v)
    walk(ep.get("claim_render"))
    for s in ep.get("strings") or []:
        out.append(s if isinstance(s, str) else s.get("string_id"))
    for s in ep.get("strings_render") or []:
        out.append(s.get("string_id") if isinstance(s, dict) else s)
    seen, uniq = set(), []
    for s in out:
        if s and s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq
