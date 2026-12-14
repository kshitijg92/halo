"""Unit test of server_parity.py against fake /tokenize servers (no model download, no GPU).
Part A (stdlib): a fake tokenizer and three fake servers: 'same' (renders and tokenizes like the offline runner -> every record
  must match), 'bos' (prepends a BOS id -> every record must mismatch), 'nothink' (renders with enable_thinking=False, so the
  template closes the think block -> every record must mismatch; note the Lightning template defaults to thinking ON when the
  kwarg is absent, chat_template.jinja line 12).
Part B (only if `transformers` imports): the REAL Lightning tokenizer from local files (--tokenizer-dir, default
  methods_train/tok/lightning; HF_HUB_OFFLINE=1, nothing is downloaded). The fake server tokenizes through its own code path
  (apply_chat_template text -> tok.encode(add_special_tokens=False), as vLLM's chat tokenization does); 'same' must match
  for every record including the two retry shapes, 'nothink' must not; the tokenizer's all_special_tokens must equal the
  client's strip list, and every prompt must open a <think> block.
Usage: python -I -B tests/test_server_parity.py [--tokenizer-dir DIR]"""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG))
import server_parity as SPY  # noqa: E402
from methods_eval import core, shim  # noqa: E402

TOK_DIR = Path("/workspace/participant/halo-assay-investigator/assay_lab/methods_train/tok/lightning")


class FakeTok:
    chat_template = "{% if enable_thinking %}{% endif %}"
    all_special_tokens = ["<s>", "<|im_end|>", "<unk>"]

    def apply_chat_template(self, msgs, chat_template=None, tokenize=False, add_generation_prompt=True, **kw):
        s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)
        if add_generation_prompt:
            s += "<|im_start|>assistant\n" + ("<think>\n" if kw.get("enable_thinking") else "<think></think>")
        return s

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": ([1] if add_special_tokens else []) + [ord(c) for c in text]}

    def encode(self, text, add_special_tokens=False):
        return self(text, add_special_tokens)["input_ids"]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) if i > 1 else "<s>" for i in ids)


def serve(tok, variant):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            b = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode())
            assert self.path == "/tokenize", self.path
            kw = {"enable_thinking": False} if variant == "nothink" else (b.get("chat_template_kwargs") or {})
            text = tok.apply_chat_template(b["messages"], tokenize=False, add_generation_prompt=b.get("add_generation_prompt", True), **kw)
            ids = tok.encode(text, add_special_tokens=b.get("add_special_tokens", False))
            if variant == "bos":
                ids = [1] + list(ids)
            out = json.dumps({"tokens": list(ids), "count": len(ids), "max_model_len": 32768}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def run_variants(tok, prompts, M, n):
    res = {}
    for v in ("same", "bos", "nothink") if isinstance(tok, FakeTok) else ("same", "nothink"):
        srv, base = serve(tok, v)
        try:
            summ, rows = SPY.run(tok, base, "m", prompts, n, M)
        finally:
            srv.shutdown()
        res[v] = summ
        if v == "same":
            assert summ["n_equal"] == summ["n_records"] == n + 2, summ
            assert any(r["id"].startswith("retry_empty") for r in rows) and any(r["id"].startswith("retry_schema") for r in rows)
        else:
            assert summ["n_equal"] == 0, (v, summ)
            assert all("first_diff" in r for r in rows)
    return res


def main():
    args = sys.argv[1:]
    tok_dir = Path(args[args.index("--tokenizer-dir") + 1]) if "--tokenizer-dir" in args else TOK_DIR
    M = shim.load()
    prompts = core.read_jsonl(PKG / "data/prompts_open.jsonl")
    out = {"part_A_fake_tokenizer": {k: {kk: v[kk] for kk in ("n_records", "n_equal")} for k, v in run_variants(FakeTok(), prompts, M, 5).items()}}
    try:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        from transformers import AutoTokenizer  # noqa: PLC0415
    except ImportError:
        out["part_B_real_tokenizer"] = "skipped: transformers not importable"
    else:
        if not (tok_dir / "tokenizer_config.json").exists():
            out["part_B_real_tokenizer"] = f"skipped: no tokenizer files at {tok_dir}"
            print(json.dumps({"test_server_parity": "pass", **out}))
            return
        tok = AutoTokenizer.from_pretrained(str(tok_dir))
        r = run_variants(tok, prompts, M, 8)
        s = r["same"]
        assert s["special_tokens_match"] and s["template_kwargs"] == {"enable_thinking": True} and s["prompts_opening_think"] == s["n_records"], s
        out["part_B_real_tokenizer"] = {"tokenizer_dir": str(tok_dir), **{k: {kk: v[kk] for kk in ("n_records", "n_equal")} for k, v in r.items()},
                                        "special_tokens": s["special_tokens"], "special_tokens_match": s["special_tokens_match"],
                                        "template_kwargs": s["template_kwargs"], "prompts_opening_think": s["prompts_opening_think"]}
    print(json.dumps({"test_server_parity": "pass", **out}))


if __name__ == "__main__":
    main()
