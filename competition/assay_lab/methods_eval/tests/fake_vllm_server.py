"""Fake OpenAI-compatible vLLM server that REPLAYS recorded generations (dry run only; stdlib).

Each request's messages are hashed (methods_eval.core.prompt_sha) and looked up among the recorded prompts:
  first pass  : --p1-prompts (the test's prompts_methods_p1.jsonl)   -> the --p1-gen row with the same id
  retry round : --p2-prompts (the test's prompts_<run>_methods_p2.jsonl) -> the --p2-gen row with the same id
An unknown prompt gets HTTP 404 (never a default reply); a request whose decoding differs from the test's gets HTTP 400.
Reply shape (--mode):
  split : as vLLM with a reasoning parser: content = the recorded `visible` (null when the reasoning never closed and nothing is
          visible), reasoning_content = the recorded `raw`
  raw   : as vLLM without a reasoning parser and skip_special_tokens=false: content = the recorded `raw` (reasoning, '</think>',
          answer, '<|im_end|>'), no reasoning field
usage.completion_tokens = the recorded new_tokens, usage.prompt_tokens = the recorded prompt_tokens, finish_reason = recorded.
/tokenize + /detokenize emulate a template whose generation prompt ends with '<think>\\n' (unless --no-tokenize).
Every chat request is appended to --log as JSON: {sha256, matched_id, n_messages, status}.
Usage: python3 -I -B fake_vllm_server.py --port P --model NAME --seed S --p1-prompts F --p1-gen F --p2-prompts F --p2-gen F
                                         --log FILE [--mode split|raw] [--no-tokenize]"""
import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from methods_eval import core  # noqa: E402

EXPECT = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": 16384, "n": 1, "stream": False,
          "chat_template_kwargs": {"enable_thinking": True}, "skip_special_tokens": False}


def table(prompts, gens):
    by_id = {g["id"]: g for g in core.read_jsonl(gens)}
    out = {}
    for r in core.read_jsonl(prompts):
        if r["id"] in by_id:
            out[core.prompt_sha(r["messages"])] = by_id[r["id"]]
    return out


def make_handler(a, tab, lock):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _log(self, rec):
            with lock, open(a.log, "a") as f:
                f.write(json.dumps(rec) + "\n")

        def do_GET(self):
            if self.path == "/v1/models":
                return self._send(200, {"object": "list", "data": [{"id": a.model, "object": "model"}]})
            self._send(404, {"error": {"message": "not found"}})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode())
            if self.path in ("/tokenize", "/detokenize"):
                if a.no_tokenize:
                    return self._send(404, {"error": {"message": "not found"}})
                if self.path == "/tokenize":
                    return self._send(200, {"tokens": [1, 2, 3], "count": 3, "max_model_len": 32768})
                return self._send(200, {"prompt": "<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\n<think>\n"})
            if self.path != "/v1/chat/completions":
                return self._send(404, {"error": {"message": "not found"}})
            key = core.prompt_sha(body.get("messages"))
            bad = {k: body.get(k) for k, v in EXPECT.items() if body.get(k) != v}
            if body.get("seed") != a.seed:
                bad["seed"] = body.get("seed")
            if body.get("model") != a.model:
                bad["model"] = body.get("model")
            if bad:
                self._log({"sha256": key, "status": 400, "bad": bad})
                return self._send(400, {"error": {"message": f"decoding differs from the test's: {bad}"}})
            g = tab.get(key)
            if g is None:
                self._log({"sha256": key, "status": 404, "n_messages": len(body["messages"])})
                return self._send(404, {"error": {"message": "unknown prompt", "sha256": key}})
            if a.mode == "split":
                content = None if (not g["visible"] and g.get("think_closed") is False) else g["visible"]
                msg = {"role": "assistant", "content": content, "reasoning_content": g["raw"]}
            else:
                msg = {"role": "assistant", "content": g["raw"]}
            self._log({"sha256": key, "status": 200, "matched_id": g["id"], "n_messages": len(body["messages"])})
            self._send(200, {"id": "fake-" + key[:12], "object": "chat.completion", "model": a.model,
                             "choices": [{"index": 0, "message": msg, "finish_reason": g["finish"]}],
                             "usage": {"prompt_tokens": g["prompt_tokens"], "completion_tokens": g["new_tokens"],
                                       "total_tokens": g["prompt_tokens"] + g["new_tokens"]}})
    return H


def main():
    ap = argparse.ArgumentParser()
    for k in ("--model", "--p1-prompts", "--p1-gen", "--p2-prompts", "--p2-gen", "--log"):
        ap.add_argument(k, required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--mode", choices=["split", "raw"], default="split")
    ap.add_argument("--no-tokenize", action="store_true")
    a = ap.parse_args()
    tab = table(a.p1_prompts, a.p1_gen)
    n1 = len(tab)
    tab.update(table(a.p2_prompts, a.p2_gen))
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(a, tab, threading.Lock()))
    print(json.dumps({"fake_server": f"http://127.0.0.1:{a.port}", "mode": a.mode, "p1_prompts": n1, "p2_prompts": len(tab) - n1}),
          file=sys.stderr, flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
