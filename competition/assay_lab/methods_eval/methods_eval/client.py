"""OpenAI-compatible client for a vLLM server (stdlib urllib only) that turns each reply into a run_gen_student.py-schema row.

Request (per prompt): POST {server}/v1/chat/completions with the test's decoding
  temperature 0.6, top_p 0.95, top_k 20 (vLLM extension), max_tokens 16384, seed --seed, n 1,
  chat_template_kwargs {"enable_thinking": true}  (the offline runner passed enable_thinking=True to the model's own template),
  skip_special_tokens false, spaces_between_special_tokens false (the offline runner decoded with skip_special_tokens=False),
  repetition_penalty 1.0, presence_penalty 0.0, frequency_penalty 0.0, min_p 0.0 (vLLM SamplingParams defaults, sent explicitly so a
  model generation_config.json cannot change them on the server).
Visible reply (the only text that is parsed), as run_gen_student.py:
  * server WITHOUT a reasoning parser (the README launch line): message.content is the whole generation; visible = the vendored
    run_gen_student.visible_part(content, opened_by_prompt) -> text after the last '</think>', '' if the block the prompt opened
    never closed;
  * server WITH a reasoning parser (message.reasoning_content / message.reasoning present): visible = content after its last
    '</think>' if any, else content; '' when content is null (reasoning never closed).
  Then the offline runner's special-token strings (Lightning tokenizer's all_special_tokens) are removed and the text stripped.
max_tokens: if the server refuses 16384 because prompt + 16384 exceeds its context, the prompt is counted with /tokenize and the
request is resent once with min(16384, max_model_len - prompt_tokens) (the offline runner's cap)."""
import http.client
import json
import os
import time
import urllib.error
import urllib.request

from . import core

# tokenizer.all_special_tokens of nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 (tokenizer_config.json: bos <s>, eos/pad
# <|im_end|>, unk <unk>); server_parity.py re-checks this list against the served model's tokenizer.
SPECIAL_TOKENS = ("<s>", "<|im_end|>", "<unk>")


class ServerError(RuntimeError):
    pass


def base_url(u):
    u = (u or "").strip().rstrip("/")
    if not u:
        raise ServerError("no server URL (pass --server-url or set VLLM_SERVER_URL)")
    return u[:-3] if u.endswith("/v1") else u


def post_json(url, body, timeout, retries=4, headers=None, log=lambda *a: None):
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    h = {"Content-Type": "application/json", "User-Agent": core.UA, **(headers or {})}
    for att in range(retries + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=h), timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            msg = e.read()[:3000].decode("utf-8", "replace")
            if e.code in (429, 500, 502, 503, 504) and att < retries:
                log(f"[client] HTTP {e.code}; retry {att + 1}/{retries}")
                time.sleep(min(60, 5 * 2 ** att))
                continue
            raise ServerError(f"HTTP {e.code} from {url}: {msg}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, OSError) as e:
            if att < retries:
                log(f"[client] {type(e).__name__}: {e}; retry {att + 1}/{retries}")
                time.sleep(min(60, 5 * 2 ** att))
                continue
            raise ServerError(f"{type(e).__name__} talking to {url}: {e}") from None
    raise ServerError("unreachable")


def get_json(url, timeout=60, headers=None):
    h = {"User-Agent": core.UA, **(headers or {})}
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def visible_from_message(msg, opened_by_prompt, visible_part, think_end=("</think>",)):
    """(visible, raw, think_closed, server_mode) from one chat.completion message, per the module docstring."""
    content = msg.get("content")
    reasoning = msg.get("reasoning_content")
    if reasoning is None:
        reasoning = msg.get("reasoning")
    if reasoning is not None:
        mode = "split"
        raw = reasoning + ("</think>" + content if content is not None else "")
        if content is None:
            vis, closed = "", False
        else:
            vis, closed, _ = visible_part(content, False)
            closed = True
    else:
        mode = "raw"
        raw = content or ""
        vis, closed, _ = visible_part(raw, opened_by_prompt)
    for sp in SPECIAL_TOKENS:
        if sp not in think_end:
            vis = vis.replace(sp, "")
    return vis.strip(), raw, closed, mode


class Client:
    def __init__(self, server_url, model, seed, visible_part, timeout=7200, max_model_len=core.MAX_MODEL_LEN, log=lambda *a: None):
        self.base = base_url(server_url)
        self.model, self.seed, self.timeout, self.max_model_len, self.log = model, seed, timeout, max_model_len, log
        self.visible_part = visible_part
        key = os.environ.get("VLLM_API_KEY")       # optional, for a server started with --api-key; never logged
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.opened_by_prompt = True

    def body(self, messages, max_tokens=None):
        return {"model": self.model, "messages": messages, "n": 1, "stream": False,
                "temperature": core.DECODING["temperature"], "top_p": core.DECODING["top_p"], "top_k": core.DECODING["top_k"],
                "max_tokens": max_tokens or core.DECODING["max_tokens"], "seed": self.seed,
                "chat_template_kwargs": {"enable_thinking": True},
                "skip_special_tokens": False, "spaces_between_special_tokens": False,
                "repetition_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0, "min_p": 0.0}

    def tokenize_chat(self, messages, return_token_strs=False):
        b = {"model": self.model, "messages": messages, "add_generation_prompt": True,
             "chat_template_kwargs": {"enable_thinking": True}, "add_special_tokens": False}
        if return_token_strs:
            b["return_token_strs"] = True
        return post_json(self.base + "/tokenize", b, 300, retries=2, headers=self.headers, log=self.log)

    def served_models(self):
        try:
            return [m.get("id") for m in get_json(self.base + "/v1/models", headers=self.headers).get("data", [])]
        except Exception as e:  # noqa: BLE001
            raise ServerError(f"cannot list models at {self.base}/v1/models: {type(e).__name__}: {e}") from None

    def detect_prompt_opens_think(self, messages):
        """Does the served chat template's generation prompt end inside an opened <think> block (Nemotron: '<think>\\n')?
        /tokenize then /detokenize; if either endpoint is unavailable, assume yes (the Lightning template does)."""
        try:
            toks = self.tokenize_chat(messages)["tokens"]
            text = post_json(self.base + "/detokenize", {"model": self.model, "tokens": toks}, 300, retries=2,
                             headers=self.headers)["prompt"]
            self.opened_by_prompt = text.rstrip().endswith(("<think>", "[THINK]", "<|channel>"))
            return {"opened_by_prompt": self.opened_by_prompt, "how": "tokenize+detokenize", "prompt_tail": text[-40:]}
        except (ServerError, KeyError, TypeError) as e:
            self.opened_by_prompt = True
            return {"opened_by_prompt": True, "how": f"assumed (tokenize/detokenize unavailable: {str(e)[:120]})"}

    def chat(self, messages):
        url = self.base + "/v1/chat/completions"
        try:
            resp = post_json(url, self.body(messages), self.timeout, headers=self.headers, log=self.log)
        except ServerError as e:
            s = str(e).lower()
            if "http 400" not in s or not any(w in s for w in ("context", "max_tokens", "maximum", "too long")):
                raise
            n = self.tokenize_chat(messages)["count"]
            cap = max(1, min(core.DECODING["max_tokens"], self.max_model_len - n))
            self.log(f"[client] context cap: prompt {n} tokens -> max_tokens {cap}")
            resp = post_json(url, self.body(messages, cap), self.timeout, headers=self.headers, log=self.log)
        ch = resp["choices"][0]
        vis, raw, closed, mode = visible_from_message(ch["message"], self.opened_by_prompt, self.visible_part)
        u = resp.get("usage") or {}
        return {"visible": vis, "raw": raw, "think_closed": closed, "new_tokens": u.get("completion_tokens"),
                "finish": ch.get("finish_reason"), "prompt_tokens": u.get("prompt_tokens"), "server_mode": mode}
