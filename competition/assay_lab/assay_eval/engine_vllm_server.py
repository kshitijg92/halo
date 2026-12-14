"""vLLM server engine (``--engine vllm-server``): a client for a vLLM server that runs in its own image (README, "Engines").

Each rendered prompt goes to ``/v1/completions`` as token ids, never through the chat route, so the server's chat template
and tokenizer play no part. Decoding is greedy with every sampling field stated, because the server fills an omitted field
from the model's generation_config.json. The returned token ids are cut at the first end-of-turn id and decoded here, as the
HF engine decodes. The client needs the tokenizer and the standard library, no GPU and no install.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import transformers

from .generation import truncate_at_eos

RETRIES = 3          # connection errors, 429 and 5xx only; greedy makes a repeated request return the same tokens
REQUEST_TIMEOUT = 600


class VLLMServerEngine:
    name = "vllm-server"

    def __init__(self, tok, url: str, served_model: str, adapter: bool, concurrency: int, wait_s: float, api_key: str | None = None):
        if concurrency < 1:
            raise SystemExit("--vllm-server-concurrency must be at least 1")
        p = urllib.parse.urlsplit(url.strip())
        if p.scheme not in ("http", "https") or not p.hostname:
            raise SystemExit(f"VLLM_SERVER_URL {url!r} is not an http(s) URL such as http://vllm:8000")
        path = p.path.rstrip("/")
        path = path[:-3] if path.endswith("/v1") else path  # the OpenAI base URL form is accepted too
        netloc = p.hostname + (f":{p.port}" if p.port else "")  # credentials in the URL are neither sent nor recorded
        self.base = urllib.parse.urlunsplit((p.scheme, netloc, path, "", ""))
        self.headers = {"Content-Type": "application/json"} | ({"Authorization": f"Bearer {api_key}"} if api_key else {})
        self.tok, self.model, self.concurrency = tok, served_model, concurrency
        self.eos_ids = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
        waited = self._wait_health(wait_s)
        version = self._call("GET", "/version").get("version")
        cards = [{k: c.get(k) for k in ("id", "root", "parent", "max_model_len")} for c in self._call("GET", "/v1/models").get("data", [])]
        card = next((c for c in cards if c["id"] == served_model), None)
        if card is None:
            raise SystemExit(f"{self.base}/v1/models does not serve {served_model!r} (it serves {[c['id'] for c in cards]}); "
                             "name it with --vllm-server-model or in the launch line (README, 'Engines')")
        if bool(card["parent"]) != adapter:
            raise SystemExit(f"{served_model!r} is served as {'a LoRA on ' + card['parent'] if card['parent'] else 'a base model'}, "
                             f"but --model resolved to {'an adapter' if adapter else 'a base model'}")
        self.info = {"engine": self.name, "url": self.base, "served_model": served_model, "concurrency": concurrency,
                     "server_version": version, "server_models": cards, "health_wait_seconds": waited,
                     "transformers": transformers.__version__,
                     "request": {"route": "/v1/completions", "prompt": "token ids", "temperature": 0.0, "top_p": 1.0, "top_k": 0,
                                 "min_p": 0.0, "repetition_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0,
                                 "stop_token_ids": self.eos_ids, "return_token_ids": True}}

    def _call(self, method: str, route: str, body: dict | None = None, timeout: float = 30) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        for attempt in range(RETRIES + 1):
            req = urllib.request.Request(self.base + route, data=data, method=method, headers=self.headers)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                if (e.code != 429 and e.code < 500) or attempt == RETRIES:
                    raise SystemExit(f"{method} {self.base}{route}: HTTP {e.code}: {e.read()[:500].decode(errors='replace')}") from None
            except (urllib.error.URLError, OSError) as e:
                if attempt == RETRIES:
                    raise SystemExit(f"{method} {self.base}{route}: {e}") from None
            time.sleep(2 ** (attempt + 1))
        raise AssertionError("unreachable")

    def _wait_health(self, wait_s: float) -> float:
        t = time.time()
        while True:
            try:
                with urllib.request.urlopen(urllib.request.Request(self.base + "/health", headers=self.headers), timeout=10) as r:
                    if r.status == 200:
                        return round(time.time() - t, 1)
            except (urllib.error.URLError, OSError):
                pass
            if time.time() - t > wait_s:
                raise SystemExit(f"{self.base}/health did not answer 200 within {wait_s:.0f} s")
            time.sleep(5)

    def new_state(self) -> dict:
        return {"calls": 0, "requests": 0}

    def _complete(self, ids: list, max_new: int) -> dict:
        body = {"model": self.model, "prompt": ids, "max_tokens": max_new, "n": 1, "temperature": 0.0, "top_p": 1.0, "top_k": 0,
                "min_p": 0.0, "repetition_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0,
                "stop_token_ids": self.eos_ids, "return_token_ids": True, "stream": False}  # top_k 0 is off, as Halo's client sends it
        return self._call("POST", "/v1/completions", body, timeout=REQUEST_TIMEOUT)

    def generate(self, texts: list, max_new: int, state: dict, keys: list | None = None) -> list:
        """Greedy continuations of rendered prompts, in input order: at most ``concurrency`` requests in flight, sent in
        input order. Tokenizing and decoding stay on this thread."""
        prompts = [self.tok(t, add_special_tokens=False)["input_ids"] for t in texts]
        with ThreadPoolExecutor(max_workers=min(self.concurrency, len(prompts)) or 1) as pool:
            replies = list(pool.map(lambda ids: self._complete(ids, max_new), prompts))
        state["calls"] += 1
        state["requests"] += len(prompts)
        out = []
        for ids_in, rep in zip(prompts, replies, strict=True):
            c = rep["choices"][0]
            if c.get("token_ids") is None:
                raise SystemExit(f"{self.base} returned no token_ids although the request set return_token_ids: serve with a "
                                 "vLLM that honours it (Halo's vLLM image does); text is never re-tokenized")
            if c.get("finish_reason") not in ("stop", "length") or len(c["token_ids"]) > max_new:
                raise SystemExit(f"unexpected completion: finish_reason {c.get('finish_reason')!r}, {len(c['token_ids'])} tokens")
            used = (rep.get("usage") or {}).get("prompt_tokens")
            if used is not None and used != len(ids_in):
                raise SystemExit(f"server counted {used} prompt tokens for a prompt of {len(ids_in)}")
            ids, n_new, stop = truncate_at_eos(list(c["token_ids"]), self.eos_ids)
            if stop == "length" and c["finish_reason"] == "stop":  # stop id not echoed in token_ids: count it as HF does
                stop, n_new = "eos", n_new + 1
            out.append({"raw": self.tok.decode(ids, skip_special_tokens=True), "new_tokens": n_new, "stop": stop,
                        "prompt_tokens": len(ids_in), "batch_size": len(texts)})
        return out
