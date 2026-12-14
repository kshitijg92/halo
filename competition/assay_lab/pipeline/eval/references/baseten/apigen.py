"""API generator for the reference panel (Claude, 2026-12-05): one chat-completions client per model, plus thin adapters that plug it
into the EXISTING episode loops without changing their prompts, parsers or scorers.

Client.complete(messages, tag): builds the request from the messages the loop produced (nothing else: no case id, hidden field or
oracle is ever added), reserves in the provider ledger, sends through the transport (the Modal function, or a no-network fake for
preflights), settles from the returned usage, and returns:
  content   = message.content (the VISIBLE reply; None -> ""), the only text the loops ever see;
  reasoning = message.reasoning_content (or .reasoning) plain text, stored because these are open-weight models; never parsed.
Request body (fixed): model, messages, max_tokens = cap (16,384; the smoke ran 8,192), temperature 0, reasoning_effort "high", seed (per request:
  int(sha256("baseten-panel-2026-12-05|" + canonical JSON of the messages)[:8], 16) % 1,000,000 + 1, so the same prompt gets the same
  seed on every path and for every model). Whether each setting is honoured is measured in the smoke (smoke.py) and recorded.
Retries: 429 / 529 (released) and 408 / 5xx / transport errors (hold kept) with exponential backoff; never on content.
Pacing per model: request starts spaced at 60 / RPM, a TPM window, and at most max_inflight requests in flight; limits are adopted
from the x-ratelimit-* response headers when the provider sends them.

Adapters:
  growth_generate  -> model_dev.run_batch's generate(list of [system, user]) -> list of reply strings   (GH-I via growth_adapter.rollout)
  msgs_generate    -> the v2/kill adapters' rollout generate(list of message lists) -> list of replies   (_engine.Fam.rollout)
  HandleTok + Engine -> submission assay_eval growth_runner.run_layout / cp_runner.run_set: the runner renders each prompt through
                      tok.apply_chat_template; HandleTok returns the message list itself (JSON with a marker) instead of a template
                      string, and Engine.generate maps it back to the messages and calls the API. The runners' code is unchanged.
"""
import json
import random
import re
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

from ledger import BudgetStop, Ledger, dump, sha

SEED_SALT = "baseten-panel-2026-12-05|"
HANDLE = "\x00API_MESSAGES\x00"
THINK_TAG = re.compile(r"</?think>")


class InfraFailure(RuntimeError):
    pass


def seed_for(messages):
    return int(sha(SEED_SALT + dump(messages))[:8], 16) % 1_000_000 + 1


class Pacer:
    def __init__(self, rpm, tpm, max_inflight):
        self.rpm, self.tpm = float(rpm), float(tpm)
        self.interval = 60.0 / self.rpm
        self.next = 0.0
        self.lock = threading.Lock()
        self.window = deque()
        self.sem = threading.BoundedSemaphore(max_inflight)
        self.max_inflight = max_inflight
        self.penalties = 0
        self.limits_seen = {}
        self.mean_completion = 2000.0

    def adopt(self, headers):
        """Use the provider's own x-ratelimit-limit-requests / -tokens (90% of them) once seen."""
        try:
            lr = float(headers.get("x-ratelimit-limit-requests", "nan"))
            lt = float(headers.get("x-ratelimit-limit-tokens", "nan"))
        except (TypeError, ValueError):
            return
        with self.lock:
            if lr == lr and lr > 0 and self.limits_seen.get("rpm") != lr:
                self.limits_seen["rpm"] = lr
                self.rpm = 0.9 * lr
                self.interval = max(self.interval, 60.0 / self.rpm) if self.penalties else 60.0 / self.rpm
            if lt == lt and lt > 0 and self.limits_seen.get("tpm") != lt:
                self.limits_seen["tpm"] = lt
                self.tpm = 0.9 * lt

    def wait(self, est_tokens):
        with self.lock:
            now = time.time()
            t = max(now, self.next)
            self.next = t + self.interval
        if t > now:
            time.sleep(t - now)
        while True:
            with self.lock:
                now = time.time()
                while self.window and self.window[0][0] < now - 60:
                    self.window.popleft()
                used = sum(x for _, x in self.window)
                if not self.window or used + est_tokens <= self.tpm:
                    self.window.append((now, est_tokens))
                    return
            time.sleep(1.0)

    def penalize(self):
        with self.lock:
            self.penalties += 1
            self.interval = min(self.interval * 1.25, 60.0)

    def observe_completion(self, n):
        with self.lock:
            self.mean_completion = 0.9 * self.mean_completion + 0.1 * n


class Client:
    def __init__(self, model_key, model_cfg, provider_cfg, transport, ledger: Ledger, run, decoding, max_inflight=48, rpm=15, tpm=100_000,
                 max_attempts=8, overrides=None):
        self.key, self.m, self.pcfg, self.transport, self.ledger, self.run = model_key, model_cfg, provider_cfg, transport, ledger, run
        self.dec = dict(decoding)
        self.overrides = dict(overrides or {})   # smoke-decided request changes (e.g. drop seed); recorded in every meta
        self.pin, self.pcache, self.pout = model_cfg["price_nd"]
        self.pacer = Pacer(rpm, tpm, max_inflight)
        self.pool = ThreadPoolExecutor(max_workers=max_inflight)
        self.max_attempts = max_attempts
        self.stopped = None          # BudgetStop message once the hard stop is hit
        self.lock = threading.Lock()
        self.stats = {"requests": 0, "cache_hits": 0, "retries": 0, "http": {}, "budget_stubs": 0}

    def body(self, messages, seed=True, **extra):
        b = {"model": self.m["id"], "messages": messages, self.dec["cap_param"]: self.dec["cap"]}
        if self.dec.get("temperature") is not None:
            b["temperature"] = self.dec["temperature"]
        if self.dec.get("seed") and seed:
            b["seed"] = seed_for(messages)
        b.update(self.m.get("request") or {})
        for k, v in self.overrides.items():
            if v is None:
                b.pop(k, None)
            else:
                b[k] = v
        b.update(extra)
        return {k: v for k, v in b.items() if v is not None}

    def _count(self, k):
        with self.lock:
            self.stats["http"][str(k)] = self.stats["http"].get(str(k), 0) + 1

    def complete(self, messages, tag, use_cache=True, body=None):
        for m in messages:
            assert set(m) == {"role", "content"} and m["role"] in ("system", "user", "assistant") and isinstance(m["content"], str), m.keys()
        body = body or self.body(messages)
        cap = body.get("max_tokens") or body.get("max_completion_tokens")
        key = sha(dump({"provider": self.ledger.provider, "body": body}))
        hold = (len(dump(body["messages"]).encode()) + 1024) * self.pin + cap * self.pout
        if use_cache:
            hit = self.ledger.cached(key)
            if hit:
                with self.lock:
                    self.stats["cache_hits"] += 1
                return dict(hit, cache_hit=True, tag=tag)
        with self.pacer.sem:
            for attempt in range(self.max_attempts):
                if self.stopped:
                    raise BudgetStop(self.stopped)
                self.pacer.wait(len(dump(body["messages"]).encode()) / 3.5 + self.pacer.mean_completion)
                try:
                    state, x = self.ledger.reserve(key, self.key, self.run, tag, hold, use_cache)
                except BudgetStop as e:
                    self.stopped = str(e)
                    raise
                if state == "hit":
                    return dict(x, cache_hit=True, tag=tag)
                rid = x
                t0 = time.time()
                try:
                    r = self.transport("POST", "/chat/completions", body)
                except Exception as e:  # Modal-side failure: outcome unknown, keep the hold
                    r = {"status": None, "error": f"transport {type(e).__name__}: {str(e)[:200]}"}
                status = r.get("status")
                self._count(status)
                with self.lock:
                    self.stats["requests"] += 1
                if r.get("headers"):
                    self.pacer.adopt(r["headers"])
                if status == 200:
                    try:
                        res = self._parse(r, body, cap, hold, seed=body.get("seed"), latency=time.time() - t0)
                    except Exception as e:
                        self.ledger.fail(rid, status, f"parse:{type(e).__name__}", release=False)
                        raise
                    self.ledger.settle(rid, res["cost_nd"], res["list_cost_nd"], status, res)
                    self.pacer.observe_completion(res["usage"].get("completion_tokens", 0))
                    return dict(res, cache_hit=False, tag=tag, attempts=attempt + 1)
                if status in (429, 529):
                    self.ledger.fail(rid, status, str(status), release=True)
                    self.pacer.penalize()
                elif status in (408, 500, 502, 503, 504) or status is None:
                    self.ledger.fail(rid, status, str(status or r.get("error", "transport"))[:60], release=False)
                else:
                    self.ledger.fail(rid, status, str(status), release=True)
                    raise InfraFailure(f"{self.key} HTTP {status}: {(r.get('text') or r.get('error') or '')[:400]}")
                with self.lock:
                    self.stats["retries"] += 1
                ra = (r.get("headers") or {}).get("retry-after")
                try:
                    wait = float(ra)
                except (TypeError, ValueError):
                    wait = min(120.0, 4.0 * 2 ** attempt)
                time.sleep(wait + random.random() * 2)
        raise InfraFailure(f"{self.key}: {self.max_attempts} attempts failed for {tag}")

    def _parse(self, r, body, cap, hold, seed, latency):
        data = json.loads(r["text"])
        served = data.get("model")
        if served != body["model"]:
            raise RuntimeError(f"served model {served!r} != requested {body['model']!r}")
        ch = data["choices"][0]
        msg = ch.get("message") or {}
        if msg.get("tool_calls"):
            raise RuntimeError("unexpected tool_calls")
        content = msg.get("content")
        if content is not None and not isinstance(content, str):
            raise RuntimeError("non-string content")
        rfield, reasoning = None, None
        for f in ("reasoning_content", "reasoning"):
            if isinstance(msg.get(f), str):
                rfield, reasoning = f, msg[f]
                break
        u = data.get("usage") or {}
        p, c = int(u.get("prompt_tokens", -1)), int(u.get("completion_tokens", -1))
        cached = int(((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
        if p < 0 or c < 0 or not (0 <= cached <= p):
            raise RuntimeError(f"usage missing or out of bounds: {u}")
        if c > cap:
            raise RuntimeError(f"completion {c} tokens > cap {cap}: the cap is not honoured, so the hold is not an upper bound")
        cost = p * self.pin + c * self.pout
        if cost > hold:
            raise RuntimeError(f"cost {cost} nd > hold {hold} nd")
        lcost = (p - cached) * self.pin + cached * (self.pcache if self.pcache is not None else self.pin) + c * self.pout
        text = content or ""
        return {"content": text, "content_null": content is None, "reasoning": reasoning, "reasoning_field": rfield,
                "reasoning_chars": len(reasoning or ""), "content_chars": len(text), "content_has_think_tag": bool(THINK_TAG.search(text)),
                "finish_reason": ch.get("finish_reason"), "usage": u, "prompt_tokens": p, "completion_tokens": c, "cached_tokens": cached,
                "reasoning_tokens_reported": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                "served_model": served, "request_id": data.get("id"), "seed": seed, "cost_nd": cost, "list_cost_nd": lcost,
                "latency_s": round(latency, 2), "rl_headers": r.get("headers") or {}, "message_keys": sorted(msg),
                "body_params": {k: v for k, v in body.items() if k != "messages"}}

    def complete_many(self, items):
        """items: [(messages, tag)] -> results in order. After a BudgetStop every remaining request gets an empty visible reply and
        budget_stop=True (the loop then finishes; episodes holding such a turn are excluded and the set is reported as partial)."""
        def one(it):
            msgs, tag = it
            if self.stopped:
                with self.lock:
                    self.stats["budget_stubs"] += 1
                return {"content": "", "budget_stop": True, "tag": tag}
            try:
                return self.complete(msgs, tag)
            except BudgetStop:
                with self.lock:
                    self.stats["budget_stubs"] += 1
                return {"content": "", "budget_stop": True, "tag": tag}
        return list(self.pool.map(one, items))


# ---------------- adapters ----------------
def _gen_row(res, extra):
    keep = ("content", "content_null", "reasoning", "reasoning_field", "reasoning_chars", "content_chars", "content_has_think_tag",
            "finish_reason", "prompt_tokens", "completion_tokens", "cached_tokens", "reasoning_tokens_reported", "served_model", "request_id",
            "seed", "cost_nd", "list_cost_nd", "latency_s", "cache_hit", "attempts", "budget_stop", "tag", "body_params")
    return dict(extra, **{k: res.get(k) for k in keep})


def growth_generate(client, glog, set_tag):
    """For model_dev.run_batch: each prompt is [system=growth.SYSTEM, user=compact({case, observations, inspections_remaining})]."""
    def generate(batch):
        items, meta = [], []
        for m in batch:
            u = json.loads(m[1]["content"])
            cid, k = u["case"]["case_id"], len(u["observations"])
            items.append((m, f"{set_tag}|{cid}|{k}"))
            meta.append({"case_id": cid, "turn": k, "n_observations": k})
        out = client.complete_many(items)
        for x, r in zip(meta, out):
            glog.append(_gen_row(r, x))
        return [r["content"] for r in out]
    return generate


def msgs_generate(client, glog, set_tag, case_of_prompt):
    """For the adapters' rollout loops (v2/kill: _engine.Fam.rollout): msgs = [user: prompt, assistant, user: obs, ...]; the case is
    found from the first user message (the frozen public prompt); turn = number of assistant messages so far."""
    def generate(batch):
        items, meta = [], []
        for m in batch:
            cid = case_of_prompt.get(m[0]["content"], "?")
            k = sum(x["role"] == "assistant" for x in m)
            items.append((m, f"{set_tag}|{cid}|{k}"))
            meta.append({"case_id": cid, "turn": k})
        out = client.complete_many(items)
        for x, r in zip(meta, out):
            glog.append(_gen_row(r, x))
        return [r["content"] for r in out]
    return generate


class HandleTok:
    """Stands in for the tokenizer the submission runners call apply_chat_template on: returns the messages themselves (marker + JSON),
    so the API receives exactly the message list the runner built. The template kwargs the runner passed are recorded."""
    def __init__(self):
        self.template_kwargs = set()

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
        assert tokenize is False and add_generation_prompt is True
        self.template_kwargs.add(dump({k: (v[:40] + "..." if isinstance(v, str) else v) for k, v in kw.items()}))
        return HANDLE + json.dumps([{"role": m["role"], "content": m["content"]} for m in msgs], ensure_ascii=False)


class Engine:
    """assay_eval engine interface (new_state / generate(texts, max_new, state, keys)) backed by the API client."""
    name = "api"

    def __init__(self, client, glog, set_tag):
        self.client, self.glog, self.set_tag = client, glog, set_tag
        self.info = {"engine": "api", "model": client.m["id"], "provider": client.ledger.provider}

    def new_state(self):
        return {"calls": 0, "requests": 0}

    def generate(self, texts, max_new, state, keys=None):
        items, meta = [], []
        for i, t in enumerate(texts):
            assert t.startswith(HANDLE), "prompt did not come from HandleTok"
            msgs = json.loads(t[len(HANDLE):])
            cid, turn = (keys[i] if keys else ("?", i))   # growth_runner: (case_id, observations so far); cp_runner: (case_id, turn from 1)
            items.append((msgs, f"{self.set_tag}|{cid}|{turn}"))
            meta.append({"case_id": cid, "turn": turn})
        out = self.client.complete_many(items)
        state["calls"] += 1
        state["requests"] += len(items)
        res = []
        for x, r in zip(meta, out):
            self.glog.append(_gen_row(r, x))
            res.append({"raw": r["content"], "new_tokens": r.get("completion_tokens"), "stop": "length" if r.get("finish_reason") == "length" else "eos",
                        "prompt_tokens": r.get("prompt_tokens"), "batch_size": len(items), "finish_reason": r.get("finish_reason"),
                        "reasoning_chars": r.get("reasoning_chars"), "cost_nd": r.get("cost_nd"), "request_id": r.get("request_id"),
                        "budget_stop": bool(r.get("budget_stop")), "cache_hit": bool(r.get("cache_hit"))})
        return res


# ---------------- no-network transports (preflight / dry runs) ----------------
def fake_transport(model_id, reply_for, usage=(0, 0)):
    """A transport that never touches the network: reply_for(messages) -> visible text (an oracle target, or "" for a canned dry run)."""
    def call(method, path, body=None, timeout_s=0):
        assert method == "POST" and path == "/chat/completions"
        text = reply_for(body["messages"])
        data = {"id": "fake", "model": model_id, "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1], "total_tokens": sum(usage)}}
        return {"status": 200, "secs": 0.0, "headers": {}, "text": json.dumps(data)}
    return call
