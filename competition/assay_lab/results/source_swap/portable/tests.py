"""Offline unit and integration checks. Uses only fictional records and an in-memory HTTP double."""
import contextlib
import io
import json
from pathlib import Path
import socket
import sys
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reader as r

EVAL = Path(sys.argv[1]).resolve() if __name__ == "__main__" else None


def reply(raw, finish="stop"):
    return dict(raw=raw, finish=finish)


class Transport:
    def __init__(self, job, arm):
        self.job, self.arm = job, arm
        self.methods = {x["messages"][0]["content"]: row for x, row in zip(job.first, job.items, strict=True)}
        self.ordinary = {x["messages"][0]["content"]: (i, job.gold[i]) for i, x in enumerate(job.requests)}
        self.calls = []

    def __call__(self, request, timeout):
        url = urlsplit(request.full_url)
        r.check((url.scheme, url.netloc) == ("http", "127.0.0.1:8000"))
        r.check(not any(k.lower() == "authorization" for k, v in request.header_items()))
        if url.path == "/v1/models":
            out = {"data": [{"id": "checked"}]}
        else:
            body = json.loads(request.data)
            r.check(body["model"] == "checked")
            if url.path == "/detokenize":
                out = {"prompt": "user <think>\n" if body["tokens"] == [1] else "user"}
            elif url.path == "/tokenize":
                out = {"tokens": [int(body["chat_template_kwargs"]["enable_thinking"])]}
            else:
                r.check(url.path == "/v1/chat/completions")
                out = self.chat(body)
        return io.BytesIO(json.dumps(out).encode())

    def chat(self, body):
        turns = body["messages"]
        prompt = turns[0]["content"]
        thinking = body["chat_template_kwargs"]["enable_thinking"]
        method = prompt in self.methods
        mode = "methods" if method else "on" if thinking else "off"
        for key, val in r.MODES[mode].items():
            r.check((thinking if key == "enable_thinking" else body[key]) == val)
        r.check(body["n"] == 1 and body["seed"] == self.job.seed and not body["stream"])
        r.check(not body["skip_special_tokens"] and "tools" not in body)
        self.calls.append(mode)
        stop = "stop"
        if method:
            item = self.methods[prompt]
            block, flag, side = (item[k] for k in ("block", "exclude", "nuisance"))
            origin = r.ORIGINS[flag]
            if self.arm == "base":
                if block == 0:
                    origin = r.ORIGINS[not flag]
                if block == 2 and side:
                    origin = "not stated"
            elif block == 4 and side and flag:
                origin = r.ORIGINS[False]
            fields = {name: dict(value="not stated", quote="") for name in self.job.vendor.PM.FIELDS}
            fields["data_origin"] = dict(value=origin, quote=item["paper_text"][:15])
            text = json.dumps(fields)
            if self.arm == "base" and block == 1:
                if len(turns) == 1 or flag:
                    text = ""
                if len(turns) != 1:
                    r.check(turns[1]["content"] == "" and turns[2]["content"] == self.job.vendor.BP.RETRY_EMPTY)
            if self.arm == "base" and block == 3:
                text = "```json\n" + text + "\n```"
        else:
            i, obj = self.ordinary[prompt]
            r.check(len(turns) == 1)
            text = json.dumps(obj)
            if self.arm == "r3":
                if not thinking and i < 6:
                    text = "```json\n" + text + "\n```"
                elif not thinking and i < 8:
                    text = "{}"
                elif thinking and i == 0:
                    text = "</think>" + text
                elif thinking and i == 1:
                    stop = "length"
        raw = ("private draft</think>" if thinking else "") + text + "<|im_end|>"
        return dict(choices=[dict(message={"content": raw}, finish_reason=stop)],
                    usage={"completion_tokens": 22, "prompt_tokens": 41})


class Checks(unittest.TestCase):
    def setUp(self):
        guard = patch.object(socket, "socket", side_effect=AssertionError("socket forbidden"))
        guard.start()
        self.addCleanup(guard.stop)
        self.job = r.Job(EVAL, 1)

    def test_panel(self):
        job = self.job
        self.assertEqual(job.preflight()["verified_vendor_files"], 14)
        self.assertEqual(len({x["messages"][0]["content"] for x in job.first}), 64)
        self.assertEqual(sum(x["exclude"] for x in job.items), 32)
        self.assertEqual(r.manifest(EVAL), json.loads(job.raw_plan))
        for x, row in zip(job.first, job.items, strict=True):
            y = dict(row, exclude=not row["exclude"], nuisance=not row["nuisance"], block=-1)
            self.assertEqual(x["messages"], r.messages(job.vendor.BP.render(r.TASK, y)))
        self.assertEqual(len({x["block"] for x in job.items}), 16)

    def test_retry_identity(self):
        # Intercept all file operations of the original retry function.
        v = self.job.vendor
        texts = ["", "no answer", "{", "{}", json.dumps(dict.fromkeys(v.PM.FIELDS, "not stated"))]
        prompts = self.job.first[:len(texts)]
        answers = [dict(p, visible=t) for p, t in zip(prompts, texts, strict=True)]
        memo = {"one": prompts, "two": answers}
        with patch.object(v.C, "read", side_effect=memo.__getitem__), patch.object(v.C, "write", side_effect=memo.__setitem__), \
             patch.object(v.C, "sha_file", return_value="dummy"), patch.object(Path, "write_text") as write, \
             contextlib.redirect_stdout(io.StringIO()):
            v.BP.p2("one", "two", "three", "unused")
        self.assertEqual(write.call_count, 1)
        actual = r.retry_records(v, prompts, answers)
        self.assertEqual(memo["three"], actual)
        self.assertEqual({x["retry_of_kind"] for x in actual}, {"empty", "schema", "no_json", "bad_json"})

    def test_json(self):
        gold = {"a": [1, False], "b": None}
        text = json.dumps(gold)
        def ok(value, thinking=False, finish="stop"):
            return r.ordinary_outcome(reply(value, finish), gold, thinking)
        self.assertTrue(ok(" \t" + text + "\r\n")["exact"])
        self.assertTrue(ok("draft</think>" + text + "<|im_end|>", True)["exact"])
        for block in ("\n```json\n" + text + "\n```\n", "```\r\n" + text + "\r\n```"):
            self.assertFalse(ok(block)["exact"])
            self.assertTrue(ok(block)["with_fence"])
        bad = [text+text, "Here "+text, text+"!", "```python\n"+text+"\n```", "```json\n"+text+"\n```\nextra",
               '{"a":[true,false],"b":null}', '{"a":[1,0],"b":null}', '{"a":[1.0,false],"b":null}',
               '{"a":[1,false],"b":null,"b":null}', text+"<s>", "<unk>"+text, "</think>"+text,
               "<think>draft</think>"+text, "\u00a0"+text, "```\n"+text+text+"\n```", "[]",
               text + "<|im_end|><|im_end|>"]
        for value in bad:
            self.assertFalse(ok(value)["with_fence"])
        for value in (text, "</think></think>"+text, "<think>draft</think>"+text):
            self.assertFalse(ok(value, True)["with_fence"])
        self.assertFalse(ok(text, False, "length")["with_fence"])
        for value in ('{"a":NaN}', '{"x":1e999}', '{"a":Infinity}', '{"a":{"x":2,"x":3}}'):
            self.assertIsNone(r.parse(value))

    def test_pair(self):
        got = []
        job = self.job
        for arm, n in (("base", 100), ("r3", 96)):
            fake = Transport(job, arm)
            with patch.object(r, "loopback_opener", return_value=fake), contextlib.redirect_stderr(io.StringIO()):
                report = job.run(arm)
            self.assertEqual(len(fake.calls), n)
            self.assertEqual(fake.calls, ["methods"]*(n-32)+["off"]*16+["on"]*16)
            got.append(report)
        with self.assertRaises(ValueError):
            job.run("base")
        pair = job.compare()["joint"]
        a, b = [x["methods"] for x in got]
        self.assertEqual(a["retries"], 4)
        self.assertEqual(a["first"]["invalid"], 4)
        self.assertEqual(a["final"]["invalid"], 2)
        self.assertEqual([a["final"][k] for k in ("tp", "fp", "fn")], [27, 2, 5])
        self.assertEqual([a["final"][k] for k in ("source", "correct", "strict_source")], [56, 57, 52])
        self.assertEqual(a["final"]["flips"]["source"], 27)
        self.assertEqual(a["final"]["flips"]["reversed"], 2)
        self.assertEqual(b["final"]["controls"]["changed"], 1)
        self.assertEqual(pair["final"]["flips"], dict(n=32, gain=5, loss=1, both=26, neither=0))
        self.assertEqual(pair["final"]["source_when_both_readable"]["n"], 62)
        self.assertEqual(pair["first"]["source_when_both_readable"]["n"], 60)
        self.assertEqual(pair["off"]["exact"]["loss"], 8)
        self.assertEqual(pair["off"]["with_fence"]["loss"], 2)
        self.assertEqual(pair["on"]["with_fence"]["loss"], 2)
        self.assertEqual(got[1]["ordinary"]["on"]["usage"]["length"], 1)
        output = json.dumps([got, pair], allow_nan=False)
        for forbidden in ("private draft", "messages", "paper_text", "claim_text", "episode_id", "gold"):
            self.assertNotIn(forbidden, output)

    def test_guard(self):
        with self.assertRaises(ValueError):
            self.job.compare()
        with self.assertRaises(ValueError):
            self.job.run("base", port=0)
        with self.assertRaises(ValueError):
            r.Job(EVAL, seed=0)
        fake = Transport(self.job, "base")
        with patch.object(r, "loopback_opener", return_value=fake), self.assertRaises(ValueError):
            self.job.run("base", model="absent")
        self.assertFalse(fake.calls)
        with self.assertRaises(ValueError):
            r.NoRedirect().redirect_request(None)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=2)
