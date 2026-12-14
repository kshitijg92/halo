"""Offline unit tests. No accelerator, network access, weights or generated answers required."""
from collections import defaultdict
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import run_probe as runner
from run_probe import P
import verify


def payload():
    return json.loads((ROOT / "questions.json").read_bytes())


def reference(item):
    if item["category"] == "irrelevance":
        return "No tool applies."
    answers = []
    for call in item["ground_truth"]:
        name, params = next(iter(call.items()))
        fn = P.bfcl_ast.find_description(item["functions"], name)
        if fn is None and len(item["functions"]) == 1:
            fn = item["functions"][0]
        args = {}
        for key, choices in params.items():
            if "" in choices and key not in fn["parameters"].get("required", []):
                continue
            options = [v for v in choices if v != ""]
            if not options:
                continue
            schema = fn["parameters"]["properties"].get(key, {})
            value = options[0]
            def obj(d):
                return {k: next(e for e in vs if e != "") for k, vs in d.items()
                        if any(e != "" for e in vs)}
            if schema.get("type") == "dict" and isinstance(value, dict):
                value = obj(value)
            if (schema.get("type") in ("array", "tuple") and
                    (schema.get("items") or {}).get("type") == "dict" and isinstance(value, list)):
                value = [obj(v) for v in value]
            args[key] = value
        answers.append("<tool_call>\n" + json.dumps({"name": fn["name"], "arguments": args}) + "\n</tool_call>")
    return "\n".join(answers)


def reply(task, record):
    if task.startswith("mock_"):
        if record["group"] == "direct":
            return record["gold"]
        ans = json.dumps(record["gold"])
        return "<tool_call>\n" + ans + "\n</tool_call>" if task == "mock_native" else ans
    if task == "bfcl":
        return reference(record)
    if task == "gsm8k":
        return "\\boxed{" + record["gold"] + "}"
    return ("<think>ready</think>\n" if task == "arc_on" else "") + record["gold"]


class FakeTokenizer:
    def __init__(self, tokens):
        self.tokens = tokens

    def decode(self, ids, **kwargs):
        return self.tokens[ids[0]] if ids else ""


def fake():
    obj = payload()
    record = dict(complete=True, protocol="qwen-general-v3c-1", seed=runner.SEED, batch=runner.BATCH,
                  budget_seconds=2880, model_revision="b968826d9c46dd6066d109eabc6255188de91218",
                  adapter_sha256="b"*64, config_sha256="c"*64, manifest_sha256="a"*64,
                  arms={"base": {}, "V3C": {}}, input_checks={}, paired={}, caps=runner.CAPS,
                  versions=dict(torch="test", transformers="test", peft="test", device="mock"),
                  prefixes=list(runner.PREFIX), load_seconds=1.0, seconds=2.0)
    for task, cap in runner.CAPS.items():
        items = obj[task.split("_")[0]]
        record["input_checks"][task] = dict(n=len(items), max_prompt=10, token_ids_sha256="0"*64,
                                          prompts_sha256="1"*64)
        chunks = [(item, [1]) for item in items]
        pair = {}
        for arm in record["arms"]:
            buckets = defaultdict(list)
            tokens = [reply(task, r) if arm == "V3C" else "Unexpected!" for r in items]
            runner.evaluate_batch(FakeTokenizer(tokens), task, chunks,
                                  [[i, runner.EOS[0], runner.PAD] for i in range(len(items))], buckets)
            pair[arm] = buckets
            record["arms"][arm][task] = dict(groups={k: P.total(v) for k, v in buckets.items()}, seconds=0.2)
        record["paired"][task] = {k: P.paired(pair["base"][k], v) for k, v in pair["V3C"].items()}
    return record


class GeneralCheck(unittest.TestCase):
    def test_inputs(self):
        _, data = runner.checks()
        self.assertEqual(len(data["arc"]), 96)

    def test_termination(self):
        self.assertEqual(runner.prefix([7, runner.EOS[0], 8], 2), ([7], True, 2))
        self.assertEqual(runner.prefix([7, runner.EOS[0], 8], 1), ([7], False, 1))
        self.assertEqual(runner.prefix([runner.EOS[1]], 3), ([], True, 1))
        with self.assertRaises(ValueError):
            runner.prefix([1, 2], 3)

    def test_visible(self):
        record = {"gold": "B", "n_options": 4}
        for eos in (True, False):
            x = P.academic("arc", record, "<think>B", eos, 3)
            self.assertTrue(x["legacy_correct"] and x["unclosed"])
            self.assertFalse(x["correct"] or x["strict"])
            self.assertEqual(x["unclosed_at_cap"], not eos)
            self.assertEqual(x["unclosed_at_eos"], eos)
        self.assertTrue(P.academic("arc", record, "<think>A</think> B", True, 4)["strict"])
        self.assertFalse(P.academic("arc", record, "<think>Z</think><think>B", True, 4)["correct"])
        self.assertFalse(P.academic("arc", record, "</think>B", True, 4)["correct"])
        self.assertTrue(P.academic("arc", record, "B. Then C", True, 4)["correct"])

    def test_math(self):
        self.assertTrue(P.academic("gsm8k", {"gold": "3"}, "So 3", True, 4)["correct"])
        self.assertFalse(P.academic("gsm8k", {"gold": "3"}, "So 3", True, 4)["strict"])
        self.assertTrue(P.academic("gsm8k", {"gold": "3"}, "\\boxed{3}", True, 4)["strict"])

    def test_tool_contracts(self):
        it = {"group": "new", "gold": {"name": "pick", "arguments": {"i": 1}}}
        valid = json.dumps(it["gold"])
        tag = "<tool_call>\n"+valid+"\n</tool_call>"
        wrapped = "\x60\x60\x60json\n" + valid + "\n\x60\x60\x60"
        dup = '{"name":"pick","arguments":{"i":2,"i":1}}'
        for malformed in (tag, wrapped, dup, valid+valid, valid.replace("1", "true"), valid.replace("1", "1.0")):
            self.assertFalse(P.mock("mock_json", it, malformed, True, 2)["correct"])
        self.assertTrue(P.mock("mock_json", it, wrapped, True, 2)["fenced_json"])
        self.assertTrue(P.mock("mock_native", it, tag, True, 2)["correct"])
        self.assertFalse(P.mock("mock_native", it, tag+tag, True, 2)["correct"])
        self.assertFalse(P.mock("mock_native", it, valid, True, 2)["correct"])
        self.assertTrue(P.mock("mock_json", it, valid, True, 2)["correct"])

    def test_bfcl_irrelevance(self):
        empty = P.bfcl({"category": "irrelevance"}, "", True, 1)
        self.assertTrue(empty["correct"])
        self.assertFalse(empty["plain_complete"])
        broken = P.bfcl({"category": "irrelevance"}, "<tool_call>\n...\n</tool_call>", True, 1)
        self.assertTrue(broken["correct"])
        self.assertFalse(broken["plain_complete"])

    def test_all_groups_and_report(self):
        z = fake()
        pins = ("a"*64, "b"*64, "c"*64)
        verify.verify(z, *pins)
        self.assertLess(len(runner.blob(z)), 640000)
        for stage in z["arms"]["V3C"].values():
            for group in stage["groups"].values():
                self.assertEqual(group["n"], group["correct"])
        tests = [
            (["complete"], False),
            (["config_sha256"], "b"*64),
            (["arms", "base", "arc_on", "groups", "all", "n"], 95),
            (["arms", "base", "arc_on", "groups", "all", "at_cap"], 77),
            (["arms", "V3C", "mock_native", "groups", "calls", "native"], 120),
            (["paired", "bfcl", "ast", "correct", "base_only"], 1),
            (["paired", "gsm8k", "all", "correct", "delta_points"], 97.8),
            (["arms", "V3C", "arc_on", "groups", "all", "raw"], "forbidden"),
        ]
        for path, value in tests:
            altered = copy.deepcopy(z)
            target = altered
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.assertRaises(ValueError, msg=str(path)):
                verify.verify(altered, *pins)

    def test_discordant(self):
        a, b = ({"correct": x} for x in (True, False))
        z = P.paired([a, a, b, b, b], [b, a, a, a, b])["correct"]
        self.assertEqual(z, dict(n=5, both=1, base_only=1, tuned_only=2, neither=1, delta_points=20.0))


if __name__ == "__main__":
    unittest.main()

