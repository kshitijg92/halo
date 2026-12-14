"""CLI smoke tests: every subcommand runs end to end in a subprocess on synthetic files and returns the right exit code."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ..io import write_jsonl

KIT = Path(__file__).resolve().parents[2]  # the directory that holds the package
PKG = __package__.rsplit(".", 1)[0]  # the package name, so a rename needs no edit here


def cli(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=str(KIT), PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, "-m", PKG, *args], capture_output=True, text=True, env=env, cwd=KIT)


def chat(p: str, t: str) -> dict:
    return {"messages": [{"role": "user", "content": p}, {"role": "assistant", "content": t}]}


class TestCLI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_help(self):
        r = cli("--help")
        self.assertEqual(r.returncode, 0)
        for sub in ("prereg", "leakage", "baseline-ceiling", "determinism", "compare", "recipe"):
            self.assertIn(sub, r.stdout)

    def test_prereg(self):
        pre = self.d / "P.md"
        pre.write_text("plan\n")
        r = cli("prereg", "lock", str(pre))
        self.assertEqual(r.returncode, 0, r.stderr)
        out = self.d / "res.json"
        out.write_text("{}")
        r = cli("prereg", "verify", str(pre), "--lock", str(pre) + ".lock.json", "--results", str(out), "--json")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(json.loads(r.stdout)["status"], "PASS")

    def test_leakage(self):
        tr = self.d / "train.jsonl"
        write_jsonl(tr, [chat("same prompt", "a"), chat("same prompt", "b")])
        r = cli("leakage", "inferability", "--data", str(tr), "--json")
        self.assertEqual(r.returncode, 1)
        self.assertEqual(json.loads(r.stdout)["findings"][0]["code"], "LEAK_TARGET_NOT_INFERABLE")
        pub, hid = self.d / "pub.jsonl", self.d / "hid.jsonl"
        write_jsonl(pub, [{"case_id": f"c{i}", "claim": "x", "tag": ["up", "down"][i % 2] + f"-{i % 3}"} for i in range(30)])
        write_jsonl(hid, [{"case_id": f"c{i}", "label": ["up", "down"][i % 2]} for i in range(30)])
        r = cli("leakage", "hidden-field", "--public", str(pub), "--hidden", str(hid), "--label", "label", "--allow", "claim", "--json")
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertIn("tag", json.loads(r.stdout)["metrics"]["leaking_fields"])
        ev = self.d / "eval.jsonl"
        write_jsonl(ev, [{"case_id": "e1", "text": "nothing in common with training at all here"}])
        r = cli("leakage", "overlap", "--train", str(tr), "--eval", str(ev), "--eval-field", "text")
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_runs_checks(self):
        a, b = self.d / "a.jsonl", self.d / "b.jsonl"
        write_jsonl(a, [{"case_id": f"c{i}", "strict": i < 5, "turns": [{"raw": "x"}]} for i in range(10)])
        write_jsonl(b, [{"case_id": f"c{i}", "strict": i < 6, "turns": [{"raw": "y" if i == 5 else "x"}]} for i in range(10)])
        r = cli("determinism", str(a), str(b), "--traj-field", "turns", "--traj-subfield", "raw", "--json")
        self.assertEqual(r.returncode, 1)
        r = cli("baseline-ceiling", "--tuned", f"T={a}", "--baseline", "script=10/10")
        self.assertEqual(r.returncode, 1)
        self.assertIn("BASELINE_AT_CEILING", r.stdout)
        r = cli("compare", "--arm", f"A={a},{b}", "--arm", f"B={b}", "--pair", "A:B:0", "--boot", "200", "--json")
        self.assertIn(r.returncode, (0, 1), r.stderr)
        self.assertIn("SEED_SPREAD_UNKNOWN", r.stdout)

    def test_recipe(self):
        tr = self.d / "train.jsonl"
        write_jsonl(tr, [chat(f"q{i}", "a") for i in range(16)])
        rc = self.d / "recipe.yaml"
        rc.write_text(f"dataset:\n- {tr}\nnum_train_epochs: 1\nper_device_train_batch_size: 4\ngradient_accumulation_steps: 4\n")
        r = cli("recipe", str(rc), "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)[0]["metrics"]["expected_optimizer_updates"], 1)

    def test_sealed_path_refused(self):
        p = self.d / "final_public.jsonl"
        write_jsonl(p, [chat("a", "b")])
        r = cli("leakage", "inferability", "--data", str(p))
        self.assertEqual(r.returncode, 2)
        self.assertIn("sealed", r.stderr)


if __name__ == "__main__":
    unittest.main()
