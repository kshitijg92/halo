"""Mutations, synthetic replay and exact enumeration of the verifier's possible totals."""
import contextlib
from copy import deepcopy
import io
from itertools import product
import json
from pathlib import Path
import random
import socket
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reader
from tests import Transport
import verify as v

EVAL = Path(sys.argv[1]).resolve() if __name__ == "__main__" else None


def mock_pair():
    job = reader.Job(EVAL)
    runs = []
    with contextlib.redirect_stderr(io.StringIO()):
        for arm in ("base", "r3"):
            with patch.object(reader, "loopback_opener", return_value=Transport(job, arm)):
                runs.append(job.run(arm))
    return dict(runs=runs, paired=job.compare())


def simulated(seed):
    """Randomize source words, compliance, retries and truncation. No server is constructed."""
    rng = random.Random(seed)
    job = reader.Job(EVAL)
    runs = []

    def generate(client, records, threads, key):
        replies = []
        for x in records:
            method = x["task"] == reader.TASK
            if method:
                gold = job.items[int(x["episode_id"])]["exclude"]
                origin = rng.choice([reader.ORIGINS[gold]]*4 + list(reader.ORIGINS) + ["not stated", "public_database"])
                obj = {k: dict(value="not stated", quote="") for k in job.vendor.PM.FIELDS}
                obj["data_origin"] = {"value": origin, "quote": ""}
            else:
                obj = job.gold[int(x["episode_id"])]
            text = json.dumps(obj)
            visibility = rng.randrange(10)
            if seed == 0 or (seed > 2 and visibility <= 2):
                text = ""
            elif seed > 2 and visibility in (3, 4):
                text = "```json\n" + text + "\n```"
            elif seed > 2 and visibility == 5:
                text = "Preface. " + text
            elif seed > 2 and visibility == 6:
                text = "[]"
            thinking = "off" not in key
            raw = ("draft</think>" if thinking else "") + text
            finish = "length" if rng.randrange(13) == 0 else "stop"
            replies.append(dict(x, raw=raw, visible=text, server_mode="raw", finish=finish, new_tokens=50,
                                prompt_tokens=100, think_closed=thinking))
        return replies

    with patch.object(job, "_client", return_value=None), patch.object(reader, "loopback_opener", return_value=None), \
         patch.object(job.ev, "generate", side_effect=generate):
        for arm in ("base", "r3"):
            runs.append(job.run(arm))
    return dict(runs=runs, paired=job.compare())


def signatures():
    # Entry order is upper left, upper right, lower left, lower right.
    one = set()
    for a, b, c, d in product((0, 1), repeat=4):
        one.add((a+b+c+d, a*b+c*d, a*c+b*d, a*b*c*d))
    possible = {(0, 0, 0, 0)}
    for _ in range(16):
        possible = {(s+a, f+b, u+c, k+d) for s, f, u, k in possible for a, b, c, d in one}
    return possible


class Audit(unittest.TestCase):
    def setUp(self):
        guard = patch.object(socket, "socket", side_effect=AssertionError("no sockets"))
        guard.start()
        self.addCleanup(guard.stop)

    def test_baselines(self):
        t = v.chance()
        self.assertEqual([r["expected_flips"] for r in t.values()], [0, 0, 8, 16, 16])
        self.assertEqual([r["expected_blocks"] for r in t.values()], [0, 0, 1, 4, 8])
        self.assertEqual(t["always_cited"]["expected_exclusion_f1"], round(2/3, 6))
        self.assertEqual(t["independent_fair"]["expected_exclusion_f1"], 0.498024)

    def test_inconsistent_reports(self):
        report = mock_pair()
        self.assertTrue(v.verify(report)["verified"])
        changes = (
            (("runs", 0, "methods", "final", "f1"), 0),
            (("runs", 0, "methods", "final", "tp"), 0),
            (("runs", 0, "methods", "final", "controls", "changed"), 1),
            (("runs", 0, "methods", "first", "flips", "reversed"), 0),
            (("runs", 0, "methods", "final", "origins", "cited", "invalid"), 0),
            (("runs", 0, "methods", "usage", "first", "length"), 90),
            (("runs", 0, "methods", "retries"), 0),
            (("runs", 1, "ordinary", "off", "categories", "plain_correct"), 12),
            (("runs", 1, "ordinary", "on", "with_fence"), 16),
            (("runs", 1, "arm"), "base"),
            (("runs", 1, "complete"), False),
            (("paired", "joint", "final", "flips", "loss"), 0),
            (("paired", "joint", "first", "source_when_both_readable", "n"), 62),
            (("paired", "joint", "off", "exact", "neither"), 1),
            (("paired", "inputs", "ordinary_prompts"), "changed"),
            (("paired", "plan_sha256"), "changed"),
            (("paired", "seed"), 3),
        )
        for path, value in changes:
            x = deepcopy(report)
            part = x
            for k in path[:-1]:
                part = part[k]
            part[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                v.verify(x)

    def test_varied_synthetic_runs(self):
        for i in range(40):
            with self.subTest(seed=i):
                self.assertTrue(v.verify(simulated(i))["verified"])

    def test_orientation_feasibility(self):
        feasible = set()
        for row in product((0, 1, 2), repeat=8):
            current, prior = row[::2], row[1::2]
            summary = (current.count(0), current.count(1), prior.count(0), prior.count(1))
            flips = list(zip(current, prior))
            controls = [row[i:i+4:2] for i in (0, 1, 4, 5)]
            entries = (flips.count((0, 0)), flips.count((1, 1)), sum(2 not in x for x in flips))
            unrelated = (controls.count((0, 0)), sum(set(x) == {0, 1} for x in controls),
                         sum(2 not in x for x in controls))
            full = sum(row[i:i+4] == (0, 0, 0, 0) for i in (0, 4))
            feasible.add((summary, entries, unrelated, full))
        trials = 0
        for summary, entries in {(z[0], z[1]) for z in feasible}:
            h = dict(measured_here=summary[0], cited=summary[1])
            c = dict(measured_here=summary[3], cited=summary[2])
            f = dict(source=entries[0], reversed=entries[1], both_explicit=entries[2])
            for known in range(5):
                for solved in range(known+1):
                    for changed in range(known+1-solved):
                        u = dict(source=solved, changed=changed, both_explicit=known)
                        for b in range(min(solved, entries[0])//2+1):
                            expected = (summary, entries, (solved, changed, known), b) in feasible
                            self.assertEqual(v.orientations(h, c, f, u, b, 2), expected)
                            trials += 1
        print(f"Checked {trials:,} orientation combinations against every three-state assignment to two excerpts.")

    def test_exact_feasibility(self):
        expected = signatures()
        accepted = set()
        for s in range(65):
            for f in range(33):
                for c in range(33):
                    for b in range(17):
                        try:
                            v.rectangle(s, f, c, b)
                        except ValueError:
                            continue
                        accepted.add((s, f, c, b))
        self.assertFalse(accepted.symmetric_difference(expected))
        print(f"Checked {65*33*33*17:,} combinations against {len(expected):,} feasible totals.")


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=2)
