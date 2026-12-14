"""Unit tests on small synthetic data: each check flags the planted problem and passes the clean version."""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from ..checks import baseline_ceiling, compare, determinism, hidden_field, inferability, lock, overlap, verify
from ..halo import expected_updates, parse_run_log, read_run_budget
from ..io import SealedPathError, guard, is_sealed, write_jsonl
from ..runs import Run, RunOptions, aggregate_run, load_run
from ..stats import binom_sf, percentile


def chat(prompt: str, target: str) -> dict:
    return {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": target}]}


def run_of(label: str, scores: dict, trajs: dict | None = None) -> Run:
    r = Run(label=label, source="synthetic")
    for k, v in scores.items():
        r.members[k] = {"score": float(v), "traj": (trajs or {}).get(k)}
    r.units = {k: float(v) for k, v in sorted(scores.items())}
    return r


class TestIO(unittest.TestCase):
    def test_sealed_guard(self):
        for p in ["data/final_public.jsonl", "x/final/hidden.jsonl", "cache_final.pkl", "templates_final.py"]:
            self.assertTrue(is_sealed(p), p)
            with self.assertRaises(SealedPathError):
                guard(p)
        for p in ["data/dev_public.jsonl", "FINAL_PLAN.md", "finalize.py", "semifinalist.txt"]:
            self.assertFalse(is_sealed(p), p)

    def test_stats(self):
        self.assertAlmostEqual(binom_sf(0, 10, 0.3), 1.0)
        self.assertAlmostEqual(binom_sf(10, 10, 0.5), 0.5 ** 10)
        self.assertEqual(percentile([1, 2, 3, 4, 5], 50), 3)


class TestPrereg(unittest.TestCase):
    def test_lock_verify_pass_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            pre = d / "PREREG.md"
            pre.write_text("# Plan\n\nPrimary metric: strict.\n")
            scorer = d / "score.py"
            scorer.write_text("def score(x): return x\n")
            past = time.time() - 120
            os.utime(pre, (past, past))
            os.utime(scorer, (past, past))
            lr = lock(str(pre), pins=[str(scorer)])
            self.assertEqual(lr.status, "PASS")
            lock_file = str(pre) + ".lock.json"
            self.assertTrue(Path(lock_file).exists())
            # a second lock is refused
            self.assertTrue(lock(str(pre)).has("PREREG_LOCK_EXISTS"))
            time.sleep(0.02)
            out = d / "results.json"
            out.write_text("{}")
            ok = verify(str(pre), lock_path=lock_file, results=[str(out)])
            self.assertEqual(ok.status, "PASS", ok.codes())
            # edit the scorer after results exist
            time.sleep(0.02)
            scorer.write_text("def score(x): return 1\n")
            bad = verify(str(pre), lock_path=lock_file, results=[str(out)])
            self.assertTrue(bad.has("PREREG_EDITED_AFTER_RESULTS"), bad.codes())

    def test_results_before_lock(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            out = d / "results.json"
            out.write_text("{}")
            past = time.time() - 600
            os.utime(out, (past, past))
            pre = d / "PREREG.md"
            pre.write_text("plan\n")
            lock(str(pre))
            r = verify(str(pre), lock_path=str(pre) + ".lock.json", results=[str(out)])
            self.assertTrue(r.has("RESULTS_PREDATE_LOCK"))

    def test_sidecar_chain_and_stated_time(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            pre = d / "P.md"
            pre.write_text("# Plan\n\nWritten 2026-12-04 ~02:05 PST by an agent.\n")
            code = d / "code.py"
            code.write_text("v1\n")
            from ..io import sha256_file
            s1 = d / "P.sha256"
            s1.write_text(f"# (hashed 2026-12-04T01:26:29-08:00)\n{sha256_file(pre)}  P.md\n{sha256_file(code)}  code.py\n")
            code.write_text("v2\n")
            am = d / "A.md"
            am.write_text("amendment\n")
            s2 = d / "A.sha256"
            s2.write_text(f"# (hashed 2026-12-04T01:40:00-08:00)\n{sha256_file(am)}  A.md\n{sha256_file(code)}  code.py\n")
            r = verify(str(pre), sidecar=[str(s1), str(s2)])
            self.assertTrue(r.has("PREREG_STATED_TIME_AFTER_LOCK"))
            self.assertAlmostEqual(r.get("PREREG_STATED_TIME_AFTER_LOCK")[0].evidence["minutes"], 38.5, places=1)
            self.assertTrue(r.has("PREREG_PIN_SUPERSEDED"))
            self.assertFalse(r.has("PREREG_HASH_CHANGED"))


class TestLeakage(unittest.TestCase):
    def test_inferability(self):
        rows = [chat("q1", "a"), chat("q1", "b"), chat("q2", "c"), chat("Q2 ", "c")]
        r = inferability(rows, group_ids=["g1", "g1", "g2", "g2"])
        self.assertTrue(r.has("LEAK_TARGET_NOT_INFERABLE"))
        self.assertEqual(r.metrics["normalized"]["conflicting_prompts"], 1)
        self.assertEqual(r.metrics["groups"]["groups_with_conflict_within"], 1)
        clean = inferability([chat("q1", '{"a": 1}'), chat("q1", '{"a":1}')])
        self.assertEqual(clean.status, "PASS")

    def test_hidden_field(self):
        intents = ["loss", "half", "both", "either"]
        pub, hid = [], []
        for i in range(40):
            y = intents[i % 4]
            pub.append({"case_id": f"c{i}", "claim": f"claim text {i}", "paraphrase_id": f"{y}-style-{i % 3}", "noise": str(i * 7 % 5)})
            hid.append({"case_id": f"c{i}", "rule": y})
        r = hidden_field(pub, hid, "case_id", "rule", allow=["claim"], permutations=99)
        self.assertTrue(r.has("LEAK_HIDDEN_FIELD"))
        self.assertEqual(r.metrics["leaking_fields"], ["paraphrase_id"])
        self.assertTrue(r.has("LEAK_LABEL_LITERAL"))
        for p in pub:
            del p["paraphrase_id"]
        self.assertEqual(hidden_field(pub, hid, "case_id", "rule", allow=["claim"], permutations=99).status, "PASS")
        # A constant field carries no information: it scores exactly chance, never below.
        for p in pub:
            p["budget"] = 2
        r = hidden_field(pub, hid, "case_id", "rule", allow=["claim"], permutations=99)
        row = next(t for t in r.tables[0].rows if t[0] == "budget")
        self.assertEqual(row[3], row[4])

    def test_overlap(self):
        def case(i):
            return {"case_id": f"e{i}", "text": f"shared template words that every item carries along the way plus unique content alpha{i} beta{i} gamma{i} delta{i} eps{i} zeta{i} eta{i} theta{i}"}
        train = [chat(json.dumps({"case": case(i)}), "x") for i in range(100, 160)]
        evals = [case(i) for i in range(30)]
        self.assertEqual(overlap(train, evals, eval_field="text").status, "PASS")
        train.append(chat(json.dumps({"case": evals[3], "history": []}), "x"))
        r = overlap(train, evals, eval_field="text")
        self.assertTrue(r.has("LEAK_EVAL_CONTAINED_IN_TRAIN"), r.codes())


class TestRunsAndChecks(unittest.TestCase):
    def test_load_units(self):
        with tempfile.TemporaryDirectory() as d:
            for cid, s in [("p0_x", 1), ("p0_y", 1), ("p1_x", 1), ("p1_y", 0)]:
                Path(d, f"{cid}.json").write_text(json.dumps({"case_id": cid, "score": {"strict": s}, "turns": [{"raw": cid}]}))
            Path(d, "_run_meta.json").write_text("{}")
            r = load_run(d, RunOptions(score_field="score.strict", traj_field="turns", traj_subfield="raw", unit_regex="_[xy]$"))
            self.assertEqual(r.units, {"p0": 1.0, "p1": 0.0})
            self.assertEqual(len(r.members), 4)

    def test_determinism(self):
        a = run_of("a", {"c1": 1, "c2": 0}, {"c1": "t1", "c2": "t2"})
        b = run_of("b", {"c1": 1, "c2": 0}, {"c1": "t1", "c2": "t2"})
        self.assertEqual(determinism([a, b]).status, "PASS")
        c = run_of("c", {"c1": 1, "c2": 1}, {"c1": "t1", "c2": "t2'"})
        r = determinism([a, c])
        self.assertTrue(r.has("EVAL_NONDETERMINISTIC_SCORES"))
        self.assertTrue(r.has("EVAL_NONDETERMINISTIC_TRAJECTORIES"))

    def test_baseline_ceiling(self):
        tuned = {"T": [run_of("t", {f"c{i}": int(i < 8) for i in range(10)})]}
        r = baseline_ceiling(tuned, {"script": aggregate_run("10/10", "script")})
        self.assertTrue(r.has("BASELINE_AT_CEILING") and r.has("BASELINE_MATCHES_OR_BEATS_TUNED"))
        r2 = baseline_ceiling(tuned, {"weak": run_of("w", {f"c{i}": int(i < 3) for i in range(10)})})
        self.assertEqual(r2.status, "PASS")

    def test_compare_flags(self):
        units = [f"u{i}" for i in range(50)]
        A = [run_of(f"A{s}", {u: int(i < 40 + d) for i, u in enumerate(units)}) for s, d in enumerate([-3, 0, 3])]
        B = [run_of("B0", {u: int(i < 42) for i, u in enumerate(units)})]
        r = compare({"A": A, "B": B}, [("A", "B", -2)], n_boot=200)
        self.assertTrue(r.has("UNDERPOWERED_DECISION_RULE"))
        self.assertTrue(r.has("DECISION_FLIPS_ACROSS_SEEDS"))
        self.assertTrue(r.has("SEED_SPREAD_UNKNOWN"))
        self.assertFalse(r.has("TRAINING_BUDGET_CONFOUND"))
        bud = {"A": [{"optimizer_updates": 198, "epochs": 2}], "B": [{"optimizer_updates": 62, "epochs": 2}]}
        r2 = compare({}, [("A", "B", None)], budgets=bud)
        self.assertTrue(r2.has("TRAINING_BUDGET_CONFOUND"))
        bud_eq = {"A": [{"optimizer_updates": 62, "epochs": 2}], "B": [{"optimizer_updates": 62, "epochs": 2}]}
        self.assertFalse(compare({}, [("A", "B", None)], budgets=bud_eq).has("TRAINING_BUDGET_CONFOUND"))


class TestHalo(unittest.TestCase):
    LOG = """[INFO|trainer.py:1619] >>   Num examples = 1,572
[INFO|trainer.py:1620] >>   Num Epochs = 2
[INFO|trainer.py:1625] >>   Total train batch size (w. parallel, distributed & accumulation) = 16
[INFO|trainer.py:1627] >>   Total optimization steps = 198
12/04/2026 - INFO - halo.data.pipeline.rejected_rows - Filtered out 0/1672 examples (0.0%) rejected during processing
  {'train_runtime': '712.9', 'train_loss': '0.06686', 'num_unmasked_output_tokens_seen': 109666, 'num_attended_tokens_seen': '4.738e+06', 'epoch': '2'}
"""

    def test_log_and_budget(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "run.log")
            p.write_text(self.LOG)
            log = parse_run_log(p)
            self.assertEqual(log["num_examples"], 1572)
            self.assertEqual(log["total_optimization_steps"], 198)
            self.assertEqual(log["filtered_out"], [[0, 1672]])
            self.assertEqual(log["final_num_unmasked_output_tokens_seen"], 109666)
            b = read_run_budget([str(p)])
            self.assertEqual(b["optimizer_updates"], 198)
            self.assertIn("Total optimization steps", b["_provenance"]["optimizer_updates"])

    def test_expected_updates(self):
        self.assertEqual(expected_updates(492, 2, 4, 4), 62)
        self.assertEqual(expected_updates(1572, 2, 4, 4), 198)
        self.assertEqual(expected_updates(1080, 2, 4, 4), 136)

    def test_recipe(self):
        from ..checks import recipe_audit
        with tempfile.TemporaryDirectory() as d:
            data = Path(d, "train.jsonl")
            write_jsonl(data, [chat(f"q{i}", "a") for i in range(32)])
            rc = Path(d, "recipe.yaml")
            rc.write_text(f"dataset:\n- {data}\nnum_train_epochs: 2\nper_device_train_batch_size: 4\ngradient_accumulation_steps: 4\n")
            log = Path(d, "run.log")
            log.write_text("Num examples = 30\nTotal optimization steps = 4\nFiltered out 2/32 examples\n")
            res = recipe_audit(str(rc), run_log=str(log))
            self.assertTrue(res[0].has("HALO_ROWS_DROPPED"))
            self.assertTrue(res[0].has("HALO_FILTERED_ROWS"))
            self.assertFalse(res[0].has("HALO_UPDATES_MISMATCH"))  # 32 rows -> 2 x ceil(8/4) = 4


if __name__ == "__main__":
    unittest.main()
