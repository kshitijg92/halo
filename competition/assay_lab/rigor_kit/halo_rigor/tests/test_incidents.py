"""Incident replays: each test runs a check on a real artifact from the Assay Lab project and asserts the
check catches the real incident (and, where a fixed version exists, that the fix passes).

The artifacts live outside the kit. Set HALO_RIGOR_PROJECT_ROOT to the project root; by default it is the
directory four levels above this file (assay_lab/rigor_kit/halo_rigor/tests -> project root). A test whose
artifacts are missing is skipped, not failed, so the kit's own tests still run when it ships alone.
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from ..checks import baseline_ceiling, compare, determinism, hidden_field, inferability, verify
from ..halo import read_run_budget
from ..io import read_jsonl, write_jsonl
from ..runs import RunOptions, aggregate_run, load_cluster_map, load_run

ROOT = Path(os.environ.get("HALO_RIGOR_PROJECT_ROOT", Path(__file__).resolve().parents[4]))
AL = ROOT / "assay_lab"
OV = ROOT / "overnight_assay"  # Codex's directory: read only
MR = AL / "modal" / "results"
SEEDS = ("20261202", "20261203", "20261204")
PAIR_UNITS = r"_[xy](?=$|__)"
CP_OPTS = RunOptions(score_field="score.strict", traj_field="turns", traj_subfield="raw", unit_regex=PAIR_UNITS)
GROWTH_OPTS = RunOptions(score_field="strict", traj_field="turns", traj_subfield="raw")


def need(*paths: Path) -> None:
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        raise unittest.SkipTest("artifact not on disk: " + ", ".join(missing))


class IncidentA_OracleTargets(unittest.TestCase):
    """Oracle SFT export: identical first prompts for both members of a matched pair, different first targets."""

    S = AL / "cellpainting" / "sft"

    def test_oracle_export_flagged(self):
        need(self.S / "sft_singleturn.jsonl", self.S / "rows_meta.jsonl")
        groups = [m["pair_id"] for m in read_jsonl(self.S / "rows_meta.jsonl")]
        r = inferability(read_jsonl(self.S / "sft_singleturn.jsonl"), group_ids=groups)
        self.assertTrue(r.has("LEAK_TARGET_NOT_INFERABLE"))
        self.assertEqual(r.metrics["n_rows"], 1020)
        self.assertEqual(r.metrics["normalized"]["conflicting_prompts"], 70)
        self.assertEqual(r.metrics["normalized"]["rows_in_conflict"], 144)
        self.assertEqual(r.metrics["groups"]["n_groups"], 192)
        self.assertEqual(r.metrics["groups"]["groups_with_conflict_within"], 72)  # the README's "72 of 192 pairs"

    def test_fixed_export_passes(self):
        v = self.S / "executor_variant"
        need(v / "sft_singleturn.jsonl", v / "rows_meta.jsonl")
        groups = [m["pair_id"] for m in read_jsonl(v / "rows_meta.jsonl")]
        r = inferability(read_jsonl(v / "sft_singleturn.jsonl"), group_ids=groups)
        self.assertEqual(r.status, "PASS", r.codes())
        self.assertEqual(r.metrics["n_rows"], 1080)
        self.assertEqual(r.metrics["groups"]["groups_with_conflict_within"], 0)


class IncidentB_ParaphraseIdLeak(unittest.TestCase):
    """paraphrase_id (for example 'loss-notebook-0') spelled out the hidden intent in the model-facing file."""

    G = AL / "growth_paraphrase_dev" / "data"

    def setUp(self):
        need(self.G / "dev" / "paraphrase.jsonl", self.G / "dev" / "hidden.jsonl", self.G / "dev_paraphrase_audit_map.jsonl")
        self.pub = read_jsonl(self.G / "dev" / "paraphrase.jsonl")
        self.hid = read_jsonl(self.G / "dev" / "hidden.jsonl")
        self.amap = {r["case_id"]: r["paraphrase_id"] for r in read_jsonl(self.G / "dev_paraphrase_audit_map.jsonl")}

    def leaky(self) -> list:
        return [dict(r, paraphrase_id=self.amap[r["case_id"]]) for r in self.pub]

    def test_fact_prefix_is_intent(self):
        rule = {h["case_id"]: h["rule"] for h in self.hid}
        self.assertEqual(sum(self.amap[c].split("-")[0] == rule[c] for c in rule), 56)

    def test_leaky_version_flagged(self):
        with tempfile.TemporaryDirectory() as d:  # the reconstruction is written to a temp dir, never next to the data
            p = Path(d) / "paraphrase_with_id.jsonl"
            write_jsonl(p, self.leaky())
            r = hidden_field(read_jsonl(p), self.hid, "case_id", "rule", allow=["claim"])
        self.assertEqual(r.metrics["leaking_fields"], ["paraphrase_id"])
        f = r.get("LEAK_HIDDEN_FIELD")[0]
        self.assertGreaterEqual(f.evidence["accuracy"], 55)
        self.assertEqual(f.evidence["chance"], 17)
        lit = r.get("LEAK_LABEL_LITERAL")[0]
        self.assertEqual(lit.evidence["literal_correct"], 56)

    def test_fixed_file_passes(self):
        r = hidden_field(self.pub, self.hid, "case_id", "rule", allow=["claim"])
        self.assertEqual(r.status, "PASS", r.codes())
        self.assertNotIn("paraphrase_id", json.dumps(self.pub[0]))


class IncidentC_NondeterministicEval(unittest.TestCase):
    """Local FP8 greedy reruns disagreed; bf16 on Modal reproduced exactly."""

    def test_fp8_reruns_flagged(self):
        lc = AL / "eval" / "runner" / "local_checks" / "growth"
        a, b = lc / "baseA_repro_challenge.jsonl", lc / "baseA_repro2_challenge.jsonl"
        need(a, b)
        r = determinism([load_run(a, GROWTH_OPTS, "fp8_repro"), load_run(b, GROWTH_OPTS, "fp8_repro2")])
        self.assertTrue(r.has("EVAL_NONDETERMINISTIC_SCORES"))
        self.assertTrue(r.has("EVAL_NONDETERMINISTIC_TRAJECTORIES"))
        self.assertEqual(r.metrics["totals"], [1.0, 5.0])
        self.assertEqual(r.metrics["pairs"][0]["identical_trajectories"], 12)

    def test_fp8_three_runs(self):
        first = AL / "eval" / "growth_base" / "out" / "A_challenge.jsonl"
        lc = AL / "eval" / "runner" / "local_checks" / "growth"
        need(first, lc / "baseA_repro_challenge.jsonl", lc / "baseA_repro2_challenge.jsonl")
        runs = [load_run(p, GROWTH_OPTS, p.stem) for p in (first, lc / "baseA_repro_challenge.jsonl", lc / "baseA_repro2_challenge.jsonl")]
        r = determinism(runs)
        self.assertEqual(r.metrics["totals"], [0.0, 1.0, 5.0])
        self.assertEqual(sorted(p["identical_trajectories"] for p in r.metrics["pairs"]), [11, 12, 13])

    def test_bf16_growth_passes(self):
        a, b = MR / "growth" / "base_A_challenge.jsonl", MR / "growth" / "base_A_rep2_challenge.jsonl"
        need(a, b)
        r = determinism([load_run(a, GROWTH_OPTS), load_run(b, GROWTH_OPTS)])
        self.assertEqual(r.status, "PASS", r.codes())
        self.assertEqual(r.metrics["pairs"][0]["identical_trajectories"], 56)

    def test_bf16_cp_passes(self):
        a, b = MR / "cp" / "base_A_dev", MR / "cp" / "base_A_rep2_dev"
        need(a, b)
        r = determinism([load_run(a, CP_OPTS), load_run(b, CP_OPTS)])
        self.assertEqual(r.status, "PASS", r.codes())
        p = r.metrics["pairs"][0]
        self.assertEqual((p["identical_trajectories"], p["cases"]), (320, 320))
        self.assertEqual((p["score_agreement"], p["units"]), (160, 160))
        self.assertEqual(r.metrics["totals"], [8.0, 8.0])


class IncidentD_UnderpoweredGate(unittest.TestCase):
    """Stage 1 gate: J (3 seeds: 150/154/156 of 160 CP dev pairs) against C (1 seed: 156), rule C - J <= 4."""

    def test_gate_flagged(self):
        paths = [MR / "cp" / f"J_s{s}_A_dev" for s in SEEDS] + [MR / "cp" / "C_s20261202_A_dev"]
        need(*paths, AL / "cellpainting" / "cases" / "dev_hidden.jsonl")
        J = [load_run(p, CP_OPTS, p.name) for p in paths[:3]]
        C = [load_run(paths[3], CP_OPTS, paths[3].name)]
        clusters = load_cluster_map(str(AL / "cellpainting" / "cases" / "dev_hidden.jsonl"), "case_id", "template_id", PAIR_UNITS)
        r = compare({"J": J, "C": C}, [("J", "C", -4.0)], clusters=clusters, n_boot=500)  # no budgets: incident E cannot satisfy this test
        self.assertEqual([x.total for x in J], [150.0, 154.0, 156.0])
        self.assertEqual(C[0].total, 156.0)
        und = r.get("UNDERPOWERED_DECISION_RULE")
        self.assertEqual(len(und), 1)
        self.assertEqual(und[0].severity, "high")
        self.assertEqual(und[0].evidence["margin"], 4.0)
        self.assertEqual(und[0].evidence["seed_range"]["J"], 6.0)
        flips = r.get("DECISION_FLIPS_ACROSS_SEEDS")[0]
        self.assertEqual([p["diff"] for p in flips.evidence["per_seed"]], [-6.0, -2.0, 0.0])
        self.assertTrue(r.has("SEED_SPREAD_UNKNOWN"))
        self.assertFalse(r.has("TRAINING_BUDGET_CONFOUND"))


def budget_sources(arm: str, seed: str) -> list:
    ck = sorted((MR / "adapters" / f"{arm}_s{seed}").glob("checkpoint-*"))
    return [str(MR / "logs" / f"{arm}_s{seed}.log"), str(ck[-1] / "trainer_state.json") if ck else "",
            str(MR / "runs" / f"{arm}_s{seed}_meta" / "halo_config.yaml")]


class IncidentE_UpdateConfound(unittest.TestCase):
    """G (growth only, 62 updates) versus J (joint, 198 updates): same epochs, 3.2x the optimizer updates."""

    def test_confound_flagged(self):
        need(*(MR / "logs" / f"{a}_s{s}.log" for a in "GJ" for s in SEEDS))
        budgets = {a: [read_run_budget([x for x in budget_sources(a, s) if x and Path(x).exists()]) for s in SEEDS] for a in "GJ"}
        r = compare({}, [("J", "G", None)], budgets=budgets)
        f = r.get("TRAINING_BUDGET_CONFOUND")
        self.assertEqual(len(f), 1)
        self.assertEqual(f[0].evidence["differences"]["optimizer_updates"], [198, 62])
        self.assertIn("Total optimization steps", f[0].evidence["provenance"]["J"]["optimizer_updates"])  # read from the Halo log
        self.assertEqual(budgets["J"][0]["epochs"], budgets["G"][0]["epochs"])  # equal epochs: the flag must not key on epochs
        self.assertFalse(r.has("UNDERPOWERED_DECISION_RULE"))

    def test_j_vs_c_also_differs(self):
        need(MR / "logs" / "C_s20261202.log", MR / "logs" / "J_s20261202.log")
        budgets = {a: [read_run_budget([str(MR / "logs" / f"{a}_s20261202.log")])] for a in "JC"}
        r = compare({}, [("J", "C", None)], budgets=budgets)
        self.assertEqual(r.get("TRAINING_BUDGET_CONFOUND")[0].evidence["differences"]["optimizer_updates"], [198, 136])


class IncidentF_ScriptAtCeiling(unittest.TestCase):
    """Growth rules 56/56 and CP router_exec 160/160 against tuned arms that do not reach the ceiling."""

    def test_growth_rules(self):
        db = OV / "growth_stage0" / "dev_baselines.json"
        need(db, *(MR / "growth" / f"{a}_s{s}_A_challenge.jsonl" for a in "GJ" for s in SEEDS))
        rules = json.loads(db.read_text())["challenge"]["rules"]
        self.assertEqual((rules["strict"], rules["n"]), (56, 56))
        tuned = {a: [load_run(MR / "growth" / f"{a}_s{s}_A_challenge.jsonl", GROWTH_OPTS) for s in SEEDS] for a in "GJ"}
        r = baseline_ceiling(tuned, {"rules": aggregate_run(f"{rules['strict']}/{rules['n']}", "rules")})
        self.assertTrue(r.has("BASELINE_AT_CEILING"))
        f = r.get("BASELINE_MATCHES_OR_BEATS_TUNED")[0]
        self.assertEqual(f.evidence["tuned_best"], 33.0)
        self.assertEqual(f.evidence["tuned_seeds"], [31.0, 33.0, 33.0])

    def test_cp_router_exec(self):
        rd = AL / "cellpainting" / "baselines" / "results_dev.json"
        need(rd, MR / "cp" / "C_s20261202_A_dev")
        rx = json.loads(rd.read_text())["dev"]["router_exec"]["overall"]
        self.assertEqual((rx["strict"], rx["n_pairs"]), (100.0, 160))
        tuned = {"C": [load_run(MR / "cp" / "C_s20261202_A_dev", CP_OPTS)]}
        r = baseline_ceiling(tuned, {"router_exec": aggregate_run("160/160", "router_exec")})
        self.assertTrue(r.has("BASELINE_AT_CEILING"))
        f = r.get("BASELINE_MATCHES_OR_BEATS_TUNED")[0]
        self.assertEqual(f.evidence["tuned_best"], 156.0)
        self.assertEqual(r.metrics["baselines"]["router_exec"]["cases_only_script_solves"], 4)


class IncidentG_PreregRecords(unittest.TestCase):
    """Two pre-registration incidents: a stated clock time 39 min after the real hash time (Stage 1), and pinned
    baseline code edited after the first dev baseline outputs existed (CP Stage 0, disclosed in an erratum)."""

    def test_stage1_stated_time(self):
        e = AL / "eval"
        need(e / "PREREG_STAGE1_MODAL_2026-12-04.md", e / "PREREG_STAGE1_MODAL_2026-12-04.sha256")
        r = verify(str(e / "PREREG_STAGE1_MODAL_2026-12-04.md"), sidecar=str(e / "PREREG_STAGE1_MODAL_2026-12-04.sha256"),
                   results=[str(MR / "growth"), str(MR / "cp")])
        self.assertFalse(r.has("PREREG_HASH_CHANGED") or r.has("PREREG_EDITED_AFTER_RESULTS") or r.has("RESULTS_PREDATE_LOCK"), r.codes())
        st = r.get("PREREG_STATED_TIME_AFTER_LOCK")
        self.assertEqual(len(st), 1)
        self.assertGreater(st[0].evidence["minutes"], 35)  # stated ~02:05, hashed 01:26:29

    def test_cp_stage0_edit_after_results(self):
        c = AL / "cellpainting"
        need(c / "PREREG_CP_STAGE0_AMENDMENT1.md", c / "PREREG_CP_STAGE0.sha256", c / "PREREG_CP_STAGE0_AMENDMENT1.sha256",
             c / "baselines", c / "runs" / "results_dev_prefix_buggy_pooled.json")
        r = verify(str(c / "PREREG_CP_STAGE0_AMENDMENT1.md"),
                   sidecar=[str(c / "PREREG_CP_STAGE0.sha256"), str(c / "PREREG_CP_STAGE0_AMENDMENT1.sha256")],
                   results=[str(c / "baselines"), str(c / "runs" / "results_dev_prefix_buggy_pooled.json")])
        edited = sorted(Path(f.evidence["file"]).name for f in r.get("PREREG_EDITED_AFTER_RESULTS"))
        self.assertEqual(edited, ["baselines.py", "freeze.py"])
        self.assertTrue(r.has("PREREG_PIN_SUPERSEDED"))  # menu.py, env.py ... re-pinned by the amendment: info, not a flag
        self.assertFalse(r.has("PREREG_HASH_CHANGED"))


if __name__ == "__main__":
    unittest.main()
