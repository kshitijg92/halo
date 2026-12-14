#!/usr/bin/env python3
"""Run the rigor kit over Assay Lab's real artifacts and write AUDIT_ASSAY_LAB.md and audit_assay_lab.json.

    python3 audit_assay_lab.py            # from assay_lab/rigor_kit/

Inputs are explicit path lists (no recursive globbing of the project); the kit's sealed-set guard refuses
any final_* path. Nothing outside this directory is written; the reconstructed leaky paraphrase file goes
to a temporary directory and is deleted afterwards.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

from halo_rigor import BRAND, __version__  # noqa: E402
from halo_rigor.checks import baseline_ceiling, compare, determinism, hidden_field, inferability, overlap, recipe_audit, verify  # noqa: E402
from halo_rigor.core import md_table  # noqa: E402
from halo_rigor.halo import read_run_budget  # noqa: E402
from halo_rigor.io import read_json, read_jsonl, write_jsonl  # noqa: E402
from halo_rigor.runs import RunOptions, aggregate_run, load_cluster_map, load_run  # noqa: E402

ROOT = HERE.parents[1]
AL = ROOT / "assay_lab"
OV = ROOT / "overnight_assay"  # Codex's directory: read only
EV = AL / "eval"
CP = AL / "cellpainting"
MR = AL / "modal" / "results"
GP = AL / "growth_paraphrase_dev"
SEEDS = ("20261202", "20261203", "20261204")
PAIR = r"_[xy](?=$|__)"
CP_O = RunOptions(score_field="score.strict", traj_field="turns", traj_subfield="raw", unit_regex=PAIR)
GR_O = RunOptions(score_field="strict", traj_field="turns", traj_subfield="raw")


def growth_runs(arm: str, layout: str) -> list:
    return [load_run(MR / "growth" / f"{arm}_s{s}_A_{layout}.jsonl", GR_O, f"{arm}_s{s}") for s in SEEDS]


def cp_runs(arm: str, eval_set: str, seeds=SEEDS) -> list:
    return [load_run(MR / "cp" / f"{arm}_s{s}_A_{eval_set}", CP_O, f"{arm}_s{s}") for s in seeds]


def budget(arm: str, seed: str) -> dict:
    ck = sorted((MR / "adapters" / f"{arm}_s{seed}").glob("checkpoint-*"))
    srcs = [MR / "logs" / f"{arm}_s{seed}.log", MR / "runs" / f"{arm}_s{seed}_meta" / "halo_config.yaml"]
    if ck:
        srcs.append(ck[-1] / "trainer_state.json")
    return read_run_budget([str(s) for s in srcs if s.exists()])


def main() -> int:
    started = dt.datetime.now().astimezone()
    sections: list = []  # (group, heading, [Result])

    def add(group, heading, *results):
        sections.append((group, heading, list(results)))
        return results[0] if len(results) == 1 else results

    # ---------------- A. inferability ----------------
    S = CP / "sft"
    a_oracle = add("A", "Oracle SFT export (pre-fix)", inferability(read_jsonl(S / "sft_singleturn.jsonl"),
                   group_ids=[m["pair_id"] for m in read_jsonl(S / "rows_meta.jsonl")], label="CP oracle export sft_singleturn.jsonl"))
    a_fixed = add("A", "Executor SFT export (fix; trained as C and J)", inferability(read_jsonl(S / "executor_variant" / "sft_singleturn.jsonl"),
                  group_ids=[m["pair_id"] for m in read_jsonl(S / "executor_variant" / "rows_meta.jsonl")], label="CP executor_variant sft_singleturn.jsonl"))
    a_growth = add("A", "Growth SFT rows (trained as G and J)", inferability(read_jsonl(OV / "growth_stage0" / "train" / "sft.jsonl"), label="growth train sft.jsonl"))

    # ---------------- B. hidden-field leakage ----------------
    pub = read_jsonl(GP / "data" / "dev" / "paraphrase.jsonl")
    hid = read_jsonl(GP / "data" / "dev" / "hidden.jsonl")
    amap = {r["case_id"]: r["paraphrase_id"] for r in read_jsonl(GP / "data" / "dev_paraphrase_audit_map.jsonl")}
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "paraphrase_with_paraphrase_id.jsonl"
        write_jsonl(p, [dict(r, paraphrase_id=amap[r["case_id"]]) for r in pub])
        b_leaky = hidden_field(read_jsonl(p), hid, "case_id", "rule", allow=["claim"], title="growth paraphrase, reconstructed with paraphrase_id")
    add("B", "Growth paraphrase dev, leaky version (paraphrase_id joined back in)", b_leaky)
    b_fixed = add("B", "Growth paraphrase dev, shipped version", hidden_field(pub, hid, "case_id", "rule", allow=["claim"], title="growth paraphrase (fixed)"))
    gh = read_jsonl(OV / "growth_stage0" / "dev" / "hidden.jsonl")
    scans = []
    for lay in ("regular", "challenge"):
        for lab in ("rule", "verdict"):
            scans.append(hidden_field(read_jsonl(OV / "growth_stage0" / "dev" / f"{lay}.jsonl"), gh, "case_id", lab, allow=["claim"], title=f"growth dev {lay}"))
    for lab in ("verdict", "fm", "claim_type"):
        scans.append(hidden_field(read_jsonl(CP / "cases" / "dev_public.jsonl"), read_jsonl(CP / "cases" / "dev_hidden.jsonl"), "case_id", lab,
                                  allow=["claim"], group_regex=r"_[xy]$", title="CP dev"))
    for lab in ("verdict", "fm"):
        scans.append(hidden_field(read_jsonl(CP / "cases" / "dev_para_public.jsonl"), read_jsonl(CP / "cases" / "dev_para_hidden.jsonl"), "case_id", lab,
                                  allow=["claim"], group_regex=r"_[xy](__[a-z]+)?$", title="CP dev paraphrase (held out by pair, across styles)"))
    add("B", "Other public dev files scanned for hidden-field leaks", *scans)

    # ---------------- C. determinism ----------------
    lc = EV / "runner" / "local_checks" / "growth"
    c_fp8 = add("C", "Local FP8 base, growth challenge: two reruns with identical argv",
                determinism([load_run(lc / "baseA_repro_challenge.jsonl", GR_O, "fp8_repro"), load_run(lc / "baseA_repro2_challenge.jsonl", GR_O, "fp8_repro2")],
                            label="FP8 local, identical command"))
    c_fp8_3 = add("C", "Local FP8 base, growth challenge: all three runs (the first came from growth_base/run_growth_base.py, no argv recorded)",
                  determinism([load_run(EV / "growth_base" / "out" / "A_challenge.jsonl", GR_O, "fp8_run1_growth_base"),
                               load_run(lc / "baseA_repro_challenge.jsonl", GR_O, "fp8_repro"), load_run(lc / "baseA_repro2_challenge.jsonl", GR_O, "fp8_repro2")],
                              label="FP8 local, three runs"))
    c_bf_g = add("C", "Modal bf16 base, growth challenge, two containers",
                 determinism([load_run(MR / "growth" / "base_A_challenge.jsonl", GR_O, "bf16_run1"), load_run(MR / "growth" / "base_A_rep2_challenge.jsonl", GR_O, "bf16_rep2")],
                             label="bf16 Modal growth"))
    c_bf_cp = add("C", "Modal bf16 base, CP dev, two containers",
                  determinism([load_run(MR / "cp" / "base_A_dev", CP_O, "bf16_run1"), load_run(MR / "cp" / "base_A_rep2_dev", CP_O, "bf16_rep2")],
                              label="bf16 Modal CP dev"))

    # ---------------- D + E. compare ----------------
    cp_clusters = load_cluster_map(str(CP / "cases" / "dev_hidden.jsonl"), "case_id", "template_id", PAIR)
    para_clusters = load_cluster_map(str(CP / "cases" / "dev_para_hidden.jsonl"), "case_id", "template_id", PAIR)
    g_clusters = load_cluster_map(str(OV / "growth_stage0" / "dev" / "hidden.jsonl"), "case_id", "cluster", None)
    budgets = {a: [budget(a, s) for s in SEEDS] for a in ("G", "J")}
    budgets["C"] = [budget("C", "20261202")]
    J_dev, C_dev = cp_runs("J", "dev"), cp_runs("C", "dev", ("20261202",))
    d_gate = add("D", "Stage 1 gate, CP dev: J (3 seeds) vs C (1 seed), rule C - J <= 4 pairs",
                 compare({"J": J_dev, "C": C_dev}, [("J", "C", -4.0)], clusters=cp_clusters, label="CP dev pairs, J vs C (no budgets: score noise only)"))
    d_para = add("D", "Stage 1 gate, CP dev paraphrase: rule J - C >= +23 units",
                 compare({"J": cp_runs("J", "para"), "C": cp_runs("C", "para", ("20261202",))}, [("J", "C", 23.0)], clusters=para_clusters,
                         label="CP dev paraphrase units, J vs C"))
    d_growth = add("D", "Stage 1 gate, growth: J vs G, challenge (J - G >= +3) and regular (J - G >= -1)",
                   compare({"J": growth_runs("J", "challenge"), "G": growth_runs("G", "challenge")}, [("J", "G", 3.0)], clusters=g_clusters,
                           label="growth challenge, J vs G (clustered by cell line)"),
                   compare({"J": growth_runs("J", "regular"), "G": growth_runs("G", "regular")}, [("J", "G", -1.0)], clusters=g_clusters,
                           label="growth regular, J vs G (clustered by cell line)"))
    e_conf = add("E", "Training budgets from Halo logs and trainer_state.json",
                 compare({}, [("J", "G", None), ("J", "C", None)], budgets=budgets, label="training budget only"))

    # ---------------- F. baseline ceiling ----------------
    gb = read_json(OV / "growth_stage0" / "dev_baselines.json")
    gpr = read_json(GP / "RESULTS.json")
    cpb = read_json(CP / "baselines" / "results_dev.json")

    def pct_to_k(o: dict) -> str:
        k = round(o["strict"] * o["n_pairs"] / 100)
        assert round(100 * k / o["n_pairs"], 1) == o["strict"], o  # the percentage pins k uniquely
        return f"{k}/{o['n_pairs']}"

    f_g_ch = add("F", "Growth challenge", baseline_ceiling({a: growth_runs(a, "challenge") for a in ("G", "J")},
                 {"rules": aggregate_run(f"{gb['challenge']['rules']['strict']}/{gb['challenge']['rules']['n']}", "rules"),
                  "train_router": aggregate_run(f"{gb['challenge']['train_router']['strict']}/{gb['challenge']['train_router']['n']}", "train_router")},
                 label="growth challenge (56 cases)"))
    f_g_reg = add("F", "Growth regular", baseline_ceiling({a: growth_runs(a, "regular") for a in ("G", "J")},
                  {"rules": aggregate_run(f"{gb['regular']['rules']['strict']}/{gb['regular']['rules']['n']}", "rules"),
                   "train_router": aggregate_run(f"{gb['regular']['train_router']['strict']}/{gb['regular']['train_router']['n']}", "train_router")},
                  label="growth regular (56 cases)"))
    f_g_para = add("F", "Growth paraphrase", baseline_ceiling({a: growth_runs(a, "paraphrase") for a in ("G", "J")},
                   {"train_router": aggregate_run(f"{gpr['paraphrase']['train_router']['strict']}/56", "train_router"),
                    "rules": aggregate_run(f"{gpr['paraphrase']['rules']['strict']}/56", "rules")}, label="growth paraphrase (56 cases)"))
    f_cp = add("F", "CP dev", baseline_ceiling({"C": C_dev, "J": J_dev},
               {"router_exec": aggregate_run(pct_to_k(cpb["dev"]["router_exec"]["overall"]), "router_exec"),
                "rules": aggregate_run(pct_to_k(cpb["dev"]["rules"]["overall"]), "rules")}, label="CP dev (160 pairs)"))
    f_cp_para = add("F", "CP dev paraphrase", baseline_ceiling({"C": cp_runs("C", "para", ("20261202",)), "J": cp_runs("J", "para")},
                    {"router_exec": aggregate_run(pct_to_k(cpb["dev_para_all"]["router_exec"]["overall"]), "router_exec"),
                     "rules": aggregate_run(pct_to_k(cpb["dev_para_all"]["rules"]["overall"]), "rules")}, label="CP dev paraphrase (453 units)"))

    # ---------------- G. pre-registrations ----------------
    chains = [
        ("CP Stage 0", [CP / "PREREG_CP_STAGE0.md", CP / "PREREG_CP_STAGE0_AMENDMENT1.md"], [CP / "PREREG_CP_STAGE0.sha256", CP / "PREREG_CP_STAGE0_AMENDMENT1.sha256"],
         [CP / "baselines", CP / "runs" / "results_dev_prefix_buggy_pooled.json", CP / "runs" / "RESULTS_DEV_prefix_buggy_pooled.md"]),
        ("Growth paraphrase", [GP / "PREREG.md"], [GP / "PREREG.sha256"], [GP / "RESULTS.json", GP / "data" / "candidates.jsonl", GP / "data" / "checked.jsonl"]),
        ("Base measurement", [EV / "PREREG_BASE_MEASUREMENT_2026-12-03.md", EV / "PREREG_BASE_MEASUREMENT_AMENDMENT1.md"],
         [EV / "PREREG_BASE_MEASUREMENT_2026-12-03.sha256", EV / "PREREG_BASE_MEASUREMENT_AMENDMENT1.sha256"],
         [CP / "runs" / "base_dev" / "A", CP / "runs" / "base_dev" / "B", EV / "growth_base" / "out"]),
        ("Local SFT diagnostic", [EV / "PREREG_LOCAL_SFT_DIAGNOSTIC_2026-12-04.md", EV / "PREREG_LOCAL_SFT_DIAGNOSTIC_AMENDMENT1.md"],
         [EV / "PREREG_LOCAL_SFT_DIAGNOSTIC_2026-12-04.sha256", EV / "PREREG_LOCAL_SFT_DIAGNOSTIC_AMENDMENT1.sha256"], [EV / "sft_diag" / "out"]),
        ("Stage 1 (Modal)", [EV / "PREREG_STAGE1_MODAL_2026-12-04.md", EV / "PREREG_STAGE1_MODAL_AMENDMENT1.md",
                             EV / "PREREG_STAGE1_MODAL_AMENDMENT2_RUNAGENT.md", EV / "PREREG_STAGE1_MODAL_AMENDMENT3_RUNAGENT.md"],
         [EV / "PREREG_STAGE1_MODAL_2026-12-04.sha256", EV / "PREREG_STAGE1_MODAL_AMENDMENT1.sha256",
          EV / "PREREG_STAGE1_MODAL_AMENDMENT2_RUNAGENT.sha256", EV / "PREREG_STAGE1_MODAL_AMENDMENT3_RUNAGENT.sha256"],
         [MR / "growth", MR / "cp", MR / "logs"]),
        ("J vs C, 3 x 3 seeds (in progress)", [EV / "PREREG_J_VS_C_3SEED_2026-12-04.md"], [EV / "PREREG_J_VS_C_3SEED_2026-12-04.sha256"], []),
        ("Growth repair (in progress)", [EV / "PREREG_GROWTH_REPAIR_2026-12-04.md"], [EV / "PREREG_GROWTH_REPAIR_2026-12-04.sha256"], []),
    ]
    prereg_rows, prereg_results = [], []
    for name, docs, sidecars, results in chains:
        docs = [d for d in docs if d.exists()]
        sidecars = [s for s in sidecars if s.exists()]
        if not docs:
            continue
        for i, doc in enumerate(docs):
            last = i == len(docs) - 1
            r = verify(str(doc), sidecar=[str(s) for s in sidecars], results=[str(x) for x in results] if last else [])
            prereg_results.append(r)
            m = r.metrics
            flags = sorted({f.code for f in r.findings if f.severity in ("high", "medium") and (last or f.code == "PREREG_STATED_TIME_AFTER_LOCK")})
            prereg_rows.append([name, doc.name, m["prereg_locked_at"][11:19], m.get("stated_text", "-"),
                                "-" if m.get("stated_minus_lock_min") is None else f"{m['stated_minus_lock_min']:+.0f}",
                                f"{m['n_changed']} of {m['n_pinned']}" if last else "-",
                                f"{m['n_results_older_than_lock']} of {m['n_results_files']}" if last and results else "-",
                                ", ".join(flags) or "none"])
    flagged_chain = [r for r in prereg_results if r.has("PREREG_EDITED_AFTER_RESULTS")]

    # ---------------- Halo recipes ----------------
    rec = []
    for arm, seed in (("G", "20261202"), ("C", "20261202"), ("J", "20261202")):
        rec += recipe_audit(str(MR / "runs" / f"{arm}_s{seed}_meta" / "halo_config.yaml"),
                            evals=[str(OV / "growth_stage0" / "dev" / "challenge.jsonl"), str(OV / "growth_stage0" / "dev" / "regular.jsonl"),
                                   str(GP / "data" / "dev" / "paraphrase.jsonl"), str(CP / "cases" / "dev_public.jsonl"), str(CP / "cases" / "dev_para_public.jsonl")]
                            if arm == "J" else [], run_log=str(MR / "logs" / f"{arm}_s{seed}.log"))
        rec_head = [r for r in rec if r.check == "recipe"][-1]
        rec_head.title = f"Halo recipe: arm {arm}, seed {seed} (halo_config.yaml)"
    heads = [r for r in rec if r.check == "recipe"]
    # Positive control, in memory only: J's growth rows plus one row whose prompt is a CP dev item verbatim.
    dev_items = read_jsonl(CP / "cases" / "dev_public.jsonl")
    planted = read_jsonl(OV / "growth_stage0" / "train" / "sft.jsonl") + [
        {"messages": [{"role": "user", "content": json.dumps({k: v for k, v in dev_items[17].items() if k not in ("case_id", "item_id")})},
                      {"role": "assistant", "content": "{}"}]}]
    control = overlap(planted, dev_items, label="positive control: growth rows + 1 planted CP dev item")
    oracle_vs_dev = overlap(read_jsonl(S / "sft_singleturn.jsonl"), read_jsonl(CP / "cases" / "dev_public.jsonl"), label="CP oracle export vs CP dev")

    # =====================================================================
    # Write the report
    all_results = [r for _, _, rs in sections for r in rs] + prereg_results + rec + [oracle_vs_dev, control]
    status = lambda r: r.status  # noqa: E731

    ji = d_gate.get("UNDERPOWERED_DECISION_RULE")[0].evidence
    flips = d_gate.get("DECISION_FLIPS_ACROSS_SEEDS")[0].evidence["per_seed"]
    conf = {tuple(f.evidence["arms"]): f.evidence["differences"] for f in e_conf.get("TRAINING_BUDGET_CONFOUND")}
    jg, jc = conf[("J", "G")], conf[("J", "C")]
    fp = c_fp8.metrics["pairs"][0]
    bfcp = c_bf_cp.metrics["pairs"][0]
    leak = b_leaky.get("LEAK_HIDDEN_FIELD")[0].evidence
    lit = b_leaky.get("LEAK_LABEL_LITERAL")[0].evidence
    gpm = f_g_para.metrics
    fcpp = f_cp_para.metrics
    stated = [r for r in prereg_results if r.has("PREREG_STATED_TIME_AFTER_LOCK")]

    incident_rows = [
        ["A. Oracle SFT targets not inferable", "leakage inferability", f"{status(a_oracle)} / fix {status(a_fixed)}",
         f"oracle: {a_oracle.metrics['normalized']['conflicting_prompts']} prompts with 2+ targets, {a_oracle.metrics['normalized']['rows_in_conflict']}/{a_oracle.metrics['n_rows']} rows; "
         f"{a_oracle.metrics['groups']['groups_with_conflict_within']}/{a_oracle.metrics['groups']['n_groups']} pairs. Fixed export: 0/{a_fixed.metrics['groups']['n_groups']} pairs"],
        ["B. Intent leak via paraphrase_id", "leakage hidden-field", f"{status(b_leaky)} / fix {status(b_fixed)}",
         f"`paraphrase_id` predicts intent for {leak['accuracy']}/{leak['n']} held out (chance {leak['chance']}/{leak['n']}); spells it out in {lit['literal_correct']}/{lit['n']}"],
        ["C. Non-deterministic evaluation", "determinism", f"FP8 {status(c_fp8)} / bf16 {status(c_bf_g)}, {status(c_bf_cp)}",
         f"FP8 identical-argv reruns: {fp['identical_trajectories']}/{fp['cases']} identical, strict {fp['total_a']:g} vs {fp['total_b']:g} (three runs: {', '.join('%g' % t for t in c_fp8_3.metrics['totals'])}). "
         f"bf16: 56/56 growth, {bfcp['identical_trajectories']}/{bfcp['cases']} CP members identical"],
        ["D. Underpowered gate", "compare", status(d_gate),
         f"J seeds {', '.join('%g' % x.total for x in J_dev)} of 160; margin {ji['margin']:g} < J seed range {ji['seed_range']['J']:g}; "
         f"decision flips across seeds ({', '.join('%+g' % p['diff'] for p in flips)}); C has 1 seed"],
        ["E. Update-count confound", "compare (budgets)", status(e_conf),
         f"J vs G: {jg['optimizer_updates'][0]} vs {jg['optimizer_updates'][1]} updates (epochs equal); also J vs C: {jc['optimizer_updates'][0]} vs {jc['optimizer_updates'][1]}"],
        ["F. Script at ceiling", "baseline-ceiling", f"{status(f_g_ch)} / {status(f_cp)}",
         f"growth rules 56/56 vs best tuned {f_g_ch.metrics['best_tuned']['best_seed_total']:g}/56; CP router_exec 160/160 vs best tuned {f_cp.metrics['best_tuned']['best_seed_total']:g}/160"],
        ["G. Pre-registration records (extra)", "prereg verify", "FLAG",
         f"{len(stated)} of {len(prereg_results)} prereg documents state a clock time 5+ min after their real hash time (max "
         f"{max(r.metrics['stated_minus_lock_min'] for r in stated):.0f} min); CP Stage 0: pinned baselines.py and freeze.py edited after the first dev baseline outputs "
         "(disclosed in the erratum and re-frozen in FREEZE_CP_STAGE0.json at 19:46:30)"],
    ]

    L: list = []
    w = L.append
    w(f"# Assay Lab rigor audit ({BRAND} {__version__})")
    w("")
    w(f"Generated {started.isoformat(timespec='seconds')} by `assay_lab/rigor_kit/audit_assay_lab.py`; regenerate with `cd assay_lab/rigor_kit && python3 audit_assay_lab.py`. "
      "CPU only, standard library, no network. Development artifacts only: the kit's sealed-set guard refuses any `final_*` path, and none was opened. "
      "This is a snapshot: other agents were writing new pre-registrations and launching runs while it ran, and inputs are explicit file lists, so new results are not picked up until the audit is rerun.")
    w("")
    w("## Incident replays")
    w("")
    w(md_table(["incident", "check", "status (incident / fix)", "numbers the kit computed"], incident_rows))
    w("")
    w("All six requested incidents reproduce from files on disk, with one caveat on C: the brief's 'three identical reruns' is only two. The two `local_checks` reruns share an identical argv. "
      "The first 0/56 run came from `eval/growth_base/run_growth_base.py`, whose meta records no argv. So the clean replay is the pair (1 vs 5 strict, 12/56 identical trajectories), and the three-way table is shown for completeness.")
    w("")
    if flagged_chain:
        ed = sorted({Path(f.evidence["file"]).name for r in flagged_chain for f in r.get("PREREG_EDITED_AFTER_RESULTS")})
        w(f"Replay G is a known, handled event that the kit also catches. CP Stage 0 pinned {', '.join('`' + e + '`' for e in ed)} in AMENDMENT1, and both were edited after the first dev baseline outputs were written. "
          "`PREREG_CP_STAGE0_AMENDMENT1_ERRATUM.md` discloses both edits: a pooled-paraphrase aggregation bug, and a change to the hashed file list. Its diff shows that only the pooled rows changed. "
          "`FREEZE_CP_STAGE0.json` (19:46:30) then hashes the erratum and the new code. "
          "The kit flags the edit because AMENDMENT1's promise ('hashed before any baseline was run on any development case') no longer covers `baselines.py`. Quote the erratum wherever pooled CP paraphrase baselines appear.")
        w("")
    w("## New findings about the current pipeline")
    w("")
    gp_best = gpm["best_tuned"]["best_seed_total"]
    w(f"1. **A cheap script beats every tuned arm on the growth paraphrase set, by a wide margin.** The train-only word-overlap router scores "
      f"{gpm['baselines']['train_router']['total']:g}/56 on `growth_paraphrase_dev` (its own RESULTS.json). The best tuned seed scores {gp_best:g}/56, and G and J range "
      f"{min(min(r.total for r in growth_runs(a, 'paraphrase')) for a in 'GJ'):g}-{gp_best:g}. The frozen four-regex rules parser ({gpm['baselines']['rules']['total']:g}/56) also beats every tuned seed. "
      "`PROJECT_DECISION_RECORD.md` and `growth_paraphrase_dev/SUMMARY.md` quote the script numbers, and `modal/STAGE1_RESULTS.md` quotes the tuned ones without the script reference; none of the three puts them side by side. On this set the tuned models lose a robustness that a word-overlap router keeps. "
      f"On the challenge layout, the same train-only router (it saw only the four training phrasings) scores {f_g_ch.metrics['baselines']['train_router']['total']:g}/56, "
      f"also above the best tuned seed ({f_g_ch.metrics['best_tuned']['best_seed_total']:g}/56). On CP paraphrase the script is at or above the tuned arms, but within noise we cannot size yet: "
      f"router_exec {fcpp['baselines']['router_exec']['total']:g}/453 against the best tuned seed {fcpp['best_tuned']['best_seed_total']:g}/453, with C on one seed. "
      "So on every dev set with a script reference, a script scores at or above the best tuned seed. Any 'learned' claim needs a set where the script fails.")
    w(f"2. **J vs C is budget-confounded too, in the Stage 1 gate and in the new 3 x 3 comparison.** J trained {jc['optimizer_updates'][0]} optimizer updates and C {jc['optimizer_updates'][1]} "
      f"({jc['optimizer_updates'][0] / jc['optimizer_updates'][1]:.2f}x), with {jc['unmasked_tokens'][0]:g} against {jc['unmasked_tokens'][1]:g} target tokens. These come from the Halo logs. "
      "The 3.2x J-vs-G gap is already flagged, and `PREREG_GROWTH_REPAIR` matches it with a G198 arm. "
      "`STAGE1_RESULTS.md` and `PREREG_J_VS_C_3SEED` both record 136 and 198 steps, but neither names the gap as a confound, and the new C seeds again train 136 steps. "
      "That is fine for the prereg's stated question (which checkpoint ships). It is not fine for a causal reading such as 'adding growth rows costs CP accuracy': J also trained 1.46x longer.")
    w(f"3. **Times written inside pre-registrations are unreliable in {len(stated)} of {len(prereg_results)} documents.** Each states a clock time 5 or more minutes after the file was actually hashed. "
      "Read naively, some would look post hoc: Stage 1 AMENDMENT1 says '~02:20', later than the first Stage 1 evaluation result (01:54:33), but its file was hashed at 01:48:24. "
      "`modal/STAGE1_RESULTS.md` records the real times for Stage 1 by hand; the kit makes the check mechanical for every prereg. The newest preregs (`J_VS_C_3SEED`, `GROWTH_REPAIR`) state times within a minute of their hash times.")
    w("4. **No train/dev contamination was found, and no hidden-field leak remains in any shipped dev file.** "
      f"Train prompts against the dev sets give a maximum distinctive-content containment of {max(r.metrics.get('containment_max') or 0 for r in rec if r.check == 'leakage.overlap'):.2f}. "
      "That holds for growth regular, challenge and paraphrase, and for CP dev and dev paraphrase, against J's full recipe. "
      f"As a positive control, one CP dev item (ids removed) pasted into the growth training rows is caught: containment {control.metrics['containment_max']:.2f}, "
      f"{', '.join(sorted(control.codes()))}. "
      f"The pre-fix oracle export reaches {oracle_vs_dev.metrics['containment_max']:.2f} against CP dev. "
      "Scanning every non-claim public field of the growth and CP dev files against intent, verdict, failure mode and claim type finds no leak. "
      "The competition README says the judges check for duplicates; this is the same check, run before they do.")
    ok = all(not any(f.code.startswith("HALO_") and f.severity in ("high", "medium") for f in h.findings) for h in heads)
    j = lambda xs: " / ".join(f"{x:,}" if isinstance(x, int) else str(x) for x in xs)  # noqa: E731
    logged = j(h.metrics["log"]["num_examples"] for h in heads)
    rows = j(h.metrics["rows"] for h in heads)
    filt = j(h.metrics["log"].get("filtered_out", [[None]])[-1][0] for h in heads)
    steps = j(h.metrics["log"]["total_optimization_steps"] for h in heads)
    expect = j(h.metrics["expected_optimizer_updates"] for h in heads)
    w(f"5. **The Halo runs {'match' if ok else 'do NOT all match'} their recipes.** For G, C and J (seed 20261202), Halo's log shows `Num examples` {logged} "
      f"against dataset rows {rows}, filtered-out counts {filt}, and `Total optimization steps` {steps} against HF arithmetic on the recipe ({expect}).")
    w("")
    w("## Gaps (what this audit does not cover)")
    w("")
    w("- **Train against final is not checked.** The final sets are sealed by design. Run the overlap and hidden-field checks once, with `HALO_RIGOR_ALLOW_SEALED=1`, immediately before the single final run, and record that run.")
    w("- **Baseline per-case scores are aggregates.** Growth rules, router_exec and the paraphrase routers are read as k/n from their result files. When k = n, per-case is exact (every case passes); otherwise only totals are compared.")
    w("- **The CP paraphrase gate (J - C >= +23) has one C seed.** The `J_VS_C_3SEED` run in progress will give C three seeds; rerun this audit then.")
    w("- **Lock times are file mtimes for most sidecars.** Only two sidecars carry a `(hashed <time>)` line. The kit's own `prereg lock` records the real clock; use it from now on.")
    w("- **The overlap check is lexical**, on word 5-grams with template text removed. It catches copies and near-copies, not semantic paraphrases of training items.")
    w("")
    w("## Pre-registration records")
    w("")
    w(md_table(["study", "document", "hashed at (PST)", "time stated in the document", "stated - hashed (min)", "pins changed", "results older than lock", "flags"], prereg_rows))
    w("")
    for r in flagged_chain[-1:]:
        w(r.to_markdown(level=3))
    cur = None
    for group, heading, rs in sections:
        if group != cur:
            w({"A": "## A. Target inferability", "B": "## B. Hidden-field leakage", "C": "## C. Determinism", "D": "## D. Seed noise and decision rules",
               "E": "## E. Training-budget confounds", "F": "## F. Baseline ceiling"}[group])
            w("")
            cur = group
        if len(rs) > 2 and group == "B":
            w(f"### {heading}")
            w("")
            rows = []
            for r in rs:
                top = max((t for t in r.tables[0].rows if t[1] == "scanned"), key=lambda t: t[5], default=None)
                rows.append([r.title.replace("Hidden-field leakage: ", ""), r.status, r.metrics["n"], r.metrics["fields_scanned"],
                             f"{top[0]} ({top[3]} vs chance {top[4]})" if top else "-"])
            w(md_table(["file and label", "status", "rows", "fields scanned", "most predictive scanned field"], rows))
            w("")
            w("CP rows are held out by matched pair (`_x`/`_y` stripped from the case id). On the paraphrase file, the pair is also held out across its paraphrase styles. "
              "The styles of one pair share `item_id` and labels, so holding out one style at a time lets `item_id` look up its own label (904/906). That would be a grouping artifact, not a leak into new items.")
            w("")
            continue
        for r in rs:
            w(r.to_markdown(level=3))
    w("## Halo recipe audits (Stage 1 runs, seed 20261202)")
    w("")
    for r in rec:
        if r.check == "recipe":
            w(r.to_markdown(level=3))
    w("Overlap of J's full training mix (growth + CP rows) against each dev file:")
    w("")
    w(md_table(["eval file", "status", "exact", "contained", "near", "max containment", "median containment"],
               [[r.title.split(" vs ")[-1], r.status, r.metrics["exact_duplicates"], r.metrics["contained_in_a_training_prompt"], r.metrics["near_duplicates"],
                 r.metrics["containment_max"], r.metrics["containment_median"]] for r in rec if r.check == "leakage.overlap"]))
    w("")
    w(oracle_vs_dev.to_markdown(level=3))
    w(control.to_markdown(level=3))
    rel = lambda t: t.replace(str(ROOT) + "/", "")  # noqa: E731  (paths relative to the project root)
    (HERE / "AUDIT_ASSAY_LAB.md").write_text(rel("\n".join(L).rstrip() + "\n"), encoding="utf-8")
    payload = {"tool": BRAND, "version": __version__, "generated": started.isoformat(timespec="seconds"),
               "incidents": incident_rows, "results": [r.to_json() for r in all_results]}
    (HERE / "audit_assay_lab.json").write_text(rel(json.dumps(payload, indent=1, default=str)) + "\n", encoding="utf-8")
    print(f"wrote {HERE / 'AUDIT_ASSAY_LAB.md'} and audit_assay_lab.json ({len(all_results)} results, "
          f"{sum(r.status == 'FLAG' for r in all_results)} flagged)")
    for row in incident_rows:
        print(" ", row[0], "|", row[2])
    return 0


if __name__ == "__main__":
    sys.exit(main())
