# GH-I: independent held-out growth test. Pre-registration (frozen)

Draft written Sat Dec 5 2026, 11:35 PST (`date`), by the GH-I lane (a Claude Opus 5.5 subagent). **This is a draft and is not hashed.** The coordinator reviews it, then hashes and freezes it **before** any model is run on GH-I. No model has been run on GH-I. This lane read no model output on any held-out set.

## 1. Why GH-I exists

V3's held-out growth sets share V3's training generator, wording pools and data source:
- GH-L holds out BRCA lines;
- GH-X holds out HMS center-1 plates.

GH-I changes three things at once:
- the **data source**: NCI-ALMANAC, screener 1A, never used in any V3 or JM training;
- the **episode code**: a new sampler, `build_indep.py`, which imports neither V3 growth generator;
- the **claim wording**: new sentences from a model whose text never entered V3.

The frozen growth environment, its rule text, the menu, the scorer and the eval loop are unchanged. GH-I asks whether V3's growth gains carry over when both the data and the wording are new.

## 2. The set (frozen by the coordinator's hash, not by this draft)

| Item | Value |
|---|---|
| File | `assay_lab/v3/indep/growth_indep.jsonl`, 288 episodes; sha256 in `MANIFEST_INDEP.json` |
| Cells | 4 intents (loss, half, both, either) × 3 verdicts (supported, refuted, unresolved) × 24 |
| Source rows | NCI-ALMANAC `ComboDrugGrowth_Nov2017`. Screener 1A, single agents only, complete 5-dose series on one plate. Only plates in the **open** half of W4b's 1A plate split; the sealed half is untouched. |
| Values | Every displayed number is the file value × 1000, exactly: endpoint = TESTVALUE, time_zero = TZVALUE, vehicle = CONTROLVALUE (plate-level mean absorbance readings). PercentGrowth is never shown. |
| Units | 52 NCI-60 cell lines, 97 NSC compounds, 214 plates; each (plate, line, compound) series is used at most once. No GH-I line is a V3 training line in any family, a line of any family's open held-out set, or a GH-L sealed line. Other families' sealed sets were not opened. |
| Clusters | cell line (`hidden.cluster`); 3–7 episodes per line |
| Synthetic nulls | 104 of 288 episodes carry a masked target control: all 96 unresolved episodes, plus 8 that resolve through a null. ALMANAC has no missing controls. The other 184 use real controls only. |
| Wording | 96 sentences (24 per intent) written by Nebius `openai/gpt-oss-120b`. Each passed two blind formal translations (Qwen3-30B-A3B and DeepSeek-V4.1-Flash) scored against the frozen `decide()` grid. A removal-only review veto dropped 2 that passed both checks but use "within … half", which can be read as ±50%. MiniLM cosine to every V3 training claim is ≤ 0.872. Each sentence is used exactly once per verdict of its intent. |
| Layout | full 7-column orders from the **held-out** order class; 2–5 rows; density column shown in half of each cell |
| Oracle | 288/288 strict through `run_v3_eval.py --generator scripted` (`oracle_replay/`) |

## 3. Models (fixed)

| Label | Model | Adapter |
|---|---|---|
| base | Qwen3-8B (`/vol/qwen3-8b`) | none |
| JM | same | `/vol/runs/JM_s20261202/checkpoint-334` |
| V3 | same | `/vol/runs/V3_s20261202/checkpoint-2250` |

- **Run:** one Modal job, `spec_indep_eval.json`, launch line in `spec_indep_eval.meta.json`.
- **Runner:** `run_v3_eval.py` with the frozen growth loop (`model_dev.run_batch`, chat.jinja), budget A (thinking off, greedy, 128 new tokens).
- **Scope:** each model runs once on all 288 episodes.
- **Re-runs:** only after an infrastructure failure, such as a crash or timeout before the summary is written. Re-run the whole step and report both attempts.

## 4. Planned comparisons

- **Primary metric:** strict rate. The frozen scorer counts an episode as strict when the verdict is correct and the cited target-row facts, using only controls opened in the episode, make `decide()` return the gold verdict.
- **Differences:**
  1. V3 − base
  2. V3 − JM
  3. JM − base
- **Interval:** a paired cluster bootstrap.
  - Resample the 52 cell-line clusters with replacement, B = 10,000, `random.Random(20261204)`.
  - Each resample uses the same clusters for all three models.
  - A rate is strict episodes over episodes in the resample; the interval is the 2.5th to 97.5th percentile.
- **Code:** `analyze_indep.py`. It was tested on the scripted oracle replay and on a synthetic perturbation, never on model output.
- **The runner's own summary interval is not the planned analysis.** It is unpaired, with B = 2,000.
- **Reporting:** all results are **descriptive**. There is no ship rule, no significance threshold, no multiplicity correction and no early stopping. Every interval is reported as computed.

**Strata**, also descriptive and run by the same script:
- all 288 episodes;
- the 184 real-controls-only episodes;
- each intent (72);
- each verdict (96).

**Also reported:** verdict accuracy, the share of episodes with an invalid action, and unresolved recall.

**Reading.**
- GH-I is set beside V3's open GH-L/GH-X results, which come from the existing runs, in the same three comparisons.
- The writeup states whether the sign and rough size of V3 − JM and V3 − base on GH-I match those on GH-L/GH-X.
- With 52 clusters, differences under about 8–10 points will read as "within noise". That band is an estimate and is not pre-committed.

**Exclusions:**
- None after the run: all 288 episodes count.
- An unparsable or missing reply scores as not strict, as the frozen loop already does.

## 5. Known limits, stated before the run

1. **The frozen rule text misstates this readout.**
   - Every prompt carries the frozen sentence "Counts are cells, shown to two decimal places or fewer". GH-I values are SRB-scale absorbance readings × 1000, not cell counts.
   - Changing the text would move the prompt off the frozen eval, so it was kept byte-identical.
   - Gold labels are unaffected, because both comparisons are scale-free. A model that reasons about plausible cell-count magnitudes could still behave differently.
   - W4b's earlier judgment (`sources_almanac/PROFILE.json` `fit_judgment`) was that ALMANAC belongs in the v2 family for this reason. GH-I accepts that cost in exchange for an independent test of the growth task.
2. **Unresolved verdicts come from synthetic masks.**
   - Unresolved cases (and 8 null-resolved cases) use masked controls, the same mechanism as the V3 generators; ALMANAC never has missing controls.
   - The 184 real-controls stratum is reported separately for this reason.
3. **All rows of one table share a plate**, so they share the same time-zero and vehicle readings. The scorer still requires the target row's own controls to be opened and cited.
4. **Some verdicts can be partly guessed from the dose response.**
   - The ratio of the target endpoint to the largest endpoint shown predicts supported vs refuted at 0.79–0.90 (chance 0.5).
   - V3's open GH-L (0.66–0.82) and GH-X (0.64–0.90) show the same cue (`work/check_report.json`).
   - This inflates verdict accuracy, not strict, because strict needs opened and cited controls.
5. **AND/OR one-clause cases lean on FT.** Rows with loss true and half false (TF) are rare in 1A: 64 of 12,168 kept rows, because time zero is usually below half of the vehicle. GH-I uses 22 of them.
6. **The wording model is not entirely new to the project.** gpt-oss-120b was one of V3's wording *checkers*, but none of its output entered V3 data. GH-I's checkers are Qwen3-30B-A3B (V3's generator, here used as a checker only) and DeepSeek-V4.1-Flash. A Claude agent wrote the GH-I prompts, which state the formal semantics only.
7. **Molecules may recur under different labels.** Compounds are NSC numbers, and no NSC-to-name map was downloaded, so a GH-I molecule may be one V3 knows by name. No (cell line × compound) pair can recur, because no GH-I cell line is a V3 line.
8. **ALMANAC carries no licence statement** (US federal data). The user deferred the licence question.
9. **A future V4 could break GH-I's independence.** If V4 ever trains on ALMANAC (W4b's FF/FG plan), GH-I is no longer independent for that model. The 1A drugs and lines also appear at FF/FG.
10. **Target doses are always high.** Every target is the 3rd, 4th or 5th of its series' five doses (13 of 24 per cell at the top dose), because loss- and half-true rows sit at high doses. The histogram is identical across verdicts within each intent, so it carries no verdict information, but the tables lean to high doses.
11. **Some rows are dropped by the frozen builder's validity rule.** Rows with endpoint ≥ vehicle are excluded (3,543 of 15,725 eligible open-half single-agent rows), mirroring `growth_stage0` (0 ≤ endpoint < vehicle). The set therefore never shows a treated reading at or above its vehicle.
12. **Most "either" sentences use a bare "or".** English reads it as inclusive, and both checkers translated it that way. Only two sentences say "(or both)", and two use "either … or" without it. A model that reads "either … or" as exclusive would differ on TT rows; there are 6 such either episodes, 4 with real controls.
13. **A drop on GH-I cannot be attributed to one cause.** Source, sampler and wording all change at once. A companion render of the same 288 episodes with V3's frozen regular sentences would separate wording from data. It is cheap to build, but it was **not built** and would need its own pre-registration line.

## 6. Coordinator review and freeze

Reviewed and frozen by the coordinator (Claude Opus 5.5, main session) on Sat Dec  5 11:42:49 PST 2026 (`date`), before any model was run on GH-I. Sections 1–5 above are the lane's draft, unchanged apart from the title. Additions:

- **Frozen files** (sha256 in `PREREG_INDEP.sha256`): this file, `growth_indep.jsonl`, `spec_indep_eval.json`, `analyze_indep.py`, `MANIFEST_INDEP.json` and `extra_files_indep.txt`. The analysis runs exactly as `analyze_indep.py` is frozen here. Any change after the run is a dated amendment, reported beside the frozen analysis.
- **Spend:** one Modal job, `assay-lab-v3-indep`, under the V3 spend guard (hard stop of all `assay-lab-v3-*` apps at a $60.00 estimate). The estimate before launch is about $1, from the earlier growth step times (about 250 s per 600 episodes on an H100).
- **Checkers:** DeepSeek-V4.1-Flash and Qwen3-30B-A3B served only as blind checkers. None of their text is in the set. All 96 sentences in the set come from gpt-oss-120b.
- **Integrity context:** the same day's raw-row check (`assay_lab/v3/integrity/INTEGRITY_REPORT.md`) found 0 shared rows between V3 training and V3's open held-out sets. GH-I's lines are disjoint from all V3 lines, as described in section 2.
- **Role in the entry:** GH-I is descriptive evidence for the writeup. It is not part of V3's ship rule, and it cannot change which checkpoint ships.
