# V3 amendment A4: confirmation seeds 2 and 3 (trimmed protocol). Written before either seed was launched.

**User decision (Dec 4, about 23:17 PST, AskUserQuestion): "Trimmed, within $120".** §5 says seeds 2–3 run only if V3 ships and only with budget approval. V3 seed 1 passed rules 1–3 (`results/SHIP_RULE_V3_s20261202.json`). Claude's Modal lanes stood at about $77 of $120.

## Protocol (specs `train/spec_v3_s20261203_trim.json` and `train/spec_v3_s20261204_trim.json`)

Both specs are derived mechanically from `train/spec_v3_s20261202.json`.

- **Training:** identical. Same data, recipe, schedule and 2,250 updates, with seeds 20261203 and 20261204.
- **Checkpoint: fixed, not selected.** Each seed uses its own last checkpoint (step 2250, 3.0 passes), via `LATEST:/vol/runs/V3_s<seed>`. That is the checkpoint index seed 1's rule chose. The preflight, the five probes and the selector are not run.
- **Evaluations kept:**
  - the five dev evals (growth challenge, regular and paraphrase; CP dev and dev_para), exactly as seed 1;
  - the growth and CP open held-out sets, with stall 1200 per A3;
  - G4 generation, then local G4 scoring including IFEval via `lab_regress.py::score_ifeval`.
- **Evaluations dropped:** the v2 and kill open held-out sets. They are slow and descriptive.

## Reading (pre-stated)

- **The shipped checkpoint stays V3 seed 1.** Seeds 2–3 are confirmation and are reported as such.
- **Per-seed rules.** Rules 1–3 are computed per seed with `eval/ship_rule_v3.py` (sha 13f1a16d…, unchanged), with label overrides. In that mode the script forces `ship: false`; only the per-rule pass flags and intervals are read.
- **3-seed summaries.** Report the V3 3-seed mean and range against JM's 3-seed mean and range on growth challenge and CP dev, and the per-seed GH-L/GH-X intervals.
- **Escalation.** If any seed fails rule 1, rule 2 GH-L or rule 3, that is reported in the writeup's headline, and the user is asked whether to keep shipping seed 1 before submission.

## Cost

About $12–13 per seed: 2.25 h training plus about 30 min of evals at $4.395/h. The two seeds run in parallel. The lane guard stays at $60, and Claude's projected Modal total is about $103 of $120.
