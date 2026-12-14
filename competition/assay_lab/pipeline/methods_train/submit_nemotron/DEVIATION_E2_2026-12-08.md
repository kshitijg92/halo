# E1/E2 measurement note (Dec 8 2026, ~23:20 PST, written before any E1/E2 run)

This is a submission-rule measurement, not a new test. The one-time test result stays the primary, reported unchanged:
key P, extract arm, r3 0.800 vs base_on_extract 0.687, `methods_train/test/RESULTS_TEST.md`.

**Why.** The ft-nemotron manifest needs `result.repeats` ≥ 3, measured on base and on our checkpoint through the shipped
eval_command. These runs supply those numbers.

**Fixed in advance:**
- **Command:** the eval command in `eval_pkg/run_eval.py` against a vLLM 0.32 server (Halo image `vllm-0.32.0-1.3.0`, TP2,
  `--trust-remote-code`, `--mamba-ssm-cache-dtype float32`) on H100:2. The data is `eval_pkg/data` with all 163 claims; the 18 NC
  papers are fetched from Europe PMC at run time and hash-checked.
- **Metric:** out_of_scope F1 of the extract arm after `rule_m.decide`. Invalid counts as wrong.
- **Models:**
  - base: the Lightning bf16 copy on the volume, hash-verified against the Hub;
  - ours: `/vol/runs/METHODS_lightning_r3_s20261215/checkpoint-66`.
- **Seeds:** 1, 2, 3 for both models. Also r3 at seed 20261214 (E1 parity, compared claim by claim with the test's preds).
  vLLM seeds each request while the test seeded the engine, so E1 is not expected to replay the test token for token.
- **Reported:** mean and per-seed F1 for each model, and the difference. The one-time result goes beside them. Every run is
  reported, including any that fail. A failed or partial run is re-run once at most, and the reason is logged.
