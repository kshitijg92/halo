# Choice of the V3C checkpoint and measurement

13 December 2026. We chose the following rule before training. This is a release-driven refit. Historical model selection and earlier outcomes on this split were known. We kept the earlier reports separate from the comparison here.

Train a fresh rank-16 LoRA on Qwen3-8B with the entire retained file, seed 20261202. No replacement examples or hyperparameter sweep. Use the first numerically valid last checkpoint at step 2442. Require six saves at 407-step intervals, a matching trainer step count, finite tensors and nonzero LoRA B updates. A technical failure can justify repeating the same settings, with an account of what failed.

Compare the public base and the new adapter in one H200 job, in order base then trained at seeds 1, 2 and 3. Preserve the seven final input digests and evaluation code. Use the default Hugging Face engine, budget A, no thinking, greedy decoding and bf16. Each pass must have 67 growth challenges and 192 matched pairs. Score half the challenge strict fraction plus half the strict pair fraction and average the exact seed scores. The regular layout, verdicts without a proof requirement, behavior on fictional missing observations and broader checks stay outside this score.

Only aggregate results are used in this analysis. Retain every score. Neither the primary comparison nor the supplementary checks can select a checkpoint. We hold the archived V3T diagnostic procedure fixed for the missing-observation exercise and the associated ARC check, changing the adapter, label and pins. The [general diagnostic](general/job/DESIGN.md) was designed separately before inference. The two diagnostic panels measure selected skills and cannot predict a hidden benchmark.
