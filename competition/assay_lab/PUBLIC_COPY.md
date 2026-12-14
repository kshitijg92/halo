# Reproducing this copy

This snapshot descends directly from Halo’s competition base. Development histories are retained privately. The original server checks, separate jobs and paired release study are all documented in [results](results/README.md). A date in an archived note does not certify when the organizers first saw it.

[Use the evaluation command](methods_eval/README_EVAL.md) with the [Hub dataset](https://huggingface.co/datasets/kshgupta1/assay-lab-methods-eval-nemotron). The evaluator verifies the three file digests in [DATA.sha256](methods_eval/methods_eval/DATA.sha256). The Git tree carries [the dataset card](methods_eval/data/DATASET_CARD.md) and [article notices](methods_eval/data/ATTRIBUTION.jsonl). It omits a second copy of the three evaluation files and three historical test or parity dumps. A fetch failure, mismatch or missing reconstruction is a failed reproduction. Never report a partial cohort as the 163-claim result.

The [training notices](train/ATTRIBUTION.jsonl) cover 430 papers and 704 rows. The [evaluation notices](methods_eval/data/ATTRIBUTION.jsonl) cover 77 openly distributed papers and 140 rows. The other 23 prompts are reconstructed separately. No source-paper identifier or episode identifier from the 95 evaluation papers and 163 claims appeared in the corresponding training set. [Count-only check](results/overlap/identifiers.json). This comparison cannot exclude cited-paper overlap, textual similarity, appearances in other corpora or pretraining exposure.

Each of the 507 distributed credits has a licence link. The notices distinguish original article text, links in current archive permissions and DOI deposits. One link to a licence comes from a DOI deposit with publication version unspecified. Review third-party credits separately. These checks document attribution and leave the pinned model, training examples, prompts, scoring code and original labels unchanged.

Historical scripts and logs use a generic path where the source recorded a local account. The path token /workspace/participant denotes the old working directory. [The copy inventory](public_copy.json) maps historical digests to their relocated copies. Original manifests describe the historical files, which can differ from the relocated ones.


## What changed in the executable copies?

[Measured files](results/evaluators.json) and [portable files](results/portable_evaluators.json) are separate inventories. The six moved vendor files differ from their originals solely by substitution of the local path. The loader changed the same path, reads [PUBLIC_FILES](methods_eval/methods_eval/vendor/PUBLIC_FILES) and checks the SHA-256 of that list before verifying all 14 contents. [VENDOR.sha256](methods_eval/methods_eval/vendor/VENDOR.sha256) stays as a historical record. The new scoring utility checks these portable hashes when combining fresh results. The prompt-recovery utility also pins the relocated loader and scorer.

The [source assignment experiment](results/source_swap/README.md) includes two plan hashes. The portable plan changes only the loader digest. The two plans pin identical prompt and answer-key digests, server sampling and reader code. Replays of synthetic responses use the portable files. The original report remains attached to the measured plan.

