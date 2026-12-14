# Paired release measurement

Recorded 13 December 2026 before launch. The original evaluation and the later H200 reproduction ran each arm in a separate job. We planned one further check to match the same-job wording in section 3 of the Halo template. Use the first complete paired job as the release score regardless of the result. Preserve both previous series. No choice of checkpoint, prompt, interpretation rule or cases depends on the result.

Use a single two-H200 job and the same evaluation code archive as the H200 reproduction. Verify the 140 supplied prompts. Recover 23 prompts from 18 additional sources once and verify their hashes. For each seed in order 1, 2 and 3, launch a fresh vLLM server for the base and then a fresh one for the merged r3 model. The same scorer must accept all 163 claims on every pass. A technical failure is the sole reason for repeating the check. Retain aggregate counts only.

Use exclusion F1 per seed and average the three exact fractions for each model. Round the base upward and r3 downward to six places in the manifest. All measurements use the same 95 papers. A repeat can assess stability under the stated conditions. It cannot show performance on new papers.
