# J vs C, 3 seeds × 3 seeds, Cell Painting: results

Run agent, 2026-12-04 (system clock).

- **Prereg:** `assay_lab/eval/PREREG_J_VS_C_3SEED_2026-12-04.md`, sha256 3ca0b9a4…, hashed at 10:43:04. The C seeds launched after that, at 10:43:46. The analysis script is `analyze_jc.py` (7373a38c…), unchanged.
- **Data:** development sets only. No `final_*` file was used.
- **What this does not change:** the single-seed Stage 1 gate (seed 20261202: J not promoted, CP dev J − C = −6) stands as recorded. This is a separate comparison.

## Result

| Set | J − C, 3-seed means [95% interval over pairs and seeds] | Reading (prereg rule) |
|---|---|---|
| CP dev (160 pairs) | **+0.67 [−7.00, +9.67]** | **Inconclusive.** The interval includes 0 but extends beyond ±4. |
| CP dev paraphrase (453 units) | **+0.33 [−13.33, +17.67]** | **Inconclusive.** The interval includes 0 but extends beyond ±12. |

- **The 3-seed means are almost equal.**
  - Dev: J 153.3 against C 152.7.
  - Paraphrase: J 430.7 against C 430.3.
- **The intervals are wide because C varies across seeds.**
  - C's seed 20261204 scored 145/160 on dev and 416/453 on paraphrase; most of its losses are in FM4 (80.6% on dev) and FM2.
  - C's seed range is 145–157 on dev and 416–439 on paraphrase. J's is 150–156 and 429–432.
  - C's dev range is 12 pairs, three times the Stage 1 gate's 4-pair margin. That gate still stands as recorded.
  - C s20261204 is a valid run, so its low score is seed variance, not a broken run:
    - it passed every validity check (1,080 examples, 136 steps, collator dump 32/32, `checkpoint-136` loaded);
    - re-scoring found 0 mismatches;
    - its `halo_config.yaml` differs from the other C seeds' only in seed and output_dir;
    - C s20261203 ran the same image and code and scored 157 and 436.
- **Units where one arm's 3-seed mean is higher:**
  - Dev: J higher on 9, C higher on 5, equal on 146.
  - Paraphrase: J higher on 26, C higher on 23, equal on 404.
- **Per failure mode:** no difference excludes 0.

**For the one-checkpoint choice:** on Cell Painting, J and C cannot be told apart at 3 × 3 seeds, and J has the narrower seed range. The growth repair batch, however, shows J distinguishably below the 198-update growth-only arms on growth regular and paraphrase; see GROWTH_REPAIR_RESULTS.md.
