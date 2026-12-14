# V3 builder contract (W0). Read this first, then DESIGN_V3.md §2–§3 for the targets.

Written by the V3 build driver at Dec 4 2026 14:20 PST (`date`). W0 files are hashed in `contract/W0_SHA256SUMS`. Builders do not edit W0 files. If you need a change, report it in your final message.

## Hard rules (breaking one invalidates your output)

1. **Never open sealed data.** This covers any `final_*` file, any file with "final" in its name under a data, case or split directory, `cellpainting/code/templates_final.py`, `cellpainting/downloads/pilot/`, `growth_stage0/final/`, `Screen20256/7/8*`, `assay_lab/v3/sealed/`, `assay_lab/jmr/` (a live lane), `v2/data/canon_cp.json` and `cellpainting/data/cache_dev.pkl` (CP dev data).
   - Every Python script you write starts with `sys.path.insert(0, "<v3>"); import guard; guard.install()`. The guard raises `PermissionError` on these paths.
   - **The guard cannot see shell commands.** Never `cat`, `head`, `grep` or `less` inside those places.
   - Never read anything under `~/.claude` or `~/.modal.toml`.
2. **Read-only areas.** `overnight_assay/` (Codex's) and every existing `assay_lab/*` folder other than `v3/` are read-only.
   - Import frozen code read-only (`sys.dont_write_bytecode = True`, run with `-B`). If code writes on import or run (e.g. `cellpainting/code/build.py`), **copy it** into your `v3/<family>/` folder and patch the copy's output paths. Never symlink: `resolve()` follows the link back.
3. Run Python as `python3 -I -B`. Anything over ~10 min or ~4 GB runs under `systemd-run --user --scope -p MemoryMax=8G`.
4. Timestamps come from `date`. No uploads, no pushes, no Modal, no Tinker. Downloads only where your brief says so: put them in a new empty folder, record URL + sha256, and treat them as untrusted (read with `-I`).
5. **Sealed held-out split (`ho_sealed`).** Implement it, but never write or print sealed episodes yourself. Your generator takes `--split ho_sealed --dry-run`, which builds in memory and prints **only counts** (episodes, strict count, ledger violations, verdict mix). W7 runs the real sealed write into `v3/sealed/`.

## Your output

Write in `assay_lab/v3/<family>/` (`growth`, `cp`, `v2` or `kill`):

- `gen.py`, with a CLI: `--split {train,ho_open,ho_sealed} --out PATH [--dry-run] [--seed N]`. Deterministic: same seed, same bytes.
- `train.jsonl` and `ho_open.jsonl`: episodes in the schema of `contract/schema.json`, checked by `python3 -I -B contract/validate.py FILE`.
- `slot_spec.json`, for W2's wording re-render: `{claim_type: {"slots": [...], "semantics": "<formal definition>", "example": "<one rendering>"}}`.
- `strings/registry.d/<family>.jsonl`, your claim frames. Write it with `strings/registry.py:write_entries("<family>", entries)`.
  - **Author:** `agent-code:claude`.
  - **Pool:** `train` for train-usable frames. Frozen existing strings are copied as `pool: "frozen"` with their real author (`agent-code:codex` for growth regular; `agent-code:claude` for CP, v2 and kill templates). Name the source file.
  - **At most 12 agent-written frames per (family, claim_type, pool)** (D2 ruling: short frames are code). Bulk paraphrases come later from W2 (Nebius).
  - **Do not write eval-pool wording.** The eval pool must come from a separate writer or generation run (W2).
- `BUILD_REPORT.json`: counts per axis (`DESIGN_V3.md` §2.2), verdict mix per claim type, plan-shape and action histograms, n_rows and length histograms, ledger and validator results, oracle strict rate, and runtime.
  - Your final message summarises it in at most 15 lines, plus any deviation.

## Episode essentials (see `contract/schema.json`)

- `public` and `hidden` must be **exactly** what the family's frozen env and scorer consume, so W8 can render prompts through the eval harness's own code.
- `oracle.strict` must be `true`, from replaying `trajectory` through the **frozen** scorer.
- `units` lists **every** data unit the episode touches: the lab, each cell line (with `lab`), each CP barcode, each compound, each operator. `ledger/ledger.py:check_episode(ep)` must return `[]` for every episode.
- `claim_render = {"string_id", "slots"}`. `strings/registry.py:render(entry, slots)` must reproduce `public`'s claim text exactly.
- `axes`: `claim_type`, `operator`, `verdict`, `schema_id`, `column_order`, `column_order_class`, `n_rows`, `plan_shape`, `n_actions`, `nulls`, `wording_pool`.
  - Growth column orders use `contract/axes.py:growth_order_class` on the full 7-column permutation. Other families use `generic_order_class`.
  - **Train episodes use only the `train` class.** `ho_*` episodes use the `heldout` class.
- `render`: `placeholder` for now. W2/W7 re-render.
- `pair_key`: equal to `episode_id` for train; the same for both renders of one held-out case.

## Ledger (`ledger/units.json`, via `ledger.py`)

**Growth / BRCA:**
- 38 train lines → train;
- 8 dev lines → dev_existing (never use);
- historical-test lines → GH-L: `ho_open` = ZR751, UACC893, AU565, HCC1395, BT474, CAL51; `ho_sealed` = BT549, PDX1206, EFM19, HCC1419, HCC1954;
- BRCA test-line `MCF10A` is banned.

**Labs:**
- multi-center Centers 2–5 → train (`mc_center2..5`). Their `Center 1A` and blank-center rows in `grvalues_merged.csv` are banned.
- HMS center-1 workbooks: scientist A → `ho_open`, B and C → `ho_sealed` (D5; held-out only).

**CP:**
- train barcodes BR00115125–131, BR00115134 (+ HighExp re-imagings of 125/126/128), BR00117008/009/054/055;
- dev and final barcodes are never used;
- new downloaded plates are added only through `ledger/additions/cp_new_plates.json`, which may add but never relabel;
- train episodes use **train-partition compounds only** (`cellpainting/data/compound_partition.json`); BRD-K32730239 is banned.

**v2 operators:** LEVEL, CTRL_RATIO, REPLICATE, AND, OR are trainable. TREND, CONSISTENCY, AT_LEAST_K appear in held-out episodes only.

**Shared and banned:**
- Compounds and doses are shared across BRCA lines; this is disclosed.
- Never touch sources HMS LINCS 20256/20257/20258 (the growth final).

## Acceptance (the W6 gate re-checks all of it)

- `validate.py`: 0 invalid.
- Ledger: 0 violations.
- Oracle strict: 100%.
- Quotas in `contract/quotas.json` met, or the shortfall reported with its cause.
- Verdict share per family within 28–40%.
- No string outside the registry.
- Every training row is estimated at ≤ 2,800 tokens (chars/3.5). W8 measures exactly with the Qwen tokenizer.
