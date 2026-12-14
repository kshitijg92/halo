> **Historical procedure.** This folder documents earlier V3 and V3T training files. References to the shipped model below describe the earlier plan. The current V3C release has different inputs. See the [current rebuild](../REBUILD_CLEAN.md) or [source reconstruction](../REBUILD_SOURCES.md).

# V3T / V3 training data: portable rebuild

This folder regenerates, from published inputs on any Linux x86_64 machine, the training file of the shipped model V3T:

- **V3T:** `assay_lab/v3/tooluse_fix/v3t_sft.jsonl`, 13,984 rows, sha256 `437ab428...a32529b9c`, as recorded in `tooluse_fix/V3T_SFT_MANIFEST.json`. It is V3's rows plus 1,993 cached tool-use rehearsal rows.
- **V3:** `assay_lab/v3/train/v3_sft.jsonl`, 11,991 rows, sha256 `9eccdd1e...c1e5ea`, as recorded in `train/V3_SFT_MANIFEST.json`. It is built on the way.
- **V4 (optional, `--target v4`; added Dec 6 2026):** `assay_lab/v4/data/v4_sft.jsonl`, 14,528 rows, sha256 `06865089...b28b33`, as recorded in `v4/data/V4_SFT_MANIFEST.json`. It is built from V3T's file; see "V4" below.

Every pinned intermediate is checked byte for byte: 20 pins, 18 of them V3's. The original trees under `assay_lab/v3` are not
modified. They stay the hash-pinned reference (`PREREG_V3.sha256`, the amendments, `tooluse_fix/PREREG_V3T.sha256`). This folder is
a publishable copy of their train chain.

Measured results are in `VERIFY_REPORT.txt`. The verified runs' own reports, timings, checks, console and systemd stats are in
`verify_run_v3t/` (V3T, the default target), `verify_run_v3/` (V3 alone, with the JM check result) and `verify_run_v4/` (V4).

## Quick start

Needs: Linux x86_64, bash, coreutils, curl (for the fetch only), Python 3.11 (verified on CPython 3.11.14) and about 1 GB of disk.
The verified runs were capped at 12 GB of memory and did not hit the cap; peak memory was not measured. The network is used only by
`fetch_inputs.sh` and the Hub download in step 2b. `rebuild.sh` never uses it.

```bash
cd assay_lab/v3/portable
# 1. one Python environment with exact pins (the verified env was built with uv; the pip line is untested)
uv venv --python 3.11 /path/venv && VIRTUAL_ENV=/path/venv uv pip install --no-deps -r requirements.txt
#    or: python3.11 -m venv /path/venv && /path/venv/bin/pip install --no-deps -r requirements.txt
# 2. fetch the inputs that are not shipped (Qwen3-8B tokenizer files, two public growth tables; 31.8 MB, sha256-checked)
bash fetch_inputs.sh --inputs inputs_bundle
# 2b. download the 23 bundled inputs too large for GitHub (116.9 MB) from the training-data repo on the Hub, into
#     inputs_bundle/files/; rebuild.sh checks all 47 bundled files against inputs_bundle/SHA256SUMS before it starts
#     (the `hf` command comes with huggingface_hub, e.g. `pip install huggingface_hub` in any other environment)
hf download kshgupta1/assay-lab-train-v3t --repo-type dataset --include 'inputs_bundle/files/*' --local-dir .
# 3. rebuild V3T (and V3 on the way) and check (about 8 min; --out must be new or empty)
bash rebuild.sh --inputs inputs_bundle --out /some/new/dir --python /path/venv/bin/python
```

`rebuild.sh` exits 0 only if every pinned output of the target matches. It prints and writes `<out>/REBUILD_REPORT.txt`:

- the per-stage `date` timings;
- every check (`MATCH`, `MISMATCH`, or `UNPINNED` for the manifests);
- the sha256 of `v3_sft.jsonl` and `v3t_sft.jsonl` against their manifests.

The work tree is `<out>/work` and the logs are in `<out>/logs`.

Options:

| option | effect |
|---|---|
| `--python PATH` | the interpreter (default `python3` on PATH). It must match `requirements.txt` exactly, or the run stops (`--allow-env-mismatch` overrides; the result is then unverified). |
| `--target v3t\|v3\|v4` | `v3t` (default): all stages through `rehearsal`, 20 pins. `v3`: stop after `mix`, 18 pins. `v4`: all stages, then `v4`; 27 pins (the 20 plus the 7 of `expected_v4.sha256`). |
| `--stages "growth cp ..."` | a subset of `growth cp v2 kill rerender render tokens mix rehearsal v4`, run in that order |
| `--upstream-cache DIR` | optional upstream stage: rebuilds the CP train cache from the raw CellProfiler profiles in DIR and requires it to equal the bundled cache byte for byte. Get DIR with `bash fetch_inputs.sh --upstream-raw DIR` (16 files, 84 MB). |
| `--jm-root DIR` | optional JM-era tokenizer validation (`code/assay_lab/v3/train/jm_check.py`) after the chain. It needs JM files that are not published; see below. |

Sandboxed run (no network, no home directory, read-only everything except `--out`; needs bubblewrap):

```bash
bash tools/sandbox_rebuild.sh --python /path/venv/bin/python --inputs inputs_bundle --out /some/new/dir
# as a capped systemd user unit (the verified configuration):
systemd-run --user --setenv=TZ=America/Los_Angeles -p MemoryMax=12G --collect --wait \
  -p StandardOutput=file:/some/log.txt \
  bash $PWD/tools/sandbox_rebuild.sh --python /path/venv/bin/python --inputs $PWD/inputs_bundle --out /some/new/dir
```

## The stages

| stage | script (under `code/assay_lab/v3`) | output (pinned) |
|---|---|---|
| growth | `growth/gen.py --split train` | `growth/train.jsonl`, `strings/registry.d/growth.jsonl` |
| cp | `cp/gen.py --split train` | `cp/train.jsonl`, `cp/work/data/items_v3tr.jsonl`, `cp/work/data/outputs_v3tr.json`, `strings/registry.d/cp.jsonl` |
| v2 | `v2/gen.py --split train` | `v2/train.jsonl` |
| kill | `kill/gen.py --split train` | `kill/train.jsonl` |
| rerender | `wording/rerender.py --mode train` (x4) | `wording/rendered/{growth,cp,v2,kill}_train.jsonl` |
| render | `train/render_sft.py` | `train/rows/{growth,cp,v2,kill}_train.jsonl` |
| tokens | `train/tokens.py` | `train/TOKENS.json` (not pinned) |
| mix | `train/mix_v3.py` | **`train/v3_sft.jsonl`** and `.meta.jsonl` |
| rehearsal | `tooluse_fix/mix_v3t.py` | **`tooluse_fix/v3t_sft.jsonl`** and `.meta.jsonl` (`V3T_SFT_MANIFEST.json` is not pinned) |

`tools/stages.sh` runs them with one interpreter (`-I -B`). It times each with `date`, checks each output against
`expected.sha256` as soon as it exists, and stops at the first mismatch, so `rehearsal` only ever runs on a byte-identical V3. This was
tested: with the `v3_sft.jsonl` pin altered, the run stopped at `mix`, exit 1, and `rehearsal` wrote nothing. `mix_v3t.py` also
asserts V3's sha itself.

## V3T: the rehearsal rows are an input

V3T is V3's 11,991 rows, byte-identical and in V3's order, with the 1,993 rows of
`inputs_bundle/files/assay_lab/v3/tooluse_fix/rows/tooluse_rehearsal.jsonl` (sha256 `0ccde9cb...`) inserted at seeded positions.
`mix_v3t.py` uses seed 20261202 and stdlib `random`:

- the slots are `random.Random(SEED).sample(range(N), K)`;
- the order of the rehearsal rows is a second draw from the same generator.

`mix_v3t.py` asserts the following:

- deleting the rehearsal lines gives back `v3_sft.jsonl`;
- no line occurs twice;
- every row's Halo tokens are recounted (the V3 part equals `V3_SFT_MANIFEST.json`'s total);
- no row is over 3,072 tokens;
- there is one completion span per assistant turn.

The rebuilt `V3T_SFT_MANIFEST.json` differs from the original only in `date` and `tool_sha256`. The latter is the sha of the
path-patched script.

The rows are a cached, published input, like the V3 wording registry. Making them needed paid API calls and a GPU job, so the
rebuild does not rerun that. The generation scripts are shipped for transparency only, verbatim, in `provenance/tooluse_fix/`
(`SOURCES.sha256` lists their originals). They contain the author's original absolute paths and are never run by `rebuild.sh`.

How the rows were made (details in `provenance/tooluse_fix/BUILD.md`):

1. **Items** (`gen_prompts.py`, with the transport `nebius_tooluse_modal.py`; the API key stayed in a Modal secret): openai/gpt-oss-120b (Apache-2.0) wrote function schemas, a user query and an intended answer, through Nebius Token Factory. That took 1,180 calls and gave 3,421 valid items.
2. **Decontamination** (`decontam.py`): items were dropped against all 1,240 BFCL v3 rows, on query MiniLM cosine > 0.85 or a function-name match. 3,360 were kept. The report, `DECONTAM_REPORT.json`, is not shipped because it quotes BFCL eval questions. **Caveat:** the name match compares whole names after keeping only `[a-z0-9]`, so namespaced names such as `finance.get_exchange_rate` never matched an eval function named `get_exchange_rate`. 125 of the 1,993 rows (130 schemas) have such suffix overlaps (corrected on Dec 10 from 115); see "V3T rehearsal rows: function names shared with the tool-use eval" in `inputs_bundle/README.md`.
3. **Targets** (`gen_targets.py`, `render_local.py`, `mkspec_targets.py`, `launch_targets.sh`; one H100 on Modal): base Qwen/Qwen3-8B (Apache-2.0) generated greedily, thinking off, with the native Qwen3 tools template. The assistant turns are base Qwen3-8B's own outputs.
4. **Filter** (`filter_targets.py`): an item was kept only when base's output agreed with the intended answer (BFCL AST match, or no tool call for no-call items) and the token round trip held. Items were then selected to the plan mix with seed 20261202, giving 1,993 rows (`FILTER_REPORT.json`).
5. **Rows** (`build_rows.py`, `v3t_common.py`): each row is `[system = Qwen3's native tools block, user = query, assistant = base's output]`. Under V3's unchanged chat template it renders byte-identically to the tool-use eval prompt plus the target (`rows/ROWS_MANIFEST.json`).
6. **Mix** (`mix_v3t.py`): the `rehearsal` stage of this rebuild.

## What is here

| path | what |
|---|---|
| `rebuild.sh` | the entry point |
| `fetch_inputs.sh` | downloads the fetched inputs (`inputs_bundle/FETCH.tsv`) and, optionally, the raw CP profiles (`tools/upstream_cp_raw.tsv`). Each file is written to a temp name, checked against its sha256, then moved into place. |
| `requirements.txt` | the one environment, with exact pins, and the environments that originally produced V3 |
| `expected.sha256` | 20 pins. The first 18 are V3's Dec 4 pins (from `rerun_check/expected.sha256`; checked against `V3_SFT_MANIFEST.json` and `PREREG_V3.sha256`). The last 2 are V3T's (from `V3T_SFT_MANIFEST.json`; `v3t_sft.jsonl` is also in `PREREG_V3T.sha256`). |
| `code/assay_lab/v3/` | the train-chain code: 58 files, of which 32 are unchanged copies, 24 are patched and 2 are new |
| `CODE_MAP.json` | for each code file: the original sha256, the portable sha256 and the patch kinds. `rebuild.sh` checks every file against it. |
| `PATCH.diff` | the unified diff from the original to the portable code |
| `inputs_bundle/` | the data and frozen code the chain reads (see `inputs_bundle/README.md`) |
| `provenance/tooluse_fix/` | the V3T row-generation scripts and reports, verbatim. Not run. |
| `tools/stages.sh` | the stage runner |
| `tools/sandbox_rebuild.sh` | the bubblewrap wrapper, adapted from `rerun_check/sandbox.sh` |
| `tools/make_cache_train.py` | the optional upstream stage (raw profiles -> CP train cache) |
| `tools/make_portable.py`, `assemble_bundle.py`, `bundle_filters.py`, `convert_cache.py`, `scan_bundle.py` | author tools that built `code/` and `inputs_bundle/` from the repo, and the prohibited-content scan. Judges do not need them. |

## Changes from the pinned tree

`tools/make_portable.py` applies explicit, counted text patches. Each must match exactly the expected number of times, or the tool
stops.

| kind | files | what |
|---|---|---|
| path | 23 | Hardcoded `/workspace/participant/halo-assay-investigator/...` paths now resolve from each file's own location (`Path(__file__).resolve().parents[n]`). This includes `tooluse_fix/mix_v3t.py` and `tooluse_fix/v3t_common.py`, which get no other change. Nothing in `code/` names a home directory. `guard.py` resolves ROOT the same way. |
| sha | 4 | **Provenance freeze.** `generator.code_sha256` holds the sha256 of a builder's own source and is written into every episode. It is kept at the pinned original's value as a constant: growth `dbe6c163...`, cp `6680b893...`, v2 `385f00c2...`, kill `0e431304...` (all in `CODE_MAP.json`). Without this, the path patches would change every episode file. Episode ids hash the family, the generator name, the seed and the key, not the code sha, so nothing else depends on it. |
| cache | 2 | The CP train cache is read from `cache_train.npz` + `cache_train.json` through `cp/build_code/cache_io.py` (new) instead of `cache_train.pkl`. No pickle is loaded anywhere in the chain. |
| jm | 1 | `train/tokens.py` no longer reads the JM-era files: the run of Dec 4 and the reconversion of JM's rows. The validation moved to `train/jm_check.py` (new, optional). `TOKENS.json` therefore differs from the original in `jm_validation`: it now holds a note instead of the JM numbers. It also lacks `tokenizer.recorded_in_repo`, and its path, timestamps, `runtime_s` and `tool_sha256` differ. That file is not pinned. Every token count and schedule field is identical. |
| loud | 1 | `wording/rerender.py` stops with `rerender: required v2/slot_spec.json is missing (...)`, exit 1. The original silently skipped a missing v2 or kill `slot_spec.json`. |

(23 files carry the path patch; together with the other kinds, 24 files are patched.)

## Python environment

One interpreter for every stage: CPython 3.11.14 with numpy 2.4.6, pandas 2.3.3, transformers 4.57.3, tokenizers 0.22.2,
jinja2 3.1.6 and their exact dependencies (`requirements.txt`, 25 pins, installed with `--no-deps`). No torch is needed.
`rebuild.sh` refuses to run with any other version.

V3 was originally produced with three interpreters. The rerun of Dec 5 (`rerun_check/stages.sh`) used them as follows:

| stages | original interpreter | packages |
|---|---|---|
| growth, rerender (x4), render, mix | system CPython 3.12.3 | stdlib only |
| cp | `~/assay-agent-eval/.venv`, CPython 3.11.14 | numpy 2.4.6, pandas 2.3.3 |
| v2, kill, tokens | `~/agentenv-posttraining-lab/.venv`, CPython 3.11.14 | numpy 2.4.6, transformers 4.57.3, tokenizers 0.22.2, jinja2 3.1.6 |
| (V3T) rehearsal | `~/agentenv-posttraining-lab/.venv`, CPython 3.11.14 | same as v2/kill/tokens |

**Interpreter independence, as verified.**

- The stdlib-only stages were made on CPython 3.12.3 and reproduce byte for byte on 3.11.14.
- The numpy, pandas and transformers stages run on the same CPython 3.11.14 and the same package versions as the originals.

Other Python versions or package versions have not been tested; the run stops on them by default.

## Pickle replacement and the upstream cache

`assay_lab/cellpainting/data/cache_train.pkl` (98 MB, sha256 `1b138ca6...`) is replaced by:

- `cache_train.json` (766 KB), holding the split, feature lists, plate order, info dicts and the 5 metadata columns;
- `cache_train.npz` (81 MB): one float32 `.npy` per plate, with Fortran order kept, `allow_pickle=False`, and fixed zip timestamps, so the bytes are deterministic.

`tools/convert_cache.py` wrote them. Both the pickle and the reloaded npz+json give the same content digest, `55cd2251...`, which
covers:

- dict order;
- dtypes and the memory order of each array;
- the type of every meta cell, including the 519 float-NaN `broad_sample` cells;
- the meta RangeIndex.

`cache_io.compare` finds no difference. The downstream proof is the rebuild itself. The cp stage is the only reader of the cache.
Its 4 pins match, and so does every pin downstream of it. The second cache patch, in `v2/code/sources.py`, is not exercised by the
train chain. It only matters when `canon_cp_train.json` itself is rebuilt.

**Upstream stage.**

- **Raw inputs** (`tools/upstream_cp_raw.tsv`, all CC0):
  - 11 JUMP-MOA Stain3 profiles from broadinstitute/pilot-data-public @ `c1a5dd93`;
  - 4 CPJUMP1 compound plates from jump-cellpainting/2024_Chandrasekaran_NatureMethods @ `0d64eabc`;
  - the JUMP-MOA compound platemap.
- **Build:** `tools/make_cache_train.py` ports `assay_lab/cellpainting/code/make_cache.py main("train")`, which wrote the pickle.
- **Result:** it rebuilds the cache from those 16 files in about 8 s. The output is byte-identical to the bundled npz + json and object-identical to the original pickle.

It runs as the optional `--upstream-cache` stage.

## Optional JM-era check

`train/jm_check.py` reproduces the validation that `tokens.py` used to run inline. That validation does three things:

- It compares Halo's in-container collator dump (32 examples) with the tokenisation of JM's 2664 rows.
- It checks the JM growth length statistics.
- It checks that the tokenizer hashes recorded by the JM Modal runs equal the tokenizer used here.

Its inputs are JM-era files that are not part of the inputs bundle (listed in its docstring). One of them is under
`assay_lab/modal/results/`. Run it with `--jm-root <repo root>` on a machine that has them. It passed once against the project repo;
see `VERIFY_REPORT.txt`.

## V4 (stage `v4`, target `v4`; added Dec 6 2026)

- **What it runs.** `code/assay_lab/v4/build/stage_v4.sh`, V4's own frozen stage runner, after `rehearsal`. Its three sub-steps are
  `v4_killgen` (600 extra kill train episodes from V3's unchanged `kill/code/kgen.py`, new seeds), `v4_rerender` (V3's
  `wording/rerender.py`, the flags of `rerender_kill`) and `v4_build` (the note-first v2/kill rows spliced into `v3t_sft.jsonl`).
  Sub-step times are in `<out>/logs/v4.log`. See `assay_lab/v4/PORTABLE_PLAN.md`.
- **Code.** The 7 files of `assay_lab/v4/build/` are copied byte for byte by `tools/make_portable.py` (`V4_FILES`), with no patch at
  all. They contain no absolute path, and `build_v4.py` writes the sha256 of every `.py` in its folder into the pinned
  `V4_SFT_MANIFEST.json`. Their `CODE_MAP.json` keys are `../v4/build/<file>`; `rebuild.sh` checks them like the rest of `code/`.
- **Pins.** `expected_v4.sha256` holds 7 pins (paths `../v4/data/...`), derived from the frozen `assay_lab/v4/build/expected_v4.sha256`.
  `expected.sha256` is unchanged, so the `v3` and `v3t` pin counts are unchanged. `stage_v4.sh` also checks its own copy of the 7 pins.
- **Inputs.** None new. `v4` reads only files that earlier stages make or that are already bundled or fetched (the tokenizer).
- **Scan.** `tools/scan_bundle.py` now also runs P7n, the A2.5 function-name probe. On V4's new rows it finds 0 hits on every probe
  (`inputs_bundle/SCAN_REPORT_V4_NEW_ROWS.json`). On the bundle it hits only the V3T rehearsal rows (132 rows), which is the overlap
  A2.1 already records and V4 inherits (see `VERIFY_REPORT.txt`).
- **Measured.** In the sandbox, 27/27 pins matched and `v4_sft.jsonl` was byte-identical. The full chain took 9 min 14 s, of which the
  `v4` stage took 60 s. Evidence is in `verify_run_v4/`.

## Adding a stage

The default stage list lives in two places: `rebuild.sh` (`DEFAULT_STAGES`) and `tools/stages.sh`. A stage is:

1. one `case` arm in `tools/stages.sh`, made of `run <name> ...` plus `check <name> <outputs>`;
2. its pins appended to `expected.sha256`;
3. its new inputs added to `tools/assemble_bundle.py` (`ENTRIES`), after which the bundle is reassembled;
4. its code added to `tools/make_portable.py` (`CODE_FILES`, plus any path patches), after which `code/` is regenerated.

The `rehearsal` stage was added exactly this way. The `v4` stage differs: it has its own pin file (`expected_v4.sha256`, passed as
`EXP_V4`) and unpatched code under `code/assay_lab/v4/`.

## Known limits

- Verified on one machine: Linux x86_64 under WSL2.
- `fetch_inputs.sh` needs network access to huggingface.co and raw.githubusercontent.com. The rebuild itself does not.
- Data provenance strings inside the bundled canon tables (`origin.file`) and `assay_lab/modal/eval_v2sft.py` contain the author's home paths. They are never opened as paths; that file is only sha-checked, never run.
- The author-side files also carry home paths:
  - this README (the path-patch row above names the original prefix);
  - `tools/make_portable.py` (the patterns it replaces);
  - `PATCH.diff` (the removed lines);
  - `provenance/tooluse_fix/` (verbatim originals).

  `VERIFY_REPORT.txt` and `verify_run_*/` show the scratch paths of the verified runs. `code/` has none.
- See `inputs_bundle/README.md` for licence status and the held-out-content findings.
