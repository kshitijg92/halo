# V3T training data: how it was built and how to rebuild it

DRAFT for review. Written Sat Dec 5 2026 by the V3T build agent; rows, mix and training spec built 13:35-13:36 PST from the real targets.

V3T = V3's 11,991 SFT rows (`assay_lab/v3/train/v3_sft.jsonl`, sha256 9eccdd1e…), byte-identical and in V3's order, plus tool-use
rehearsal rows. The rehearsal rows are a cached, published input, like the V3 wording registry: rebuilding V3T's training file needs no
API call and no GPU.

## Rebuild (judges; CPU, about 1 minute, no network)

From `assay_lab/v3/tooluse_fix/`:

```
python3 -I -B mix_v3t.py --skip-tokens --out /tmp/v3t_sft.jsonl --manifest /tmp/V3T_SFT_MANIFEST_rebuild.json
sha256sum /tmp/v3t_sft.jsonl    # must be 437ab428770ba47ad76acb7e04fdb94b211acd6d4b4889a2ffe9ea4a32529b9c (V3T_SFT_MANIFEST.json "sha256")
```

Checked: this command reproduced the file byte for byte in 1.4 s (13:45 PST, Dec 5). Pass `--out`/`--manifest` so the published
`v3t_sft.jsonl` and `V3T_SFT_MANIFEST.json` are not overwritten (the manifest records the build date).

`mix_v3t.py` asserts that deleting the rehearsal lines gives back `v3_sft.jsonl` byte for byte. Without `--skip-tokens` it also recounts
every row's tokens under Halo's tokenisation (needs `transformers` and the Qwen3-8B tokenizer files; about 25 s).

Inputs:

| File | Role | sha256 |
|---|---|---|
| `assay_lab/v3/train/v3_sft.jsonl` | V3's rows (unchanged) | 9eccdd1ea39a9dc9ed80d07b6d248df5e41c57bc6255474bcd1e7a1d16e1c5ea |
| `assay_lab/v3/tooluse_fix/rows/tooluse_rehearsal.jsonl` | rehearsal rows (cached input), 1,993 rows | 0ccde9cbacaa0592cf0c00bfb7b3bc3cf247aad537804ec4707e8f4eb7556f6e |
| `assay_lab/v3/tooluse_fix/v3t_sft.jsonl` | output: the V3T training file, 13,984 rows | 437ab428770ba47ad76acb7e04fdb94b211acd6d4b4889a2ffe9ea4a32529b9c |

## How the rehearsal rows were made (provenance; not needed for the rebuild)

1. **Items** (`gen_prompts.py`, Nebius Token Factory `openai/gpt-oss-120b`, Apache-2.0, through `nebius_tooluse_modal.py` on a Modal CPU
   function; every call in `nebius_ledger.jsonl`). Each item is a list of function schemas, one user query and an intended answer
   (calls, or none). Mix by request: simple 10%, multiple 15%, parallel 15%, parallel-multiple 30%, no-call 30%; 101 seeded domains.
   The intended answer is turned into a BFCL ground truth and must pass the ported BFCL checker (`regress/tooluse/bfcl_ast.py`).
2. **Decontamination** (`decontam.py`) against all 1,240 BFCL v3 rows in `regress/bfcl_raw/gh_data/`: drop on query MiniLM cosine > 0.85
   or a function-name match (exact or normalised). Report: `DECONTAM_REPORT.json`.
3. **Targets** (`gen_targets.py`, one H100 on Modal): base Qwen3-8B, greedy, bf16, thinking off, native Qwen3 template with tools,
   512 new tokens. The targets are base's own outputs, not gpt-oss text.
4. **Filter** (`filter_targets.py`): keep an item only if base's output agrees with the intended answer (BFCL AST match for call items;
   no `<tool_call>` for no-call items) and the token round trip holds. Selection to the plan mix: `FILTER_REPORT.json`.
5. **Rows** (`build_rows.py`): `[system = Qwen3's native tools block, user = query, assistant = base's output]`. Under V3's unchanged
   recipe (`overnight_assay/chat.jinja`) each row renders byte-identically to the tool-use eval prompt plus the target; the training
   tokens equal the eval prompt tokens + base's generated tokens + `<|im_end|>`, checked on every row (`rows/ROWS_MANIFEST.json`).
6. **Mix** (`mix_v3t.py`): seeded insertion (seed 20261202), described above.

## The numbers (from the reports in this directory)

| Step | Result |
|---|---|
| Items | 1,180 gpt-oss-120b calls, $2.84; 3,421 valid items (`work/PARSE_REPORT.json`) |
| Decontamination | 3,360 kept: simple 344, multiple 506, parallel 514, parallel-multiple 1,020, no-call 976 (`DECONTAM_REPORT.json`) |
| Targets | 3,360 base outputs, 1 H100 job, 591 s wall; container prompts = local render (sha 4abe76ac…, 0 mismatches) |
| Agreement with the intended answer | simple 306/344 (89.0%), multiple 410/506 (81.0%), parallel 371/514 (72.2%), parallel-multiple 614/1,020 (60.2%), no-call 724/976 (74.2%; 15 cut at 512 tokens) |
| Round-trip drops | 3 (1 parallel-multiple, 2 no-call: re-tokenising prompt + output did not give the same ids) |
| Selected (seed 20261202) | 1,993 = simple 199, multiple 299, parallel 299, parallel-multiple 598, no-call 598 (K = 1,994 by the plan shares; `FILTER_REPORT.json`) |
| Rows | 1,247,053 row tokens (mean 625.7, max 1,555), 241,439 trained tokens; 0 rows over 3,072 (`rows/ROWS_MANIFEST.json`) |
| Mix | 13,984 rows; V3 part byte-identical (deleting the 1,993 rehearsal lines gives V3's sha); rehearsal = 7.3% of row tokens (`V3T_SFT_MANIFEST.json`) |

## Training (prepared, not run)

V3's recipe, unchanged except the data file and the step count that follows from it (`mkspec_train_v3t.py`, `spec_train_v3t.meta.json`):
Halo 1.3.0 `scripts/training/sft.py`, LoRA r16 / alpha 32, lr 1e-4 cosine, warmup 5 steps, per-device batch 4 x gradient accumulation 4
(effective 16), max length 3,072, seed 20261202, completions-only loss on `overnight_assay/chat.jinja`. 874 updates per pass, 2,622 steps
(3.0 passes), checkpoints every 437 steps; the last checkpoint (2622) is the one evaluated. Launcher: `launch_train_v3t.sh`.

