# Methods-scope eval (ft-nemotron): out_of_scope F1 of the extract arm

[Article](https://assay-investigator.lovable.app/methods-reader/index.html) · [Showcase code](https://github.com/kshitijg92/assay-investigator) · [Interactive case](https://assay-investigator.lovable.app/play/index.html#paper)

The [dataset](https://huggingface.co/datasets/kshgupta1/assay-lab-methods-eval-nemotron) is on the Hub. The local data directory contains credits and a card. Use the Hub ID in the command, or point --data at a downloaded snapshot. For a full result keep --require-complete. See [the release notes](../PUBLIC_COPY.md).

The model reads one published drug-response claim and the paper's Methods excerpt. It returns seven protocol fields, and the
fixed rule `rule_m.decide` flags explicit reasons for exclusion. A decision of `in_scope` means no exclusion was found. Unstated fields do not establish a match.
- **The reference conditions:** 24-96 h exposure (the screen uses 48 h), a growth/viability readout (SRB), 2D culture, the parental
  line, a single free drug, and a number measured in this paper.
- **The metric:** F1 on `out_of_scope` (that is, `matches_reference_conditions: "no"`). An unreadable reply counts as wrong.
- **The CI:** 95% paper-clustered bootstrap (B 10,000, seed 20261208).

**Requirements:** Python 3, stdlib only (tested on 3.11, 3.12 and 3.14; 3.9 and 3.10 were not available to test). Nothing to
install, no token.

## Command

Start the matching server as shown [below](#serving-the-models).
From the repository root, the [manifest](../../submission.yaml) uses this client command for the trained model at seed 1.
Set `VLLM_SERVER_URL` to the running server address before starting the client.

```bash
python -I -B competition/assay_lab/methods_eval/run_eval.py --model kshgupta1/assay-lab-methods-nemotron-sft --server-url $VLLM_SERVER_URL --data kshgupta1/assay-lab-methods-eval-nemotron --seed 1 --out-parent /tmp --require-complete
```

| Argument | Meaning |
|---|---|
| `--model` | the name the server serves; it must match `/v1/models` (the Hub id given to `vllm serve`, or its `--served-model-name`) |
| `--server-url` | base URL of the OpenAI-compatible server, with or without `/v1` (default `$VLLM_SERVER_URL`) |
| `--data` | a local copy of the public HF dataset, or its Hub ID. The command checks three files (`claims.jsonl`, `prompts_open.jsonl`, `nc_claims.jsonl`); `--data-revision` picks a revision (default `main`) |
| `--seed` | sent as the per-request `seed` |
| `--out-parent DIR` | Create a unique directory under an existing parent for each model, seed and repeat. The path goes to stderr. Choose this or `--out`. |
| `--require-complete` | Require all 163 pinned claims, including 23 rebuilt prompts. Missing data stops the run before generation with exit 6 and no score. Incompatible with `--no-nc` or `--limit`. |
| `--out` | output directory; it refuses one that already holds `result.json` unless `--overwrite` is given |
| `--no-nc` | skip the 23 NC claims and score the 140 open-licence claims only (no network to Europe PMC needed) |
| `--nc-xml-dir DIR` | read `<PMCID>.xml` from DIR instead of fetching it (offline) |
| `--concurrency` | parallel requests (default 256, which sends every prompt at once, as the offline batch did) |
| `--request-timeout` | seconds per request (default 7200) |
| `--max-model-len` | the server's context length (default 32768); used only for the `max_tokens` cap below |
| `--limit N` | the first N claims only (smoke test; the result is marked `"partial": true`) |

**Environment variables (optional):**
- `VLLM_API_KEY`, for a server started with `--api-key`;
- `HF_ENDPOINT`, for an HF mirror.

## What it does
1. **Checks the package.** Every vendored Methods file is checked against `methods_eval/vendor/PUBLIC_FILES`, and the data
   against `methods_eval/DATA.sha256`. Any difference stops the run with exit code 2.
2. **Rebuilds the NC claims.** 18 papers under non-commercial licences carry 23 claims and ship no text.
   - For each paper, it fetches the JATS XML from `https://www.ebi.ac.uk/europepmc/webservices/rest/<PMCID>/fullTextXML`
     (User-Agent `batch-client/1.0`, requests at least 1 s apart).
   - It rebuilds unit → inputs → extract prompt with the vendored pipeline, and checks the prompt's sha256 against
     `nc_claims.jsonl`.
   - With `--require-complete`, a failed prompt hash stops the evaluation before generation. Diagnostic runs without this flag list missing claims and report a partial score.
3. **Generates.** Each extract prompt (one user turn) goes to `/v1/chat/completions` with the decoding of the one-time test:
   - `temperature` 0.6, `top_p` 0.95, `top_k` 20, `max_tokens` 16384, `seed` N, `n` 1;
   - `chat_template_kwargs: {"enable_thinking": true}`;
   - `skip_special_tokens: false` and `spaces_between_special_tokens: false`, as the offline runner decoded;
   - `repetition_penalty` 1, `presence_penalty` 0, `frequency_penalty` 0 and `min_p` 0, sent explicitly so that a model
     `generation_config.json` cannot change them on the server.
   - If the server refuses 16,384 new tokens because of its context length, the prompt is counted with `/tokenize` and the
     request is resent with `min(16384, max_model_len - prompt_tokens)`. This is the offline runner's cap.
4. **Reads the visible reply**, which is the only part that is parsed. The rule is the offline runner's, via the vendored
   `run_gen_student.visible_part`:
   - it is the text after the last `</think>`, or `''` if the reasoning block the chat template opened never closed;
   - then `<s>`, `<|im_end|>` and `<unk>` are removed.
   - The client handles both server shapes: with no reasoning parser (the launch line below), and with a parser, where the
     reasoning is returned separately.
5. **Retries once.** Replies with no readable decision get one retry round, built by the vendored `build_prompts.p2`: the
   test's retry messages, unchanged.
6. **Decides and scores.** `parse_m.parse_extract` reads the fields and `rule_m.decide` makes the decision, using
   `exec_methods`' logic: attempt 1 if readable, else the retry, else `invalid`. Scoring uses the vendored `score_run1.py`
   (`predicted`, `metrics`) plus the per-arm CI as `score_test.py` computes it.

## Serving the models
Both models are served with Halo's vLLM image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` on 2 GPUs (TP2). The flags
mirror the offline runner's `LLM(...)` call: bf16, max length 32768, 0.90 memory, prefix caching, trust-remote-code, and float32
Mamba SSM cache. No `--reasoning-parser` is passed (vLLM's default is none).

Run both shells from the **repository root**.
In each, set the same model and seed. Use `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` and `kshgupta1/assay-lab-methods-nemotron-sft` in turn.
For each model, repeat for seeds 1, 2 and 3, restarting the server each time.
Use the same dataset for both. This first example sets up the base model at seed 1.

```bash
export MODEL=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
export EVAL_DATA=kshgupta1/assay-lab-methods-eval-nemotron
export SEED=1
```

**First shell.** Start the server. Keep it running for this model and seed.

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=1 vllm serve "${MODEL:?}" \
  --tensor-parallel-size 2 --trust-remote-code \
  --mamba-ssm-cache-dtype float32 --dtype bfloat16 \
  --max-model-len 32768 --gpu-memory-utilization 0.90 \
  --enable-prefix-caching --seed "${SEED:?}" --port 8000
```

**Second shell.** After the same exports above, wait until the server is ready, then run the client.

```bash
export VLLM_SERVER_URL=http://localhost:8000
```

```bash
scores=$(mktemp -d) || exit 1
python -I -B competition/assay_lab/methods_eval/run_eval.py \
  --model "${MODEL:?}" --server-url "${VLLM_SERVER_URL:?}" \
  --data "${EVAL_DATA:?}" --seed "${SEED:?}" --out-parent "$scores" --require-complete
```

A complete run reports 163 claims on 95 papers, including 140 supplied prompts and 23 reconstructed prompts.
Use the per-seed confusion counts to compute `2*tp/(2*tp+fp+fn)` before averaging. An unreadable response after a retry is already counted as an error.
Keep output directories private. They can contain material from the non-commercial sources.

Optional extras:
- `--generation-config vllm` also disables the model's sampling defaults on the server side. The client already sends every
  sampling parameter, so this is not required.
- How the image's entrypoint takes `vllm serve` has not been checked.

## Release measurement

The [paired job](../results/README.md) uses two H200s and a fresh vLLM server for each model and seed. We verified the 23 reconstructed prompts once and supplied the same XML cache to each run. The [counts](../results/counts.json) include recovery and client timings. Each complete run uses the same 163 claims. The official command retrieves the articles directly when no cache is supplied.

## Original study runtime

Across the three complete seeds, the CLI took 947.5 to 2,186.1 seconds for base and 856.6 to 1,064.5 seconds for r3. See the [run table](../pipeline/methods_train/submit_nemotron/evalrun/E2_RESULTS.md). The original analysis excluded incomplete runs separately. The manifest now requests that check before generation. This changes handling of an incomplete rebuild and leaves scoring on complete data unchanged.

## Outputs
**stdout** is exactly one JSON line, for example (the dry-run replay of the test's r3 generations):
```json
{"eval":"methods_scope_extract","metric":"out_of_scope_f1","model":"dry-run-model","seed":20261214,"f1":0.8,
 "f1_ci95":[0.6154,0.9091],"tp":26,"fp":11,"fn":2,"invalid":1,"n":163,"n_papers":95,"n_out_of_scope":28,"precision":0.7027,
 "recall":0.9286,"accuracy":0.9202,"mean_new_tokens":2421.9,"n_with_tokens":163,"bootstrap_resamples":10000,
 "open":{"n":140,"tp":24,"fp":10,"fn":1,"invalid":1,"f1":0.8136},
 "nc":{"n":23,"tp":2,"fp":1,"fn":1,"invalid":0,"f1":0.6667,"n_expected":23,"n_excluded":0,"excluded_claim_ids":[],
       "rebuild_status":{"ok":23}},"retries":3,"partial":false,"server_reply_mode":{"split":166},"elapsed_s":2.5}
```

**Notes on the fields:**
- Diagnostic runs without `--require-complete` mark `partial` true for missing prompts, `--no-nc` or `--limit`. Only full runs with 140 open claims and 23 rebuilt claims are comparable to the headline.
- `mean_new_tokens` is `usage.completion_tokens` of the attempt used, averaged over the scored claims.
- The separate SCALE-1 table in the writeup counts all generated tokens, including retries. Its totals use a different convention from `mean_new_tokens` here.
- `server_reply_mode` counts replies by shape: `raw` (no reasoning parser) or `split` (reasoning returned separately).

**`--out` files** (they contain NC paper text: keep them local and do not redistribute):
- `prompts_p1.jsonl`, `gen_p1.jsonl`: first-pass prompts and replies, in `run_gen_student.py`'s row schema plus `server_mode`;
- `prompts_p2.jsonl`, `P2.sha256`, `gen_p2.jsonl`: the retry round;
- `preds_extract.jsonl`: per claim, `pred`, `reasons`, `fields`, `quotes`, `attempt_used`, `kind_a1`/`kind_a2`, `new_tokens`,
  `finish`;
- `result.json`: the stdout line plus decoding, served models, the template check, data and vendor sha256s, and the NC rebuild
  report;
- `nc_rebuild.json`, `nc_prompts.jsonl`, `nc_xml/<k>/`: the NC rebuild (a fresh numbered download folder per run).
- The JSONL files the vendored code reads back are written ASCII-escaped, so no reply text can break a line.

**Exit codes:**
- 0: scored.
- 2: vendor or data check failed.
- 3: server or transport failure. Requests are retried 4 times on network errors, 429 and 5xx; after that, no score is printed.
- 4: bad arguments or `--out`.
- 5: the NC rebuild step itself failed unexpectedly. A paper that cannot be fetched or rebuilt does not cause this; it is
  excluded and listed.
- 6: incomplete data with `--require-complete`. No score is printed.

## Other scripts

The relative paths below start in `competition/assay_lab/methods_eval/`.
- **`rebuild_nc.py`** runs the NC rebuild alone:
  `python -I -B rebuild_nc.py --data DIR --out DIR [--xml-dir DIR]`. A zero exit code alone does not establish a complete rebuild. Check for 18 papers, 23 matched prompt hashes and zero exclusions.
- **`server_parity.py`** (needs `transformers`) compares, for N prompts plus two retry-shaped prompts, the token ids the
  offline runner built with vLLM's `/tokenize` on the same messages:
  `python -I -B server_parity.py --server-url $VLLM_SERVER_URL --model M [--tokenizer PATH_OR_ID] [--n 20]`.
- **`build_eval_data.py`** and **`build_vendor.py`** rebuild `data/` and `methods_eval/vendor/` from the repo, on the owner's
  machine only.
- **`tests/`:**
  - `run_all.py` runs every offline check;
  - `dry_run.py` is the fake-server replay of the test;
  - `judge_path.py` runs the documented command with nothing else: data from a fake HF endpoint, NC from a fake Europe PMC,
    every repo read outside the package refused, then a rerun into the same `--out`;
  - `test_units.py`, `test_server_parity.py`;
  - `compare_preds.py RUN_DIR PREDS.jsonl` gives per-claim agreement with another predictions file;
  - `fake_vllm_server.py`.

## Do not ship
`_local_do_not_ship/` holds the Europe PMC XML fetched on Dec 8 and the dry-run outputs, which quote NC papers. Copy the package
without it.
