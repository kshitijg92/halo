> Reading copy of PREREG_BASETEN_PANEL_DRAFT.md. A local path or job identifier was removed. The historical hash refers to the private original. See [the release notes](../../PUBLIC_COPY.md).

# Open-weight reference panel on Baseten: pre-registration (DRAFT)

Draft by the reference-panel lane (a Claude Opus 5.5 subagent). Written Sat Dec 5 12:41 PST 2026 (`date`); smoke run 12:29–12:37 PST (ledger timestamps). **This draft is not hashed.** The coordinator reviews it, hashes it with the panel code (`launch_panel.sh`, step 1), and launches the run.

- **No eval-set runs.** No model has been run on any set named here.
- **Smoke.** The smoke used training items only: `assay_lab/v3/train/probe400.jsonl`, with every episode asserted as split "train".
- **No outputs read.** This lane read no model output on any held-out set, and opened no comparator file named in section 6.
- **No final or sealed files.** No file whose path contains `final` or `/sealed/` was opened, grepped or sent.

The panel is **descriptive**. It does not affect the ship decision: V3's checkpoint and ship rule are fixed by `assay_lab/v3/PREREG_V3.md`, and nothing here can change what ships.

## 1. Purpose

Score three large open-weight models through the **same frozen environments, prompts, action parsers and strict scorers** as our tuned Qwen3-8B (V3 s20261202), on five non-final, non-sealed sets.

The writeup can then set two systems side by side:
- **"8B tuned, no visible reasoning":** V3 uses about 70 visible tokens per episode, with thinking off.
- **"Frontier open-weight, untuned, reasoning on":** this panel.

Wording rule: these are *untuned frontier open-weight references with reasoning on*. They are not baselines tuned for the task.

## 2. Models

Each model gets one rollout per episode. The model IDs were confirmed by `GET /v1/models` on 2026-12-05. Model metadata is in `smoke/limits_20261205-122914.json`.

| Key | Baseten ID | USD per M tokens: input / cached input / output | Serving | Rate limits seen (`x-ratelimit-*` headers, smoke) |
|---|---|---|---|---|
| gpt-oss-120b | `openai/gpt-oss-120b` | 0.10 / 0.10 (no discount) / 0.50 | fp4 | **15 RPM, 100k TPM** |
| deepseek-v4-pro | `deepseek-ai/DeepSeek-V4-Pro-0813` | 1.32 / 0.132 / 3.96 | fp4 | 120 RPM, 500k TPM |
| nemotron-3-ultra | `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B` | 0.60 / 0.12 / 2.40 | fp4 | 120 RPM, 500k TPM |

**Prices** were checked on baseten.co/pricing on Sat Dec 5 2026, about 12:10 PST. The API's own `/v1/models` pricing fields give the same numbers. `/v1/models` also lists the maximum completion tokens: 128,072 for gpt-oss-120b, 262,144 for DeepSeek-V4-Pro and 202,800 for Nemotron 3 Ultra, all above the panel's 16,384 cap.

**The ledger is conservative.** It charges every prompt token at the full input price and ignores the cached-input discount, so the hard stop can only trip early. The list-price figure is kept separately, as `settled_list_price_usd`.

**Rate limits are per model** (Baseten docs, "Rate limits and budgets"). gpt-oss-120b's limit of 15 RPM sets the panel's wall time.

**Optional arm, not part of this panel.** A Nebius Token Factory `Qwen/Qwen3.8-27B` same-family reference, on GH-I only, would be added as a `MODELS` row in `providers.py` (provider `nebius`, secret `nebius-assay`, env `NEBIUS_API_KEY`, `Authorization: Bearer`, own ledger `ledger_nebius.sqlite`). It is **not approved; it needs the user's go-ahead and a terms check.**
- Its hard stop is $0.00, so every request is refused until an amount is approved.
- Its `MODELS` row is marked `approved: False`, so `providers.model()` refuses it.
- Nothing has run on Nebius.

## 3. Request settings (fixed) and what the smoke showed

All requests go to the OpenAI-compatible endpoint `https://inference.baseten.co/v1/chat/completions` with the header `Authorization: Api-Key <key>`.

**Body:** `model`, `messages`, `max_tokens` 16384, `temperature` 0, `reasoning_effort` "high" and `seed`, with no other fields.
- The Modal transport refuses any other key, and any streaming request.
- **Seed:** `int(sha256("baseten-panel-2026-12-05|" + canonical JSON of the messages)[:8], 16) % 1,000,000 + 1`. The same prompt gets the same seed on every path and for every model.

| Setting | Smoke evidence (probe400, first growth prompt; `smoke/smoke1/params_*.json`) | Decision |
|---|---|---|
| `reasoning_effort` "high" | **Honoured by all three.** gpt-oss: omitted gives 736 completion tokens (default medium); "none" gives 233, and reasoning is still visible; "high" gives 5,262, and a repeat ran past 8,192. DeepSeek: omitted 2,468 (on by default), "none" 17 (off), "high" 2,549 and 2,654; "high" also adds 79 prompt tokens. Nemotron: omitted and "none" both 16 (**off by default**); "high" 6,351 and 4,208. | Send "high" to all three. Without it, Nemotron would run with reasoning **off**. |
| Reasoning text | All three return it in `message.reasoning_content` (220 of 220 logged episode turns). `completion_tokens_details.reasoning_tokens` is filled for DeepSeek and Nemotron, and is always 0 for gpt-oss. | Store the plain text, with its character count and the billed completion tokens. These are open-weight models. The text is never parsed. |
| Temperature 0 and `seed` | Accepted by all three, with no HTTP 400. **Not reproducible:** a repeat of the same "high" request had different reasoning for all three models and different visible content for gpt-oss. | Keep both. Report as "temperature 0 with seed; provider sampling not reproducible". One rollout per episode. |
| Completion cap | `max_tokens` 64 and `max_completion_tokens` 64 both stop at exactly 64 (`finish_reason` "length"). The cap counts reasoning. | Use `max_tokens`. The ledger hold is then a true upper bound, and usage above the hold is a hard error. |
| Cap size | At 8,192, 2 of 183 smoke episode turns hit the cap (DeepSeek kill, gpt-oss kill), as did 1 of the 3 repeated "high" probes. All 3 had empty visible content. None looped: every 200-character window in the last 20k characters was distinct, so this was deliberation (long division, evidence planning). The longest turn that finished took 6,432 tokens. All three models were then sent `max_tokens` 16,384 on training episodes (`smoke/smoke1/recheck_*`, `recheck_*.log`): the two capped episodes for DeepSeek and gpt-oss, and two growth episodes for Nemotron. All were accepted, and every turn finished (DeepSeek 592–961 tokens, gpt-oss 530–2,184, Nemotron 935–6,432). The two re-run episodes finished far below 8,192, so they show run-to-run variance in the long tail. They do not show that 16,384 was needed. | **16,384 per turn**, chosen as headroom: twice the point at which the cap bound, and the smoke cannot show how often held-out items will need more than 8,192. A higher cap costs money only on turns that use it. **The smoke itself ran at 8,192;** the cap was changed after it. |
| Served model | `response.model` equals the requested ID on every response. | Checked on every response; a mismatch is a hard error. |

**Parsing.** Only `message.content`, the visible reply, reaches the loops. A `None` content counts as "" (unparseable). Each family's frozen parser runs unchanged:
- growth: strict `json.loads`;
- CP: `run_base.parse_action`;
- v2 and kill: `engine.parse_action` on the stripped text.

The smoke found no `<think>` tags in visible content.

**Inputs.** The API receives only the message lists the frozen loops build. These are each environment's public prompt and observations; the scorer alone reads the hidden files. `Client.complete` asserts that every message has only `role` and `content`.

**Identical requests.** A byte-identical request body is sent once and its response reused, through the ledger cache. This holds within a set and across reruns.
- Example: in the smoke, the growth dev path's 13 turns per model were all cache hits of the GH-I path's. This also shows that the two paths send identical prompts.
- Cost fields: `usd` counts reused responses at their original cost, and `usd_new_spend` excludes them.

**Retries.**
- HTTP 429 and 529 are released and retried.
- HTTP 408, 5xx and transport errors keep their hold, because the charge is unknown, and are retried.
- At most 8 attempts, with exponential backoff. A request is never retried because of its content.
- The smoke had 0 retries and 0 HTTP 429s.

**Pacing per model.**
- Request starts are spaced to 90% of the RPM limit from the headers.
- A TPM window applies. Each request is counted as its prompt bytes ÷ 3.5 plus a running mean of completion tokens, not the cap. Baseten's own TPM count also leaves the cap out: in the 16,384-cap re-check, `x-ratelimit-remaining-tokens` fell by about 1.1–1.8k per gpt-oss request (about its prompt), not by 17k.
- At most 48 requests are in flight per model.

## 4. Sets, loops, order

All five sets are run for each model. Only the eval-wording render of the open sets is used.

| Run order | Set | File (sha256) | n | Loop (frozen, unchanged) | Scored by |
|---|---|---|---|---|---|
| 1 | **growth_dev**: growth challenge dev | `submission/eval_data_dev/growth/dev/challenge.jsonl` (c8daa7ca…), checked against `eval_data_dev/SHA256SUMS` | 56 cases | `assay_eval.growth_runner.run_layout` → `model_dev.run_batch` | `growth_runner.score_layout` (growth.py 1ab33e1e) |
| 2 | **cp_dev**: CP dev matched pairs | `submission/eval_data_dev/cellpainting/cases/dev_public.jsonl` (f997b47c…) + `dev_hidden`, items and outputs, all checked against SHA256SUMS | 160 pairs / 320 members | `assay_eval.cp_runner.run_set` (the run_base episode loop) | `cp_runner.score_set` (env.py 510dc8ce); a pair is strict iff both members are |
| 3 | **ghi**: GH-I | `assay_lab/v3/indep/growth_indep.jsonl` (aaf31948…), render `indep_wording` | 288 | `growth_adapter.rollout` = `model_dev.run_batch` | growth.py, through the V3 adapter |
| 4 | **open_kill**: open kill (MH) | `assay_lab/v3/eval/open/kill.jsonl` (825533e7…), **render `eval_wording` only** | 100 | `kill_adapter.rollout` (`_engine.Fam.rollout`) | `kengine.kscore` |
| 5 | **open_v2**: open v2 (VH) | `assay_lab/v3/eval/open/v2.jsonl` (13a5a2f3…), **render `eval_wording` only** | 525 | `v2_adapter.rollout` (`_engine.Fam.rollout`) | `engine.score_trajectory` |

**Render filter (please confirm).** `v2.jsonl` holds 1,050 episodes and `kill.jsonl` 200, because each case is rendered twice, in train and in eval wording. The panel runs the eval-wording render: 525 and 100 episodes, as requested. That render is the unit of PREREG_V3 §4. The train-wording render is not run.

**Counts were checked without any model** (`preflight.py dry-eval`). A canned empty reply was run through every loop, with no network: 56 / 160 pairs (320 members) / 288 / 100 / 525.

**How the generator plugs in** (`apigen.py`):
- **growth:** `generate()` for `run_batch`.
- **v2 and kill:** the adapters' message-level rollout. This is the torch-free mirror of `assay_lab/modal/eval_v2sft.run_split` that the V3 adapters ship for CPU scoring: the same messages, Env, parser and scorer. The tuned arms ran `run_split` itself, which needs token IDs that an API does not return.
- **submission runners:** a stand-in tokenizer whose `apply_chat_template` returns the message list itself, and an engine whose `generate()` sends that list to the API. The runner code is unchanged. The template kwargs the runners pass are recorded: chat.jinja for growth and `enable_thinking: false` for CP. The provider applies its own chat template.

**Oracle preflight** (`preflight.py oracle`, no network; run under Python 3.12 and under the Modal CLI's 3.14). Every probe400 training episode was sent through every panel path, with a fake model that answers each request with the oracle target for exactly that message list.
- Results: growth 100/100 (V3 path) and 100/100 (submission path); v2 100/100; kill 100/100; CP 5/5 complete pairs (10/10 members).
- 0 lookup misses across 887 decision states.
- The submission growth path's 245 requests were all cache hits of the V3 path's.

**Execution.**
- Models run in parallel, each going through the sets in the order above.
- The V3-format sets run in chunks of 96 episodes, in the order of `sha256("baseten-panel-order|" + episode_id)`. Each chunk is written when it finishes.
- Dev sets run as one chunk each.
- The episode loops, the ledger and every output stay on the local machine; the Modal CPU app `assay-lab-baseten-panel` makes the HTTPS calls.

## 5. Budget, hard stop, failures

**Ledger.** One ledger, `ledger_baseten.sqlite`, covers the whole panel, **smoke included**. The smoke, the parameter probes and the cap re-checks spent **$0.7305** (207 requests, 0 errors) of the $3.00 smoke stop.

**Reservation.** Before every request attempt, the ledger reserves:
`(UTF-8 bytes of the messages + 1,024) × input price + 16,384 × output price`.

**Hard stop: $70.00 cumulative.** A request is refused if settled costs + open holds + its own hold would exceed $70.00.
- **The stop trips before $70.00 of real spend**, by the open holds at that moment. A hold at the 16,384 cap is about $0.077 for DeepSeek, $0.045 for Nemotron and $0.009 for gpt-oss. With all 48 requests per model in flight, that is about $6. With the in-flight counts the smoke's rate and latency imply, it is about $1–3. The ledger also charges cached prompt tokens at the full price, so real spend at a stop is lower again.
- **Kept holds.** A 408, 5xx or transport failure keeps its hold, because the charge is unknown: up to $0.077 per attempt on DeepSeek, twice what it was at the smoke's cap.
- Every request is logged with its model, tag (set, case and turn), hold, cost, list-price cost, status, usage and response.
- The API key is never stored.

**If the stop is hit mid-set:**
1. Every remaining request of every model gets an empty stub reply.
2. The chunk in progress is quarantined (`*.BUDGET_STOPPED.jsonl`) and never merged.
3. The set is reported as **partial**, on its finished chunks, with n.
4. For a dev set, the episodes or pairs that hold a stubbed turn are excluded and reported.
5. Later sets are reported as "not run: budget stop".

**No reruns, except after an infrastructure failure**, meaning a crash, a Modal failure, or retries exhausted (`InfraFailure`).
- In that case the same command is rerun with the same run id. Finished chunks and settled requests are reused, so nothing finished is paid for twice.
- Both attempts are reported.

**Timeouts.** Each request may take 900 s (the Modal function allows 1,800 s). The slowest smoke turns took 61 s for 8,192 tokens (DeepSeek) and 39 s (gpt-oss), so a full 16,384-token turn should take about 2 min, well inside the limit. If one turn still fails all 8 attempts, the `InfraFailure` stops that model alone. The holds of the 8 attempts stay committed: at most about $0.62 on DeepSeek. Failed requests are not cached, so a resume sends that turn again.

## 6. Analysis (descriptive; `analyze_panel.py`, hashed with this file)

The analysis script was written and tested before any panel output existed, on dry-run files with synthetic comparators only.

**Per set and per model:**
- strict / n and the strict rate with a 95% interval;
- verdict accuracy and the invalid-action share;
- the partial flag and n.

**Comparisons**, paired on identical episodes:
- **panel model − V3 s20261202**;
- **panel model − base** (Qwen3-8B, budget A).

For the comparisons, the intervals keep each set's existing convention:

| Set | Interval (as in the existing V3 reporting) |
|---|---|
| ghi | `analyze_indep.py`'s statistic, generalised to any set of arms: B = 10,000 resamples of the 52 cell-line clusters (`hidden.cluster`), `random.Random(20261204)`. Every arm uses the same draws; a rate is strict episodes over episodes in the draw. |
| growth_dev | `ship_rule_v3.paired_cluster_bootstrap`, imported unchanged: a fresh numpy `default_rng(20261204)` per comparison, B = 10,000, `integers(0, K, (B, K))`, over the 8 growth dev clusters (`eval_data_dev/growth/dev/hidden.jsonl`, 0dd26b44…). |
| cp_dev | The same function, with each of the 160 pairs as its own cluster. A pair is strict iff both members are. |
| open_v2, open_kill | The same function over `run_v3_eval`'s cluster IDs (`hidden.cluster` / cell lines), eval-wording render. Reported for the whole set **and per held-out cell** (VH 2×2: 21 / 45 / 1 / 1 clusters; MH M1–M4), never pooling across sets. A cell with a single cluster gets a point estimate only. |

Each model's own rate interval comes from the same function, run against an all-zero arm.

**Comparator files.** They are named here and were **not opened** by this lane; the coordinator should confirm they are the files V3's reporting used.

| Set | V3 s20261202 | base |
|---|---|---|
| growth_dev | `assay_lab/v3/results/dev/growth/V3_s20261202_A_challenge.jsonl` | `assay_lab/modal/results/growth/base_A_challenge.jsonl` |
| cp_dev | `assay_lab/v3/results/dev/V3_s20261202_A_dev/` (member files) | `assay_lab/modal/results/cp/base_A_dev/` |
| ghi | `assay_lab/v3/results/indep/V3_s20261202/V3_s20261202__growth__growth_indep.jsonl` | `assay_lab/v3/results/indep/base/base__growth__growth_indep.jsonl` |
| open_kill | `assay_lab/v3/results/open/V3_s20261202/V3_s20261202_sel__kill__kill.jsonl` | `assay_lab/v3/results/open/base/base__kill__kill.jsonl` |
| open_v2 | `assay_lab/v3/results/open/V3_s20261202/V3_s20261202_sel__v2__v2.jsonl` | `assay_lab/v3/results/open/base/base__v2__v2.jsonl` |

**Cost and length profile, per model per set:**
- turns per episode, prompt and billed completion tokens per turn and per episode;
- reasoning and visible characters per turn, and **$ per episode**;
- parse-failed turns, turns at the cap, and empty visible replies.

It is set against V3's **about 70 visible tokens per episode**, with thinking off. That figure comes from the coordinator's brief; this lane did not open V3's outputs to check it. The analysis also computes, for every arm, a tokenizer-free **visible characters per episode** from the saved replies, and the generated tokens where the file records them.

**Reading:**
- There are no thresholds, no ship rule and no multiplicity correction. Every interval is reported as computed.
- Nothing is excluded after the run. An unparseable or empty reply is not strict, as the frozen loops already decide.

## 7. Projection (from the smoke) and proposed cut

**Smoke** (`smoke/smoke1/`, 6.3 min wall time; training items only):
- **Selection:** per model, 5 episodes per family for growth, v2 and kill, plus 3 CP pairs (6 members), chosen by the lowest `sha256("baseten-smoke-2026-12-05|" + id)`.
- **Spend:** gpt-oss $0.057, DeepSeek $0.430, Nemotron $0.244, including the parameter probes and the cap re-checks.
- **Effective RPM:** gpt-oss 10.9, DeepSeek 13.9, Nemotron 53.8. On sets of five episodes the waiting was on latency, not the rate limits: 0 HTTP 429s.
- **Latency:** median / max of 4.5 / 32 s for gpt-oss, 5.2 / 61 s for DeepSeek and 1.4 / 12 s for Nemotron.

| Model | Family | Turns per episode | Prompt tokens per turn | Completion tokens per turn (p90 / max) | Reasoning chars per turn | Visible chars per turn | $ per episode | Parse-failed turns | Cap hits at 8,192 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gpt-oss-120b | growth | 2.6 | 642 | 2,559 (3,679 / 5,262) | 10,931 | 109 | 0.0035 | 0/13 | 0 |
| | v2 | 3.0 | 1,605 | 908 (1,240 / 2,630) | 3,064 | 316 | 0.0018 | 0/15 | 0 |
| | kill | 2.6 | 1,577 | 1,538 (1,294 / 8,192) | 4,572 | 244 | 0.0024 | 1/13 | 1 |
| | CP | 2.5 | 1,943 | 1,066 (2,016 / 3,019) | 4,651 | 166 | 0.0018 | 1/15 | 0 |
| deepseek-v4-pro | growth | 2.4 | 665 | 1,849 (2,549 / 4,257) | 7,937 | 102 | 0.0197 | 0/12 | 0 |
| | v2 | 3.0 | 1,616 | 477 (806 / 1,095) | 1,588 | 212 | 0.0121 | 0/15 | 0 |
| | kill | 2.6 | 1,599 | 1,600 (1,246 / 8,192) | 5,274 | 297 | 0.0220 | 1/13 | 1 |
| | CP | 3.17 | 1,964 | 1,022 (2,019 / 5,428) | 4,571 | 134 | 0.0210 | 0/19 | 0 |
| nemotron-3-ultra | growth | 2.4 | 640 | 2,051 (3,137 / 6,351) | 8,806 | 102 | 0.0127 | 0/12 | 0 |
| | v2 | 3.6 | 1,746 | 451 (659 / 1,725) | 1,305 | 206 | 0.0077 | 0/18 | 0 |
| | kill | 3.0 | 1,667 | 703 (1,195 / 1,811) | 1,850 | 255 | 0.0081 | 0/15 | 0 |
| | CP | 3.83 | 2,010 | 540 (797 / 2,507) | 2,184 | 156 | 0.0096 | 0/23 | 0 |

**Projected full panel cost:** episodes × $ per episode of the set's family, at the ledger price. The ×1.3 margin is there because held-out items may need more reasoning than training items.

| Model | growth_dev | cp_dev | ghi | open_kill | open_v2 | Total | × 1.3 | Wall time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gpt-oss-120b | $0.20 | $0.58 | $1.01 | $0.24 | $0.97 | $2.99 | $3.89 | about 4.5 h (15 RPM) |
| deepseek-v4-pro | $1.10 | $6.73 | $5.67 | $2.20 | $6.34 | $22.03 | $28.64 | about 0.8 h |
| nemotron-3-ultra | $0.71 | $3.07 | $3.67 | $0.81 | $4.03 | $12.28 | $15.97 | about 0.7 h |
| **Panel** | | | | | | **$37.30** | **$48.50** | **about 4.5–5.5 h** (models in parallel) |

With the smoke's $0.73, the projection is about $38 raw and about $49 with the margin, under the $70.00 stop with about $21 of headroom. The raise from an 8,192 to a 16,384 cap adds an estimated ≤ $1: about 1% of turns (2 of 183) hit 8,192, and each such turn costs up to 8,192 more tokens. The wall time is set by gpt-oss-120b's 15 RPM over about 3,500 requests. A rate-limit increase for that model would cut it to about 1 h. Requesting one is optional.

**Proposed cut: none needed at this projection.**

**Pre-registered fallback if spend outruns it.**
- open_v2 runs last for every model.
- A hard stop therefore ends at a chunk boundary of v2, whose chunks follow a fixed `sha256("baseten-panel-order|" + episode_id)` order. What has finished is a **fixed seeded subsample** of v2, reported as partial with its n.
- DeepSeek-V4-Pro is the expensive arm, at about 59% of the projection. If the coordinator wants v2 complete for the two cheaper models whatever happens, launch with DeepSeek on the first four sets only (`--sets growth_dev,cp_dev,ghi,open_kill`). Then run its v2 as a second launch, under the same ledger and stop.

## 8. Known asymmetries and limits (stated before the run)

1. **Reasoning on vs thinking off.**
   - The references reason, with up to 16,384 completion tokens per turn, reasoning included.
   - V3 and base ran budget A: thinking off, with 128 (growth) or 400 (CP, v2, kill) new visible tokens.
   - This contrast is the point of the panel, not something to fix.
2. **Chat templates differ.** The provider applies each model's own template. The message contents are identical to the tuned arms' (growth: system + user JSON; CP, v2, kill: user prompt then observations, with the assistant history holding the visible reply only).
3. **Sampling is not reproducible.** Temperature 0 and a seed are sent, but repeats differ. Each episode has one rollout, and every interval reflects case sampling only.
4. **Different loop code for v2 and kill.** These run through the adapters' torch-free mirror of `run_split`, not `run_split` itself. The oracle preflight passed on 200 training episodes.
5. **gpt-oss-120b wrote GH-I's claim sentences** (all 96, via Nebius; PREREG_INDEP §2). On GH-I, gpt-oss-120b reads wording it generated itself. This is stated in the writeup; it may favour that model. DeepSeek-V4.1-Flash was a GH-I wording checker; the panel uses V4-Pro, a different model from the same family.
6. **fp4 serving.** Baseten serves all three models in fp4 (`/v1/models`). Results describe this service, not the reference weights at full precision.
7. **The cap can still bind.** A turn that hits 16,384 has empty visible content, which counts as unparseable. Turns at the cap are reported per model and set.
8. **The smoke is small**, 5–6 episodes per family. The projection's spread is wide, hence the ×1.3 margin and the hard stop.

## 9. Launch

The coordinator, from `assay_lab/eval/references/baseten/`, after hashing:
```
sha256sum PREREG_BASETEN_PANEL_DRAFT.md providers.py ledger.py apigen.py run_v3_api.py run_dev_api.py panel.py panel_modal.py \
  analyze_panel.py > PREREG_BASETEN_PANEL.sha256 && echo "# hashed $(date)" >> PREREG_BASETEN_PANEL.sha256
./launch_panel.sh panel1
```

**What the launch does.** `launch_panel.sh` starts the systemd user unit `assay-baseten-panel-panel1`, capped at 6 GiB of memory with TZ set to Pacific. The unit runs:
```
/workspace/participant/.local/share/uv/tools/modal/bin/python -I -B -m modal run panel_modal.py::panel --run-id panel1
```

**Hash check.** `panel.py` refuses to start unless `PREREG_BASETEN_PANEL.sha256` lists a `PREREG_*.md` and the panel code, and every listed file still matches.

**Outputs:**
- `out/panel1/<model>/`: the run_v3_eval-format records with summaries, model_dev rows, cp_runner records and per-request generation logs with reasoning text;
- `out/panel1/PANEL_STATUS.json`;
- `out/panel1/driver.log`.

**Analysis:**
```
uv run --no-project --with numpy python -I -B analyze_panel.py --panel out/panel1 --out out/panel1/ANALYSIS.json
```

## 10. Files (this folder)

**Panel code (hashed):**
- `providers.py`: the provider and model table (Baseten plus a Nebius row, each provider with its own ledger and stop), prices and decoding.
- `ledger.py`: the per-provider sqlite ledger, holds, hard stop and request cache.
- `apigen.py`: the API client, pacing and retries, and the adapters into the frozen loops.
- `run_v3_api.py`: an adapted copy of `run_v3_eval.py` (growth, v2, kill).
- `run_dev_api.py`: an adapted copy of `run_eval.py`'s growth and CP runs.
- `panel.py`: the driver.
- `panel_modal.py`: the Modal transport and entrypoints (`limits`, `smoke`, `recheck`, `panel`).
- `analyze_panel.py`: the analysis.

**Preflight and smoke (not hashed):**
- `preflight.py`: the oracle and dry-eval checks, with no network.
- `smoke.py` and `smoke_project.py`: the smoke run and its projection.
- `launch_panel.sh`: the launch script.

**Evidence:**
- `smoke/smoke1/`: `SMOKE_SUMMARY.json`, `PROJECTION.json`, `params_*.json`, the per-path outputs and the cap re-check.
- `ledger_baseten.sqlite`.
- `smoke_run1.log`, and `recheck_ds.log`, `recheck_go.log` and `recheck_nemo.log` for the cap re-checks.

## Coordinator review and freeze (Sat Dec  5 12:49:31 PST 2026, `date`)

Reviewed and frozen by the coordinator (Claude Opus 5.5, main session) before any panel call on an eval set. The file keeps its `_DRAFT` name because the launcher's hash check expects it. The content as frozen here is binding.
- **User approval** (Dec 5): the panel on the scored sets (GH-I, growth challenge dev, CP dev pairs) and on the harder open families (v2, kill), paid from Baseten credits. The optional Nebius Qwen3.8-27B row stays not approved.
- **Render:** eval-wording only for open v2 (525) and open kill (100). Confirmed.
- **Comparators:** all ten paths in §6 exist. The coordinator checked existence and line counts only; no content was read for design. The V3 and base open v2 files hold 1,050 rows and the kill files 200 (both renders, complete; the base v2 file is the A3 rerun). The analysis filters them to the eval-wording render.
- **Output cap:** 16,384 tokens per turn is accepted, as justified in the smoke section.
- **Spend:** a $70.00 hard stop on the Baseten ledger; projected $37.30 ($48.50 with a 1.3× margin). The Modal CPU transport app `assay-lab-baseten-panel` is outside the V3 GPU guard; its cost is expected under $1 and is checked after the run.
- **Caveats stated before the run:** gpt-oss-120b wrote GH-I's claim sentences; the panel reasons up to 16,384 tokens per turn while V3 runs thinking off; single rollouts; provider-side fp4 serving.
