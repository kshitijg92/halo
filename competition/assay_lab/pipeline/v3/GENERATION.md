# Assay Lab V3: how the training and held-out data were generated

Written 2026-12-04 18:21 PST (`date`) by the V3 build driver (a Claude Opus 5.5 subagent). Hashes of the frozen files are in `gate/GATES.json` (`pins`), `train/RENDER_MANIFEST_train.json`, `eval/W7_MANIFEST.json` and `sealed/SHA256SUMS`.

## 1. Who wrote what

| Material | Author | Kind | Where |
|---|---|---|---|
| Generator code for every family (growth, Cell Painting, v2 tool-menu, kill mechanics), the gate runner, renderers and eval runner | Claude Opus 5.5 subagents (W0–W8), directed by the driver | **agent work** (code) | `v3/{growth,cp,v2,kill,gate,envs,train,eval,wording}/` |
| Episode data: tables, values, verdicts and oracle trajectories | computed by that code from public source data, through the frozen environments and scorers | derived data, no model text | `v3/*/train.jsonl`, `v3/*/ho_open.jsonl`, `v3/sealed/` |
| Short claim frames and templates written into generator code: ≤12 per (family, claim type, pool) per writer, registry authors `agent-code:claude` / `agent-code:codex` | the builders (Claude) and the earlier frozen builders (Codex, Claude) | **agent-written templates** (D2: counted as code, disclosed as agent work) | `strings/registry.jsonl`, `strings/registry.d/{growth,cp,v2,kill}.jsonl` |
| Kill M1 protocol section templates: 36 registry entries (`kind` protocol), 19 frozen from the earlier v2 kill code and 17 new from W5, 6 sections × variants, assembled into protocol documents by code with slots | the builders (Claude) | **agent-written templates** (D2, the driver's reading: short section templates in code, not bulk-generated protocol documents; flagged for confirmation) | `strings/registry.d/kill.jsonl` |
| JM-R claim-paraphrase pool: 71 growth sentences (the 72 written minus 1 filtered) | a Claude Opus 5.5 subagent in a clean room. It had no repository, data or web access; its only inputs were the four training sentences and their logic. Provenance: `assay_lab/jmr/pool/PROVENANCE.md`; filtering: `assay_lab/jmr/GENERATION.md` | **agent-written templates**, disclosed as agent work. The user approved this at 14:15 PST on Dec 4 with the D2 answer "Templates OK, bulk via open"; the question named this pool as an example. | `strings/registry.d/jmr_pool.jsonl` (imported by `strings/import_jmr_pool.py`, source sha256 86ddc304…) |
| Bulk claim paraphrases: the train pool and the separate eval pool, for all four families | **Nebius Token Factory `Qwen/Qwen3-30B-A3B-Instruct-2507`** (Apache-2.0) | open-licence model output (D2 "bulk via open") | `strings/registry.d/wording.jsonl`; pipeline `wording/` |
| Checks on those paraphrases (semantic equivalence; either=OR, both=AND) | Nebius `openai/gpt-oss-120b` (Apache-2.0) and Qwen3-30B-A3B as checkers only | checker output; no checker text enters any prompt | `wording/nebius_ledger.jsonl` |

**`generated_with`** for the submission: `nebius: Qwen/Qwen3-30B-A3B-Instruct-2507`. `openai/gpt-oss-120b` was used as a checker only and is disclosed as such.

**Not used for any text in the data:** Claude-sampled bulk text, Mistral and Inkling. The JM-R pool is the one Claude-written sentence set beyond the ≤12-per-cell builder frames; it is disclosed above as agent-written templates.

## 2. Wording separation

- Training wording and evaluation wording come from **separate Nebius generation runs** (`wording/POOLS_REPORT.json`).
- The eval pool is checked against every train-side string, against all protected texts, and against itself, all at the gate's normalisation: gate G1b, `failed=[]`.
- The protected texts are:
  - the growth dev challenge sentences and dev paraphrases;
  - the CP dev templates and paraphrases;
  - the v2 test and extension claims.
- The CP **final** templates were compared once by the driver inside the sealed guard, with counts only: 0 exact matches and 0 literals at or above 0.5 containment in either pool (`gate/g1b_sealed_counts.json`, 18:20 PST).
- Train-split episodes carry train-pool wording only: frozen, agent frames, JM-R pool or Nebius train.
- Each held-out case is rendered twice from identical data: once in train-pool wording and once in eval-pool wording (`wording/rerender.py`).
- Growth train claim sources after re-render (2,400 episodes):

  | Source | Episodes |
  |---|---:|
  | Nebius train pool | 1,194 |
  | JM-R pool | 494 |
  | frozen regular sentences | 373 |
  | builder frames | 339 |

## 3. Source data (public; every download recorded with URL and sha256)

- **Growth:**
  - BRCA LINCS growth-rate data (the existing frozen builder's sources), split by cell line;
  - the multi-center Centers 2–5 CSV (train);
  - HMS center-1 workbooks, held-out only (D5). Scientist A is open; scientist B is sealed. Scientist C yields 0 rows after the BRCA overlap filter.
  - Center 1A rows and blank-center rows in the merged CSV are banned.
- **Cell Painting:**
  - CPJUMP1 / JUMP pilot train plates (existing train caches);
  - for the held-out sets, 4 new CPJUMP1 A549 24 h compound plates and their re-imagings (D6). These are CC0, at a pinned revision; see `cp/DOWNLOADS.json`. Plates 993 and 994 are open; 991 and 992 are sealed.
- **v2:** BRCA train lines, Centers 2–5, CP train plates (`v2/data/canon_cp_train.json`, rebuilt from the train cache; the old `canon_cp.json` was CP dev data and is banned); HMS center-1 for held-out.
- **Kill mechanics:** BRCA and CP train plates for train; BRCA held-out lines for held-out.
- **Prepared but not used in this seed:** NCI-ALMANAC (`sources_almanac/`; US federal data, no licence statement). It is a candidate held-out source for a follow-up.

## 4. Nebius usage (partner-track evidence)

- 19,556 calls: 7,589,323 prompt and 4,937,554 completion tokens, **$3.74** against the $10 V3 cap.
- By model: Qwen3-30B-A3B 11,196 calls ($0.55); gpt-oss-120b 8,360 calls ($3.19).
- Every call is logged with its cost in `wording/nebius_ledger.jsonl`.
- The API key lived only in the Modal secret `nebius-assay` and was called from inside Modal functions. The Modal app `assay-lab-v3-wording` is stopped.

## 5. Determinism

- Every builder rebuilds byte-identically from its seed.
- W2's re-render with the final `wording/eval_retry.json` reproduces all 8 rendered files byte for byte.
- The build commands are recorded in each `BUILD_REPORT.json`.
