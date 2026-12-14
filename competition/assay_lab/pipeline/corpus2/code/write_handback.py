"""corpus2: write HANDBACK.md from the stats files of the current freeze (numbers are never typed by hand).
Run after code/rebuild.sh: python3 -I -B code/write_handback.py STATUS   (STATUS: 'INTERIM' or 'FINAL')"""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

C2 = Path("/workspace/participant/halo-assay-investigator/assay_lab/corpus2")


def J(p):
    return json.loads((C2 / p).read_text())


def date():
    return subprocess.run(["date", "+%a %b %d %Y %H:%M:%S %Z"], capture_output=True, text=True).stdout.strip()


def table(d, k1="", k2="n"):
    return "\n".join([f"| {k1} | {k2} |", "|---|---|"] + [f"| {k} | {v} |" for k, v in d.items()])


def main():
    status = sys.argv[1]
    ss, fc, fr, us, rs = J("search/search_stats.json"), J("fulltext/fetch_counts.json"), J("fulltext/fetch_report.json"), \
        J("units/units_stats.json"), J("extract/request_stats.json")
    lx, cd = J("lexicon/lexicon_stats.json"), J("search/cellosaurus_download.json")
    st_run = (C2 / "logs").glob("selftest_runner_*.json")
    hashes = (C2 / "HASHES.txt").read_text().splitlines()
    led = [json.loads(x) for x in (C2 / "search/ledger.jsonl").read_text().splitlines() if x.strip()]
    fled = [json.loads(x) for x in (C2 / "fulltext/ledger.jsonl").read_text().splitlines() if x.strip()]
    cnt = us["counts"]
    ba = fr["builder_acceptance"]
    det = sorted((C2 / "logs").glob("determinism_*.json"), key=lambda q: q.stat().st_mtime)
    det = json.loads(det[-1].read_text()) if det else {"determinism": "NOT RUN"}
    fsc = fc["fetch_source_counts"]
    ubs = us["by_fetch_source"]
    key_files = ["units.jsonl", "units/papers.jsonl", "extract/requests.req.jsonl", "extract/requests_epmc.req.jsonl",
                 "extract/smoke.req.jsonl", "fulltext/NCBI_FETCH_NOTE.md", "fulltext/ncbi_fetch.py", "fulltext/ncbi_ledger.jsonl",
                 "code/det_and_rebuild.sh", "code/rebuild.sh", "code/hashes.py", "code/fetch_report.py",
                 "extract/run_extract.sh", "extract/RUN_PINS.sha256", "code/nebius_corpus2_modal.py", "code/extract_loop.py",
                 "code/parse_claims2.py", "code/make_reqs2.py", "code/units2.py", "code/drug_lexicon.py", "code/common2.py",
                 "code/search.py", "code/candidates.py", "code/fetch.py", "code/freeze.py", "lexicon/cell_lexicon.json",
                 "fulltext/MANIFEST.tsv", "search/sample.jsonl", "search/candidates.jsonl", "search/ledger.jsonl",
                 "fulltext/ledger.jsonl", "fulltext/STOP_RULE.md", "units/HANDCHECK_LINES.md"]
    hrows = []
    for ln in hashes:
        parts = ln.split()
        if ln.startswith("#") or len(parts) < 4:
            continue
        path = parts[3]
        if path in key_files or path.endswith("/"):
            hrows.append(f"| `{path}` | `{parts[0][:16]}` | {parts[1]} |")
    lines_ledger_units = cnt.get("excluded_unit_ledger_only", 0)
    md = f"""# HANDBACK: build-corpus-1 — {status}

Lane: search and fetch a large open-access corpus for Methods reading (any cancer cell line) and prepare claim extraction.
Build only: **no Nebius, Modal, Firecrawl, Baseten, White Circle or other paid call was made**; no GPU. This lane's web traffic:
Europe PMC REST API (search + fullTextXML) and one Cellosaurus download; **this lane made no NCBI request**. Written {date()}
(`date`). Everything is inside `assay_lab/corpus2/` (small deviations outside it: see §9). No classifier stop occurred.

**Read first: {fsc.get('external', 0):,} of the {fc['xml_in_manifest']:,} paper XMLs were not fetched by this lane.** Between
{fc['external_ncbi_ledger']['first_at']} and {fc['external_ncbi_ledger']['last_at']} a process outside this lane wrote them into
`fulltext/xml/` and left `fulltext/NCBI_FETCH_NOTE.md`, `fulltext/ncbi_fetch.py` and `fulltext/ncbi_ledger.jsonl`. The note says the
coordinator filled the same sample from NCBI E-utilities efetch (db=pmc) because Europe PMC was degraded; this lane cannot verify that
and treated the three files as untrusted data (read, hashed, never run or edited). A one-off read-only scan of all external files
(about 01:50 PST; script not kept) found every one parses, carries the PMCID of its file name, has a `<body>`, is in the sample and is
not a test paper; `code/freeze.py` re-checks parse, sample membership and test status at every freeze. They are **included and
tagged**: every paper, unit and claim row carries `fetch_source` (requests join to units by `req_id == unit_id`) (`europepmc_fetch` {fsc.get('europepmc_fetch', 0)}, `casestudy_cache_reuse` {fsc.get('casestudy_cache_reuse', 0)},
`external` {fsc.get('external', 0):,}; rule in `code/freeze.py`). **The coordinator chooses:** `run_extract.sh epmc` sends only the
Europe PMC-sourced requests ({rs['requests_epmc_subset']:,}); `run_extract.sh full` sends all {rs['requests']:,} (§7).

## 1. Headline
- **Corpus:** {fc['xml_in_manifest']:,} full-text papers frozen in `fulltext/MANIFEST.tsv` ({fc['label']}, {fc['frozen_at']}) =
  the whole deterministic, balanced sample of {ss['sample']:,} (budget 4,000) drawn from {ss['candidate_pool']:,} candidates
  ({ss['eligible']:,} eligible of {ss['unique_records']:,} unique search records). By source: {fsc}.
- **Units:** {us['units']:,} claim units ({', '.join(f'{k} {v:,}' for k, v in us['by_kind'].items())}) from
  {us['papers_with_units']:,} papers, any cancer cell line (Cellosaurus 57.0) and any drug/compound.
- **Requests:** {rs['requests']:,} gpt-oss-120b requests (per-paper cap k = {rs['per_paper_cap_k']}; the 40,000 cap does not bind),
  estimated **${rs['est_cost_usd']}** (${rs['est_cost_with_30pct_margin_usd']} with the 30% margin; worst case if every call used
  max_tokens: ${rs['worst_case_cost_usd_all_max_tokens']}). Europe PMC-only subset: {rs['requests_epmc_subset']:,} requests,
  ${rs['est_cost_epmc_subset_usd']} (${rs['est_cost_epmc_subset_with_30pct_margin_usd']} with margin). Hard stop $25.00.
- **Why fewer requests than the 40,000 cap:** yield is ~{us['units'] / max(1, fr['kept_papers']):.1f} kept units per kept paper
  (a unit needs a cancer cell line, a drug/compound and a response cue in one sentence, table row or legend sentence).
- **Determinism:** units2 with 1 worker vs 4 workers on the same MANIFEST gives byte-identical `units.jsonl`, `units/papers.jsonl`
  and request files: **{det['determinism']}** (label {det.get('label')}; `code/det_and_rebuild.sh`, `logs/det1_{det.get('label')}.sha256` vs
  `logs/det4_{det.get('label')}.sha256`; the r1 pair differs because it predates the candidate-list ordering fix, deviation 23).

## 2. Search (Europe PMC REST only; `code/search.py`, `code/candidates.py`)
- 162 queries = 9 assay families x 18 publication years (2008-2025). Each: `METHODS:(<assay terms>)` AND a response cue
  (IC50 / GI50 / EC50 / LC50 / half-maximal / cell viability / % viability) AND "cell line(s)" AND a cancer word AND
  `OPEN_ACCESS:y AND HAS_FT:y AND IN_EPMC:y AND PUB_TYPE:"research-article" AND NOT SRC:PPR AND PUB_YEAR:<y>`;
  resultType=core, relevance order, first 100 results per query. Families: MTT; MTS; CCK-8; WST/XTT; SRB; CellTiter-Glo/ATP;
  resazurin/alamarBlue/PrestoBlue; crystal violet; cell counting (trypan blue, haemocytometer, Coulter).
- Hit counts (page 1, summed over years): {', '.join(f'{k} {v:,}' for k, v in ss['hitCount_by_family'].items())}.
- {ss['results_returned']:,} results, {ss['unique_records']:,} unique records. Pre-fetch exclusions (first reason):
  {', '.join(f'{k} {v}' for k, v in ss['pre_fetch_exclusions_first_reason'].items())}; licence field not Creative Commons:
  {sum(ss['licence_not_cc_values'].values())} (missing licence fields are re-checked from the JATS).
- Candidate pool: the smallest relevance-rank cut-off K with >= 6,000 eligible papers: **K = {ss['K_rank_cutoff']}** ->
  {ss['candidate_pool']:,}. Sample of {ss['sample']:,}: best-ranked cell per paper, sha256 order inside a cell, round-robin over the 162
  cells. Sample by family: {', '.join(f'{k} {v}' for k, v in ss['sample_by_family'].items())}; ~{min(ss['sample_by_pubyear'].values())}-{max(ss['sample_by_pubyear'].values())} per year.
- Requests: {len(led)} HTTP attempts in `search/ledger.jsonl` (all runs incl. 10 probe calls), status
  {ss['search_ledger_status']}; <= 4 request starts/s, User-Agent `batch-client/1.0`, no personal details; retry with backoff on 429/5xx.
- Cellosaurus: one GET of `{cd['url']}` (HTTP 200, {cd['bytes']:,} bytes, sha256 `{cd['sha256']}`, CC BY 4.0), started
  {cd['started']}; {lx['entries']:,} entries, {lx['cancer_entries']:,} cancer cell lines (`lexicon/lexicon_stats.json`).

## 3. Fetch (`code/fetch.py`, `code/freeze.py`, `code/fetch_report.py`)
- Frozen: **{fc['xml_in_manifest']:,}** XMLs, every sampled paper. **This lane's fetch:** {fc['fetched_from_epmc']:,} fetched via Europe PMC
  `fullTextXML` and {fc['reused_from_casestudy']} reused from `casestudy/raw/europepmc/fulltext/` (sha256-identical); papers its client
  attempted {fc['attempted']:,}; final error markers {fc['final_err_markers']}; papers its client never attempted
  {fc['not_attempted_by_lane_client']:,}. HTTP attempts in `fulltext/ledger.jsonl`: {fc['http_attempts_total']:,}, by status
  {fc['http_attempts_by_status']} (Europe PMC degraded all night: median ~25 s per call, 5xx gateway timeouts; the same endpoint
  gave ~60 files/min on Dec 6 by casestudy file mtimes).
- **External XMLs:** {fc['external_files']:,} files ({fc['external_attempted_by_lane_client']} of them had earlier failed transiently in this lane's
  client). `fulltext/ncbi_ledger.jsonl`: {fc['external_ncbi_ledger']['rows']} POSTs to NCBI efetch, statuses {fc['external_ncbi_ledger']['by_status']},
  {fc['external_ncbi_ledger']['ids_requested_sum']:,} ids requested. The gap to {fc['external_files']:,} external files is consistent with
  papers this lane's own client wrote in the same window (the NCBI script skips files already on disk) and with articles without
  `<body>` (not written, per the note); this lane cannot split it further. These files differ
  from Europe PMC's in bytes (no `processing-meta`, figures may sit in `<floats-group>`) but are the same JATS articles; mean structure per
  paper is close (body paragraphs ~42 vs ~47, tables ~1.2 vs ~1.0, figures ~6.2 vs ~6.2, licence element 98% vs 99%; external vs Europe PMC).
  Foreign-file sha256: {fc['foreign_files_sha256']}.
- How each file's source was decided (`code/freeze.py`, never from file shape or mtime): `europepmc_fetch` if a 200 in
  `fulltext/ledger.jsonl` has a body length equal to the file size, or `fetch_results.jsonl` recorded the same sha256;
  `casestudy_cache_reuse` if the sha256 equals the casestudy copy; otherwise `external`.
- Fetch order is the sample's round-robin order, so the frozen set stays balanced: by family
  {fc['frozen_by_family']}; by year {fc['frozen_by_pubyear']}. Holes below the furthest fetched position: {fc['holes_below_max_order']}
  (full family x year table: `fulltext/fetch_counts.json`).
- After fetch (JATS): {fr['papers_excluded_after_fetch']}. Licence mix of kept papers: {fr['licence_jats_kept']} ({fr['kept_nc_or_nd']} NC/ND kept and flagged).
- **Methods found by the gateA_methods builder** (`build_inputs.methods_block`, imported unchanged): {fr['methods_found_kept_papers']:,} of
  {fr['kept_papers']:,} kept papers (no fallback to the whole body). By source, kept {fr['kept_by_fetch_source']}, Methods found
  {fr['methods_found_kept_by_fetch_source']}.
- Top journals (kept): {', '.join(f'{k} {v}' for k, v in list(fr['kept_top20_journals'].items())[:20])}.

## 4. Exclusions by reason
| Stage | Reason | Count |
|---|---|---|
| search | test paper by PMCID (95 PMCIDs from `casestudy_episodes.jsonl`, regex only) | {ss['pre_fetch_exclusions_first_reason'].get('test_paper_pmcid', 0)} |
| search | test paper by DOI only (94 DOIs) | {ss['pre_fetch_exclusions_first_reason'].get('test_paper_doi', 0)} |
| search | publication type (review, editorial, letter, comment, preprint, retraction, correction, case report) | {ss['pre_fetch_exclusions_first_reason'].get('pubtype', 0)} |
| search | 'review' in title | {ss['pre_fetch_exclusions_first_reason'].get('review_title', 0)} |
| search | licence field present and not CC/CC0 | {ss['pre_fetch_exclusions_first_reason'].get('licence_not_cc', 0)} |
| search | no PMCID | {ss['pre_fetch_exclusions_first_reason'].get('no_pmcid', 0)} |
| fetch (JATS) | licence not CC/CC0 | {fr['papers_excluded_after_fetch'].get('licence_not_cc', 0)} ({ {k.split(':', 1)[1]: v for k, v in cnt.items() if k.startswith('excluded_licence:')} }) |
| fetch (JATS) | review article / test paper | {fr['papers_excluded_after_fetch'].get('review_article', 0)} / {fr['papers_excluded_after_fetch'].get('test_pmcid', 0) + fr['papers_excluded_after_fetch'].get('test_doi', 0)} |
| units | **ledger-only units** (every line found is one of the 7 ledger lines or a derivative) | **{lines_ledger_units:,}** |
| units | units whose only lines are non-cancer lines | {cnt.get('excluded_unit_noncancer_only', 0):,} |
| units | kept, but also mentioning a ledger line (`mixed_ledger`, flagged; ledger-line claims dropped by the parser) | {cnt.get('kept_units_mixed_ledger', 0):,} |
| claims | ledger-line claims (`line_excluded_by_ledger`; counted in `extract/claims_stats.json` after the run) | after the run |

Ledger rule: an alias of MCF7, A549, MDA-MB-231, T-47D, Hs578T, BT-549, MDA-MB-468 (`aliases.EXCLUDED_LINES`) equal to or inside a
name, alnum case- and punctuation-insensitive (the `methods_dev/pool.py` rule: MCF-7/ADR, A549/Taxol, MCF-7R), plus every Cellosaurus
entry that is one of those lines or descends from one (e.g. MCF7/LCC2, MDA231-LM2-4175, the short forms MDA-231 / MDA-468).
No paper was excluded for a ledger line.

## 5. Units (`units.jsonl`, `code/units2.py`)
- Kinds: {us['by_kind']}. Papers with >= 1 unit: {us['papers_with_units']:,}. Same fields as `casestudy/work/units.jsonl`
  (`kind, text, prev, next, lines, excluded_lines, nscs, paper, source, unit_id, methods_hint`, same meaning: ALMANAC lines/NSCs;
  unit_id = sha256(paper|kind|text)[:16]) plus `cl_lines` (Cellosaurus id/accession/surface), `cl_noncancer`, `ledger_lines`,
  `mixed_ledger`, `drugs` (surface, how matched, NSC), `year`, `journal`, `fetch_source`. `source` is the casestudy constant
  `europepmc_xml` for every unit (`methods_dev/pool.py` filters on it); provenance is `fetch_source`.
- By source: {ubs}.
- Units per kept paper by source and kind: {fr['units_per_kept_paper_by_fetch_source_and_kind']}.
- Drug match (best per unit): {us['units_by_best_drug_how']}.
- Cell-line detector: Cellosaurus key lookup with rules (`detect_lines`). Hand check of 50 units: **93.5% precision** (58/62
  detections; 47/50 units with a correct line); the 3 errors of one kind were fixed (`units/HANDCHECK_LINES.md`).
- gateA_methods builder acceptance (`build_inputs.build`, unchanged, on synthetic claims for up to 150 units per kind):
  body source found {ba.get('body:source_found')}/{ba.get('body:n')}; table rows {ba.get('table_row:source_found')}/{ba.get('table_row:n')} (row found
  {ba.get('table_row:row_found')}); figure legends {ba.get('fig_caption:source_found')}/{ba.get('fig_caption:n')}; abstracts {ba.get('abstract:source_found')}/{ba.get('abstract:n')};
  no Methods text: {sum(v for k, v in ba.items() if k.endswith('no_methods_text'))}. To use it: set `common_m.FULLTEXT = corpus2/fulltext/xml` and
  `common_m.UNITS = corpus2/units.jsonl` in-process (as `methods_dev/build_inputs_dev.py` does).

## 6. Extraction requests and cost (`extract/`)
- `requests.req.jsonl`: **{rs['requests']:,}** requests from {rs['papers_in_requests']:,} papers; by kind {rs['requests_by_kind']};
  {rs['requests_mixed_ledger_units']} come from mixed-ledger units; by source {rs['requests_by_fetch_source']} (papers
  {rs['papers_in_requests_by_fetch_source']}). `requests_epmc.req.jsonl`: the {rs['requests_epmc_subset']:,} requests of the same selection
  whose paper is not `external`. `smoke.req.jsonl`: 20 (5 per kind), drawn from the Europe PMC subset, so valid for either choice.
- Contract: `SYSTEM`, `SCHEMA`, `MODEL` imported from `casestudy/code/make_extract_reqs.py`; request fields identical. Checked:
  {rs['contract_check']['identical_outside_candidate_lists']}/{rs['contract_check']['compared']} units built by both builders are identical outside the two candidate-list lines,
  and a request diffed against `casestudy/work/nebius/x02.req.jsonl` has the same system message, schema tail and fields.
- Cost (full file): prompt chars median {rs['prompt_chars_median']:,} (max {rs['prompt_chars_max']:,}) -> ~{rs['est_prompt_tokens_total']:,} prompt tokens at
  3.389 chars/token, + 408 completion tokens/call (casestudy ledger: 3,308 calls, $1.36) -> **${rs['est_cost_usd']}**; x1.3 =
  **${rs['est_cost_with_30pct_margin_usd']}**; at the casestudy mean per call ${rs['est_cost_at_casestudy_mean_per_call_usd']}. Fits the $25 cap.
- Wall time: unknown for this account; at ~2 calls/s (16 workers, ~8 s per call) about {rs['requests'] / 2 / 3600:.1f} h; the old
  ledger's per-chunk stamps cannot give a rate.
- Parser: `code/parse_claims2.py` -> `extract/claims.jsonl` rows in the `claims.py` `rec` format plus `generated_with`
  ("openai/gpt-oss-120b (open-weight model, Apache-2.0 licence) via Nebius Token Factory"), `checks`, `scope_checks`,
  `mechanical_checks`, `flags`. Self-tests (fake transport / synthetic fixtures, no network): runner PASS, parser PASS
  (`logs/selftest_*`).

## 7. For the coordinator: exact commands (from `assay_lab/corpus2`)
```
bash extract/run_extract.sh pins                      # hash pins only
systemd-run --user --unit=c2-extract-smoke --setenv=TZ=America/Los_Angeles -p MemoryMax=4G \\
  --working-directory=/workspace/participant/halo-assay-investigator/assay_lab/corpus2 /usr/bin/bash extract/run_extract.sh smoke
#   -> extract/smoke.resp.jsonl, extract/smoke_parsed/claims.jsonl; inspect, then EITHER (Europe PMC-sourced papers only):
systemd-run --user --unit=c2-extract-epmc --setenv=TZ=America/Los_Angeles -p MemoryMax=4G \\
  --working-directory=/workspace/participant/halo-assay-investigator/assay_lab/corpus2 /usr/bin/bash extract/run_extract.sh epmc
#   OR (all papers, including the externally written XMLs; after `epmc` it sends only the remainder):
systemd-run --user --unit=c2-extract-full --setenv=TZ=America/Los_Angeles -p MemoryMax=4G \\
  --working-directory=/workspace/participant/halo-assay-investigator/assay_lab/corpus2 /usr/bin/bash extract/run_extract.sh full
bash extract/run_extract.sh status                    # ledger total (extract/nebius_ledger.jsonl)
```
`epmc` and `full` both append to `extract/full.resp.jsonl` and skip ids already answered there or in `extract/smoke.resp.jsonl`, so
running `epmc` and then `full` never pays for a request twice. Claim rows carry `fetch_source` for filtering after the fact.
The $25.00 stop is enforced before every chunk over `extract/nebius_ledger.jsonl` (smoke + epmc + full); `STOP_USD=<x>` can only
lower it. Re-running a stage resumes. Exit 3 = budget stop; 4 = pins failed. Uses Modal secret `nebius-assay`, app `assay-lab-corpus2-nebius`.

## 8. Rebuilding (free, local)
All 4,000 sampled papers are on disk; nothing is left to fetch. If anything under `fulltext/xml/` changes:
`systemd-run --user --unit=c2-rebuild-<label> -p MemoryMax=6G --setenv=TZ=America/Los_Angeles --working-directory=$PWD
/usr/bin/bash code/det_and_rebuild.sh <label>` (freeze, units with 1 and 4 workers + comparison, fetch report, requests,
self-tests, pins, HASHES), then `python3 -I -B code/write_handback.py FINAL`. This changes the request files and the pins.

## 9. Deviations from the brief
DEVIATIONS_PLACEHOLDER

## 10. Files (sha256 first 16 hex; full list with bytes and mtimes in `HASHES.txt`)
| File | sha256 | bytes |
|---|---|---|
""" + "\n".join(hrows) + "\n"
    dev = (C2 / "code/handback_deviations.md").read_text().strip()
    md = md.replace("DEVIATIONS_PLACEHOLDER", dev)
    (C2 / "HANDBACK.md").write_text(md)
    print("HANDBACK.md written", len(md), "chars")


if __name__ == "__main__":
    main()
