#!/usr/bin/env bash
# corpus2 claim extraction: FOR THE COORDINATOR TO LAUNCH. The building lane never ran the smoke/full stages.
# Model: openai/gpt-oss-120b on Nebius Token Factory (open-weight model), via the Modal app `assay-lab-corpus2-nebius` (CPU only;
# key only in the Modal secret `nebius-assay`). Ledger: extract/nebius_ledger.jsonl (this lane only, smoke + full).
# HARD STOP: $25.00 over that ledger, enforced before every chunk by code/extract_loop.py (worst-case chunk cost); STOP_USD in the
# environment can only LOWER it.
#
# Usage (from anywhere):
#   bash extract/run_extract.sh pins     # verify the hash pins only (no Modal)
#   bash extract/run_extract.sh smoke    # 20 requests  -> extract/smoke.resp.jsonl, then parse
#   bash extract/run_extract.sh epmc     # Europe PMC-sourced papers only (extract/requests_epmc.req.jsonl) -> extract/full.resp.jsonl
#   bash extract/run_extract.sh full     # all requests -> extract/full.resp.jsonl (skips smoke- and epmc-answered ids), then parse
# epmc vs full: 3,704 of the 4,000 paper XMLs were written into fulltext/xml/ by a process outside this lane (attributed by
# fulltext/NCBI_FETCH_NOTE.md to the coordinator, NCBI efetch). `epmc` sends only requests from the other 296 papers; `full` sends
# everything. Both write the same output file, so running epmc and then full never pays for a request twice.
#   bash extract/run_extract.sh parse    # responses -> extract/claims.jsonl + extract/claims_stats.json (local, no network)
#   bash extract/run_extract.sh status   # ledger total so far
# Optional env: CHUNK (default 64), WORKERS (default 16), STOP_USD (<= 25), MODAL_BIN (default ~/.local/bin/modal).
# Re-running smoke/full resumes: ids answered with HTTP 200 are not re-sent.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
C2="$(pwd)"
case "$C2" in */assay_lab/corpus2) ;; *) echo "unexpected directory $C2" >&2; exit 2 ;; esac
MODAL_BIN="${MODAL_BIN:-$HOME/.local/bin/modal}"
CHUNK="${CHUNK:-64}"
WORKERS="${WORKERS:-16}"
STAGE="${1:-}"

pins() {
  sha256sum -c --quiet extract/RUN_PINS.sha256 || { echo "hash pins FAILED: refusing to run" >&2; exit 4; }
  echo "pins ok ($(wc -l < extract/RUN_PINS.sha256) files)"
}

ledger_total() {
  python3 -I -B -c 'import sys; sys.path.insert(0, "code"); import extract_loop as L; print(round(L.ledger_total("extract/nebius_ledger.jsonl"), 6))'
}

precheck() {
  pins
  local spent stop
  spent="$(ledger_total)"
  stop="$(python3 -I -B -c 'import sys; sys.path.insert(0, "code"); import extract_loop as L; print(L.stop_usd())')"
  echo "ledger so far: \$${spent}; stop: \$${stop}; $(date)"
  python3 -I -B -c "import sys; sys.exit(0 if float('$spent') < float('$stop') else 5)" || { echo "budget exhausted" >&2; exit 5; }
}

case "$STAGE" in
  pins) pins ;;
  status) echo "ledger total: \$$(ledger_total) (hard stop \$25.00); $(date)" ;;
  smoke)
    precheck
    "$MODAL_BIN" run code/nebius_corpus2_modal.py --req extract/smoke.req.jsonl --out extract/smoke.resp.jsonl \
      --run-id c2_smoke --chunk 20 --workers 8
    python3 -I -B code/parse_claims2.py --resp 'extract/smoke.resp.jsonl' --out extract/smoke_parsed
    echo "smoke done: $(date)"
    ;;
  epmc)
    precheck
    "$MODAL_BIN" run code/nebius_corpus2_modal.py --req extract/requests_epmc.req.jsonl --out extract/full.resp.jsonl \
      --run-id c2_epmc --chunk "$CHUNK" --workers "$WORKERS" --done-from extract/smoke.resp.jsonl
    python3 -I -B code/parse_claims2.py
    echo "epmc done: $(date)"
    ;;
  full)
    precheck
    "$MODAL_BIN" run code/nebius_corpus2_modal.py --req extract/requests.req.jsonl --out extract/full.resp.jsonl \
      --run-id c2_full --chunk "$CHUNK" --workers "$WORKERS" --done-from extract/smoke.resp.jsonl
    python3 -I -B code/parse_claims2.py
    echo "full done: $(date)"
    ;;
  parse) python3 -I -B code/parse_claims2.py ;;
  *) echo "usage: bash extract/run_extract.sh pins|smoke|epmc|full|parse|status" >&2; exit 2 ;;
esac
