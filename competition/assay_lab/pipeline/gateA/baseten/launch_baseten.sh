#!/usr/bin/env bash
# Gate A frontier arm (PREREG_GATEA.md). FOR THE COORDINATOR ONLY, after PREREG_GATEA.sha256 exists. Not run by the build lane.
# Pattern of assay_lab/eval/references/baseten/launch_panel.sh (unchanged): a capped systemd --user unit, TZ pinned to Pacific; the
# driver and the ledger run locally, Modal app `assay-lab-gatea-baseten` (CPU only, default Modal profile, where the secret
# `baseten-api-key` lives) carries the HTTPS calls.
#
# Usage: bash launch_baseten.sh <stage> [model]     stage: smoke | p1 | p2     model: deepseek-v4-pro (default) | nemotron-3-ultra
#   smoke: first 9 phase-1 records (3 items x 3 tasks), stop $3          -> ../frontier_smoke/fr_smoke__gen.jsonl
#   p1:    all 651 phase-1 records, cumulative stop $40                  -> ../fetched_frontier/fr_p1__gen.jsonl
#   p2:    the frontier's own retries (prompts/phase2_frontier.jsonl, built from ITS attempt 1; GATEA_PHASE2_FRONTIER.sha256 must
#          verify), cumulative stop $45                                  -> ../fetched_frontier/fr_p2__gen.jsonl
# The stop is CUMULATIVE over the ledger file (baseten/ledger_gatea_baseten.sqlite) and can never exceed the provider hard stop ($60).
# Same RUN_ID for every stage: a rerun after an infrastructure failure replays settled requests from the ledger (not paid twice);
# the smoke's 9 requests are byte-identical to p1's first 9 and are replayed, not re-sent. Never run two stages at once.
# Watch: journalctl --user -u assay-gatea-baseten-<stage> -f ; the log is ../logs/frontier_<stage>.log
set -euo pipefail
STAGE="${1:?stage: smoke | p1 | p2}"
MODEL="${2:-deepseek-v4-pro}"
RUN_ID=gatea1
GA=/workspace/participant/halo-assay-investigator/assay_lab/gateA
HERE=$GA/baseten
PY=/workspace/participant/.local/share/uv/tools/modal/bin/python
( cd $GA && sha256sum -c --quiet PREREG_GATEA.sha256 ) || { echo "PREREG_GATEA.sha256 missing or does not verify"; exit 5; }
case "$MODEL" in deepseek-v4-pro|nemotron-3-ultra) ;; *) echo "unknown model $MODEL"; exit 2;; esac
case "$STAGE" in
  smoke) ARGS="--prompts ../prompts/phase1.jsonl --label fr_smoke --out ../frontier_smoke --stop-usd 3 --limit 9";;
  p1)    ARGS="--prompts ../prompts/phase1.jsonl --label fr_p1 --out ../fetched_frontier --stop-usd 40";;
  p2)    ( cd $GA && sha256sum -c --quiet GATEA_PHASE2_FRONTIER.sha256 ) || { echo "GATEA_PHASE2_FRONTIER.sha256 does not verify"; exit 6; }
         ARGS="--prompts ../prompts/phase2_frontier.jsonl --label fr_p2 --out ../fetched_frontier --stop-usd 45";;
  *) echo "unknown stage $STAGE"; exit 2;;
esac
mkdir -p $GA/logs
UNIT="assay-gatea-baseten-$STAGE"
systemd-run --user --unit="$UNIT" --collect \
  -p MemoryMax=4G -p CPUQuota=200% -p LimitNOFILE=65536 --setenv=TZ=America/Los_Angeles --working-directory="$HERE" \
  bash -c "PYTHONDONTWRITEBYTECODE=1 $PY -I -B -m modal run gatea_baseten_modal.py::gen --model $MODEL $ARGS --run-id $RUN_ID >> $GA/logs/frontier_$STAGE.log 2>&1"
echo "started unit $UNIT (model $MODEL); log: $GA/logs/frontier_$STAGE.log"
