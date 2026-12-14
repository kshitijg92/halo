#!/usr/bin/env bash
# corpus2: rebuild everything downstream of the fetch from ONE freeze, in order. Local CPU only; no network, no paid API.
#   bash code/rebuild.sh LABEL     (run under systemd-run --user ... -p MemoryMax=6G)
# freeze (MANIFEST.tsv + fetch_counts.json) -> units -> fetch report (+ gateA builder acceptance) -> requests (+ contract check)
# -> self-tests (runner, parser) -> run pins -> HASHES.txt
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
LABEL="${1:?label}"
PY="python3 -I -B"
echo "rebuild $LABEL start $(date)"
$PY code/freeze.py "$LABEL" > logs/freeze_"$LABEL".json
$PY code/units2.py 4 > logs/units_"$LABEL".json
$PY code/fetch_report.py > logs/fetch_report_"$LABEL".json
$PY code/make_reqs2.py > logs/requests_"$LABEL".json
$PY code/selftest_runner.py > logs/selftest_runner_"$LABEL".json
$PY code/selftest_parser.py > logs/selftest_parser_"$LABEL".json
$PY code/hashes.py pins > /dev/null
bash extract/run_extract.sh pins
$PY code/hashes.py all
echo "rebuild $LABEL done $(date)"
