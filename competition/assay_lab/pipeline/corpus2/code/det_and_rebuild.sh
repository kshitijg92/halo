#!/usr/bin/env bash
# corpus2: determinism check (units2 with 1 worker vs 4 workers on the same MANIFEST) followed by the full rebuild.
#   bash code/det_and_rebuild.sh LABEL   (run under systemd-run --user ... -p MemoryMax=6G)
# Pass 1: freeze + units2 (1 worker) + make_reqs2; record sha256 of units.jsonl, units/papers.jsonl, both request files and the
# smoke file. Pass 2: code/rebuild.sh LABEL (freeze again, units2 with 4 workers, everything downstream). Then compare.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
LABEL="${1:?label}"
PY="python3 -I -B"
F="units.jsonl units/papers.jsonl extract/requests.req.jsonl extract/requests_epmc.req.jsonl extract/smoke.req.jsonl"
echo "det pass1 start $(date)"
$PY code/freeze.py "${LABEL}_det1" > logs/freeze_"${LABEL}"_det1.json
$PY code/units2.py 1 > logs/units_"${LABEL}"_det1.json
$PY code/make_reqs2.py > logs/requests_"${LABEL}"_det1.json
sha256sum $F > logs/det1_"$LABEL".sha256
echo "det pass1 done $(date)"
bash code/rebuild.sh "$LABEL"
sha256sum $F > logs/det4_"$LABEL".sha256
if diff <(awk '{print $1, $2}' logs/det1_"$LABEL".sha256) <(awk '{print $1, $2}' logs/det4_"$LABEL".sha256) > logs/det_diff_"$LABEL".txt; then
  echo "{\"determinism\": \"PASS\", \"label\": \"$LABEL\", \"at\": \"$(date +%Y-%m-%dT%H:%M:%S%z)\"}" > logs/determinism_"$LABEL".json
else
  echo "{\"determinism\": \"FAIL\", \"label\": \"$LABEL\", \"at\": \"$(date +%Y-%m-%dT%H:%M:%S%z)\"}" > logs/determinism_"$LABEL".json
fi
cat logs/determinism_"$LABEL".json
echo "all done $(date)"
