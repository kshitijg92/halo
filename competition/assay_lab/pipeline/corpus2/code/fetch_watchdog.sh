#!/usr/bin/env bash
# corpus2 fetch watchdog: applies fulltext/STOP_RULE.md mechanically. Local only (it starts/stops code/fetch.py units; it makes no
# request itself). Run under systemd-run. Log: logs/fetch_watchdog.log (times from `date`).
#  - at the cut-off (2026-12-08 05:00 PST): touch fulltext/STOP (clean stop), wait for the fetch unit to exit, then exit.
#  - when a pass ends: if sampled papers remain without .xml or a final .err, start another pass; if none remain, exit.
#  - every check: if > 50% of the last 100 fetch attempts were 5xx while running 8 workers, restart with 4 workers.
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
CUTOFF=$(date -d '2026-12-08 05:00 PST' +%s)
UNIT="${1:?current fetch unit}"
W="${2:-8}"
N=0
log() { echo "$(date '+%Y-%m-%dT%H:%M:%S%z') $*" >> logs/fetch_watchdog.log; }
remaining() {
  python3 -I -B -c '
import json, pathlib
s = [json.loads(x)["pmcid"] for x in open("search/sample.jsonl")]
d = pathlib.Path("fulltext/xml")
print(sum(1 for p in s if not (d / (p + ".xml")).exists() and not (d / (p + ".err")).exists()))'
}
frac5xx() {
  tail -n 100 fulltext/ledger.jsonl | python3 -I -B -c '
import sys, json
r = [json.loads(x) for x in sys.stdin if x.strip()]
print(round(sum(1 for x in r if (x.get("status") or 0) >= 500) / max(1, len(r)), 3), len(r))'
}
start() {
  N=$((N + 1)); UNIT="c2-fetch-wd$N"; rm -f fulltext/STOP
  systemd-run --user --unit="$UNIT" --setenv=TZ=America/Los_Angeles -p MemoryMax=2G --working-directory="$PWD" \
    /usr/bin/python3 -I -B code/fetch.py "$W" 4000 >/dev/null 2>&1
  log "started $UNIT workers=$W remaining=$(remaining)"
}
stop_clean() {
  touch fulltext/STOP; log "STOP touched ($1); waiting for $UNIT"
  while systemctl --user is-active --quiet "$UNIT"; do sleep 5; done
  log "$UNIT exited"
}
log "watchdog start unit=$UNIT workers=$W cutoff=$(date -d @"$CUTOFF") remaining=$(remaining)"
while true; do
  if [ "$(date +%s)" -ge "$CUTOFF" ]; then stop_clean cutoff; log "cut-off reached; remaining=$(remaining)"; exit 0; fi
  if ! systemctl --user is-active --quiet "$UNIT"; then
    R=$(remaining); log "$UNIT not active; remaining=$R"
    if [ "$R" -eq 0 ]; then log "all sampled papers have .xml or final .err: done"; exit 0; fi
    sleep 30; start
  else
    read -r F NREC < <(frac5xx)
    if [ "$W" -eq 8 ] && [ "$NREC" -ge 100 ] && python3 -I -B -c "import sys; sys.exit(0 if $F > 0.5 else 1)"; then
      log "5xx fraction $F over last 100 attempts > 0.5: restarting with 4 workers"; stop_clean 5xx; W=4; start
    fi
  fi
  sleep 60
done
