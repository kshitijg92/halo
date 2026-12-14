#!/bin/bash
# JM-R spend guard: every 60 s runs spend_jmr.py --guard (hard stop of assay-lab-jmr-* apps at $8.50 estimate + 75 s burn).
# Stops when assay_lab/jmr/guard_jmr.stop exists. Run under systemd-run --user.
cd /workspace/participant/halo-assay-investigator/assay_lab/modal
while [ ! -f ../jmr/guard_jmr.stop ]; do
  python3 -I -B spend_jmr.py --guard guard 2>&1 | grep -v '^{' | tee -a ../jmr/logs/guard_jmr.log
  sleep 60
done
echo "guard stopped $(date '+%H:%M:%S')" | tee -a ../jmr/logs/guard_jmr.log
