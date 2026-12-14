#!/bin/bash
# V3 spend guard: every 60 s runs spend_v3.py --guard (hard stop of assay-lab-v3-* apps at $50 estimate + 75 s burn).
# Stops when assay_lab/v3/train/logs/guard_v3.stop exists. Run under systemd-run --user.
cd /workspace/participant/halo-assay-investigator/assay_lab/modal
while [ ! -f ../v3/train/logs/guard_v3.stop ]; do
  python3 -I -B spend_v3.py --guard guard 2>&1 | grep -v '^{' | tee -a ../v3/train/logs/guard_v3.log
  sleep 60
done
echo "guard stopped $(date '+%H:%M:%S')" | tee -a ../v3/train/logs/guard_v3.log
