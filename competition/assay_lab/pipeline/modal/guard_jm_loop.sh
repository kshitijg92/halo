#!/bin/bash
cd /workspace/participant/halo-assay-investigator/assay_lab/modal
while [ ! -f guard_jm.stop ]; do
  python3 spend_jm.py --guard guard 2>&1 | grep -v '^{' | tee -a logs/guard_jm.log
  sleep 60
done
echo "guard stopped $(date '+%H:%M:%S')" | tee -a logs/guard_jm.log
