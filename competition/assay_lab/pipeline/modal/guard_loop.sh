#!/bin/bash
# Spend guard for the Dec-4 daytime batch: every 60 s, spend_rep.py --guard (stops assay-lab-rep-*/assay-lab-jc-* apps at $9.00 incl. 75 s burn).
cd /workspace/participant/halo-assay-investigator/assay_lab/modal
while [ ! -f guard.stop ]; do
  python3 spend_rep.py --guard guard 2>&1 | grep -v '^{' | tee -a logs/guard.log
  sleep 60
done
echo "guard stopped $(date '+%H:%M:%S')" | tee -a logs/guard.log
