#!/bin/bash
# REGRESS spend guard: every 60 s runs spend_regress.py --guard (stops ONLY assay-lab-regress-* apps at $3.00) until
# assay_lab/regress/guard.stop exists. Log: assay_lab/regress/logs/guard.log
cd /workspace/participant/halo-assay-investigator/assay_lab/modal
mkdir -p ../regress/logs
while [ ! -f ../regress/guard.stop ]; do
  /usr/bin/python3 -I -B spend_regress.py --guard guard 2>&1 | grep -v '^{' >> ../regress/logs/guard.log
  sleep 60
done
echo "guard stopped $(date '+%H:%M:%S')" >> ../regress/logs/guard.log
