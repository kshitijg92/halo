#!/bin/bash
cd /workspace/participant/halo-assay-investigator/assay_lab/modal
while [ ! -f /workspace/participant/halo-assay-investigator/assay_lab/v2/sft/guard.stop ]; do
  python3 spend_v2sft.py --guard guard 2>&1 | grep -v '^{' | tee -a /workspace/participant/halo-assay-investigator/assay_lab/v2/sft/logs/guard.log
  sleep 60
done
echo "guard stopped $(date '+%H:%M:%S')" | tee -a /workspace/participant/halo-assay-investigator/assay_lab/v2/sft/logs/guard.log
