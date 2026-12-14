#!/bin/bash
# Download all Stage 1 outputs (trajectories, gens, meta, training meta, adapters) from the assay-lab-dec04 volume into results/.
cd /workspace/participant/halo-assay-investigator/assay_lab/modal
mkdir -p results
modal volume get assay-lab-dec04 out/growth results/ --force >/dev/null 2>&1
modal volume get assay-lab-dec04 out/cp results/ --force >/dev/null 2>&1
modal volume get assay-lab-dec04 logs results/ --force >/dev/null 2>&1
modal volume get assay-lab-dec04 spend results/ --force >/dev/null 2>&1
for d in $(modal volume ls assay-lab-dec04 runs 2>/dev/null | grep -o '[A-Za-z0-9_]*_meta'); do
  modal volume get assay-lab-dec04 runs/$d results/runs/ --force >/dev/null 2>&1
done
ls results results/growth results/cp 2>/dev/null | head -60
