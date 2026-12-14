#!/bin/bash
# Download the growth repair outputs (trajectories, gens, meta, training meta, logs, spend records) into results_repair/.
cd /workspace/participant/halo-assay-investigator/assay_lab/modal
mkdir -p results_repair/runs
modal volume get assay-lab-dec04 out/repair/growth results_repair/ --force >/dev/null 2>&1
modal volume get assay-lab-dec04 spend results_repair/ --force >/dev/null 2>&1
for d in $(modal volume ls assay-lab-dec04 runs 2>/dev/null | grep -o 'G[B]*198_s[0-9]*_meta'); do
  modal volume get assay-lab-dec04 runs/$d results_repair/runs/ --force >/dev/null 2>&1
done
ls results_repair/growth 2>/dev/null | grep -v gens_ | grep -v meta_
