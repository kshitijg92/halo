#!/bin/bash
# Download JM outputs: growth trajectories (out/jm/growth -> results_jm/growth), CP (out/cp/JM_* -> results/cp), training meta, spend records.
cd /workspace/participant/halo-assay-investigator/assay_lab/modal
mkdir -p results_jm/runs results/cp
modal volume get assay-lab-dec04 out/jm/growth results_jm/ --force >/dev/null 2>&1
for d in $(modal volume ls assay-lab-dec04 out/cp 2>/dev/null | grep -o 'JM_s[0-9]*_A_[a-z]*'); do
  modal volume get assay-lab-dec04 out/cp/$d results/cp/ --force >/dev/null 2>&1
done
modal volume get assay-lab-dec04 spend results_jm/ --force >/dev/null 2>&1
for d in $(modal volume ls assay-lab-dec04 runs 2>/dev/null | grep -o 'JM_s[0-9]*_meta'); do
  modal volume get assay-lab-dec04 runs/$d results_jm/runs/ --force >/dev/null 2>&1
done
ls results_jm/growth 2>/dev/null | grep -v gens_ | grep -v meta_; ls -d results/cp/JM_* 2>/dev/null
