#!/bin/bash
# Download JM-R outputs from volume assay-lab-dec04 into assay_lab/jmr/results/: growth trajectories (out/jmr/growth), CP
# (out/cp/JMR_*), training meta (runs/JMR_s*_meta), eval-command re-time (out/jmr/evalcmd) and this lane's spend records (gpu_jmr_*).
cd /workspace/participant/halo-assay-investigator/assay_lab/jmr
mkdir -p results/runs results/cp results/spend results/evalcmd
modal volume get assay-lab-dec04 out/jmr/growth results/ --force >/dev/null 2>&1
for d in $(modal volume ls assay-lab-dec04 out/cp 2>/dev/null | grep -o 'JMR_s[0-9]*_A_[a-z]*' | sort -u); do
  modal volume get assay-lab-dec04 out/cp/$d results/cp/ --force >/dev/null 2>&1
done
for d in $(modal volume ls assay-lab-dec04 runs 2>/dev/null | grep -o 'JMR_s[0-9]*_meta' | sort -u); do
  modal volume get assay-lab-dec04 runs/$d results/runs/ --force >/dev/null 2>&1
done
modal volume get assay-lab-dec04 out/jmr/evalcmd results/ --force >/dev/null 2>&1
for f in $(modal volume ls assay-lab-dec04 spend 2>/dev/null | grep -o 'gpu_jmr_[A-Za-z0-9_]*\.json' | sort -u); do
  modal volume get assay-lab-dec04 spend/$f results/spend/ --force >/dev/null 2>&1
done
ls results/growth 2>/dev/null | grep -v gens_ | grep -v meta_; ls -d results/cp/JMR_* results/runs/* results/evalcmd/* results/spend/* 2>/dev/null
