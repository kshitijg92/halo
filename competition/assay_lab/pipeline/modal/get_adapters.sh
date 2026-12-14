#!/bin/bash
# Download each arm's last-step adapter (adapter_model.safetensors, adapter_config.json, trainer_state.json, chat_template.jinja) to results/adapters/<arm>/<checkpoint>/
cd /workspace/participant/halo-assay-investigator/assay_lab/modal
for r in "$@"; do
  ck=$(modal volume ls assay-lab-dec04 runs/$r 2>/dev/null | grep -o 'checkpoint-[0-9]*' | sort -t- -k2 -n | tail -1)
  mkdir -p results/adapters/$r/$ck
  for f in adapter_model.safetensors adapter_config.json trainer_state.json chat_template.jinja; do
    modal volume get assay-lab-dec04 runs/$r/$ck/$f results/adapters/$r/$ck/$f --force >/dev/null 2>&1
  done
  echo "$r $ck $(ls results/adapters/$r/$ck | tr '\n' ' ')"
done
