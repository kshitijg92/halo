#!/usr/bin/env bash
# Launch the open-weight reference panel (PREREG_BASETEN_PANEL_DRAFT.md). FOR THE COORDINATOR ONLY, after hashing. Not run by the lane.
#
# 1. Freeze (coordinator), from this folder:
#      sha256sum PREREG_BASETEN_PANEL_DRAFT.md providers.py ledger.py apigen.py run_v3_api.py run_dev_api.py panel.py panel_modal.py \
#        analyze_panel.py > PREREG_BASETEN_PANEL.sha256 && echo "# hashed $(date)" >> PREREG_BASETEN_PANEL.sha256
#    panel.py refuses to start unless PREREG_BASETEN_PANEL.sha256 exists, lists a PREREG_*.md and the panel code, and every listed
#    file still matches.
# 2. Launch (below): a capped systemd --user unit (WSL rule: long jobs as capped user services, TZ pinned to Pacific). The driver and
#    ledger run locally; Modal app `assay-lab-baseten-panel` (CPU only) carries the HTTPS calls. Expected: about $37 (x1.3 margin
#    about $49) and about 4.5-5.5 h wall time, bound by gpt-oss-120b's 15 RPM limit; DeepSeek and Nemotron finish in about 1 h.
# 3. Watch: out/<RUN_ID>/PANEL_STATUS.json (per model per set; ledger_now), journalctl --user -u assay-baseten-panel-<RUN_ID> -f.
#    Resume after an infrastructure failure: run the same line again with the same RUN_ID (finished chunks and cached requests are
#    reused; nothing finished is re-sent). Never run two panel processes at once.
# 4. Analysis after the run (numpy python):
#      uv run --no-project --with numpy python -I -B analyze_panel.py --panel out/<RUN_ID> --out out/<RUN_ID>/ANALYSIS.json
set -euo pipefail
RUN_ID="${1:-panel1}"
HERE=/workspace/participant/halo-assay-investigator/assay_lab/eval/references/baseten
PY=/workspace/participant/.local/share/uv/tools/modal/bin/python
test -f "$HERE/PREREG_BASETEN_PANEL.sha256" || { echo "PREREG_BASETEN_PANEL.sha256 missing: hash first"; exit 1; }
mkdir -p "$HERE/out/$RUN_ID"
systemd-run --user --unit="assay-baseten-panel-$RUN_ID" --collect \
  -p MemoryMax=6G -p CPUQuota=200% -p LimitNOFILE=65536 --setenv=TZ=America/Los_Angeles --working-directory="$HERE" \
  bash -c "$PY -I -B -m modal run panel_modal.py::panel --run-id $RUN_ID >> out/$RUN_ID/driver.log 2>&1"
echo "started unit assay-baseten-panel-$RUN_ID; log: $HERE/out/$RUN_ID/driver.log"
