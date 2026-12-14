# Synthetic generations for a CPU pipeline test (no model). Writes run_gen.py-schema rows with a mix of valid/invalid replies.
import json, random, sys
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/gateA_methods")
import common_m as C
src, out, seed, attempt = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
rng = random.Random(seed)
rows = []
for r in C.read(src):
    u = rng.random()
    if r["task"] == "scope_direct":
        sc = rng.choice(["in_scope", "in_scope", "out_of_scope"])
        vis = json.dumps({"scope": sc, "reason": "meets_all_rules" if sc == "in_scope" else "exposure_out_of_range", "quote": "Cells"})
    else:
        f = {"exposure_hours": {"value": rng.choice([72, 120, "not stated", [24, 48, 72]]), "quote": ""},
             "exposure_mode": {"value": "continuous", "quote": ""}, "readout": {"value": "growth_viability", "quote": ""},
             "assay_format": {"value": "not stated", "quote": ""}, "cell_modification": {"value": rng.choice(["parental", "engineered"]), "quote": "cells"},
             "data_origin": {"value": "measured_here", "quote": ""}, "treatment": {"value": "single_free_drug", "quote": ""}}
        vis = json.dumps(f)
    if attempt == 1 and u < 0.08:
        vis = ""
    elif attempt == 1 and u < 0.12:
        vis = "I think in scope"
    rows.append({"id": r["id"], "task": r["task"], "episode_id": r["episode_id"], "attempt": r["attempt"], "visible": vis, "raw": "",
                 "think_closed": True, "think_tokens": 10, "think_empty": False, "new_tokens": 20, "finish": "stop", "prompt_tokens": 100})
C.write(out, rows)
print("fake gen", len(rows))
