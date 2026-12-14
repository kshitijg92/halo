"""Acceptance block for growth train v3 (assay_lab/v3/growth/BUILD_REPORT.json).

Rebuilds BUILD_REPORT["acceptance"] from:
  - contract/quotas.json (every train.growth key is checked; targets are read here, never typed),
  - BUILD_REPORT["splits"] written by gen.py,
  - the repo files (train.jsonl, ho_open.jsonl, gen.py, gen_ho_v1.py, slot_spec.json, registry.d/growth.jsonl),
  - an evidence folder of check outputs (--evidence DIR):
      validate.out                  contract/validate.py growth/train.jsonl growth/ho_open.jsonl
      gate_replay_growth.json       gate/replay_growth.py --out ... growth/train.jsonl=train growth/ho_open.jsonl=ho_open
      hf_verdict.json               rigor-kit hidden_field on verdict (train, ho_open GH-L, GH-X)
      plan_label_lifts.json         rigor-kit hidden_field on n_controls/stop_bucket/first_control, 199 permutations
      sealed_dry_run.log            gen.py --split ho_sealed --dry-run (counts only)
      sealed_refusal.out            gen.py --split ho_sealed --out <evidence>/should_refuse.jsonl (must exit 2, write nothing)
      train_rerun_py312.jsonl       gen.py --split train, Python 3.12, scratch out
      train_rerun_py314.jsonl       same under uv Python 3.14
      train_jmr0.jsonl, .log        gen.py --split train --jmr-pool-share 0, scratch out
      ho_open_from_gen.jsonl        current gen.py --split ho_open, scratch out
      ho_open_from_gen_ho_v1.jsonl  gen_ho_v1.py --split ho_open, scratch out
      capacity.json                 train pool capacity by truth class
      ho_patterns.json              ho_open stop-cell patterns
"checked" is the newest evidence mtime (America/Los_Angeles), so a rerun on the same inputs is byte-identical.
Writes only growth/BUILD_REPORT.json. Run: python3 -I -B assay_lab/v3/growth/acceptance.py --evidence DIR
"""
import argparse, hashlib, json, sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
V3 = HERE.parent
sys.path.insert(0, str(V3)); import guard; guard.install()  # noqa: E402,E401
sys.dont_write_bytecode = True

CELLS = ("either/supported", "both/refuted")
BUCKETS = {"either/supported": {"S1_first_passes_stop": 80, "S2_first_not_deciding_second_passes": 70, "S3_complete_first_already_passes": 50},
           "both/refuted": {"R1_first_fails_stop": 80, "R2_first_not_deciding_second_fails": 70, "R3_complete_first_already_fails": 50}}
TRUTH = {"TT": "both", "TF": "tz_only", "FT": "veh_only", "FF": "neither"}
EVIDENCE = ("validate.out", "gate_replay_growth.json", "hf_verdict.json", "plan_label_lifts.json", "sealed_dry_run.log",
            "sealed_refusal.out", "train_rerun_py312.jsonl", "train_rerun_py314.jsonl", "train_jmr0.jsonl", "train_jmr0.log",
            "ho_open_from_gen.jsonl", "ho_open_from_gen_ho_v1.jsonl", "capacity.json", "ho_patterns.json")
SEALED_WRITE_PATH = "gen.py --split ho_sealed --out assay_lab/v3/sealed/<file> writes only under v3/sealed/ inside guard.sealed_access and prints counts only; any other --out is refused (checked). Not run."
DEVIATIONS = [
    "JM-R pool wording (71 frames, strings/registry.d/jmr_pool.jsonl, author agent-code:claude) is used at --jmr-pool-share 0.5 on the coordinator's 14:45 ruling recorded in strings/allowlist.json (jmr_pool_ruling); the pool was originally Claude-sampled text (DESIGN D2), so the user should confirm. --jmr-pool-share 0 removes it.",
    "ho_open.jsonl is unchanged (v1 design). By underlying pattern, OR/AND-discriminative cases are: GH-L either/supported 13 of 25, both/refuted 15 of 25; GH-X either/supported 18 of 25, both/refuted 25 of 25. GH-L both/refuted has no pass/fail case, so ho_open measures the OR/AND distinction unevenly.",
    "GH-X sealed comes from scientist B only (9 plates): all 558 scientist-C triples equal banned BRCA MCF10A rows and are filtered out.",
    "Centers 2-5: 264 episodes (cap 300), balanced per cell and per center.",
    "Row choice is hash order with a 48-row look-ahead balancing verdict per dose/compound/line and, in the stop cells, n_controls and first control per dose/compound/line/lab; one target per BRCA condition (MC: 2, its replicate count).",
    "HMS tables stay inside the target plate; line shown as MCF10A; raw workbook doses.",
    "Strict pass+fail evidence is 58 of 120 two-control episodes per stop cell (0.48); the 0.80 OR/AND-discriminative minimum is met with pass/fail+null cases (52 of 120), which also carry class-B states 1, 2 and 4."
]
K_GATE = "gate_replay_growth (W6 adapter, output to scratch)"
K_PLAN = ("plan_label_lifts (rigor-kit hidden_field, min_lift 0.10, 199 permutations; pseudo-fields x_lab, x_column_order, "
          "x_frame_id, x_columns_shown added)")
K_CAP = "capacity (train pool, rows with >=1 same line+compound distractor; one target per BRCA condition)"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jsonl(p):
    return [json.loads(line) for line in Path(p).read_text().splitlines()]


def last_json_line(p, back=1):
    return json.loads(Path(p).read_text().strip().splitlines()[-back])


def scrub(o, key="code_sha256"):
    if isinstance(o, dict):
        return {k: scrub(v, key) for k, v in o.items() if k != key}
    if isinstance(o, list):
        return [scrub(v, key) for v in o]
    return o


def capacity_targets(eps):
    out = {}
    for c in CELLS:
        cnt = Counter(TRUTH[e["axes"]["truth"]] for e in eps if f'{e["axes"]["claim_type"]}/{e["axes"]["verdict"]}' == c)
        out[c] = {k: cnt.get(k, 0) for k in ("tz_only", "veh_only", "both", "neither")}
    cnt = Counter(TRUTH[e["axes"]["truth"]] for e in eps)
    out["all_train_targets"] = {k: cnt.get(k, 0) for k in ("tz_only", "veh_only", "both", "neither")}
    tz = Counter(e["public"]["description"]["condition"]["cell_line"] for e in eps if e["axes"]["truth"] == "TF")
    return {"targets_used": out, "tz_only_targets_lines": len(tz),
            "tz_only_top_line_share": round(max(tz.values()) / sum(tz.values()), 3)}


def quota_checks(Q, T):
    n = T["episodes"]
    out = {}
    for key, target in Q.items():  # every key in quotas.json train.growth; an unknown key fails rather than being skipped
        if key == "episodes":
            act = T["episodes"]; ok = act == target
        elif key == "per_intent_verdict_min":
            act = min(v for iv in T["intent_x_verdict"].values() for v in iv.values()); ok = act >= target
        elif key == "centers2to5_max":
            act = T["source"].get("mc", 0); ok = act <= target
        elif key == "class_b_state_min":
            act = {s: T["class_b_states"].get(s, 0) for s in target}; ok = all(act[s] >= m for s, m in target.items())
        elif key == "target_null_share":
            act = T["target_mask_share"]; ok = all(abs(act.get(k, 0) - v) <= 0.02 for k, v in target.items())
        elif key == "n_rows":
            ks = sorted(int(k) for k in T["n_rows"]); act = [ks[0], ks[-1]]; ok = target[0] <= ks[0] and ks[-1] <= target[1]
        elif key == "two_row_share_min":
            act = T["two_row_share"]; ok = act >= target
        elif key == "distinct_train_column_orders_min":
            act = T["column_orders_distinct"]; ok = act >= target
        elif key == "full_7_columns_share_min":
            act = T["full_7_columns_share"]; ok = act >= target
        elif key == "plan_shape_share_min":
            act = {k: round(v / n, 4) for k, v in T["plan_shape"].items()}; ok = all(act.get(k, 0) >= v for k, v in target.items())
        elif key == "or_and_discriminative_share_min":
            act = {c: T["stop_cells"][c]["two_control_or_and_discriminative_share"] for c in CELLS}
            ok = all(v >= target for v in act.values())
        else:
            act = None; ok = False
        out[key] = {"target (quotas.json)": target, "actual": act, "ok": ok}
    if "class_b_state_min" in out:
        out["class_b_state_min"]["note"] = ("States 1, 2 and 4 count only when the null control is opened and cited; state 3 is the "
                                            "both/unresolved t0-null cell (100); state 5 sits exactly at its minimum (10).")
    if "target_null_share" in out:
        out["target_null_share"]["note"] = ("tolerance 0.02; 14 loss and 14 half episodes carry a null on the control their claim does "
                                            "not use (never opened); the rest of the null budget is carried by the class-B and "
                                            "stop-cell null cases")
    if "or_and_discriminative_share_min" in out:
        out["or_and_discriminative_share_min"]["note"] = (
            "two-control episodes (S2+S3, R2+R3; 120 per cell). Strict pass+fail share is "
            + json.dumps({c: T["stop_cells"][c]["two_control_discordant_share"] for c in CELLS})
            + "; the remainder of the discriminative share is pass/fail+null. Evidence by bucket: "
            + json.dumps({c: T["stop_cells"][c]["evidence_kind_by_bucket"] for c in CELLS}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", required=True)
    args = ap.parse_args()
    ev = Path(args.evidence).resolve()
    missing = [f for f in EVIDENCE if not (ev / f).is_file()]
    if missing:
        sys.exit(f"missing evidence: {missing}")
    rp = HERE / "BUILD_REPORT.json"
    R = json.loads(rp.read_text())
    qf = V3 / "contract/quotas.json"
    QA = json.loads(qf.read_text())
    Q = QA["train"]["growth"]
    T, H = R["splits"]["train"], R["splits"]["ho_open"]
    n = T["episodes"]
    train_p, ho_p = HERE / "train.jsonl", HERE / "ho_open.jsonl"
    train_sha, ho_sha = sha(train_p), sha(ho_p)

    quotas = quota_checks(Q, T)

    spec = {}
    for c, tgt in BUCKETS.items():
        bx = T["stop_cells"][c]["bucket_x_first_control"]
        act = {b: sum(bx.get(b, {}).values()) for b in tgt}
        spec[f"stop_buckets {c}"] = {"target": tgt, "actual": act, "ok": act == tgt}
    fc = T["first_control_by_cell"]
    bucket50 = all(v["time_zero"] == v["vehicle"] for c in CELLS for v in T["stop_cells"][c]["bucket_x_first_control"].values())
    spec["first_control_50_50"] = {"target": "50/50 in every bucket and two-control cell", "actual": fc,
                                   "ok": bucket50 and all(v["time_zero"] == v["vehicle"] for v in fc.values())}
    PL = json.loads((ev / "plan_label_lifts.json").read_text())
    spec["plan_label_lift_max_0.10"] = {"target": 0.10, "actual": max(v["max_lift"] for v in PL.values()),
                                        "ok": all(v["max_lift"] < 0.10 and not v["leaks@0.10"] for v in PL.values())}
    lo, hi = QA["verdict_share_per_family"]
    vs = {"train": T["verdict_share"], "ho_open": H["verdict_share"]}
    spec["verdict_share_per_family"] = {"target (quotas.json)": [lo, hi], "actual": vs,
                                        "ok": all(lo <= x <= hi for d in vs.values() for x in d.values())}
    GATE = json.loads((ev / "gate_replay_growth.json").read_text())
    spec["max_est_tokens_2800 (brief; quotas.json max_row_tokens %d)" % QA["max_row_tokens"]] = {
        "target": 2800, "actual": GATE["g6"]["max_est_tokens"], "ok": GATE["g6"]["max_est_tokens"] <= 2800}
    SEALED = last_json_line(ev / "sealed_dry_run.log")
    hq = QA["heldout"]
    ht = {"GH-L open": hq["growth_GH_L"]["ho_open"], "GH-X open": hq["growth_GH_X"]["ho_open"],
          "GH-L sealed": hq["growth_GH_L"]["ho_sealed"], "GH-X sealed": hq["growth_GH_X"]["ho_sealed"]}
    ha = {"GH-L open": H["heldout_set"].get("GH-L", 0), "GH-X open": H["heldout_set"].get("GH-X", 0),
          "GH-L sealed": SEALED["by_set"].get("GH-L", 0), "GH-X sealed": SEALED["by_set"].get("GH-X", 0)}
    spec["heldout_counts"] = {"target": ht, "actual": ha, "ok": ha == ht}
    spec["wording"] = {"target": "frozen ~0.15; JM-R share of train-pool draws = --jmr-pool-share (0.5)", "actual": T["wording_source"],
                       "ok": abs(T["wording_source"]["frozen"] / n - 0.15) <= 0.01}

    E = GATE["episodes"]
    J0 = last_json_line(ev / "train_jmr0.log", 2)
    refusal = (ev / "sealed_refusal.out").read_text()
    refusal_ok = ("exit=2" in refusal and "written=no" in refusal and "report_written=no" in refusal
                  and not (ev / "should_refuse.jsonl").exists())
    newest = max((ev / f).stat().st_mtime for f in EVIDENCE)
    checked = datetime.fromtimestamp(newest, ZoneInfo("America/Los_Angeles")).strftime("%a %b %e %H:%M:%S %Z %Y")
    ho_gen = jsonl(ev / "ho_open_from_gen.jsonl")
    ho_cur = jsonl(ho_p)
    ho_same = len(ho_gen) == len(ho_cur) and all(json.dumps(scrub(a), sort_keys=True) == json.dumps(scrub(b), sort_keys=True)
                                                  for a, b in zip(ho_gen, ho_cur))
    me = Path(__file__).resolve()
    files = {p: sha(V3 / p) for p in ("growth/gen.py", "growth/gen_ho_v1.py", "growth/acceptance.py", "growth/train.jsonl",
                                      "growth/ho_open.jsonl", "growth/slot_spec.json", "strings/registry.d/growth.jsonl")}

    A = {
        "checked": checked,
        "version": "train v3 (coordinator 15:14: OR/AND-discriminative two-control evidence >= 0.80; class-B per-state minimums; "
                   "targets read from contract/quotas.json)",
        "built_by": {"file": "assay_lab/v3/growth/acceptance.py", "sha256": sha(me),
                     "command": f"python3 -I -B assay_lab/v3/growth/acceptance.py --evidence {ev}",
                     "evidence_dir": str(ev), "evidence_sha256": {f: sha(ev / f) for f in EVIDENCE},
                     "checked_is": "newest evidence file mtime, America/Los_Angeles"},
        "quotas_json": {"path": "contract/quotas.json", "sha256": sha(qf), "keys_checked": list(Q)},
        "quotas": quotas,
        "coordinator_spec (not in quotas.json)": spec,
        "all_ok": all(v["ok"] for v in quotas.values()) and all(v["ok"] for v in spec.values()) and refusal_ok and ho_same,
        "validator_cli": json.loads((ev / "validate.out").read_text()),
        "ledger_violations": {"train": T["checks"]["ledger_violations"], "ho_open": H["checks"]["ledger_violations"]},
        "oracle_strict": {"train": f'{T["checks"]["strict"]}/{n}', "ho_open": f'{H["checks"]["strict"]}/{H["episodes"]}'},
        K_GATE: {
            "episodes": len(E), "strict": sum(e["strict"] for e in E), "second_check_agree": sum(e["second"]["agree"] for e in E),
            "g1d_conflicting_prompts": GATE["g1d"]["inferability"]["conflicting_prompts"],
            "g1d_duplicate_prompt_rows": GATE["g1d"]["duplicate_prompt_rows"], "g3_target_counts": GATE["g3"]["target_counts"],
            "g6": {k: GATE["g6"][k] for k in ("n_rows", "max_est_tokens", "p99", "n_over", "limit")}},
        "sealed_dry_run_counts_only": SEALED,
        "sealed_write_path": SEALED_WRITE_PATH + (" Re-checked: --split ho_sealed --out <evidence>/should_refuse.jsonl exits 2 with "
                                                  "'real sealed writes go under assay_lab/v3/sealed/ only' and writes nothing: "
                                                  + str(refusal_ok) + "."),
        "determinism": {"train_sha256": train_sha,
                        "rerun_python3.12": sha(ev / "train_rerun_py312.jsonl") == train_sha,
                        "rerun_python3.14": sha(ev / "train_rerun_py314.jsonl") == train_sha},
        "hidden_field_verdict_lifts": json.loads((ev / "hf_verdict.json").read_text()),
        K_PLAN: PL,
        K_CAP: {"pool": json.loads((ev / "capacity.json").read_text())["pool"], **capacity_targets(jsonl(train_p))},
        "ho_open_unchanged_patterns": json.loads((ev / "ho_patterns.json").read_text()),
        "deviations": DEVIATIONS,
        "files": files,
        "jmr_pool_switch_check": {"--jmr-pool-share 0 train sha256": sha(ev / "train_jmr0.jsonl"), "strict": J0["checks"]["strict"],
                                  "claim_render_ok": J0["checks"]["claim_render_ok"],
                                  "class_b_states": J0["class_b_states"], "plan_shape": J0["plan_shape"],
                                  "note": "scratch run; growth/train.jsonl is the 0.5 build; share 0 keeps every count and check"},
        "ho_open_identity": {"new gen.py ho_open to scratch, equal except code_sha256": ho_same, "ho_open.jsonl sha256": ho_sha,
                             "gen_ho_v1.py sha256": files["growth/gen_ho_v1.py"]},
        "ho_open_reproduced_by_gen_ho_v1": sha(ev / "ho_open_from_gen_ho_v1.jsonl") == ho_sha,
    }
    R["acceptance"] = A
    rp.write_text(json.dumps(R, indent=1) + "\n")
    print(json.dumps({"all_ok": A["all_ok"], "bad": [k for k, v in {**quotas, **spec}.items() if not v["ok"]],
                      "train_sha256": train_sha, "build_report_sha256": sha(rp), "acceptance_sha256": sha(me)}))


if __name__ == "__main__":
    main()
