"""S1 consistency check (PLAN_SCALE1.md section 3): Nebius-served teacher vs the Baseten-served teacher on the same 200 claims and
the same prompts. CPU only. Reads work_s1/teacher_labels.jsonl (corpus2_pool/teacher_labels.py, unchanged, on the Nebius
generations) and corpus2_pool/run2/teacher_labels.jsonl (Baseten).

Pass rule (all three):
  (a) label agreement >= 92% on claims both providers labelled (a label exists only where a provider's two arms agree);
  (b) out_of_scope rate (among labelled claims) within 5 pp;
  (c) Nebius arm-agreement rate within 5 pp of Baseten's on the same 200 claims.
Writes S1_RESULT.json. Usage: python3 -I -B check_s1.py"""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
RUN2 = Path("/workspace/participant/halo-assay-investigator/assay_lab/corpus2_pool/run2")


def read(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def main():
    neb = {r["claim_id"]: r for r in read(HERE / "work_s1/teacher_labels.jsonl")}
    bas = {r["claim_id"]: r for r in read(RUN2 / "teacher_labels.jsonl") if r["claim_id"] in neb}
    assert set(neb) == set(bas) and len(neb) == 200, (len(neb), len(bas))
    ids = sorted(neb)
    both = [c for c in ids if neb[c]["teacher_label"] and bas[c]["teacher_label"]]
    agree = sum(neb[c]["teacher_label"] == bas[c]["teacher_label"] for c in both)
    lab_n = [c for c in ids if neb[c]["teacher_label"]]
    lab_b = [c for c in ids if bas[c]["teacher_label"]]
    out_n = sum(neb[c]["teacher_label"] == "out_of_scope" for c in lab_n) / max(1, len(lab_n))
    out_b = sum(bas[c]["teacher_label"] == "out_of_scope" for c in lab_b) / max(1, len(lab_b))
    arm_n, arm_b = len(lab_n) / len(ids), len(lab_b) / len(ids)
    per_arm = {a: sum(neb[c][a]["pred"] == bas[c][a]["pred"] for c in ids) / len(ids) for a in ("direct", "extract")}
    invalid = {a: sum(neb[c][a]["pred"] == "invalid" for c in ids) for a in ("direct", "extract")}
    res = {
        "n": len(ids), "both_labelled": len(both), "label_agreement": round(agree / max(1, len(both)), 4),
        "out_rate_nebius": round(out_n, 4), "out_rate_baseten": round(out_b, 4),
        "arm_agreement_nebius": round(arm_n, 4), "arm_agreement_baseten": round(arm_b, 4),
        "per_arm_decision_agreement": {k: round(v, 4) for k, v in per_arm.items()}, "nebius_invalid": invalid,
        "disagreements": [{"claim_id": c, "nebius": neb[c]["teacher_label"], "baseten": bas[c]["teacher_label"]}
                          for c in both if neb[c]["teacher_label"] != bas[c]["teacher_label"]],
    }
    res["rule"] = {"a_label_agreement_ge_0.92": res["label_agreement"] >= 0.92,
                   "b_out_rate_within_5pp": abs(out_n - out_b) <= 0.05,
                   "c_arm_agreement_within_5pp": abs(arm_n - arm_b) <= 0.05}
    res["PASS"] = all(res["rule"].values())
    (HERE / "S1_RESULT.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "disagreements"}, indent=1))


if __name__ == "__main__":
    main()
