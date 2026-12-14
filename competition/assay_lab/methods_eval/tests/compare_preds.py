"""Per-claim agreement between a run_eval.py output and another predictions file (e.g. the one-time test's
methods_train/test/preds/r3/preds_base_extract.jsonl) - for the coordinator's parity run (E1). Stdlib; prints one JSON line.
Usage: python3 -I -B tests/compare_preds.py RUN_OUT_DIR OTHER_PREDS.jsonl
Reports: claims in both, pred agreement (in_scope / out_of_scope / invalid), the 2x3 cross-table, attempt_used agreement, field-level
agreement of the seven extract fields where both are valid, and the claim ids that disagree. Note: the server path seeds per request
(vLLM `seed`), the offline test seeded the engine; at temperature 0.6 identical prompts can still give different samples."""
import json
import sys
from collections import Counter
from pathlib import Path


def read(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def main(run_dir, other):
    a = {r.get("claim_id") or r["episode_id"]: r for r in read(Path(run_dir) / "preds_extract.jsonl")}
    b = {r["episode_id"]: r for r in read(other)}
    both = sorted(set(a) & set(b))
    agree = [e for e in both if a[e]["pred"] == b[e]["pred"]]
    fields = Counter()
    for e in both:
        fa, fb = a[e].get("fields"), b[e].get("fields")
        if fa and fb:
            for k in fb:
                fields[(k, fa.get(k) == fb[k])] += 1
    out = {"n_run": len(a), "n_other": len(b), "n_both": len(both), "pred_agree": len(agree),
           "pred_agree_rate": round(len(agree) / len(both), 4) if both else None,
           "cross_run_vs_other": {f"{x}|{y}": n for (x, y), n in sorted(Counter((a[e]["pred"], b[e]["pred"]) for e in both).items())},
           "attempt_used_agree": sum(a[e].get("attempt_used") == b[e].get("attempt_used") for e in both),
           "field_agree_rate": {k: round(fields[(k, True)] / (fields[(k, True)] + fields[(k, False)]), 4)
                                for k in sorted({k for k, _ in fields})},
           "disagree_claim_ids": [e for e in both if e not in set(agree)]}
    print(json.dumps(out))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
