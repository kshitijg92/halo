"""Turn one model's generation files into per-arm predictions for the corpus-2 run (PREREG_CORPUS2.md section 6). CPU only.
Usage: exec_c2.py MODEL INPUTS.jsonl GEN1.jsonl [GEN2.jsonl] OUTDIR
  MODEL nem | base -> arms direct, extract (+ extract_qc). INPUTS: inputs_all.jsonl (nem) or inputs_val.jsonl (base).
Per claim and task: attempt 1 if its reply gives a readable decision; else attempt 2 (the single retry round) if present and
readable; else 'invalid'. A budget-stop row is never readable. Same logic as ../methods_dev/exec_dev.py and
../gateA_methods/exec_methods.py (qc_fields imported unchanged); replies parsed by ../gateA_methods/parse_m.py and the extract
fields decided by ../gateA_methods/rule_m.py, both unchanged. Quote checks: parse_m.quote_verbatim against CLAIM + PAPER TEXT.
Writes OUTDIR/preds_<MODEL>_<arm>.jsonl and OUTDIR/exec_<MODEL>.json (counts, budget-stop rows, gen hashes)."""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/corpus2_pool")
import common2 as C2  # noqa: E402

sys.path.insert(0, str(C2.GM))
import exec_methods as EM  # noqa: E402  (unchanged: qc_fields)
import parse_m as PM  # noqa: E402  (unchanged)
import rule_m as RM  # noqa: E402  (unchanged)

TASK_ARM = {"scope_direct": "direct", "scope_extract": "extract"}


def readable(g):
    if g is None:
        return ("missing", "no generation row")
    if g.get("budget_stop"):
        return ("budget_stop", "provider budget stop")
    return (PM.parse_direct if g["task"] == "scope_direct" else PM.parse_extract)(g["visible"])


def main(model, inputs_path, gen1, gen2, outdir):
    assert model in ("nem", "base")
    inputs = C2.read(inputs_path)
    g1 = {(r["task"], r["episode_id"]): r for r in C2.read(gen1)}
    g2 = {(r["task"], r["episode_id"]): r for r in C2.read(gen2)} if gen2 else {}
    assert all(r["attempt"] == 1 for r in g1.values()) and all(r["attempt"] == 2 for r in g2.values())
    ids = {r["claim_id"] for r in inputs}
    stray = {k for k in list(g1) + list(g2) if k[1] not in ids or k[0] not in TASK_ARM}
    assert not stray, f"{len(stray)} generation rows do not belong to {inputs_path}"
    out = {"direct": [], "extract": [], "extract_qc": []}
    cnt = Counter()
    for inp in inputs:
        cid = inp["claim_id"]
        text = inp["claim_text"] + "\n" + inp["paper_text"]
        for task, arm in TASK_ARM.items():
            a1 = g1.get((task, cid))
            k1, d1 = readable(a1)
            used, k2, d = (1, None, d1) if k1 == "ok" else (None, None, None)
            a2 = g2.get((task, cid))
            if used is None and a2 is not None:
                k2, d2 = readable(a2)
                if k2 == "ok":
                    used, d = 2, d2
            src = a1 if used == 1 else a2 if used == 2 else (a2 or a1)
            meta = {"episode_id": cid, "claim_id": cid, "paper": inp["paper"], "split": inp["split"], "pool": inp["pool"],
                    "model": model, "attempt_used": used, "kind_a1": k1, "kind_a2": k2, "finish": (src or {}).get("finish"),
                    "new_tokens": (src or {}).get("new_tokens"), "prompt_tokens": (src or {}).get("prompt_tokens")}
            cnt[(arm, "a1_" + k1)] += 1
            if k2:
                cnt[(arm, "a2_" + k2)] += 1
            if used is None:
                cnt[(arm, "invalid")] += 1
                out[arm].append(dict(meta, arm=f"{model}_{arm}", pred="invalid", reasons=[]))
                if arm == "extract":
                    out["extract_qc"].append(dict(meta, arm=f"{model}_extract_qc", pred="invalid", reasons=[]))
                continue
            if arm == "direct":
                out["direct"].append(dict(meta, arm=f"{model}_direct", pred=d["scope"], reasons=[d["reason"]], quote=d["quote"],
                                          quote_verbatim=PM.quote_verbatim(d["quote"], text),
                                          reason_consistent=(d["scope"] == "in_scope") == (d["reason"] == "meets_all_rules")))
                continue
            fields = {k: v for k, v in d.items() if not k.startswith("_")}
            scope, reasons = RM.decide(d)
            qv = {k: PM.quote_verbatim(q, text) for k, q in d["_quotes"].items()}
            out["extract"].append(dict(meta, arm=f"{model}_extract", pred=scope, reasons=reasons, fields=fields, quotes=d["_quotes"],
                                       quote_verbatim=qv))
            fq = EM.qc_fields(d, text)
            s2, r2 = RM.decide(fq)
            out["extract_qc"].append(dict(meta, arm=f"{model}_extract_qc", pred=s2, reasons=r2,
                                          fields={k: v for k, v in fq.items() if not k.startswith("_")}))
    Path(outdir).mkdir(parents=True, exist_ok=True)
    for arm, rows in out.items():
        assert len(rows) == len(inputs), (arm, len(rows))
        C2.write(Path(outdir) / f"preds_{model}_{arm}.jsonl", rows)
    summ = {"model": model, "inputs": str(inputs_path), "n": len(inputs), "gen1": str(gen1), "gen1_sha256": C2.sha_file(gen1),
            "gen2": str(gen2) if gen2 else None, "gen2_sha256": C2.sha_file(gen2) if gen2 else None,
            "counts": {f"{a}|{k}": v for (a, k), v in sorted(cnt.items())},
            "preds": {arm: dict(Counter(r["pred"] for r in rows)) for arm, rows in out.items()},
            "missing_rows_a1": sum(1 for inp in inputs for t in TASK_ARM if (t, inp["claim_id"]) not in g1),
            "budget_stop_rows": sum(1 for r in list(g1.values()) + list(g2.values()) if r.get("budget_stop")),
            "budget_stop_unresolved": sum(1 for r in out["direct"] + out["extract"]
                                          if r["pred"] == "invalid" and "budget_stop" in (r["kind_a1"], r["kind_a2"]))}
    C2.write_json(Path(outdir) / f"exec_{model}.json", summ)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 4:
        main(a[0], a[1], a[2], None, a[3])
    elif len(a) == 5:
        main(*a)
    else:
        raise SystemExit(__doc__)
