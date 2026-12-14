"""Turn one model's generation files into per-arm predictions for the dev prompt test (PREREG_DEV.md). CPU only, no labels.
Usage: exec_dev.py MODEL SUBSET GEN1.jsonl [GEN2.jsonl] OUTDIR
  MODEL nem -> arms direct, extract (+ extract_qc); MODEL base -> direct, extract, bind (+ extract_qc, bind_qc).
  SUBSET dev | ext (inputs_<SUBSET>.jsonl).
Per claim and task: attempt 1 if its reply gives a readable decision; else attempt 2 (the single retry round) if present and
readable; else 'invalid'. A budget-stop row is never readable. As ../gateA_methods/exec_methods.py (whose qc_fields is imported
unchanged), with scope_bind parsed by parse_dev.parse_bind and decided by ../gateA_methods/rule_m.py unchanged.
Writes OUTDIR/preds_<MODEL>_<arm>.jsonl and OUTDIR/exec_<MODEL>.json (counts, budget-stop rows, gen hashes)."""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/methods_dev")
import common_dev as D  # noqa: E402
import parse_dev as PD  # noqa: E402

sys.path.insert(0, str(D.GM))
import exec_methods as EM  # noqa: E402  (unchanged: qc_fields)
import parse_m as PM  # noqa: E402  (unchanged)
import rule_m as RM  # noqa: E402  (unchanged)

ARMS = {"nem": {"scope_direct": "direct", "scope_extract": "extract"},
        "base": {"scope_direct": "direct", "scope_extract": "extract", "scope_bind": "bind"}}


def readable(g):
    if g is None:
        return ("missing", "no generation row")
    if g.get("budget_stop"):
        return ("budget_stop", "provider budget stop")
    return PD.parse(g["task"], g["visible"])


def main(model, subset, gen1, gen2, outdir):
    assert model in ARMS and subset in ("dev", "ext")
    inputs = D.read(D.HERE / f"inputs_{subset}.jsonl")
    g1 = {(r["task"], r["episode_id"]): r for r in D.read(gen1)}
    g2 = {(r["task"], r["episode_id"]): r for r in D.read(gen2)} if gen2 else {}
    assert all(r["attempt"] == 1 for r in g1.values()) and all(r["attempt"] == 2 for r in g2.values())
    ids = {r["dev_id"] for r in inputs}
    stray = {k for k in list(g1) + list(g2) if k[1] not in ids or k[0] not in ARMS[model]}
    assert not stray, f"{len(stray)} generation rows do not belong to {subset}/{model}"
    out = {a: [] for a in ARMS[model].values()}
    for a in [a for a in ARMS[model].values() if a != "direct"]:
        out[a + "_qc"] = []
    cnt = Counter()
    for inp in inputs:
        eid = inp["dev_id"]
        text = inp["claim_text"] + "\n" + inp["paper_text"]
        for task, arm in ARMS[model].items():
            a1 = g1.get((task, eid))
            k1, d1 = readable(a1)
            used, k2, d = (1, None, d1) if k1 == "ok" else (None, None, None)
            a2 = g2.get((task, eid))
            if used is None and a2 is not None:
                k2, d2 = readable(a2)
                if k2 == "ok":
                    used, d = 2, d2
            src = a1 if used == 1 else a2 if used == 2 else (a2 or a1)
            meta = {"episode_id": eid, "paper": inp["paper"], "model": model, "attempt_used": used, "kind_a1": k1, "kind_a2": k2,
                    "finish": (src or {}).get("finish"), "think_closed": (src or {}).get("think_closed"),
                    "new_tokens": (src or {}).get("new_tokens"), "prompt_tokens": (src or {}).get("prompt_tokens")}
            cnt[(arm, "a1_" + k1)] += 1
            if k2:
                cnt[(arm, "a2_" + k2)] += 1
            if used is None:
                cnt[(arm, "invalid")] += 1
                out[arm].append(dict(meta, arm=f"{model}_{arm}", pred="invalid", reasons=[]))
                if arm != "direct":
                    out[arm + "_qc"].append(dict(meta, arm=f"{model}_{arm}_qc", pred="invalid", reasons=[]))
                continue
            if arm == "direct":
                out[arm].append(dict(meta, arm=f"{model}_direct", pred=d["scope"], reasons=[d["reason"]], quote=d["quote"],
                                     quote_verbatim=PM.quote_verbatim(d["quote"], text),
                                     reason_consistent=(d["scope"] == "in_scope") == (d["reason"] == "meets_all_rules")))
                continue
            fields = {k: v for k, v in d.items() if not k.startswith("_")}
            scope, reasons = RM.decide(d)
            qv = {k: PM.quote_verbatim(q, text) for k, q in d["_quotes"].items()}
            row = dict(meta, arm=f"{model}_{arm}", pred=scope, reasons=reasons, fields=fields, quotes=d["_quotes"], quote_verbatim=qv)
            if arm == "bind":
                e = d.get("_experiment")
                row.update(experiment=e, experiment_present=e is not None,
                           experiment_quote_verbatim=PM.quote_verbatim(e["quote"], text) if e else None)
            out[arm].append(row)
            fq = EM.qc_fields(d, text)
            s2, r2 = RM.decide(fq)
            out[arm + "_qc"].append(dict(meta, arm=f"{model}_{arm}_qc", pred=s2, reasons=r2,
                                         fields={k: v for k, v in fq.items() if not k.startswith("_")}))
    Path(outdir).mkdir(parents=True, exist_ok=True)
    for arm, rows in out.items():
        assert len(rows) == len(inputs), (arm, len(rows))
        D.write(Path(outdir) / f"preds_{model}_{arm}.jsonl", rows)
    summ = {"model": model, "subset": subset, "n": len(inputs), "gen1": str(gen1), "gen1_sha256": D.sha_file(gen1),
            "gen2": str(gen2) if gen2 else None, "gen2_sha256": D.sha_file(gen2) if gen2 else None,
            "counts": {f"{a}|{k}": v for (a, k), v in sorted(cnt.items())},
            "preds": {arm: dict(Counter(r["pred"] for r in rows)) for arm, rows in out.items()},
            "missing_rows_a1": sum(1 for inp in inputs for t in ARMS[model] if (t, inp["dev_id"]) not in g1),
            "budget_stop_rows": sum(1 for r in list(g1.values()) + list(g2.values()) if r.get("budget_stop")),
            "budget_stop_unresolved": sum(1 for r in out["direct"] + out["extract"] + out.get("bind", [])
                                          if r["pred"] == "invalid" and "budget_stop" in (r["kind_a1"], r["kind_a2"]))}
    (Path(outdir) / f"exec_{model}.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 4:
        main(a[0], a[1], a[2], None, a[3])
    elif len(a) == 5:
        main(*a)
    else:
        raise SystemExit(__doc__)
