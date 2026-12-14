"""Turn one model's generation files into per-arm predictions (PREREG_METHODS.md). CPU only, no labels.
Usage: exec_methods.py MODEL INPUTS.jsonl GEN1.jsonl [GEN2.jsonl] OUTDIR
  MODEL in {base, nem}. GEN files are run_gen.py / gatea_baseten.py outputs (same schema).
Per episode and task: attempt 1 is used if its reply gives a readable decision; otherwise attempt 2 (the single retry round) if
present and readable; otherwise the prediction is 'invalid' (scored as wrong on both sides by score_methods.py). A budget-stop
row is never readable.
Writes OUTDIR/preds_<MODEL>_direct.jsonl, preds_<MODEL>_extract.jsonl (primary fixed rule), preds_<MODEL>_extract_qc.jsonl
(secondary: a field may fail a rule only if its quote is verbatim in the CLAIM + PAPER TEXT; otherwise it is read as 'not
stated'), and OUTDIR/exec_<MODEL>.json (counts)."""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/gateA_methods")
import common_m as C  # noqa: E402
import parse_m as PM  # noqa: E402
import rule_m as RM  # noqa: E402

TASK_ARM = {"scope_direct": "direct", "scope_extract": "extract"}


def readable(g):
    if g is None:
        return ("missing", "no generation row")
    if g.get("budget_stop"):
        return ("budget_stop", "provider budget stop")
    return (PM.parse_direct if g["task"] == "scope_direct" else PM.parse_extract)(g["visible"])


def qc_fields(f, text):
    """Secondary variant: a field value that would fail a rule is kept only if its quote is verbatim in text."""
    g = dict(f)
    q = f.get("_quotes", {})
    for field in ["exposure_hours"] + list(RM.OUT_VALUES):
        if g[field] == "not stated":
            continue
        if PM.quote_verbatim(q.get(field, ""), text) is not True:
            g[field] = "not stated"
    return g


def main(model, inputs, gen1, gen2, outdir):
    assert model in ("base", "nem")
    inp = {r["episode_id"]: r for r in C.read(inputs)}
    g1 = {(r["task"], r["episode_id"]): r for r in C.read(gen1)}
    g2 = {(r["task"], r["episode_id"]): r for r in C.read(gen2)} if gen2 else {}
    assert all(r["attempt"] == 1 for r in g1.values()) and all(r["attempt"] == 2 for r in g2.values())
    out = {"direct": [], "extract": [], "extract_qc": []}
    cnt = Counter()
    for e in C.episodes():
        eid = e["episode_id"]
        text = inp[eid]["claim_text"] + "\n" + inp[eid]["paper_text"]
        for task, arm in TASK_ARM.items():
            a1 = g1.get((task, eid))
            k1, d1 = readable(a1)
            used, k2, d = (1, None, d1) if k1 == "ok" else (None, None, None)
            a2 = g2.get((task, eid))
            if used is None and a2 is not None:
                k2, d2 = readable(a2)
                if k2 == "ok":
                    used, d = 2, d2
            src = a1 if used == 1 else a2 if used == 2 else (a2 or a1)
            meta = {"episode_id": eid, "model": model, "attempt_used": used, "kind_a1": k1, "kind_a2": k2,
                    "finish": (src or {}).get("finish"), "think_closed": (src or {}).get("think_closed"),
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
                out[arm].append(dict(meta, arm=f"{model}_direct", pred=d["scope"], reasons=[d["reason"]], quote=d["quote"],
                                     quote_verbatim=PM.quote_verbatim(d["quote"], text),
                                     reason_consistent=(d["scope"] == "in_scope") == (d["reason"] == "meets_all_rules")))
            else:
                fields = {k: v for k, v in d.items() if k != "_quotes"}
                scope, reasons = RM.decide(d)
                qv = {k: PM.quote_verbatim(q, text) for k, q in d["_quotes"].items()}
                out[arm].append(dict(meta, arm=f"{model}_extract", pred=scope, reasons=reasons, fields=fields,
                                     quotes=d["_quotes"], quote_verbatim=qv))
                fq = qc_fields(d, text)
                s2, r2 = RM.decide(fq)
                out["extract_qc"].append(dict(meta, arm=f"{model}_extract_qc", pred=s2, reasons=r2,
                                              fields={k: v for k, v in fq.items() if k != "_quotes"}))
    Path(outdir).mkdir(parents=True, exist_ok=True)
    for arm, rows in out.items():
        assert len(rows) == 163, (arm, len(rows))
        C.write(Path(outdir) / f"preds_{model}_{arm}.jsonl", rows)
    summ = {"model": model, "gen1": str(gen1), "gen1_sha256": C.sha_file(gen1), "gen2": str(gen2) if gen2 else None,
            "gen2_sha256": C.sha_file(gen2) if gen2 else None, "counts": {f"{a}|{k}": v for (a, k), v in sorted(cnt.items())},
            "preds": {arm: dict(Counter(r["pred"] for r in rows)) for arm, rows in out.items()},
            "budget_stop_rows": sum(1 for r in list(g1.values()) + list(g2.values()) if r.get("budget_stop"))}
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
