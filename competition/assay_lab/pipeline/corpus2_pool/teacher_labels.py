"""Teacher labels and the pre-registered report for the corpus-2 run (PREREG_CORPUS2.md sections 6-7). CPU only.
Usage: python3 -I -B teacher_labels.py WORKDIR
  reads WORKDIR/inputs_all.jsonl, preds_nem/preds_nem_{direct,extract,extract_qc}.jsonl (exec_c2.py) and, if present,
  preds_base/preds_base_{direct,extract,extract_qc}.jsonl -> WORKDIR/teacher_labels.jsonl, TEACHER_REPORT.json

Teacher-label rule (per claim): both Nemotron arms readable (not 'invalid') and the direct arm's scope equals the extract arm's
rule_m decision -> teacher_label = that scope (agreement 'agree'); readable but different -> 'disagree', no label; either arm
invalid (unreadable after the retry round, missing, budget-stopped) -> 'missing', no label.
Quote-verbatim rule: parse_m.quote_verbatim(quote, CLAIM + PAPER TEXT) (whitespace / hyphen / micro-sign normalised substring
after stripping surrounding quotes, periods and ellipses). An empty quote is None and is left out of every verbatim-rate
denominator. 'Decisive' extract fields = the fields whose values produced the extract arm's out_of_scope reasons. Verbatim never
gates the primary label; label_strict (secondary) = agree AND (label in_scope OR every decisive quote is verbatim).
Base val arms (secondary, if present): scored against teacher labels on labelled val claims; out_of_scope is the positive class;
an invalid base prediction counts as wrong (the opposite of the teacher label).
Flags (descriptive, no decision): INCOMPLETE when > 10% of a split's claims are 'missing'; BUDGET_STOP when any arm row involves a
budget stop."""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/corpus2_pool")
import common2 as C2  # noqa: E402

sys.path.insert(0, str(C2.GM))
import rule_m as RM  # noqa: E402  (unchanged)

GENERATED_WITH = "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B (open-weights, NVIDIA Open Model License) via Baseten"
INCOMPLETE_FRAC = 0.10   # descriptive flag only: > 10% of a split's claims 'missing'
CODE_FIELD = {code: field for field, (_, code) in RM.OUT_VALUES.items()}
CODE_FIELD["exposure_out_of_range"] = "exposure_hours"


def label_of(d, e):
    """(agreement, teacher_label) from the direct and extract prediction rows."""
    if d["pred"] == "invalid" or e["pred"] == "invalid":
        return "missing", None
    if d["pred"] == e["pred"]:
        return "agree", d["pred"]
    return "disagree", None


def decisive(e):
    if e["pred"] != "out_of_scope":
        return {}
    return {CODE_FIELD[c]: e["quote_verbatim"].get(CODE_FIELD[c]) for c in e["reasons"]}


def rate(t, f):
    return {"nonempty": t + f, "verbatim": t, "rate": round(t / (t + f), 4) if t + f else None}


def summarise(rows):
    n = len(rows)
    ag = Counter(r["agreement"] for r in rows)
    both = ag["agree"] + ag["disagree"]
    lab = Counter(r["teacher_label"] for r in rows if r["teacher_label"])
    eq = [v for r in rows if r["extract"]["pred"] != "invalid" for v in r["extract"]["quote_verbatim"].values()]
    dq = [v for r in rows for v in r["decisive_quotes_verbatim"].values()]
    dr = [r["direct"]["quote_verbatim"] for r in rows if r["direct"]["pred"] != "invalid"]
    agree_out = [r for r in rows if r["teacher_label"] == "out_of_scope"]
    return {"n": n, "papers": len({r["paper"] for r in rows}), "agreement": dict(ag), "both_readable": both,
            "agreement_rate": round(ag["agree"] / both, 4) if both else None,
            "labelled_of_all": round(ag["agree"] / n, 4) if n else None,
            "label_mix": {"in_scope": lab["in_scope"], "out_of_scope": lab["out_of_scope"],
                          "out_of_scope_fraction": round(lab["out_of_scope"] / sum(lab.values()), 4) if lab else None},
            "label_strict": sum(bool(r["label_strict"]) for r in rows),
            "invalid": {"direct": sum(r["direct"]["pred"] == "invalid" for r in rows),
                        "extract": sum(r["extract"]["pred"] == "invalid" for r in rows)},
            "budget_stop_involved": sum("budget_stop" in (r[a]["kind_a1"], r[a]["kind_a2"]) for r in rows for a in ("direct", "extract")),
            "verbatim": {"extract_all_fields": rate(eq.count(True), eq.count(False)),
                         "extract_decisive_fields": rate(dq.count(True), dq.count(False)),
                         "extract_decisive_empty_quotes": dq.count(None),
                         "direct": rate(dr.count(True), dr.count(False))},
            "agree_out_direct_reason_in_extract_reasons": (
                round(sum(r["direct"]["reasons"][0] in r["extract"]["reasons"] for r in agree_out) / len(agree_out), 4)
                if agree_out else None),
            "extract_reasons_when_labelled_out": dict(Counter(c for r in agree_out for c in r["extract"]["reasons"]).most_common())}


def score_arm(lbl, preds):
    tp = fp = fn = tn = inv = 0
    for cid, y in lbl.items():
        p = preds[cid]["pred"]
        if p == "invalid":
            inv += 1
            p = "in_scope" if y == "out_of_scope" else "out_of_scope"
        tp += p == y == "out_of_scope"
        tn += p == y == "in_scope"
        fp += p == "out_of_scope" != y
        fn += p == "in_scope" != y
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None
    return {"n": len(lbl), "tp": tp, "fp": fp, "fn": fn, "tn": tn, "invalid": inv, "precision": round(pr, 4),
            "recall": None if rc is None else round(rc, 4), "f1": None if f1 is None else round(f1, 4),
            "accuracy": round((tp + tn) / len(lbl), 4) if lbl else None}


def main(work):
    w = C2.guard_path(work)
    inputs = C2.read(w / "inputs_all.jsonl")
    pn = w / "preds_nem"
    P = {a: {r["claim_id"]: r for r in C2.read(pn / f"preds_nem_{a}.jsonl")} for a in ("direct", "extract", "extract_qc")}
    for a in P:
        assert set(P[a]) == {r["claim_id"] for r in inputs}, f"preds_nem_{a} does not cover inputs_all"
    rows = []
    for inp in inputs:
        cid = inp["claim_id"]
        d, e = P["direct"][cid], P["extract"][cid]
        agr, lab = label_of(d, e)
        dec = decisive(e)
        rows.append({
            "claim_id": cid, "paper": inp["paper"], "unit_id": inp["unit_id"], "split": inp["split"], "pool": inp["pool"],
            "stratum": inp["stratum"], "claim_type": inp["claim_type"], "licence": inp["licence"],
            "direct": {k: d.get(k) for k in ("pred", "reasons", "quote", "quote_verbatim", "reason_consistent", "attempt_used",
                                             "kind_a1", "kind_a2", "finish")},
            "extract": {k: e.get(k) for k in ("pred", "reasons", "fields", "quotes", "quote_verbatim", "attempt_used", "kind_a1",
                                              "kind_a2", "finish")},
            "extract_qc_pred": P["extract_qc"][cid]["pred"],
            "agreement": agr, "teacher_label": lab, "decisive_quotes_verbatim": dec,
            "decisive_quotes_all_verbatim": (all(v is True for v in dec.values()) if dec else None),
            "label_strict": (lab == "in_scope") or (lab == "out_of_scope" and bool(dec) and all(v is True for v in dec.values())),
            "generated_with": GENERATED_WITH})
    for r in rows:
        r["extract"]["quote_verbatim"] = r["extract"]["quote_verbatim"] or {}
        r["extract"]["reasons"] = r["extract"]["reasons"] or []
        r["direct"]["reasons"] = r["direct"]["reasons"] or []
    C2.write(w / "teacher_labels.jsonl", rows)
    rep = {"rule": "PREREG_CORPUS2.md sections 6-7", "generated_with": GENERATED_WITH,
           "by_split": {s: summarise([r for r in rows if r["split"] == s]) for s in ("val", "train")},
           "all": summarise(rows),
           "by_split_pool": {f"{s}/{p}": summarise([r for r in rows if r["split"] == s and r["pool"] == p])
                             for s in ("val", "train") for p in ("main", "broad")},
           "by_pool": {p: summarise([r for r in rows if r["pool"] == p]) for p in ("main", "broad")},
           "broad_by_stratum": {s: {k: v for k, v in summarise([r for r in rows if r["stratum"] == s]).items()
                                    if k in ("n", "agreement", "agreement_rate", "label_mix")}
                                for s in sorted({r["stratum"] for r in rows if r["pool"] == "broad"})},
           "exec_nem": json.loads((pn / "exec_nem.json").read_text()) if (pn / "exec_nem.json").exists() else None}
    pb = w / "preds_base"
    if (pb / "preds_base_direct.jsonl").exists():
        lbl = {r["claim_id"]: r["teacher_label"] for r in rows if r["split"] == "val" and r["teacher_label"]}
        base = {}
        for a in ("direct", "extract", "extract_qc"):
            pr = {r["claim_id"]: r for r in C2.read(pb / f"preds_base_{a}.jsonl")}
            assert set(lbl) <= set(pr), f"preds_base_{a} does not cover the labelled val claims"
            base[f"base_{a}"] = score_arm(lbl, pr)
        rep["base_val_vs_teacher"] = {"labelled_val_claims": len(lbl), "arms": base,
                                      "exec_base": json.loads((pb / "exec_base.json").read_text())
                                      if (pb / "exec_base.json").exists() else None}
    flags = []
    for s_, v in list(rep["by_split"].items()) + [("all", rep["all"])]:
        miss = v["agreement"].get("missing", 0)
        if v["n"] and miss / v["n"] > INCOMPLETE_FRAC:
            flags.append(f"INCOMPLETE:{s_}: {miss} of {v['n']} claims have an unreadable / missing / budget-stopped teacher arm")
        if v["budget_stop_involved"]:
            flags.append(f"BUDGET_STOP:{s_}: {v['budget_stop_involved']} arm rows involve a budget stop (rerun nem_teacher with RERUN=1)")
    rep["flags"] = flags
    C2.write_json(w / "TEACHER_REPORT.json", rep)
    print(json.dumps({"by_split": {s: {k: v[k] for k in ("n", "agreement", "agreement_rate", "label_mix", "verbatim")}
                                   for s, v in rep["by_split"].items()},
                      "base_val_vs_teacher": {a: {k: v[k] for k in ("n", "f1", "precision", "recall", "invalid")}
                                              for a, v in rep.get("base_val_vs_teacher", {}).get("arms", {}).items()}}, indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
