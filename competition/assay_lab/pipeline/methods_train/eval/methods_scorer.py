"""Scorer for the proposed `methods` family (methods_runner.py records). CPU, stdlib. Labels only by path.
  methods_scorer.py score RECORDS.jsonl LABELS OUT.json     score one set
  methods_scorer.py selftest                               fake engine, tokenizer, inputs and labels; no model, no real labels
LABELS: a JSON list or JSONL of {episode_id, verdict} in the Methods-test L1 schema (verdict 'drop' -> out_of_scope, the
positive class; 'ok' / 'extraction wrong' -> in_scope), or of {episode_id, gold: in_scope|out_of_scope}; optional pair_id. For
the counterfactual binding test (binding_cf/, being built: episode_id = '<base_id>~<edit_id>', an unedited ORIG row per item plus its
edits) a label without pair_id takes the part of episode_id before '~', so each item and its edits form one group.
Metrics, as gateA_methods/score_methods.py: precision / recall / F1 for out_of_scope (F1 = 2TP/(2TP+FP+FN); precision 0 when
nothing is predicted out), verdict accuracy; an invalid or missing prediction counts as WRONG on both sides (the opposite of
gold). Quote-verbatim rate = verbatim quotes / non-empty quotes on stated fields (empty quotes on stated fields counted
separately). Bind: experiment-quote verbatim rate and names-line-and-drug rate. Groups (pair_id): group strict = every member
correct (the CP matched-pair convention, generalised from 2 members to an item and all its edits); singletons are counted apart.
TODO(binding_cf): once PREREG_BCF.md's primary metric is final, report it here under its own name (e.g. a core-edits-only rate)."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

GOLD_MAP = {"drop": "out_of_scope", "ok": "in_scope", "extraction wrong": "in_scope"}


def load_labels(path) -> dict:
    t = Path(path).read_text(encoding="utf-8").strip()
    return load_labels_rows(json.loads(t) if t.startswith("[") else [json.loads(x) for x in t.splitlines() if x.strip()])


def load_labels_rows(rows: list) -> dict:
    out = {}
    for r in rows:
        g = r.get("gold") or GOLD_MAP[r["verdict"]]
        assert g in ("in_scope", "out_of_scope"), r
        eid = r["episode_id"]
        out[eid] = {"gold": g, "pair_id": r.get("pair_id") or (eid.split("~", 1)[0] if "~" in eid else None)}
    return out


def _metrics(tp, fp, fn, tn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    n = tp + fp + fn + tn
    return {"precision": round(p, 6), "recall": round(r, 6), "f1": round(f1, 6), "accuracy": round((tp + tn) / n, 6) if n else 0.0,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def score_set(records: list, labels: dict) -> dict:
    recs = {r["episode_id"]: r for r in records}
    tp = fp = fn = tn = invalid = missing = 0
    correct = {}
    for eid, lab in labels.items():
        gold_out = lab["gold"] == "out_of_scope"
        r = recs.get(eid)
        if r is None or r["pred"] == "invalid":
            missing += r is None
            invalid += r is not None
            pred_out = not gold_out          # wrong on both sides
        else:
            pred_out = r["pred"] == "out_of_scope"
        tp += gold_out and pred_out
        fp += (not gold_out) and pred_out
        fn += gold_out and not pred_out
        tn += (not gold_out) and not pred_out
        correct[eid] = pred_out == gold_out
    res = {"n": len(labels), "invalid": invalid, "missing": missing, "extra_records": len(set(recs) - set(labels)),
           "out_of_scope": _metrics(tp, fp, fn, tn), "verdict_accuracy": round(sum(correct.values()) / len(labels), 6) if labels else 0.0}
    qv = qn = empty = 0
    for r in records:
        if r["pred"] == "invalid" or r["episode_id"] not in labels:
            continue
        for f, v in r["quote_verbatim"].items():
            if not r["stated"][f]:
                continue
            if v is None:
                empty += 1
            else:
                qn += 1
                qv += v is True
    res["quotes"] = {"verbatim_rate": round(qv / qn, 6) if qn else None, "verbatim": qv, "non_empty_on_stated": qn,
                     "empty_on_stated": empty}
    binds = [r for r in records if r.get("format") == "bind" and r["pred"] != "invalid" and r["episode_id"] in labels]
    if binds:
        res["bind"] = {"n": len(binds), "experiment_present": sum(r["experiment"] is not None for r in binds),
                       "experiment_quote_verbatim": sum(r["experiment_quote_verbatim"] is True for r in binds),
                       "names_line_and_drug": sum(bool(r["experiment_names_line_drug"]) for r in binds)}
    pairs = defaultdict(list)
    for eid, lab in labels.items():
        if lab.get("pair_id"):
            pairs[lab["pair_id"]].append(correct[eid])
    groups = {p: v for p, v in pairs.items() if len(v) >= 2}
    if groups:
        strict = sum(all(v) for v in groups.values())
        res["pairs"] = {"n": len(groups), "strict": strict, "rate": round(strict / len(groups), 6),
                        "members": sum(len(v) for v in groups.values()), "singletons": len(pairs) - len(groups)}
    return res


# ------------------------------------------------------------------------------------------------ self-test
class FakeTok:
    chat_template = "{% if enable_thinking %}{% endif %}"

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
        assert not tokenize and add_generation_prompt
        return "<|user|>" + msgs[-1]["content"] + ("<|assistant|><think>\n\n</think>\n\n" if not kw.get("enable_thinking") else "<|assistant|>")


class FakeEngine:
    """Replies chosen by the episode id embedded in the prompt: in-scope, out-of-scope, invalid, non-verbatim quote, thinking."""

    def __init__(self, replies):
        self.replies = replies

    def new_state(self):
        return {"calls": 0}

    def generate(self, texts, max_new, state, keys=None):
        state["calls"] += 1
        return [{"raw": self.replies[k[0]], "new_tokens": 10, "stop": "eos", "prompt_tokens": len(t) // 4, "batch_size": len(texts)}
                for t, k in zip(texts, keys)]


def selftest():
    import tempfile  # noqa: PLC0415
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import methods_runner as MR  # noqa: PLC0415
    methods = "Cells were treated for 72 h. Viability was measured by MTT assay. MCF-7 cells were from ATCC."
    fields_in = {"exposure_hours": {"value": 72, "quote": "treated for 72 h"}, "exposure_mode": {"value": "not stated", "quote": ""},
                 "readout": {"value": "growth_viability", "quote": "measured by MTT assay"}, "assay_format": {"value": "not stated", "quote": ""},
                 "cell_modification": {"value": "parental", "quote": "MCF-7 cells were from ATCC"},
                 "data_origin": {"value": "measured_here", "quote": ""}, "treatment": {"value": "single_free_drug", "quote": ""}}
    inputs, replies, labels = [], {}, []
    plan = [("in", "in_scope"), ("in", "out_of_scope"), ("out", "out_of_scope"), ("out", "out_of_scope"), ("invalid", "out_of_scope"),
            ("invalid", "in_scope"), ("in", "in_scope"), ("badquote", "in_scope"), ("think", "out_of_scope"), ("emptyq", "in_scope")]
    for i, (kind, gold) in enumerate(plan):
        eid = f"e{i:02d}"
        claim = f"Claim text:\nMCF-7 cells IC50 {i} µM.\n  cell line as written: MCF-7  ->  screen cell line: MCF7\n  drug as written: drugX  ->  screen drug: drugX\n"
        inputs.append({"episode_id": eid, "paper": f"PMC{i // 2}", "pair_id": f"p{i // 2}", "claim_text": claim,
                       "paper_text": f">>> MCF-7 cells IC50 {i} µM with drugX. <<<\n{methods}"})
        f = json.loads(json.dumps(fields_in))
        f["data_origin"]["quote"] = f"MCF-7 cells IC50 {i} µM"
        f["treatment"]["quote"] = "with drugX"
        if kind in ("out", "think"):
            f["exposure_hours"]["value"] = 120
        if kind == "badquote":
            f["readout"]["quote"] = "measured by SRB assay"
        if kind == "emptyq":
            f["readout"]["quote"] = ""
        rep = json.dumps(dict({"experiment": {"location": "Results sentence", "assay": "MTT", "quote": f"MCF-7 cells IC50 {i} µM with drugX."}}, **f))
        replies[eid] = {"invalid": "I cannot tell.", "think": "<think>long reasoning</think>" + rep}.get(kind, rep)
        labels.append({"episode_id": eid, "verdict": "drop" if gold == "out_of_scope" else "ok", "pair_id": f"p{i // 2}"})
    with tempfile.TemporaryDirectory() as td:
        ip, lp = Path(td) / "inputs.jsonl", Path(td) / "labels.json"
        ip.write_text("".join(json.dumps(r) + "\n" for r in inputs))
        lp.write_text(json.dumps(labels))
        lab = load_labels(lp)
        for fmt in ("extract", "bind"):
            recs, st = MR.run_set(FakeEngine(replies), FakeTok(), ip, fmt=fmt, thinking="off")
            res = score_set(recs, lab)
            # gold out: e01 e02 e03 e04 e08 ; preds: e00 in, e01 in(FN), e02 out(TP), e03 out(TP), e04 invalid->FN, e05 invalid->FP,
            # e06 in(TN), e07 in(TN), e08 out(TP), e09 in(TN)
            o = res["out_of_scope"]
            assert (o["tp"], o["fp"], o["fn"], o["tn"]) == (3, 1, 2, 4), o
            assert o["f1"] == round(6 / 9, 6) and res["verdict_accuracy"] == 0.7 and res["invalid"] == 2, res
            q = res["quotes"]
            assert q["empty_on_stated"] == 1 and q["non_empty_on_stated"] - q["verbatim"] == 1, q   # e09 empty, e07 non-verbatim
            assert res["pairs"]["n"] == 5 and res["pairs"]["strict"] == 3, res["pairs"]            # p1 (e02,e03), p3 (e06,e07), p4 (e08,e09)
            if fmt == "bind":
                assert res["bind"]["names_line_and_drug"] == 8 and res["bind"]["experiment_quote_verbatim"] == 8, res["bind"]
            assert recs[8]["think_closed"] is True and recs[8]["pred"] == "out_of_scope"
        # thinking on: the template sees enable_thinking and the budget is 4,096
        recs, _ = MR.run_set(FakeEngine(replies), FakeTok(), ip, fmt="extract", thinking="on", limit=3)
        assert len(recs) == 3
        # L1-schema mapping and a missing record count as wrong
        res = score_set([r for r in recs], lab)
        assert res["missing"] == 7
    assert MR.visible_part("reasoning that never closes", opened_by_prompt=True) == ("", False)
    assert MR.visible_part("reasoning</think>\n{\"a\": 1}", opened_by_prompt=True) == ('{"a": 1}', True)
    assert MR.visible_part('{"a": 1}') == ('{"a": 1}', None)
    assert MR.prompt_opens_think("<|im_start|>assistant\n<think>\n") and not MR.prompt_opens_think("<|im_start|>assistant\n")
    cf_labels = {"b1~orig": {"gold": "in_scope", "pair_id": None}, "b1~e1": {"gold": "out_of_scope", "pair_id": None},
                 "b1~e2": {"gold": "out_of_scope", "pair_id": None}, "b2~orig": {"gold": "in_scope", "pair_id": None}}
    cf_labels = load_labels_rows([{"episode_id": k, "gold": v["gold"]} for k, v in cf_labels.items()])
    assert cf_labels["b1~e2"]["pair_id"] == "b1"
    cf_recs = [{"episode_id": e, "pred": p, "quote_verbatim": {}, "stated": {}} for e, p in
               (("b1~orig", "in_scope"), ("b1~e1", "out_of_scope"), ("b1~e2", "in_scope"), ("b2~orig", "in_scope"))]
    cf = score_set(cf_recs, cf_labels)["pairs"]
    assert cf == {"n": 1, "strict": 0, "rate": 0.0, "members": 3, "singletons": 1}, cf
    print(json.dumps({"extract_f1": o["f1"], "pairs": res.get("pairs"), "cf_groups": cf, "result": "ok"}))
    print("methods_scorer selftest ok")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["selftest"]:
        selftest()
    elif len(a) == 4 and a[0] == "score":
        recs = [json.loads(x) for x in Path(a[1]).read_text(encoding="utf-8").splitlines() if x.strip()]
        out = score_set(recs, load_labels(a[2]))
        Path(a[3]).write_text(json.dumps(out, indent=1) + "\n")
        print(json.dumps(out))
    else:
        raise SystemExit(__doc__)
