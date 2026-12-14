"""Run-1 scorer (PREREG_RUN1.md section 4). CPU only, stdlib only.
Reference (teacher label, both Nemotron-3-Ultra arms agree; other claims are not scored):
  val      corpus2_pool/run2/teacher_labels.jsonl, split == val, agreement == agree -> teacher_label
  devext   methods_dev preds_dev + preds_ext: preds_nem_direct.pred == preds_nem_extract.pred (both valid) -> that label
Arms: --arm NAME=PREDS.jsonl (an exec_methods / exec_dev preds file). An invalid or missing prediction counts as wrong.
Metrics per arm: out_of_scope F1, precision, recall, accuracy, FP, invalid; quote-verbatim rate over non-empty quotes (the preds'
own quote_verbatim fields, parse_m.quote_verbatim). Paired differences (--pair A,B): A - B in F1 and accuracy on the same
paper-clustered bootstrap resamples (B=10,000, seed 20261208), 95% percentile CI, and the share of resamples with A > B.
Usage: score_run1.py {val|devext} OUT.json --arm NAME=FILE [...] [--pair A,B ...]   |   score_run1.py selftest"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
from collections import defaultdict  # noqa: E402

R = "/workspace/participant/halo-assay-investigator/assay_lab/"
B, SEED = 10000, 20261208


def read(p):
    return [json.loads(x) for x in open(p) if x.strip()]


def reference(kind):
    ref, paper = {}, {}
    if kind == "val":
        for r in read(R + "corpus2_pool/run2/teacher_labels.jsonl"):
            if r["split"] == "val" and r["agreement"] == "agree":
                ref[r["claim_id"]] = r["teacher_label"]; paper[r["claim_id"]] = r["paper"]
    elif kind == "devext":
        for sub in ("dev", "ext"):
            d = {x["episode_id"]: x["pred"] for x in read(R + f"methods_dev/preds_{sub}/preds_nem_direct.jsonl")}
            e = {x["episode_id"]: x["pred"] for x in read(R + f"methods_dev/preds_{sub}/preds_nem_extract.jsonl")}
            for k, v in d.items():
                if v in ("in_scope", "out_of_scope") and e.get(k) == v:
                    ref[k] = v
            for x in read(R + f"methods_dev/inputs_{sub}.jsonl"):
                paper[x["episode_id"]] = x["paper"]
    else:
        raise SystemExit(f"unknown reference {kind}")
    return ref, paper


def predicted(preds, ref):
    out = {}
    for e, g in ref.items():
        p = preds.get(e, {}).get("pred")
        out[e] = p if p in ("in_scope", "out_of_scope") else ("in_scope" if g == "out_of_scope" else "out_of_scope")
    return out


def metrics(pred, ref, ids):
    tp = sum(pred[e] == "out_of_scope" and ref[e] == "out_of_scope" for e in ids)
    fp = sum(pred[e] == "out_of_scope" and ref[e] == "in_scope" for e in ids)
    fn = sum(pred[e] == "in_scope" and ref[e] == "out_of_scope" for e in ids)
    n = len(ids)
    return {"tp": tp, "fp": fp, "fn": fn, "n": n,
            "f1": 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else float("nan"),
            "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else float("nan"),
            "accuracy": (n - fp - fn) / n if n else float("nan")}


def verbatim(preds, ids):
    a = b = 0
    for e in ids:
        r = preds.get(e, {})
        qv = r.get("quote_verbatim")
        vals = list(qv.values()) if isinstance(qv, dict) else ([qv] if qv is not None else [])
        for v in vals:
            if v is None:
                continue
            a += 1; b += bool(v)
    return {"n_quotes": a, "verbatim": b, "rate": b / a if a else None}


def score(kind, arms, pairs):
    ref, paper = reference(kind)
    ids = sorted(ref)
    byp = defaultdict(list)
    for e in ids:
        byp[paper[e]].append(e)
    papers = sorted(byp)
    P, out = {}, {"reference": kind, "n_scored": len(ids), "n_papers": len(papers),
                  "n_out_of_scope": sum(ref[e] == "out_of_scope" for e in ids), "arms": {}, "pairs": {}}
    for name, path in arms.items():
        preds = {x["episode_id"]: x for x in read(path)}
        P[name] = predicted(preds, ref)
        m = metrics(P[name], ref, ids)
        m["invalid"] = sum(preds.get(e, {}).get("pred") not in ("in_scope", "out_of_scope") for e in ids)
        m["missing"] = sum(e not in preds for e in ids)
        m["quote_verbatim"] = verbatim(preds, ids)
        m["file"] = path
        out["arms"][name] = m
    rng = random.Random(SEED)
    diffs = {p: {"f1": [], "accuracy": []} for p in pairs}
    for _ in range(B):
        s = [e for pp in (rng.choice(papers) for _ in papers) for e in byp[pp]]
        cache = {a: metrics(P[a], ref, s) for a in {x for p in pairs for x in p}}
        for p in pairs:
            for k in ("f1", "accuracy"):
                x, y = cache[p[0]][k], cache[p[1]][k]
                if x == x and y == y:
                    diffs[p][k].append(x - y)
    for p in pairs:
        row = {}
        for k in ("f1", "accuracy"):
            d = sorted(diffs[p][k])
            pt = out["arms"][p[0]][k] - out["arms"][p[1]][k]
            row[k] = {"point": round(pt, 4), "lo": round(d[int(0.025 * len(d))], 4), "hi": round(d[int(0.975 * len(d)) - 1], 4),
                      "share_A_gt_B": round(sum(x > 0 for x in d) / len(d), 4), "n_resamples": len(d)}
        out["pairs"][f"{p[0]} - {p[1]}"] = row
    return out


def selftest():
    ref = {"a": "out_of_scope", "b": "in_scope", "c": "out_of_scope", "d": "in_scope"}
    pr = predicted({"a": {"pred": "out_of_scope"}, "b": {"pred": "out_of_scope"}, "c": {"pred": "invalid"}}, ref)
    m = metrics(pr, ref, sorted(ref))
    assert pr["c"] == "in_scope" and pr["d"] == "out_of_scope", pr          # invalid / missing -> wrong
    assert (m["tp"], m["fp"], m["fn"]) == (1, 2, 1) and abs(m["f1"] - 0.4) < 1e-9, m
    assert verbatim({"a": {"quote_verbatim": {"x": True, "y": False, "z": None}}}, ["a"]) == {"n_quotes": 2, "verbatim": 1, "rate": 0.5}
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        selftest(); raise SystemExit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["val", "devext"]); ap.add_argument("out")
    ap.add_argument("--arm", action="append", default=[]); ap.add_argument("--pair", action="append", default=[])
    a = ap.parse_args()
    arms = dict(x.split("=", 1) for x in a.arm)
    pairs = [tuple(x.split(",")) for x in a.pair]
    for p in pairs:
        assert p[0] in arms and p[1] in arms, p
    res = score(a.kind, arms, pairs)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("reference", "n_scored", "n_out_of_scope")}),
          {n: (round(m["f1"], 3), round(m["accuracy"], 3), m["invalid"]) for n, m in res["arms"].items()})
    for k, v in res["pairs"].items():
        print(k, v["f1"])
