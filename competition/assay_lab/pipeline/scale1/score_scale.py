"""SCALE-1 scorer (PLAN_SCALE1.md section 4). Reuses methods_train/run1/score_run1.py's predicted / metrics / verbatim and its paired
paper-clustered bootstrap (seed 20261208) unchanged; only the reference (teacher labels on the held-out set) is supplied here.

Reference: a claim is scored only where the teacher's two arms agree (teacher_label set).
  Baseten labels: corpus2_pool/run2/teacher_labels.jsonl (the 1,118 held-out claims it covers);
  Nebius labels:  work_neb/teacher_labels.jsonl (used only if S1_RESULT.json says PASS).
Subsets (claims-level filters on the reference):
  main (PRIMARY), broad, all; main_baseten, main_nebius, all_baseten, all_nebius; open (CC BY / CC0), nc; main_cap8, all_cap8
  (at most 8 claims per paper, the first 8 in the frozen selection order).
Primary: out_of_scope F1, r3_extract - base_on_extract, on main, B = 10,000. main / broad / all use B = 10,000; the other
breakdowns B = 2,000 (same seed). Invalid counts as wrong (score_run1.predicted).
Arms: r3_extract, r3_direct, base_on_extract, base_on_direct (preds/{r3,base}/preds_base_*.jsonl, corpus2_pool/exec_c2.py),
keyword (preds/keyword/preds_keyword.jsonl). Also per arm: F1 95% CI (own resample stream, same seed) and mean new tokens.
Usage: score_scale.py [OUT.json]   |   score_scale.py selftest"""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
import random  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/methods_train/run1")
import score_run1 as S  # noqa: E402

RUN2 = Path("/workspace/participant/halo-assay-investigator/assay_lab/corpus2_pool/run2")
ARMS = {"r3_extract": HERE / "preds/r3/preds_base_extract.jsonl", "r3_direct": HERE / "preds/r3/preds_base_direct.jsonl",
        "base_on_extract": HERE / "preds/base/preds_base_extract.jsonl", "base_on_direct": HERE / "preds/base/preds_base_direct.jsonl",
        "keyword": HERE / "preds/keyword/preds_keyword.jsonl"}
PAIRS = [("r3_extract", "base_on_extract"), ("r3_direct", "base_on_direct"), ("r3_extract", "base_on_direct"),
         ("r3_extract", "keyword"), ("base_on_extract", "keyword")]
BIG = ("main", "broad", "all")
OPEN = ("cc-by", "cc0")


def read(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def labels():
    held = {r["claim_id"]: r for r in read(HERE / "work/inputs_all.jsonl")}
    order = {r["claim_id"]: i for i, r in enumerate(read(HERE / "work/selection.jsonl"))}
    lab, src = {}, {}
    for r in read(RUN2 / "teacher_labels.jsonl"):
        if r["claim_id"] in held and r["teacher_label"]:
            lab[r["claim_id"]], src[r["claim_id"]] = r["teacher_label"], "baseten"
    s1 = HERE / "S1_RESULT.json"
    neb_used = s1.is_file() and json.loads(s1.read_text()).get("PASS") is True and (HERE / "work_neb/teacher_labels.jsonl").is_file()
    if neb_used:
        for r in read(HERE / "work_neb/teacher_labels.jsonl"):
            assert r["claim_id"] in held and r["claim_id"] not in src
            if r["teacher_label"]:
                lab[r["claim_id"]], src[r["claim_id"]] = r["teacher_label"], "nebius"
    return held, order, lab, src, neb_used


def subsets(held, order, lab, src):
    ids = sorted(lab)
    sub = {"main": [e for e in ids if held[e]["pool"] == "main"], "broad": [e for e in ids if held[e]["pool"] == "broad"],
           "all": ids}
    for p in ("main", "all"):
        for s in ("baseten", "nebius"):
            sub[f"{p}_{s}"] = [e for e in sub[p] if src[e] == s]
    sub["open"] = [e for e in ids if held[e]["licence"] in OPEN]
    sub["nc"] = [e for e in ids if held[e]["licence"] not in OPEN]
    for p in ("main", "all"):
        byp = defaultdict(list)
        for e in sorted(sub[p], key=lambda e: order[e]):
            byp[held[e]["paper"]].append(e)
        sub[f"{p}_cap8"] = sorted(e for v in byp.values() for e in v[:8])
    return {k: v for k, v in sub.items() if v}


def arm_ci_tokens(ref, paper, arms, b):
    ids = sorted(ref)
    byp = defaultdict(list)
    for e in ids:
        byp[paper[e]].append(e)
    papers = sorted(byp)
    P, tok = {}, {}
    for a, path in arms.items():
        preds = {x["episode_id"]: x for x in read(path)}
        P[a] = S.predicted(preds, ref)
        t = [preds[e]["new_tokens"] for e in ids if e in preds and isinstance(preds[e].get("new_tokens"), (int, float))]
        tok[a] = {"mean_new_tokens": round(sum(t) / len(t), 1) if t else None, "n_with_tokens": len(t)}
    rng = random.Random(S.SEED)
    f1 = {a: [] for a in arms}
    for _ in range(b):
        smp = [e for pp in (rng.choice(papers) for _ in papers) for e in byp[pp]]
        for a in arms:
            v = S.metrics(P[a], ref, smp)["f1"]
            if v == v:
                f1[a].append(v)
    out = {}
    for a in arms:
        d = sorted(f1[a])
        out[a] = {"f1_lo": round(d[int(0.025 * len(d))], 4) if d else None,
                  "f1_hi": round(d[int(0.975 * len(d)) - 1], 4) if d else None, "n_resamples": len(d), **tok[a]}
    return out


def run(out_path, arms=None, pairs=None):
    arms = {a: str(p) for a, p in (arms or ARMS).items()}
    pairs = pairs or PAIRS
    held, order, lab, src, neb_used = labels()
    subs = subsets(held, order, lab, src)
    res = {"scorer": "scale1/score_scale.py over methods_train/run1/score_run1.py", "nebius_labels_used": neb_used,
           "primary": "subset main, out_of_scope F1, r3_extract - base_on_extract", "subsets": {}}
    for name, ids in subs.items():
        ref = {e: lab[e] for e in ids}
        paper = {e: held[e]["paper"] for e in ids}
        S.reference = lambda kind, ref=ref, paper=paper: (ref, paper)   # the only change to score_run1's pipeline
        b = 10000 if name in BIG else 2000
        S.B = b
        r = S.score(name, arms, pairs)
        r["B"] = b
        r["label_source"] = {s: sum(src[e] == s for e in ids) for s in ("baseten", "nebius")}
        if name in BIG:
            for a, v in arm_ci_tokens(ref, paper, arms, b).items():
                r["arms"][a].update(v)
        res["subsets"][name] = r
        print(f"{name:14s} n={r['n_scored']:5d} out={r['n_out_of_scope']:4d} papers={r['n_papers']:4d} "
              + " ".join(f"{a}={r['arms'][a]['f1']:.3f}" for a in arms), flush=True)
    S.B = 10000
    Path(out_path).write_text(json.dumps(res, indent=1) + "\n")
    return res


def selftest():
    import tempfile
    held, order, lab, src, _ = labels()
    with tempfile.TemporaryDirectory() as d:
        perfect, flip = Path(d) / "perfect.jsonl", Path(d) / "flip.jsonl"
        perfect.write_text("".join(json.dumps({"episode_id": e, "pred": v, "new_tokens": 10}) + "\n" for e, v in lab.items()))
        flip.write_text("".join(json.dumps({"episode_id": e, "pred": "in_scope"}) + "\n" for e in lab))
        global BIG
        keep, BIG = BIG, ("main",)
        r = run(Path(d) / "o.json", {"perfect": perfect, "flip": flip}, [("perfect", "flip")])
        BIG = keep
    m = r["subsets"]["main"]
    assert m["arms"]["perfect"]["f1"] == 1.0 and m["arms"]["flip"]["tp"] == 0, m["arms"]
    assert m["pairs"]["perfect - flip"]["f1"]["lo"] > 0.9 and m["arms"]["perfect"]["mean_new_tokens"] == 10.0
    assert sum(r["subsets"]["main"]["label_source"].values()) == m["n_scored"]
    print("score_scale selftest ok; labelled claims", len(lab), "nebius used", r["nebius_labels_used"])


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        selftest()
    else:
        run(sys.argv[1] if len(sys.argv) > 1 else HERE / "SCORE_SCALE.json")
