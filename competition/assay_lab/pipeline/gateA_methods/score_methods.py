"""Scorer for the Methods-scope test (PREREG_METHODS.md). CPU only, stdlib only.
Usage:
  score_methods.py selftest                         synthetic gold on the real episode/paper structure (no labels read)
  score_methods.py selftest-real                    the same checks with the real L1 gold (after the prereg hash only)
  score_methods.py score PREDDIR OUT.json [--reasons drop_reasons.json] [--labels L1.json]
  score_methods.py dryrun PREDDIR WORKDIR            pipeline test on synthetic labels (no labels read)
Gold: L1.json verdict 'drop' -> out_of_scope (the positive class); 'ok' and 'extraction wrong' -> in_scope. L1.json must match
gateA_labels/L1.sha256.
Arms (files PREDDIR/preds_<arm>.jsonl): primary base_direct, base_extract, nem_direct, nem_extract, keyword; secondary
base_extract_qc, nem_extract_qc. A missing file or episode, or pred 'invalid', counts as WRONG on both sides (predicted the
opposite of gold).
Metrics: precision / recall / F1 for out_of_scope (F1 = 2TP / (2TP + FP + FN); precision = 0 when nothing is predicted
out_of_scope), accuracy. Paper-clustered bootstrap: 10,000 resamples of the 95 papers with replacement (seed 20261207); every
arm and every paired difference is computed on the SAME resample; a resample with no gold positives is skipped (counted).
95% CIs are the 2.5 / 97.5 percentiles. Decision rule: see decide()."""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
import random  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/gateA_methods")
import common_m as C  # noqa: E402

L1 = C.AL / "gateA_labels/L1.json"
L1_SHA = "a07c374e1b67de7005d4faf92f8ab61d0887a2c5c7b1019e67a6fb80ba77b0cd"  # gateA_labels/L1.sha256
GOLD_MAP = {"drop": True, "ok": False, "extraction wrong": False}
PRIMARY = ["base_direct", "base_extract", "nem_direct", "nem_extract", "keyword"]
SECONDARY = ["base_extract_qc", "nem_extract_qc"]
PAIRS = [("base_direct", "nem_direct"), ("base_extract", "nem_extract"), ("base_direct", "base_extract"),
         ("nem_direct", "nem_extract"), ("base_direct", "keyword"), ("base_extract", "keyword"), ("nem_direct", "keyword"),
         ("nem_extract", "keyword")]
B, SEED = 10000, 20261207
TOL = 1e-9
INCOMPLETE_INVALID = 16  # > 10% of 163 (i.e. >= 17) invalid after the retry round marks a model arm incomplete


# ------------------------------------------------------------------------------------------------ gold / preds
def load_gold(path=L1, check_sha=True):
    if check_sha:
        assert C.sha_file(path) == L1_SHA, "L1.json does not match gateA_labels/L1.sha256"
    g = {}
    for x in json.loads(Path(path).read_text()):
        g[x["episode_id"]] = GOLD_MAP[x["verdict"]]
    assert len(g) == 163 and set(g) == {e["episode_id"] for e in C.episodes()}
    return g


def load_preds(preddir, arm):
    p = Path(preddir) / f"preds_{arm}.jsonl"
    if not p.is_file():
        return None
    rows = {r["episode_id"]: r for r in C.read(p)}
    return rows


def effective(gold, rows):
    """{eid: bool predicted out_of_scope}; invalid / missing -> opposite of gold. Also returns the invalid count."""
    eff, n_inv = {}, 0
    for eid, gpos in gold.items():
        r = (rows or {}).get(eid)
        p = r.get("pred") if r else None
        if p == "out_of_scope":
            eff[eid] = True
        elif p == "in_scope":
            eff[eid] = False
        else:
            eff[eid] = not gpos
            n_inv += 1
    return eff, n_inv


# ------------------------------------------------------------------------------------------------ metrics
def counts(gold, eff, eids=None, w=None):
    tp = fp = fn = tn = 0
    for eid in (eids if eids is not None else gold):
        k = w[eid] if w else 1
        g, p = gold[eid], eff[eid]
        if g and p:
            tp += k
        elif p:
            fp += k
        elif g:
            fn += k
        else:
            tn += k
    return tp, fp, fn, tn


def metrics(tp, fp, fn, tn):
    n = tp + fp + fn + tn
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": n,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None,
            "accuracy": (tp + tn) / n if n else None}


def pct(v, q):
    v = sorted(v)
    if not v:
        return None
    k = (len(v) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def bootstrap(gold, effs, eids, extra_diffs=()):
    """effs: {arm: eff}. Paper-clustered; same resample for all arms. Returns per-arm CIs, pair-difference CIs, skipped."""
    papers = defaultdict(list)
    paper_of = {e["episode_id"]: e["axes"]["paper"] for e in C.episodes()}
    for eid in eids:
        papers[paper_of[eid]].append(eid)
    plist = sorted(papers)
    per = {a: {p: counts(gold, eff, papers[p]) for p in plist} for a, eff in effs.items()}
    gpos = {p: sum(gold[e] for e in papers[p]) for p in plist}
    rng = random.Random(SEED)
    samp = {a: defaultdict(list) for a in effs}
    diffs = {f"{a}-{b}": {"f1": [], "accuracy": []} for a, b in list(PAIRS) + list(extra_diffs) if a in effs and b in effs}
    skipped = 0
    for _ in range(B):
        draw = [plist[rng.randrange(len(plist))] for _ in plist]
        if sum(gpos[p] for p in draw) == 0:
            skipped += 1
            continue
        m = {}
        for a in effs:
            tp = fp = fn = tn = 0
            for p in draw:
                c = per[a][p]
                tp += c[0]
                fp += c[1]
                fn += c[2]
                tn += c[3]
            m[a] = metrics(tp, fp, fn, tn)
            for k in ("f1", "precision", "recall", "accuracy"):
                samp[a][k].append(m[a][k])
        for key in diffs:
            a, b = key.split("-", 1)
            for k in ("f1", "accuracy"):
                diffs[key][k].append(m[a][k] - m[b][k])
    ci = {a: {k: [pct(v, 0.025), pct(v, 0.975)] for k, v in d.items()} for a, d in samp.items()}
    dci = {key: {k: {"mean": sum(v) / len(v) if v else None, "ci95": [pct(v, 0.025), pct(v, 0.975)]} for k, v in d.items()}
           for key, d in diffs.items()}
    return ci, dci, skipped


# ------------------------------------------------------------------------------------------------ decision rule
def decide(f1, diff_ci=None, arm_ci=None, incomplete=False):
    """f1: {arm: point F1}. Written as in the brief (nothing loosened); additions marked [added].
    PROMPT-SUFFICES: |F1(base_direct) - F1(nem_direct)| <= 0.05 and F1(nem_direct) >= 0.80.
    EXTRACT+RULE-SUFFICES: |F1(best extract+rule arm) - F1(best direct arm)| <= 0.05
        (best extract+rule = max of base_extract, nem_extract; best direct = max of base_direct, nem_direct; primary rule only).
    TRAINING-ROOM: F1(nem_direct) - F1(best non-Nemotron arm) >= 0.10 (best of base_direct, base_extract, keyword), or every
        primary arm (5) has F1 < 0.65.
    OTHERWISE: none of the three holds -> report and let the owner decide.
    [added] BASE-EXCEEDS-NEMOTRON: F1(base_direct) > F1(nem_direct) + 0.05 (reported; it does not satisfy PROMPT-SUFFICES).
    [added] EXTRACT+RULE-EXCEEDS: best extract+rule F1 > best direct F1 + 0.05 (reported; it does not satisfy
        EXTRACT+RULE-SUFFICES).
    [added] FRAGILE(label): the paired-bootstrap 95% CI of the deciding quantity (arms fixed by the point estimates) contains
        the threshold.
    [added] INCOMPLETE: a model arm has > 10% invalid predictions after the retry round, or any budget-stop row.
    Several labels can hold at once; all are reported. Comparisons use values rounded to 6 decimals."""
    r = {a: round(v, 6) for a, v in f1.items()}
    bd = max(("base_direct", "nem_direct"), key=lambda a: (r[a], a == "nem_direct"))
    be = max(("base_extract", "nem_extract"), key=lambda a: (r[a], a == "nem_extract"))
    bn = max(("base_direct", "base_extract", "keyword"), key=lambda a: r[a])
    d_prompt = round(r["base_direct"] - r["nem_direct"], 6)
    d_ext = round(r[be] - r[bd], 6)
    d_room = round(r["nem_direct"] - r[bn], 6)
    labels = []
    if abs(d_prompt) <= 0.05 + TOL and r["nem_direct"] >= 0.80 - TOL:
        labels.append("PROMPT-SUFFICES")
    if abs(d_ext) <= 0.05 + TOL:
        labels.append("EXTRACT+RULE-SUFFICES")
    if d_room >= 0.10 - TOL or all(r[a] < 0.65 for a in PRIMARY):
        labels.append("TRAINING-ROOM")
    if not labels:
        labels.append("OTHERWISE")
    if d_prompt > 0.05 + TOL:
        labels.append("BASE-EXCEEDS-NEMOTRON")
    if d_ext > 0.05 + TOL:
        labels.append("EXTRACT+RULE-EXCEEDS")
    fragile = {}
    if diff_ci is not None and arm_ci is not None:
        def contains(ci, t):
            return ci and ci[0] is not None and ci[0] <= t <= ci[1]
        dp = diff_ci.get("base_direct-nem_direct", {}).get("f1", {}).get("ci95")
        fragile["PROMPT-SUFFICES"] = bool(contains(dp, 0.05) or contains(dp, -0.05) or contains(arm_ci["nem_direct"]["f1"], 0.80))
        de = diff_ci.get(f"{be}-{bd}", {}).get("f1", {}).get("ci95")
        fragile["EXTRACT+RULE-SUFFICES"] = bool(contains(de, 0.05) or contains(de, -0.05))
        dr = diff_ci.get(f"nem_direct-{bn}", {}).get("f1", {}).get("ci95")
        fragile["TRAINING-ROOM"] = bool(contains(dr, 0.10) or any(contains(arm_ci[a]["f1"], 0.65) for a in PRIMARY))
    if incomplete:
        labels.append("INCOMPLETE")
    return {"labels": labels, "best_direct": bd, "best_extract": be, "best_non_nemotron": bn,
            "d_base_minus_nem_direct": d_prompt, "d_best_extract_minus_best_direct": d_ext,
            "d_nem_direct_minus_best_non_nem": d_room, "fragile": fragile,
            "caveat": "Labels come from a model reader (Claude, frozen rubric). A frontier model given a rubric of the same family is "
                      "close to the label source, so Nemotron-direct F1 measures agreement with that reader, not truth."}


# ------------------------------------------------------------------------------------------------ scoring
def score(preddir, out, reasons_path=None, labels_path=L1, check_sha=True):
    gold = load_gold(labels_path, check_sha)
    eids = sorted(gold)
    arms = [a for a in PRIMARY + SECONDARY]
    rows = {a: load_preds(preddir, a) for a in arms}
    effs, inv = {}, {}
    for a in arms:
        if rows[a] is None and a in SECONDARY:
            continue
        effs[a], inv[a] = effective(gold, rows[a])
    point = {a: dict(metrics(*counts(gold, effs[a])), invalid=inv[a], file_present=rows[a] is not None) for a in effs}
    # decision-related differences need the chosen arms' pair in the bootstrap
    f1 = {a: point[a]["f1"] for a in PRIMARY}
    pre = decide(f1)
    extra = [(pre["best_extract"], pre["best_direct"]), ("nem_direct", pre["best_non_nemotron"])]
    ci, dci, skipped = bootstrap(gold, effs, eids, extra_diffs=extra)
    budget = 0
    for m in ("base", "nem"):
        ex = Path(preddir) / f"exec_{m}.json"
        if ex.is_file():
            budget += json.loads(ex.read_text()).get("budget_stop_rows", 0)
    incomplete = budget > 0 or any(inv[a] > INCOMPLETE_INVALID for a in PRIMARY if a != "keyword") or \
        any(not point[a]["file_present"] for a in PRIMARY)
    dec = decide(f1, dci, ci, incomplete)
    res = {"gold": {"n": len(gold), "out_of_scope": sum(gold.values()), "in_scope": len(gold) - sum(gold.values())},
           "arms": {a: dict(point[a], ci95=ci[a]) for a in effs}, "paired_differences": dci, "bootstrap_skipped": skipped,
           "bootstrap": {"B": B, "seed": SEED, "cluster": "paper"}, "budget_stop_rows": budget, "decision": dec}
    # sensitivity: invalid counted as in_scope; attempt-1 only
    sens = {}
    for a in effs:
        if rows[a] is None:
            continue
        e_in = {eid: (rows[a].get(eid, {}).get("pred") == "out_of_scope") for eid in eids}
        a1 = {}
        for eid in eids:
            r = rows[a].get(eid, {})
            a1[eid] = (not gold[eid]) if (r.get("pred") not in ("in_scope", "out_of_scope") or r.get("attempt_used") == 2) \
                else r["pred"] == "out_of_scope"
        sens[a] = {"invalid_as_in_scope": metrics(*counts(gold, e_in)), "attempt1_only": metrics(*counts(gold, a1))}
    res["sensitivity"] = sens
    # quote verbatim rates (descriptive)
    qv = {}
    for a in effs:
        if rows[a] is None or a == "keyword":
            continue
        vals = []
        for r in rows[a].values():
            q = r.get("quote_verbatim")
            if isinstance(q, dict):
                vals += [v for v in q.values() if v is not None]
            elif q is not None:
                vals.append(q)
        qv[a] = {"n_quotes": len(vals), "verbatim": sum(bool(v) for v in vals),
                 "rate": (sum(bool(v) for v in vals) / len(vals)) if vals else None}
    res["quote_verbatim"] = qv
    # drop-reason breakdown, scope-only secondary, coverage ceiling (post-hash reasons file)
    if reasons_path:
        R = json.loads(Path(reasons_path).read_text())["items"]
        assert set(R) == {e for e in eids if gold[e]}, "reasons file must cover exactly the drops"
        by = defaultdict(list)
        for eid, x in R.items():
            by[x["category"]].append(eid)
        brk = {}
        for cat, es in sorted(by.items()):
            brk[cat] = {"n": len(es), "scope_category": R[es[0]]["scope_category"], "caught": {}}
            for a in effs:
                brk[cat]["caught"][a] = sum(effs[a][e] for e in es)
                if a.endswith("direct") and rows[a] is not None:
                    exp = R[es[0]].get("expected_code")
                    brk[cat].setdefault("direct_reason_match", {})[a] = sum(
                        1 for e in es if exp and rows[a].get(e, {}).get("reasons") == [exp])
        res["drop_reason_breakdown"] = brk
        ew = [x["episode_id"] for x in json.loads(Path(labels_path).read_text()) if x["verdict"] == "extraction wrong"]
        res["extraction_wrong_flagged"] = {a: sum(effs[a][e] for e in ew) for a in effs}
        res["extraction_wrong_n"] = len(ew)
        keep = [e for e in eids if not gold[e] or R[e]["scope_category"]]
        ci2, dci2, sk2 = bootstrap(gold, effs, keep, extra_diffs=extra)
        p2 = {a: metrics(*counts(gold, effs[a], keep)) for a in effs}
        res["secondary_scope_drops_only"] = {"n": len(keep), "positives": sum(gold[e] for e in keep),
                                             "arms": {a: dict(p2[a], ci95=ci2[a]) for a in effs},
                                             "paired_differences": dci2, "bootstrap_skipped": sk2,
                                             "decision_descriptive": decide({a: p2[a]["f1"] for a in PRIMARY})}
        cov = Counter(x["evidence_in_selection"] for x in R.values())
        yes = [e for e, x in R.items() if x["evidence_in_selection"] == "yes"]
        res["coverage_ceiling"] = {"counts": dict(cov), "recall_on_evidence_in_selection": {
            a: {"caught": sum(effs[a][e] for e in yes), "n": len(yes)} for a in effs}}
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"arms": {a: {k: res["arms"][a][k] for k in ("f1", "precision", "recall", "accuracy", "invalid")}
                               for a in res["arms"]}, "decision": dec["labels"], "fragile": dec["fragile"]}, indent=1))
    return res


# ------------------------------------------------------------------------------------------------ self-tests
def _check(gold, tag):
    eids = sorted(gold)
    P = sum(gold.values())
    N = len(gold) - P
    near = lambda a, b: a is not None and abs(a - b) < 1e-12  # noqa: E731
    perfect = {e: gold[e] for e in eids}
    m = metrics(*counts(gold, perfect))
    assert near(m["f1"], 1) and near(m["precision"], 1) and near(m["recall"], 1) and near(m["accuracy"], 1), m
    allin = {e: False for e in eids}
    m = metrics(*counts(gold, allin))
    assert m["f1"] == 0 and m["precision"] == 0 and m["recall"] == 0 and near(m["accuracy"], N / (P + N)), m
    allout = {e: True for e in eids}
    m = metrics(*counts(gold, allout))
    assert near(m["precision"], P / (P + N)) and near(m["recall"], 1) and near(m["f1"], 2 * P / (2 * P + N)) and \
        near(m["accuracy"], P / (P + N)), m
    inv, n_inv = effective(gold, {e: {"pred": "invalid"} for e in eids})
    m = metrics(*counts(gold, inv))
    assert n_inv == len(eids) and m["f1"] == 0 and m["accuracy"] == 0, m
    miss, n_miss = effective(gold, None)
    assert n_miss == len(eids) and metrics(*counts(gold, miss))["accuracy"] == 0
    global B
    b0, B = B, 400
    try:
        ci, dci, sk = bootstrap(gold, {"base_direct": perfect, "nem_direct": allin, "keyword": allout}, eids)
    finally:
        B = b0
    assert ci["base_direct"]["f1"] == [1.0, 1.0] and ci["nem_direct"]["f1"] == [0.0, 0.0], ci
    assert dci["base_direct-nem_direct"]["f1"]["ci95"] == [1.0, 1.0]
    lo, hi = ci["keyword"]["f1"]
    assert lo <= 2 * P / (2 * P + N) <= hi
    print(f"selftest[{tag}] ok: P={P} N={N}; all-out F1={2 * P / (2 * P + N):.4f}; bootstrap skipped={sk}")


def _decision_tests():
    t = lambda **k: decide(dict({"base_direct": 0, "base_extract": 0, "nem_direct": 0, "nem_extract": 0, "keyword": 0}, **k))["labels"]  # noqa: E731,E501
    assert t(base_direct=0.80, nem_direct=0.84, base_extract=0.5, nem_extract=0.5, keyword=0.3) == ["PROMPT-SUFFICES"]
    assert t(base_direct=0.79, nem_direct=0.84, base_extract=0.81, nem_extract=0.5, keyword=0.3) == ["PROMPT-SUFFICES", "EXTRACT+RULE-SUFFICES"]
    assert t(base_direct=0.60, nem_direct=0.85, base_extract=0.62, nem_extract=0.70, keyword=0.4) == ["TRAINING-ROOM"]
    assert t(base_direct=0.60, nem_direct=0.64, base_extract=0.50, nem_extract=0.40, keyword=0.4) == ["TRAINING-ROOM"]
    assert t(base_direct=0.70, nem_direct=0.78, base_extract=0.50, nem_extract=0.60, keyword=0.4) == ["OTHERWISE"]
    assert t(base_direct=0.90, nem_direct=0.82, base_extract=0.50, nem_extract=0.60, keyword=0.4) == ["OTHERWISE", "BASE-EXCEEDS-NEMOTRON"]
    assert t(base_direct=0.60, nem_direct=0.66, base_extract=0.75, nem_extract=0.60, keyword=0.4) == ["OTHERWISE", "EXTRACT+RULE-EXCEEDS"]
    # boundary: exactly 0.05 counts as within, exactly 0.10 counts as >= (float noise tolerated)
    assert "PROMPT-SUFFICES" in t(base_direct=0.80, nem_direct=0.85, base_extract=0, nem_extract=0, keyword=0)
    assert "TRAINING-ROOM" in t(base_direct=0.70, nem_direct=0.80, base_extract=0.1, nem_extract=0.1, keyword=0.1)
    print("decision-rule tests ok")


def selftest(real=False):
    eids = sorted(e["episode_id"] for e in C.episodes())
    if real:
        gold = load_gold()
        assert sum(gold.values()) == 43
        _check(gold, "real L1")
    else:
        rng = random.Random(1)
        pos = set(rng.sample(eids, 43))
        _check({e: e in pos for e in eids}, "synthetic 43/120")
        _check({e: e in set(eids[:5]) for e in eids}, "synthetic 5/158")
    _decision_tests()


def dryrun(preddir, workdir):
    """Pipeline test on SYNTHETIC labels (random 43 drop / 6 extraction wrong / 114 ok, synthetic reasons); no real labels read."""
    eids = sorted(e["episode_id"] for e in C.episodes())
    rng = random.Random(7)
    sh = eids[:]
    rng.shuffle(sh)
    lab = [{"episode_id": e, "verdict": "drop" if i < 43 else "extraction wrong" if i < 49 else "ok"} for i, e in enumerate(sh)]
    lp = Path(workdir) / "SYNTHETIC_L1.json"
    lp.write_text(json.dumps(lab))
    cats = ["exposure", "readout", "derived", "cited", "grounding"]
    items = {x["episode_id"]: {"audit_reason": "synthetic", "category": cats[i % 5], "scope_category": cats[i % 5] != "grounding",
                               "expected_code": None, "evidence_in_selection": ["yes", "no", "unclear"][i % 3]}
             for i, x in enumerate(l for l in lab if l["verdict"] == "drop")}
    rp = Path(workdir) / "SYNTHETIC_reasons.json"
    rp.write_text(json.dumps({"items": items}))
    return score(preddir, Path(workdir) / "SYNTHETIC_score.json", rp, lp, check_sha=False)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 3 and a[0] == "dryrun":
        dryrun(a[1], a[2])
    elif a == ["selftest"]:
        selftest(False)
    elif a == ["selftest-real"]:
        selftest(True)
    elif len(a) >= 3 and a[0] == "score":
        rp = a[a.index("--reasons") + 1] if "--reasons" in a else None
        lp = a[a.index("--labels") + 1] if "--labels" in a else L1
        score(a[1], a[2], rp, lp)
    else:
        raise SystemExit(__doc__)
