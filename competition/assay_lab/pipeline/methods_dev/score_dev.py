"""Scorer for the dev prompt test (PREREG_DEV.md sections 5-7). CPU only, stdlib only. Reads no hidden labels: the reference is
the Nemotron-3-Ultra TEACHER label built here from the teacher's own two arms.
Usage:
  score_dev.py selftest                      synthetic teacher/arm predictions on the real dev paper structure
  score_dev.py score OUT.json                preds_dev/ (primary) and, if present, preds_ext/ (opt-in secondary: pool + ext)
  score_dev.py dryrun PREDDIR OUT.json [EXTDIR]   the same scoring on dry-run prediction folders (dryrun_dev.py)
Teacher label per claim: out_of_scope if nem_direct and nem_extract both say out_of_scope; in_scope if both say in_scope;
'teacher_uncertain' if they disagree; 'teacher_missing' if either is invalid / missing / budget-stopped. Only teacher-certain
claims are scored; the other two groups are counted and reported separately.
Arms: primary base_direct, base_extract, base_bind; secondary base_extract_qc, base_bind_qc. An invalid or missing prediction
counts as WRONG on both sides (the opposite of the teacher label).
Metrics (out_of_scope is the positive class): precision (0 when nothing is predicted out), recall, F1 = 2TP/(2TP+FP+FN), the FP
count, accuracy. Teacher-agreement ceiling = F1 between nem_direct and nem_extract on ALL claims where both are valid
(2a / (2a + b + c), a = both out, b and c = the two kinds of disagreement; symmetric in the two arms).
Bootstrap: paper-clustered, B resamples of the dev papers with replacement (common_dev.BOOT_SEED); every quantity computed on
the SAME resample; a resample with no teacher-certain positive is skipped and counted; 95% CI = 2.5 / 97.5 percentiles.
Decision rule: decide()."""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
import random  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/methods_dev")
import common_dev as D  # noqa: E402

PRIMARY = ["base_direct", "base_extract", "base_bind"]
SECONDARY = ["base_extract_qc", "base_bind_qc"]
TEACHER = ["nem_direct", "nem_extract"]
PAIRS = [("base_bind", "base_extract"), ("base_bind", "base_direct"), ("base_extract", "base_direct")]
TOL = 1e-9
WITHIN = 0.05        # PROMPT-FIXES-BINDING (a): |F1_bind - ceiling| <= 0.05
FP_CUT = 0.5         # PROMPT-FIXES-BINDING (b): FP_bind <= 0.5 x FP_extract ...
FP_MIN = 5           # ... evaluable only when FP_extract >= 5 (added; tightens)
REC_TOL = 0.05       # ... and |recall_bind - recall_extract| <= 0.05
GAP_DIFF = 0.05      # GAP-PERSISTS (a): F1_bind - F1_extract < 0.05
GAP_CEIL = 0.10      # GAP-PERSISTS (b): ceiling - F1_bind >= 0.10
UNDER_POS, UNDER_N = 20, 100           # UNDERPOWERED: teacher-certain positives < 20 or teacher-certain claims < 100
INCOMPLETE_FRAC = 0.10                 # INCOMPLETE: > 10% invalid in a primary arm, or > 10% teacher-missing
TEACHER_WEAK_FRAC = 0.25               # TEACHER-WEAK: teacher-uncertain + teacher-missing > 25% of claims
CAVEATS = [
    "The reference is the TEACHER (Nemotron-3-Ultra running the frozen direct and extract prompts), not a human or Claude audit "
    "label. Every F1 here is agreement with that teacher.",
    "Teacher-uncertain claims (the two teacher arms disagree) are excluded. They are likely the hardest claims, including "
    "binding cases, so dev F1 is measured on easier claims than the test set's.",
    "base_extract shares its prompt with one teacher arm and base_direct with the other; base_bind shares neither. This framing "
    "advantage works against bind.",
    "The ceiling is computed on ALL claims with both teacher arms valid; bind's F1 is computed on the teacher-certain subset. The "
    "two are not on the same items, so bind can exceed the ceiling.",
    "The dev set is small (see n and UNDERPOWERED). Decisions are point estimates; read them with the CIs.",
]


# ------------------------------------------------------------------------------------------------ inputs
def load_dir(d):
    d = Path(d)
    preds = {}
    for a in PRIMARY + SECONDARY + TEACHER:
        p = d / f"preds_{a}.jsonl"
        preds[a] = {r["episode_id"]: r for r in D.read(p)} if p.is_file() else None
    ex = {}
    for m in ("base", "nem"):
        p = d / f"exec_{m}.json"
        ex[m] = json.loads(p.read_text()) if p.is_file() else None
    return preds, ex


def pred_of(rows, e):
    r = (rows or {}).get(e)
    p = r.get("pred") if r else None
    return p if p in ("in_scope", "out_of_scope") else None


# ------------------------------------------------------------------------------------------------ teacher, metrics
def teacher(preds, eids):
    lab = {}
    for e in eids:
        a, b = pred_of(preds.get("nem_direct"), e), pred_of(preds.get("nem_extract"), e)
        lab[e] = "teacher_missing" if a is None or b is None else a if a == b else "teacher_uncertain"
    return lab, Counter(lab.values())


def effective(gold, rows, eids):
    eff, n_inv = {}, 0
    for e in eids:
        p = pred_of(rows, e)
        if p is None:
            eff[e] = not gold[e]
            n_inv += 1
        else:
            eff[e] = p == "out_of_scope"
    return eff, n_inv


def counts(gold, eff, eids, w=None):
    tp = fp = fn = tn = 0
    for e in eids:
        k = w[e] if w else 1
        g, p = gold[e], eff[e]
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


def agree_counts(preds, eids):
    a = b = c = d = 0
    for e in eids:
        x, y = pred_of(preds.get("nem_direct"), e), pred_of(preds.get("nem_extract"), e)
        if x is None or y is None:
            continue
        if x == "out_of_scope" and y == "out_of_scope":
            a += 1
        elif x == "out_of_scope":
            b += 1
        elif y == "out_of_scope":
            c += 1
        else:
            d += 1
    return a, b, c, d


def agree_stats(a, b, c, d):
    n = a + b + c + d
    f1 = 2 * a / (2 * a + b + c) if (2 * a + b + c) else None
    po = (a + d) / n if n else None
    pe = (((a + b) * (a + c) + (c + d) * (b + d)) / (n * n)) if n else None
    kappa = (po - pe) / (1 - pe) if n and pe is not None and pe < 1 else None
    return {"both_out": a, "direct_out_extract_in": b, "direct_in_extract_out": c, "both_in": d, "n_both_valid": n,
            "ceiling_f1": f1, "raw_agreement": po, "cohen_kappa": kappa}


def r6(x):
    return None if x is None else round(x, 6)


# ------------------------------------------------------------------------------------------------ bootstrap
def pct(v, q):
    v = sorted(v)
    if not v:
        return None
    k = (len(v) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def bootstrap(preds, eids, paper_of, E, gold, effs, B=D.BOOT_B, seed=D.BOOT_SEED):
    papers = defaultdict(list)
    for e in eids:
        papers[paper_of[e]].append(e)
    plist = sorted(papers)
    Es = set(E)
    pc = {a: {p: counts(gold, eff, [e for e in papers[p] if e in Es]) for p in plist} for a, eff in effs.items()}
    ac = {p: agree_counts(preds, papers[p]) for p in plist}
    gpos = {p: sum(gold[e] for e in papers[p] if e in Es) for p in plist}
    rng = random.Random(seed)
    samp = defaultdict(list)
    skipped = 0
    for _ in range(B):
        w = Counter(rng.choice(plist) for _ in plist)
        if sum(gpos[p] * k for p, k in w.items()) == 0:
            skipped += 1
            continue
        m = {}
        for a in effs:
            t = [sum(pc[a][p][i] * k for p, k in w.items()) for i in range(4)]
            m[a] = metrics(*t)
            samp[f"f1|{a}"].append(m[a]["f1"])
        ag = [sum(ac[p][i] * k for p, k in w.items()) for i in range(4)]
        ce = agree_stats(*ag)["ceiling_f1"]
        samp["ceiling"].append(ce)
        for a, b in PAIRS:
            if a in m and b in m and m[a]["f1"] is not None and m[b]["f1"] is not None:
                samp[f"diff_f1|{a}-{b}"].append(m[a]["f1"] - m[b]["f1"])
        if "base_bind" in m:
            fb = m["base_bind"]["f1"]
            if fb is not None and ce is not None:
                samp["bind_minus_ceiling"].append(fb - ce)
                samp["ceiling_minus_bind"].append(ce - fb)
            if "base_extract" in m:
                if m["base_extract"]["fp"] > 0:
                    samp["fp_ratio_bind_over_extract"].append(m["base_bind"]["fp"] / m["base_extract"]["fp"])
                if m["base_bind"]["recall"] is not None and m["base_extract"]["recall"] is not None:
                    samp["recall_diff_bind-extract"].append(m["base_bind"]["recall"] - m["base_extract"]["recall"])
    ci = {}
    for k, v in samp.items():
        vv = [x for x in v if x is not None]
        ci[k] = {"lo": r6(pct(vv, 0.025)), "hi": r6(pct(vv, 0.975)), "n": len(vv), "n_undefined": len(v) - len(vv)}
    return {"B": B, "seed": seed, "papers": len(plist), "skipped_no_positive": skipped, "ci": ci}


# ------------------------------------------------------------------------------------------------ decision rule
def contains(ci, t):
    return ci is not None and ci.get("lo") is not None and ci["lo"] - TOL <= t <= ci["hi"] + TOL


def decide(q, ci=None, flags=None):
    """q: point estimates {f1_bind, f1_extract, f1_direct, ceiling, fp_bind, fp_extract, rec_bind, rec_extract}, rounded to 6
    decimals here. ci: bootstrap CIs (bootstrap()['ci']). flags: {n_eval, n_pos, incomplete_reasons, teacher_weak}.
    Returns {labels, branches, fragile, ...}. All labels that hold are reported."""
    ci = ci or {}
    flags = flags or {}
    q = {k: r6(v) if isinstance(v, float) else v for k, v in q.items()}
    fb, fe, c = q.get("f1_bind"), q.get("f1_extract"), q.get("ceiling")
    fpb, fpe, rb, re_ = q.get("fp_bind"), q.get("fp_extract"), q.get("rec_bind"), q.get("rec_extract")
    br = {
        "PFB_a_within_ceiling": fb is not None and c is not None and abs(fb - c) <= WITHIN + TOL,
        "PFB_b_fp_cut": (fpe is not None and fpb is not None and fpe >= FP_MIN and fpb <= FP_CUT * fpe + TOL
                         and rb is not None and re_ is not None and abs(rb - re_) <= REC_TOL + TOL),
        "GAP_a_small_gain": fb is not None and fe is not None and (fb - fe) < GAP_DIFF - TOL,
        "GAP_b_below_ceiling": fb is not None and c is not None and (c - fb) >= GAP_CEIL - TOL,
    }
    frag = {
        "PFB_a_within_ceiling": contains(ci.get("bind_minus_ceiling"), -WITHIN) or contains(ci.get("bind_minus_ceiling"), WITHIN),
        "PFB_b_fp_cut": (contains(ci.get("fp_ratio_bind_over_extract"), FP_CUT)
                         or contains(ci.get("recall_diff_bind-extract"), -REC_TOL)
                         or contains(ci.get("recall_diff_bind-extract"), REC_TOL)),
        "GAP_a_small_gain": contains(ci.get("diff_f1|base_bind-base_extract"), GAP_DIFF),
        "GAP_b_below_ceiling": contains(ci.get("ceiling_minus_bind"), GAP_CEIL),
    }
    labels = []
    pfb = br["PFB_a_within_ceiling"] or br["PFB_b_fp_cut"]
    gap = br["GAP_a_small_gain"] or br["GAP_b_below_ceiling"]
    if pfb:
        labels.append("PROMPT-FIXES-BINDING")
    if gap:
        labels.append("GAP-PERSISTS")
    if pfb and gap:
        labels.append("MIXED")
    if not pfb and not gap:
        labels.append("REPORT")
    if fb is None:
        labels.append("UNDEFINED-F1")
    fragile = []
    for lab, keys in (("PROMPT-FIXES-BINDING", ["PFB_a_within_ceiling", "PFB_b_fp_cut"]),
                      ("GAP-PERSISTS", ["GAP_a_small_gain", "GAP_b_below_ceiling"])):
        held = [k for k in keys if br[k]]
        if held and all(frag[k] for k in held):  # fragile only if every branch that holds is fragile
            fragile.append(f"FRAGILE({lab})")
    labels += fragile
    if fb is not None and c is not None and fb > c + WITHIN + TOL:
        labels.append("BIND-EXCEEDS-CEILING")
    if fb is not None and fe is not None and fb < fe - WITHIN - TOL:
        labels.append("BIND-BELOW-EXTRACT")
    if (fpe is not None and fpb is not None and fpe >= FP_MIN and fpb <= FP_CUT * fpe + TOL and rb is not None
            and re_ is not None and rb > re_ + REC_TOL + TOL):
        labels.append("FP-CUT-WITH-RECALL-GAIN")
    if flags.get("n_pos") is not None and (flags["n_pos"] < UNDER_POS or flags.get("n_eval", 0) < UNDER_N):
        labels.append("UNDERPOWERED")
    if flags.get("incomplete_reasons"):
        labels.append("INCOMPLETE")
    if flags.get("teacher_weak"):
        labels.append("TEACHER-WEAK")
    return {"labels": labels, "branches": br, "branch_ci_contains_threshold": frag, "point": q,
            "thresholds": {"WITHIN": WITHIN, "FP_CUT": FP_CUT, "FP_MIN": FP_MIN, "REC_TOL": REC_TOL, "GAP_DIFF": GAP_DIFF,
                           "GAP_CEIL": GAP_CEIL, "UNDER_POS": UNDER_POS, "UNDER_N": UNDER_N}}


# ------------------------------------------------------------------------------------------------ scoring
def quote_rates(rows):
    if not rows:
        return None
    out = {}
    per = defaultdict(Counter)
    for r in rows.values():
        for f, v in (r.get("quote_verbatim") or {}).items() if isinstance(r.get("quote_verbatim"), dict) else []:
            per[f]["verbatim" if v is True else "not_verbatim" if v is False else "empty"] += 1
        if isinstance(r.get("quote_verbatim"), bool) or (r.get("quote_verbatim") is None and "quote" in r):
            v = r.get("quote_verbatim")
            per["quote"]["verbatim" if v is True else "not_verbatim" if v is False else "empty"] += 1
        if "experiment_present" in r:
            per["experiment"]["present" if r["experiment_present"] else "absent"] += 1
            v = r.get("experiment_quote_verbatim")
            per["experiment_quote"]["verbatim" if v is True else "not_verbatim" if v is False else "empty"] += 1
    tot = Counter()
    for f, c in per.items():
        q = c["verbatim"] + c["not_verbatim"]
        out[f] = dict(c, verbatim_rate=(c["verbatim"] / q) if q else None)
        if f not in ("experiment", "experiment_quote", "quote"):
            tot.update(c)
    q = tot["verbatim"] + tot["not_verbatim"]
    out["_all_fields"] = dict(tot, verbatim_rate=(tot["verbatim"] / q) if q else None)
    # quotes behind a rule-failing value (the ones that decide out_of_scope)
    dec = Counter()
    for r in rows.values():
        reasons = set(r.get("reasons") or [])
        if not reasons or r.get("pred") != "out_of_scope" or not isinstance(r.get("quote_verbatim"), dict):
            continue
        fmap = {"exposure_out_of_range": "exposure_hours", "readout_not_growth": "readout", "not_2d_culture": "assay_format",
                "modified_or_derived_line": "cell_modification", "not_single_agent": "treatment",
                "cited_not_measured": "data_origin"}
        for rc in reasons:
            v = r["quote_verbatim"].get(fmap.get(rc, ""))
            dec["verbatim" if v is True else "not_verbatim" if v is False else "empty"] += 1
    qd = dec["verbatim"] + dec["not_verbatim"]
    out["_deciding_fields"] = dict(dec, verbatim_rate=(dec["verbatim"] / qd) if qd else None)
    return out


def score_set(preds, ex, eids, paper_of, B=D.BOOT_B):
    n = len(eids)
    lab, status = teacher(preds, eids)
    E = [e for e in eids if lab[e] in ("in_scope", "out_of_scope")]
    gold = {e: lab[e] == "out_of_scope" for e in E}
    arms, effs = {}, {}
    for a in PRIMARY + SECONDARY:
        rows = preds.get(a)
        eff, n_inv = effective(gold, rows, E)
        effs[a] = eff
        m = metrics(*counts(gold, eff, E))
        m.update(file_present=rows is not None, invalid_on_eval=n_inv,
                 invalid_all=sum(pred_of(rows, e) is None for e in eids),
                 predicted_out_all=sum(pred_of(rows, e) == "out_of_scope" for e in eids))
        arms[a] = m
    ag = agree_stats(*agree_counts(preds, eids))
    boot = bootstrap(preds, eids, paper_of, E, gold, effs, B=B) if E and any(gold.values()) else None
    n_pos = sum(gold.values())
    inc = []
    for a in PRIMARY:
        if preds.get(a) is None:
            inc.append(f"{a}: prediction file missing")
        elif arms[a]["invalid_all"] > INCOMPLETE_FRAC * n:
            inc.append(f"{a}: {arms[a]['invalid_all']}/{n} invalid (> 10%)")
    for a in TEACHER:
        if preds.get(a) is None:
            inc.append(f"{a}: teacher prediction file missing")
    if status["teacher_missing"] > INCOMPLETE_FRAC * n:
        inc.append(f"teacher_missing {status['teacher_missing']}/{n} (> 10%)")
    for m in ("base", "nem"):
        if ex and ex.get(m) and ex[m].get("budget_stop_unresolved"):
            inc.append(f"{m}: {ex[m]['budget_stop_unresolved']} budget-stop rows unresolved")
    if n_pos == 0:
        inc.append("no teacher-certain positive")
    weak = (status["teacher_uncertain"] + status["teacher_missing"]) > TEACHER_WEAK_FRAC * n
    q = {"f1_bind": arms["base_bind"]["f1"], "f1_extract": arms["base_extract"]["f1"], "f1_direct": arms["base_direct"]["f1"],
         "ceiling": ag["ceiling_f1"], "fp_bind": arms["base_bind"]["fp"], "fp_extract": arms["base_extract"]["fp"],
         "rec_bind": arms["base_bind"]["recall"], "rec_extract": arms["base_extract"]["recall"]}
    dec = decide(q, boot["ci"] if boot else None, {"n_eval": len(E), "n_pos": n_pos, "incomplete_reasons": inc, "teacher_weak": weak})
    # secondary: each base arm against each teacher arm alone (all claims where that teacher arm is valid)
    vs_single = {}
    for t in TEACHER:
        Et = [e for e in eids if pred_of(preds.get(t), e) is not None]
        gt = {e: pred_of(preds.get(t), e) == "out_of_scope" for e in Et}
        for a in PRIMARY:
            eff, _ = effective(gt, preds.get(a), Et)
            vs_single[f"{a}_vs_{t}"] = metrics(*counts(gt, eff, Et))
    # secondary: sensitivity (invalid -> in_scope; attempt 1 only)
    sens = {}
    for a in PRIMARY:
        rows = preds.get(a) or {}
        e1 = {e: pred_of(rows, e) == "out_of_scope" for e in E}
        sens[f"{a}_invalid_as_in"] = metrics(*counts(gold, e1, E))
        e2 = {e: (pred_of(rows, e) == "out_of_scope") if (rows.get(e) or {}).get("attempt_used") == 1 else not gold[e] for e in E}
        sens[f"{a}_attempt1_only"] = metrics(*counts(gold, e2, E))
    reasons = {}
    for t in TEACHER:
        rows = preds.get(t) or {}
        reasons[f"{t}_reasons_on_teacher_positives"] = dict(Counter(rc for e in E if gold[e] for rc in (rows.get(e) or {}).get("reasons", [])))
    for a in PRIMARY:
        rows = preds.get(a) or {}
        reasons[f"{a}_reasons_on_FP"] = dict(Counter(rc for e in E if not gold[e] and effs[a][e] and pred_of(rows, e)
                                                     for rc in (rows.get(e) or {}).get("reasons", [])))
    return {"n_claims": n, "n_papers": len({paper_of[e] for e in eids}), "teacher_status": dict(status),
            "n_teacher_certain": len(E), "n_teacher_positive": n_pos, "arms": arms, "teacher_agreement": ag,
            "bootstrap": boot, "decision": dec, "incomplete_reasons": inc, "teacher_weak": weak,
            "secondary": {"vs_single_teacher_arm": vs_single, "sensitivity": sens, "reasons": reasons,
                          "quote_verbatim": {a: quote_rates(preds.get(a)) for a in ["nem_direct", "nem_extract"] + PRIMARY}}}


def eids_papers(subsets):
    eids, paper_of = [], {}
    for s in subsets:
        for r in D.read(D.HERE / f"inputs_{s}.jsonl"):
            eids.append(r["dev_id"])
            paper_of[r["dev_id"]] = r["paper"]
    return eids, paper_of


def merge(a, b):
    out = {}
    for k in set(a) | set(b):
        x, y = a.get(k), b.get(k)
        out[k] = None if x is None and y is None else dict(x or {}, **(y or {}))
    return out


def score(out, preddir=None, extdir=None, B=D.BOOT_B):
    pd = Path(preddir) if preddir else D.HERE / "preds_dev"
    preds, ex = load_dir(pd)
    eids, paper_of = eids_papers(["dev"])
    res = {"primary_dev": score_set(preds, ex, eids, paper_of, B=B), "caveats": CAVEATS, "preddir": str(pd)}
    pe = Path(extdir) if extdir else (D.HERE / "preds_ext" if preddir is None else None)
    if pe is not None and pe.is_dir():
        p2, ex2 = load_dir(pe)
        e2, po2 = eids_papers(["dev", "ext"])
        exm = {m: {"budget_stop_unresolved": sum((x.get(m) or {}).get("budget_stop_unresolved", 0) for x in (ex, ex2))}
               for m in ("base", "nem")}
        res["secondary_pool_plus_ext"] = score_set(merge(preds, p2), exm, e2, {**paper_of, **po2}, B=B)
        res["secondary_pool_plus_ext"]["note"] = "opt-in secondary; never changes the primary decision"
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    p = res["primary_dev"]
    print(json.dumps({"labels": p["decision"]["labels"], "point": p["decision"]["point"], "teacher_status": p["teacher_status"],
                      "n_teacher_certain": p["n_teacher_certain"], "n_teacher_positive": p["n_teacher_positive"],
                      "incomplete": p["incomplete_reasons"]}, indent=1))
    return res


# ------------------------------------------------------------------------------------------------ self-test
def _close(x, y):
    return x is not None and y is not None and abs(x - y) < 1e-9


def selftest():
    eids, paper_of = eids_papers(["dev"])
    rng = random.Random(7)
    nd, ne = {}, {}
    for i, e in enumerate(eids):
        a = "out_of_scope" if rng.random() < 0.35 else "in_scope"
        b = a if rng.random() < 0.85 else ("in_scope" if a == "out_of_scope" else "out_of_scope")
        nd[e] = {"episode_id": e, "pred": "invalid" if i in (3, 17) else a, "reasons": []}
        ne[e] = {"episode_id": e, "pred": b, "reasons": []}
    base = {"nem_direct": nd, "nem_extract": ne}
    lab, st = teacher(base, eids)
    assert st["teacher_missing"] == 2 and sum(st.values()) == len(eids)
    E = [e for e in eids if lab[e] in ("in_scope", "out_of_scope")]
    P = sum(lab[e] == "out_of_scope" for e in E)
    N = len(E) - P
    assert P > 0 and N > 0
    # independent ceiling
    a = sum(nd[e]["pred"] == ne[e]["pred"] == "out_of_scope" for e in eids)
    bc = sum(nd[e]["pred"] in ("in_scope", "out_of_scope") and nd[e]["pred"] != ne[e]["pred"] for e in eids)
    want_ceiling = 2 * a / (2 * a + bc)

    def arm_rows(f):
        return {e: {"episode_id": e, "pred": f(e), "reasons": [], "attempt_used": 1} for e in eids}

    # 1. teacher labels fed as predictions -> F1 = precision = recall = accuracy = 1, CI [1, 1], diff CI [0, 0]
    teach = arm_rows(lambda e: lab[e] if lab[e] in ("in_scope", "out_of_scope") else "in_scope")
    p1 = dict(base, **{x: teach for x in PRIMARY + SECONDARY})
    r = score_set(p1, None, eids, paper_of, B=500)
    for x in PRIMARY + SECONDARY:
        m = r["arms"][x]
        assert m["f1"] == m["precision"] == m["recall"] == m["accuracy"] == 1.0, (x, m)
        assert r["bootstrap"]["ci"][f"f1|{x}"]["lo"] == r["bootstrap"]["ci"][f"f1|{x}"]["hi"] == 1.0
    assert r["bootstrap"]["ci"]["diff_f1|base_bind-base_extract"]["lo"] == r["bootstrap"]["ci"]["diff_f1|base_bind-base_extract"]["hi"] == 0.0
    assert _close(r["teacher_agreement"]["ceiling_f1"], want_ceiling)
    assert r["n_teacher_certain"] == len(E) and r["n_teacher_positive"] == P
    assert "INCOMPLETE" not in r["decision"]["labels"], r["decision"]["labels"]
    # 2. all in_scope -> F1 0, precision 0, recall 0
    p2 = dict(base, **{x: arm_rows(lambda e: "in_scope") for x in PRIMARY})
    r = score_set(p2, None, eids, paper_of, B=200)
    m = r["arms"]["base_bind"]
    assert m["f1"] == 0 and m["precision"] == 0 and m["recall"] == 0 and _close(m["accuracy"], N / len(E))
    # 3. all out_of_scope -> precision P/(P+N), recall 1, F1 2P/(2P+N)
    p3 = dict(base, **{x: arm_rows(lambda e: "out_of_scope") for x in PRIMARY})
    m = score_set(p3, None, eids, paper_of, B=200)["arms"]["base_extract"]
    assert _close(m["precision"], P / (P + N)) and m["recall"] == 1 and _close(m["f1"], 2 * P / (2 * P + N))
    # 4. all invalid -> F1 0, accuracy 0, INCOMPLETE; 5. missing file -> the same
    p4 = dict(base, **{x: arm_rows(lambda e: "invalid") for x in PRIMARY})
    r = score_set(p4, None, eids, paper_of, B=200)
    assert r["arms"]["base_direct"]["f1"] == 0 and r["arms"]["base_direct"]["accuracy"] == 0
    assert "INCOMPLETE" in r["decision"]["labels"]
    r = score_set(dict(base), None, eids, paper_of, B=200)
    assert r["arms"]["base_bind"]["f1"] == 0 and r["arms"]["base_bind"]["accuracy"] == 0 and "INCOMPLETE" in r["decision"]["labels"]
    # 6. no teacher files -> everything teacher_missing, no bootstrap, INCOMPLETE
    r = score_set({x: teach for x in PRIMARY}, None, eids, paper_of, B=50)
    assert r["teacher_status"] == {"teacher_missing": len(eids)} and r["bootstrap"] is None and "INCOMPLETE" in r["decision"]["labels"]
    # 7. decision-rule unit tests (point estimates only)
    def q(**k):
        d = {"f1_bind": 0.7, "f1_extract": 0.6, "f1_direct": 0.6, "ceiling": 0.9, "fp_bind": 10, "fp_extract": 10,
             "rec_bind": 0.8, "rec_extract": 0.8}
        d.update(k)
        return d
    L = lambda **k: decide(q(**k))["labels"]  # noqa: E731
    assert L(f1_bind=0.85, f1_extract=0.6) == ["PROMPT-FIXES-BINDING"]                       # within 0.05 of ceiling, gain 0.25
    assert L(f1_bind=0.85, f1_extract=0.84)[:3] == ["PROMPT-FIXES-BINDING", "GAP-PERSISTS", "MIXED"]  # within ceiling, small gain
    assert L(f1_bind=0.96, f1_extract=0.6) == ["REPORT", "BIND-EXCEEDS-CEILING"]               # 0.06 above: not 'within'
    assert L(f1_bind=0.95, f1_extract=0.6) == ["PROMPT-FIXES-BINDING"]                          # exactly 0.05 above: within
    assert "PROMPT-FIXES-BINDING" in L(f1_bind=0.85, ceiling=0.9)                               # |diff| = 0.05 exactly -> within
    assert L(f1_bind=0.8, f1_extract=0.6, ceiling=0.9) == ["GAP-PERSISTS"]                      # ceiling - bind = 0.10 exactly
    assert L(f1_bind=0.81, f1_extract=0.6, ceiling=0.9) == ["REPORT"]                            # 0.09 below, gain 0.21
    assert L(f1_bind=0.65, f1_extract=0.6, ceiling=0.68) == ["PROMPT-FIXES-BINDING"]            # gain = 0.05 exactly -> not GAP(a)
    assert L(f1_bind=0.64, f1_extract=0.6, ceiling=0.68)[:3] == ["PROMPT-FIXES-BINDING", "GAP-PERSISTS", "MIXED"]
    assert "PROMPT-FIXES-BINDING" in L(f1_bind=0.66, f1_extract=0.6, ceiling=0.9, fp_bind=5, fp_extract=10, rec_bind=0.75)
    assert "PROMPT-FIXES-BINDING" not in L(f1_bind=0.66, f1_extract=0.6, ceiling=0.9, fp_bind=5, fp_extract=10, rec_bind=0.74)
    assert "PROMPT-FIXES-BINDING" not in L(f1_bind=0.66, f1_extract=0.6, ceiling=0.9, fp_bind=6, fp_extract=10)
    assert "PROMPT-FIXES-BINDING" not in L(f1_bind=0.66, f1_extract=0.6, ceiling=0.9, fp_bind=0, fp_extract=4)  # FP_extract < 5
    assert "PROMPT-FIXES-BINDING" not in L(f1_bind=0.66, f1_extract=0.6, ceiling=0.9, fp_bind=0, fp_extract=0)
    assert "FP-CUT-WITH-RECALL-GAIN" in L(f1_bind=0.66, f1_extract=0.6, ceiling=0.9, fp_bind=2, fp_extract=10, rec_bind=0.9)
    assert "BIND-BELOW-EXTRACT" in L(f1_bind=0.5, f1_extract=0.6)
    assert "UNDEFINED-F1" in L(f1_bind=None)
    d = decide(q(f1_bind=0.85, f1_extract=0.6), {"bind_minus_ceiling": {"lo": -0.2, "hi": 0.1}}, {"n_eval": 40, "n_pos": 10})
    assert "FRAGILE(PROMPT-FIXES-BINDING)" in d["labels"] and "UNDERPOWERED" in d["labels"]
    d = decide(q(f1_bind=0.85, f1_extract=0.6), {"bind_minus_ceiling": {"lo": -0.04, "hi": 0.04}}, {"n_eval": 200, "n_pos": 40})
    assert d["labels"] == ["PROMPT-FIXES-BINDING"]
    print(f"score_dev selftest ok (dev structure: {len(eids)} claims, {len({paper_of[e] for e in eids})} papers; synthetic "
          f"teacher: {dict(st)}, ceiling {want_ceiling:.4f})")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["selftest"]:
        selftest()
    elif len(a) == 2 and a[0] == "score":
        score(a[1])
    elif len(a) in (3, 4) and a[0] == "dryrun":
        score(a[2], preddir=a[1], extdir=a[3] if len(a) == 4 else None, B=1000)
    else:
        raise SystemExit(__doc__)
