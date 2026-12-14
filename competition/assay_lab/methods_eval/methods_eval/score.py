"""Per-claim decision and scoring, reusing the vendored code unchanged.
decide(): exec_methods.py's extract-arm logic (attempt 1 if readable, else the retry if readable, else 'invalid'), with the
vendored exec_methods.readable and rule_m.decide.
score(): vendored score_run1.predicted / metrics (invalid or missing = wrong), plus the per-arm 95% paper-clustered bootstrap CI
and mean new tokens exactly as methods_train/test/score_test.py computes them (B 10,000, seed 20261208, papers sorted, one
random.Random stream, NaN resamples skipped, percentile indices int(0.025*n) and int(0.975*n)-1, rounded to 4)."""
import math
import random
from collections import defaultdict

from . import core


def decide(cid, a1, a2, EX, RM):
    k1, d1 = EX.readable(a1)
    used, k2, d = (1, None, d1) if k1 == "ok" else (None, None, None)
    if used is None and a2 is not None:
        k2, d2 = EX.readable(a2)
        if k2 == "ok":
            used, d = 2, d2
    src = a1 if used == 1 else a2 if used == 2 else (a2 or a1)
    meta = {"claim_id": cid, "episode_id": cid, "attempt_used": used, "kind_a1": k1, "kind_a2": k2,
            "finish": (src or {}).get("finish"), "think_closed": (src or {}).get("think_closed"),
            "new_tokens": (src or {}).get("new_tokens"), "prompt_tokens": (src or {}).get("prompt_tokens"),
            "server_mode": (src or {}).get("server_mode")}
    if used is None:
        return dict(meta, pred="invalid", reasons=[])
    scope, reasons = RM.decide(d)
    return dict(meta, pred=scope, reasons=reasons, fields={k: v for k, v in d.items() if k != "_quotes"}, quotes=d["_quotes"])


def _clean(x):
    return None if isinstance(x, float) and math.isnan(x) else x


def counts(S, P, ref, preds, ids):
    m = S.metrics(P, ref, ids)
    return {"n": m["n"], "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
            "invalid": sum(preds.get(e, {}).get("pred") not in ("in_scope", "out_of_scope") for e in ids),
            "f1": _clean(round(m["f1"], 4)) if m["f1"] == m["f1"] else None}


def score(S, ref, paper, preds, open_ids, nc_ids):
    """ref {claim_id: in_scope|out_of_scope}, paper {claim_id: pmcid}, preds {claim_id: decide() row}."""
    ids = sorted(ref)
    P = S.predicted(preds, ref)
    m = S.metrics(P, ref, ids)
    byp = defaultdict(list)
    for e in ids:
        byp[paper[e]].append(e)
    papers = sorted(byp)
    rng = random.Random(core.BOOT_SEED)
    f1s = []
    for _ in range(core.B):
        smp = [e for pp in (rng.choice(papers) for _ in papers) for e in byp[pp]]
        v = S.metrics(P, ref, smp)["f1"]
        if v == v:
            f1s.append(v)
    d = sorted(f1s)
    ci = [round(d[int(0.025 * len(d))], 4), round(d[int(0.975 * len(d)) - 1], 4)] if d else [None, None]
    t = [preds[e]["new_tokens"] for e in ids if e in preds and isinstance(preds[e].get("new_tokens"), (int, float))]
    return {"f1": _clean(round(m["f1"], 4)), "f1_ci95": ci, "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
            "invalid": sum(preds.get(e, {}).get("pred") not in ("in_scope", "out_of_scope") for e in ids),
            "n": m["n"], "n_papers": len(papers), "n_out_of_scope": sum(ref[e] == "out_of_scope" for e in ids),
            "precision": round(m["precision"], 4), "recall": _clean(round(m["recall"], 4)), "accuracy": _clean(round(m["accuracy"], 4)),
            "mean_new_tokens": round(sum(t) / len(t), 1) if t else None, "n_with_tokens": len(t), "bootstrap_resamples": len(d),
            "open": counts(S, P, ref, preds, sorted(set(open_ids) & set(ids))),
            "nc": counts(S, P, ref, preds, sorted(set(nc_ids) & set(ids)))}
