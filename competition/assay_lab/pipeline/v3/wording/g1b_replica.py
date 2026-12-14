"""Replica of the gate's G1b wording-overlap check (gate/run_gates.py: pools(), _ov()) for W2's own filtering.

Normalisation as the gate: gate/textnorm.normalise (NFKC, casefold, every {slot} and number -> '#'), then the rigor kit's
tokens (which drop '#'), word 5-gram shingles, template shingles (df > 50% of a side) removed, threshold 0.5, min_content 1,
both directions. The overlap algorithm below is the kit's leakage.overlap loop, returning per-item flags instead of a
summary so that the flagged strings can be dropped. Counts only; no text is printed."""
import json
import sys
from collections import Counter, defaultdict

sys.dont_write_bytecode = True
V3 = "/workspace/participant/halo-assay-investigator/assay_lab/v3"
sys.path.insert(0, V3)
import guard  # noqa: E402

guard.install()
sys.path.insert(0, V3 + "/gate")
sys.path.insert(0, V3 + "/wording")
import textnorm as TN  # noqa: E402
import common as C  # noqa: E402
from common import leakage  # noqa: E402

KINDS = (None, "claim_frame", "lexicon", "rule", "protocol", "description")


def gate_tokens(text):
    return leakage.tokens(TN.normalise(text))


def kit_flags(train_texts, eval_texts, threshold=0.5, min_content=1, max_df=0.5, ngram=5):
    """[(eval_index, best_train_index or None, kind)] for eval items the kit would count as exact / contained / near."""
    tr_tok = [leakage.tokens(leakage.extract_text(t)) for t in train_texts]
    ev_tok = [leakage.tokens(leakage.extract_text(t)) for t in eval_texts]
    tr_key = [" ".join(t) for t in tr_tok]
    ev_key = [" ".join(t) for t in ev_tok]
    uniq = {}
    for i, k in enumerate(tr_key):
        uniq.setdefault(k, i)
    tr_idx = list(uniq.values())
    tr_sh = {i: leakage.shingles(tr_tok[i], ngram) for i in tr_idx}
    ev_sh = [leakage.shingles(t, ngram) for t in ev_tok]
    df_tr, df_ev = Counter(), Counter()
    for s in tr_sh.values():
        df_tr.update(s)
    for s in ev_sh:
        df_ev.update(s)
    cap_tr = max_df * len(tr_sh)
    cap_ev = max_df * len(ev_sh) if len(ev_sh) >= 20 else float("inf")
    template = {x for x, c in df_tr.items() if c > cap_tr} | {x for x, c in df_ev.items() if c > cap_ev}
    tr_c = {i: frozenset(x for x in s if x not in template) for i, s in tr_sh.items()}
    ev_c = [frozenset(x for x in s if x not in template) for s in ev_sh]
    index = defaultdict(list)
    for i, s in tr_c.items():
        for x in s:
            index[x].append(i)
    tr_keys = {k: i for i, k in enumerate(tr_key)}
    out = []
    for j, ec in enumerate(ev_c):
        if ev_key[j] in tr_keys and ev_key[j] != "":
            out.append((j, tr_keys[ev_key[j]], "exact"))
            continue
        if len(ec) < min_content:
            continue
        shared = Counter()
        for x in ec:
            for i in index.get(x, ()):
                shared[i] += 1
        best_c = best_j = 0.0
        best_i = None
        for i, k in shared.items():
            c = k / len(ec)
            jac = k / (len(ec) + len(tr_c[i]) - k)
            if (c, jac) > (best_c, best_j):
                best_c, best_j, best_i = c, jac, i
        if best_c >= 0.999:
            out.append((j, best_i, "contained"))
        elif best_c >= threshold or best_j >= threshold:
            out.append((j, best_i, "near"))
    return out


def fixed_train_side(reg=None):
    """Train-side texts not written by W2, as the gate collects them (all frozen entries kept: conservative)."""
    reg = reg or C.registry.load()
    tr = {}
    for e in reg.values():
        if e["id"].startswith("wording:") or e.get("kind") not in KINDS or e.get("pool") == "eval":
            continue
        tr.setdefault(TN.normalise(e["text"]), "registry:" + e["id"])
    tp = C.Path(V3) / "strings/train_pool.jsonl"
    if tp.is_file():
        for r in C.jl(tp):
            if r.get("text"):
                tr.setdefault(TN.normalise(r["text"]), "train_pool")
    return tr


def gate_protected():
    prot, _ = C.protected_texts()
    return {TN.normalise(t): src for src, t in prot}
