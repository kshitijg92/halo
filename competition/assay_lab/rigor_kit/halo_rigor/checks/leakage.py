"""Leakage checks.

overlap        exact and near-duplicate overlap between training prompts and eval items.
hidden_field   a field in the public eval file that predicts the hidden label far above chance.
inferability   identical training prompts mapped to different targets (the target depends on
               information that is not in the prompt).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Any, Iterable

from ..core import Result
from ..io import get_path
from ..stats import binom_sf, percentile, rng

TOKEN_RE = re.compile(r"[^\W_]+(?:\.[0-9]+)?", re.UNICODE)
ID_FIELDS = ("case_id", "item_id", "id", "uid", "pair_id", "row_id")

# ---------------------------------------------------------------------------
# text helpers


def normalize(s: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def tokens(s: str) -> list:
    return TOKEN_RE.findall(normalize(s))


def extract_text(obj: Any) -> str:
    """Values of a JSON-like object as text (keys dropped). Strings that hold JSON are parsed first,
    so a case embedded as a JSON string in a chat message and the same case as a dict give the same text."""
    parts: list = []

    def walk(x: Any) -> None:
        if isinstance(x, str):
            t = x.strip()
            if t[:1] in "{[":
                try:
                    walk(json.loads(t))
                    return
                except ValueError:
                    pass
            parts.append(x)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
        elif x is not None:
            parts.append(str(x))

    walk(obj)
    return "\n".join(parts)


def chat_split(row: dict, field: str = "messages") -> tuple:
    """(prompt messages, target) of a chat row: the target is the last assistant message."""
    msgs = get_path(row, field)
    if not isinstance(msgs, list) or not msgs:
        raise ValueError(f"row has no message list at {field!r}")
    last = msgs[-1]
    if last.get("role") != "assistant":
        raise ValueError("last message is not an assistant message")
    return msgs[:-1], last.get("content", "")


def item_text(row: dict, field: str | None, conversation_field: str = "messages", ignore: Iterable = ID_FIELDS) -> str:
    if field:
        return extract_text(get_path(row, field))
    if isinstance(row.get(conversation_field), list):
        prompt, _ = chat_split(row, conversation_field)
        return extract_text([m.get("content", "") for m in prompt])
    return extract_text({k: v for k, v in row.items() if k not in set(ignore)})


def _h(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big")


def shingles(toks: list, n: int) -> frozenset:
    if not toks:
        return frozenset()
    if len(toks) < n:
        return frozenset([_h("\x1f".join(toks))])
    return frozenset(_h("\x1f".join(toks[i:i + n])) for i in range(len(toks) - n + 1))


# ---------------------------------------------------------------------------
# overlap


def overlap(train_rows: list, eval_rows: list, train_field: str | None = None, eval_field: str | None = None,
            conversation_field: str = "messages", ngram: int = 5, threshold: float = 0.8, max_df: float = 0.5,
            eval_id_field: str = "case_id", min_content: int = 5, label: str = "") -> Result:
    res = Result("leakage.overlap", f"Train/eval overlap{(': ' + label) if label else ''}")
    tr_text = [item_text(r, train_field, conversation_field) for r in train_rows]
    ev_text = [item_text(r, eval_field, conversation_field) for r in eval_rows]
    ev_ids = [str(get_path(r, eval_id_field, i)) for i, r in enumerate(eval_rows)]

    tr_tok = [tokens(t) for t in tr_text]
    ev_tok = [tokens(t) for t in ev_text]
    tr_key = [" ".join(t) for t in tr_tok]
    ev_key = [" ".join(t) for t in ev_tok]
    # unique training docs
    uniq: dict = {}
    for i, k in enumerate(tr_key):
        uniq.setdefault(k, i)
    tr_idx = list(uniq.values())
    tr_sh = {i: shingles(tr_tok[i], ngram) for i in tr_idx}
    ev_sh = [shingles(t, ngram) for t in ev_tok]

    # Template shingles: frequent among the eval items or among the unique training prompts. Frequency is taken
    # per side so a training mix of two task families (each with its own template) still loses both templates.
    df_tr: Counter = Counter()
    for s in tr_sh.values():
        df_tr.update(s)
    df_ev: Counter = Counter()
    for s in ev_sh:
        df_ev.update(s)
    cap_tr = max_df * len(tr_sh)
    cap_ev = max_df * len(ev_sh) if len(ev_sh) >= 20 else float("inf")
    template = {x for x, c in df_tr.items() if c > cap_tr} | {x for x, c in df_ev.items() if c > cap_ev}
    tr_c = {i: frozenset(x for x in s if x not in template) for i, s in tr_sh.items()}
    ev_c = [frozenset(x for x in s if x not in template) for s in ev_sh]

    index: dict = defaultdict(list)
    for i, s in tr_c.items():
        for x in s:
            index[x].append(i)

    exact, contained, near, thin, per_item = [], [], [], [], []
    tr_keys = set(tr_key)
    for j, (ec, es) in enumerate(zip(ev_c, ev_sh)):
        is_exact = ev_key[j] in tr_keys and ev_key[j] != ""
        shared: Counter = Counter()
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
        raw_j = None
        if best_i is not None:
            a, b = es, tr_sh[best_i]
            inter = len(a & b)
            raw_j = inter / (len(a) + len(b) - inter) if (a or b) else 0.0
        rec = {"eval_id": ev_ids[j], "content_shingles": len(ec), "best_train_row": best_i, "containment": round(best_c, 4),
               "jaccard": round(best_j, 4), "raw_jaccard": None if raw_j is None else round(raw_j, 4), "exact": is_exact}
        per_item.append(rec)
        if is_exact:
            exact.append(rec)
        elif len(ec) < min_content:
            thin.append(rec)
        elif best_c >= 0.999:
            contained.append(rec)
        elif best_c >= threshold or best_j >= threshold:
            near.append(rec)

    conts = [r["containment"] for r in per_item if r["content_shingles"] >= min_content]
    raws = [r["raw_jaccard"] for r in per_item if r["raw_jaccard"] is not None]
    res.metrics = {
        "n_train_rows": len(train_rows), "n_train_unique": len(tr_idx), "n_eval": len(eval_rows),
        "ngram": ngram, "max_df": max_df, "threshold": threshold,
        "template_shingles_dropped": len(template),
        "exact_duplicates": len(exact), "contained_in_a_training_prompt": len(contained), "near_duplicates": len(near), "too_little_content": len(thin),
        "containment_median": round(percentile(conts, 50), 4) if conts else None,
        "containment_p90": round(percentile(conts, 90), 4) if conts else None,
        "containment_max": round(max(conts), 4) if conts else None,
        "raw_jaccard_median_of_best_match": round(percentile(raws, 50), 4) if raws else None,
    }
    if exact:
        res.add("LEAK_EXACT_OVERLAP", "high", f"{len(exact)} of {len(eval_rows)} eval items appear verbatim (after normalisation) in the training prompts.",
                examples=[r["eval_id"] for r in exact[:10]])
    if contained:
        res.add("LEAK_EVAL_CONTAINED_IN_TRAIN", "high",
                f"{len(contained)} of {len(eval_rows)} eval items have all of their distinctive {ngram}-gram content inside one training prompt "
                "(the item is embedded in a training row, for example with a system prompt or history around it).",
                examples=[[r["eval_id"], r["best_train_row"]] for r in contained[:10]])
    if near:
        res.add("LEAK_NEAR_DUPLICATE", "medium",
                f"{len(near)} of {len(eval_rows)} eval items share at least {threshold:.0%} of their distinctive {ngram}-gram content with one training prompt.",
                examples=[[r["eval_id"], r["containment"], r["jaccard"]] for r in near[:10]])
    if thin:
        res.add("LEAK_TOO_LITTLE_CONTENT", "low", f"{len(thin)} eval items have under {min_content} distinctive shingles after template removal, so overlap is not measurable for them.")
    top = sorted(per_item, key=lambda r: (-r["containment"], -r["jaccard"]))[:8]
    res.table("Eval items closest to a training prompt (containment = share of the item's distinctive shingles found in one training prompt)",
              ["eval item", "distinctive shingles", "containment", "jaccard", "raw jaccard (with template)", "train row"],
              [[r["eval_id"], r["content_shingles"], r["containment"], r["jaccard"], r["raw_jaccard"], r["best_train_row"]] for r in top])
    res.notes.append(f"Shingles are word {ngram}-grams. Shingles found in more than {max_df:.0%} of the eval items, or in more than {max_df:.0%} of the "
                     "unique training prompts, are treated as template text and dropped before comparing, because templated prompts share most "
                     "of their words. The raw Jaccard column keeps them. With fewer than 20 eval items only the training side defines the template.")
    return res


# ---------------------------------------------------------------------------
# hidden-field leakage


def flatten(obj: Any, prefix: str = "") -> dict:
    out: dict = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        out[prefix] = extract_text(obj)
    else:
        out[prefix] = "" if obj is None else str(obj)
    return out


def _allowed(path: str, allow: Iterable) -> bool:
    return any(path == a or path.startswith(a + ".") for a in allow)


def _loo_value(values: list, labels: list, groups: list) -> int:
    """Leave-one-group-out majority label among other rows with the same field value."""
    by_val: dict = defaultdict(Counter)
    by_val_grp: dict = defaultdict(Counter)
    glob = Counter(labels)
    glob_grp: dict = defaultdict(Counter)
    for v, y, g in zip(values, labels, groups):
        by_val[v][y] += 1
        by_val_grp[(v, g)][y] += 1
        glob_grp[g][y] += 1
    correct = 0
    for v, y, g in zip(values, labels, groups):
        c = by_val[v] - by_val_grp[(v, g)]
        if not c:
            c = glob - glob_grp[g]
        if c and max(c.items(), key=lambda kv: (kv[1], kv[0]))[0] == y:
            correct += 1
    return correct


def _loo_nb(toksets: list, labels: list, groups: list, alpha: float = 1.0) -> int:
    """Leave-one-group-out Bernoulli naive Bayes on present tokens (tokens unseen outside the group are ignored)."""
    labs = sorted(set(labels))
    n_l = Counter(labels)
    c_tl: dict = defaultdict(Counter)
    g_n: dict = defaultdict(Counter)
    g_tl: dict = defaultdict(lambda: defaultdict(Counter))
    for ts, y, g in zip(toksets, labels, groups):
        g_n[g][y] += 1
        for t in ts:
            c_tl[t][y] += 1
            g_tl[g][t][y] += 1
    N = len(labels)
    correct = 0
    for ts, y, g in zip(toksets, labels, groups):
        nl = {l: n_l[l] - g_n[g][l] for l in labs}
        Ng = N - sum(g_n[g].values())
        if Ng <= 0:
            continue
        best, best_s = None, -math.inf
        for l in labs:
            s = math.log((nl[l] + 1) / (Ng + len(labs)))
            for t in ts:
                cnt = c_tl[t][l] - g_tl[g][t][l]
                tot = sum(c_tl[t].values()) - sum(g_tl[g][t].values())
                if tot <= 0:
                    continue
                s += math.log((cnt + alpha) / (nl[l] + 2 * alpha))
            if s > best_s or (s == best_s and best is not None and l < best):
                best, best_s = l, s
        if best == y:
            correct += 1
    return correct


def _literal(toksets: list, labels: list) -> tuple:
    labs = sorted(set(labels))
    ltoks = {l: set(tokens(l)) for l in labs}
    hits = correct = 0
    for ts, y in zip(toksets, labels):
        m = [l for l in labs if ltoks[l] and ltoks[l] <= ts]
        if m:
            hits += 1
        if len(m) == 1 and m[0] == y:
            correct += 1
    return correct, hits


def _chance(labels: list) -> int:
    """Majority-class count. (A leave-one-out majority vote is biased below this when rows come in groups.)"""
    return max(Counter(labels).values())


def hidden_field(public_rows: list, hidden_rows: list, key: str, label: str, allow: Iterable = (), ignore: Iterable = (),
                 group_regex: str | None = None, permutations: int = 199, seed: int = 0, min_lift: float = 0.15,
                 alpha: float = 0.01, title: str = "") -> Result:
    allow, ignore = list(allow), list(ignore)
    res = Result("leakage.hidden_field", f"Hidden-field leakage{(': ' + title) if title else ''} (label `{label}`)")
    hid = {str(get_path(h, key)): get_path(h, label) for h in hidden_rows}
    rows, labels = [], []
    for r in public_rows:
        k = str(get_path(r, key))
        if k not in hid:
            continue
        rows.append(flatten(r))
        labels.append(str(hid[k]))
    n = len(rows)
    if n == 0:
        res.skipped = True
        res.notes.append("no public rows joined to the hidden file")
        return res
    ids = [str(get_path(r, key)) for r in public_rows if str(get_path(r, key)) in hid]
    groups = [re.sub(group_regex, "", i) for i in ids] if group_regex else list(range(n))
    fields = sorted({f for r in rows for f in r} - {key} - set(ignore))
    chance = _chance(labels)
    r_ = rng(seed)
    table, leaks = [], []
    for f in fields:
        vals = [normalize(r.get(f, "")) for r in rows]
        toks = [frozenset(tokens(v)) for v in vals]
        lit, lit_hits = _literal(toks, labels)
        if len(set(vals)) == 1:  # a constant field carries no information about the label
            acc = chance
        else:
            acc = max(_loo_value(vals, labels, groups), _loo_nb(toks, labels, groups))
        lift = (acc - chance) / n
        p_perm = None
        if lift >= min_lift and len(set(vals)) > 1:
            ge = 0
            perm = labels[:]
            for _ in range(permutations):
                r_.shuffle(perm)
                if max(_loo_value(vals, perm, groups), _loo_nb(toks, perm, groups)) >= acc:
                    ge += 1
            p_perm = (1 + ge) / (1 + permutations)
        p_binom = binom_sf(acc, n, chance / n) if n else 1.0
        is_allowed = _allowed(f, allow)
        lit_lift = (lit - chance) / n
        table.append([f, "task input" if is_allowed else "scanned", len(set(vals)), f"{acc}/{n}", f"{chance}/{n}", round(lift, 3),
                      f"{lit}/{n}", "-" if p_perm is None else round(p_perm, 4)])
        if is_allowed:
            continue
        if lift >= min_lift and p_perm is not None and p_perm <= alpha:
            leaks.append(f)
            res.add("LEAK_HIDDEN_FIELD", "high",
                    f"public field `{f}` predicts hidden `{label}` for {acc}/{n} cases held out (chance {chance}/{n}; permutation p = {p_perm:.4f}).",
                    field=f, accuracy=acc, n=n, chance=chance, p_perm=p_perm, p_binom=p_binom, distinct_values=len(set(vals)))
        if lit >= n / 2 and lit_lift >= min_lift:
            res.add("LEAK_LABEL_LITERAL", "high",
                    f"public field `{f}` spells out the hidden `{label}` value in {lit}/{n} cases (it appears in {lit_hits}).",
                    field=f, literal_correct=lit, literal_hits=lit_hits, n=n)
    table.sort(key=lambda r: -r[5])
    res.table("Fields scored by held-out prediction of the label (best of exact-value lookup and token naive Bayes; "
              "leave-one-" + ("group" if group_regex else "row") + "-out)",
              ["field", "role", "distinct values", "held-out correct", "chance", "lift", "label spelled out", "permutation p"], table)
    res.metrics = {"n": n, "label": label, "label_counts": dict(Counter(labels)), "chance_correct": chance,
                   "fields_scanned": len([f for f in fields if not _allowed(f, allow)]), "fields_declared_task_input": [f for f in fields if _allowed(f, allow)],
                   "leaking_fields": leaks, "min_lift": min_lift, "alpha": alpha, "permutations": permutations,
                   "group_regex": group_regex}
    res.notes.append("Fields declared as task input (the text the model is meant to read) are scored but never flagged: a claim is supposed to predict its intent.")
    res.notes.append("Permutation p is computed only for fields whose lift reaches the threshold; its floor is 1/(permutations+1).")
    if not group_regex:
        res.notes.append("Rows are held out one at a time. If rows come in matched groups (pairs), pass a group regex so a pair-mate cannot vouch for its partner.")
    return res


# ---------------------------------------------------------------------------
# target inferability


def _canon_target(t: str) -> str:
    s = t.strip()
    try:
        return json.dumps(json.loads(s), sort_keys=True, ensure_ascii=False)
    except ValueError:
        return normalize(s)


def inferability(rows: list, conversation_field: str = "messages", group_ids: list | None = None, label: str = "",
                 min_rate_high: float = 0.01) -> Result:
    res = Result("leakage.inferability", f"Target inferability{(': ' + label) if label else ''}")
    exact_p, norm_p, raw_t, canon_t = [], [], [], []
    for r in rows:
        prompt, target = chat_split(r, conversation_field)
        exact_p.append(json.dumps([[m.get("role"), m.get("content")] for m in prompt], ensure_ascii=False))
        norm_p.append(json.dumps([[m.get("role"), normalize(str(m.get("content", "")))] for m in prompt], ensure_ascii=False))
        raw_t.append(target)
        canon_t.append(_canon_target(target))
    n = len(rows)

    def level(prompts: list, targets: list) -> dict:
        g: dict = defaultdict(Counter)
        for p, t in zip(prompts, targets):
            g[p][t] += 1
        conflicting = {p for p, c in g.items() if len(c) > 1}
        rows_in = sum(sum(g[p].values()) for p in conflicting)
        irreducible = sum(sum(c.values()) - max(c.values()) for c in g.values())
        return {"unique_prompts": len(g), "conflicting_prompts": len(conflicting), "rows_in_conflict": rows_in,
                "irreducible_error_rows": irreducible, "prompt_only_ceiling": round(1 - irreducible / n, 4) if n else None,
                "_conflicting": conflicting, "_groups": g}

    ex = level(exact_p, raw_t)
    nm = level(norm_p, canon_t)
    res.metrics = {"n_rows": n,
                   "exact": {k: v for k, v in ex.items() if not k.startswith("_")},
                   "normalized": {k: v for k, v in nm.items() if not k.startswith("_")}}
    if group_ids is not None:
        if len(group_ids) != n:
            raise ValueError("group ids must be line-aligned with the rows")
        per_group: dict = defaultdict(lambda: defaultdict(set))
        for p, t, gid in zip(norm_p, canon_t, group_ids):
            per_group[gid][p].add(t)
        bad = sorted(gid for gid, d in per_group.items() if any(len(ts) > 1 for ts in d.values()))
        res.metrics["groups"] = {"n_groups": len(per_group), "groups_with_conflict_within": len(bad), "examples": bad[:8]}
    if nm["conflicting_prompts"]:
        rate = nm["rows_in_conflict"] / n
        sev = "high" if rate >= min_rate_high else "medium"
        msg = (f"{nm['conflicting_prompts']} distinct prompts map to more than one target, covering {nm['rows_in_conflict']} of {n} rows. "
               f"No prompt-only policy can fit more than {nm['prompt_only_ceiling']:.1%} of these rows: the targets depend on information the prompt does not show.")
        if group_ids is not None:
            msg += f" By group: {res.metrics['groups']['groups_with_conflict_within']} of {res.metrics['groups']['n_groups']} groups hold such a conflict."
        res.add("LEAK_TARGET_NOT_INFERABLE", sev, msg, conflicting_prompts=nm["conflicting_prompts"], rows_in_conflict=nm["rows_in_conflict"],
                irreducible_error_rows=nm["irreducible_error_rows"])
        ex_rows = []
        for p in sorted(nm["_conflicting"])[:3]:
            c = nm["_groups"][p]
            ex_rows.append([len(json.loads(p)), sum(c.values()), "; ".join(f"{t[:70]} (x{k})" for t, k in c.most_common(3))])
        res.table("Example conflicting prompts", ["prompt messages", "rows", "targets (count)"], ex_rows)
    res.notes.append("Prompts are compared exactly and after normalisation (Unicode NFKC, case folding, whitespace). Targets are compared as canonical JSON when they parse as JSON.")
    return res
