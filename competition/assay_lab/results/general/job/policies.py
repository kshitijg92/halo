"""Score general probes in memory. Only counts, timings and digests enter a report."""
from collections import Counter
import json
import re
import bfcl_ast
import parsers


def need(condition, message):
    if not condition:
        raise ValueError(message)


def state(text):
    tags = re.findall(r"</?think>", text)
    if not tags:
        return "absent"
    if tags == ["<think>", "</think>"]:
        return "closed"
    if tags[-1] == "<think>":
        return "unclosed"
    return "malformed"


def common(text, ended, length):
    status = state(text)
    open_end = status == "unclosed"
    return dict(new_tokens=length, at_cap=not ended, absent=status == "absent",
                unclosed=open_end, malformed=status == "malformed", closed=status == "closed",
                unclosed_at_cap=open_end and not ended, unclosed_at_eos=open_end and ended)


def academic(task, record, text, ended, length):
    row = common(text, ended, length)
    ref = parsers.score(task, record, text)
    ok = not row["malformed"] and not row["unclosed"]
    row.update(correct=ok and ref["correct"], strict=ok and ref["strict"],
               parsed=ok and ref["parsed"], legacy_correct=ref["legacy_correct"],
               credit_in_unclosed=row["unclosed"] and ref["legacy_correct"])
    return row


def call(text, gold):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate key")
        return result
    try:
        obj = json.loads(text, object_pairs_hook=unique)
    except (ValueError, RecursionError):
        return False
    if type(obj) is not dict or set(obj) != {"name", "arguments"} or obj["name"] != gold["name"]:
        return False
    got, want = obj["arguments"], gold["arguments"]
    return (type(got) is dict and got.keys() == want.keys() and
            all(type(got[k]) is type(want[k]) and got[k] == v for k, v in want.items()))


def mock(task, record, text, ended, length):
    row = common(text, ended, length)
    raw = text.strip()
    row["has_tag"] = "<tool_call>" in raw
    gold = record["gold"]
    if record["group"] == "direct":
        row["correct"] = raw == gold
        return row
    tag = re.fullmatch(r"<tool_call>\s*(\{.*\})\s*</tool_call>", raw, re.S)
    fence = re.fullmatch(r"\x60{3}(?:json)?[ \t]*\r?\n(.*?)\r?\n\x60{3}", raw, re.S | re.I)
    exact_json = call(raw, gold)
    exact_tag = bool(tag) and call(tag.group(1), gold)
    wrapped_json = bool(fence) and call(fence.group(1), gold)
    row.update(correct=exact_json if task == "mock_json" else exact_tag,
               bare_json=exact_json, native=exact_tag, fenced_json=wrapped_json,
               content_in_any_form=exact_tag or exact_json or wrapped_json)
    return row


def bfcl(record, text, ended, length):
    row = common(text, ended, length)
    result = bfcl_ast.score_item(record, text)
    row.update(correct=bool(result["correct"]), has_tag=result["has_tool_call_tag"],
               bare_json=result["bare_json_no_tag"],
               checker_error=(result.get("error_type") or "").startswith("checker_exception"))
    if record["category"] == "irrelevance":
        # BFCL's irrelevance rule can credit malformed, empty and cut-off outputs.
        row["plain_complete"] = (ended and bool(parsers.visible(text)) and
                                 not any(row[k] for k in ("has_tag", "bare_json", "malformed", "unclosed")))
    return row


def total(rows):
    need(rows and all(set(r) == set(rows[0]) for r in rows), "metric keys")
    need(all(type(v) is bool or (k == "new_tokens" and type(v) is int and v >= 0)
             for r in rows for k, v in r.items()), "unexpected non-count")
    return dict(n=len(rows), **{k: sum(r[k] for r in rows) for k in rows[0]})


def paired(base, tuned):
    need(len(base) == len(tuned) > 0 and all(a.keys() == b.keys()
         for a, b in zip(base, tuned, strict=True)), "paired rows")
    pairs = {}
    for key in base[0]:
        if key == "new_tokens":
            continue
        cells = Counter((a[key], b[key]) for a, b in zip(base, tuned, strict=True))
        yes = cells[True, True]
        loss, win = cells[True, False], cells[False, True]
        both_no = cells[False, False]
        need(yes + win + loss + both_no == len(base), "pair sum")
        pairs[key] = dict(n=len(base), both=yes, base_only=loss, tuned_only=win, neither=both_no,
                          delta_points=round(100 * (win - loss) / len(base), 4))
    return pairs


def groups(task, rows):
    if task.startswith("mock_"):
        if rows["group"] == "direct":
            return ("direct",)
        return ("calls", "form_" + str(rows["form"]))
    if task == "bfcl":
        return ("irrelevance",) if rows["category"] == "irrelevance" else ("ast", rows["category"])
    return ("all",)

