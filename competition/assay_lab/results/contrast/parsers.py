import re

THINK = re.compile(r"<think>.*?</think>", re.S)


def visible(raw):
    return THINK.sub("", raw or "").strip()


def parse_mc(raw, n_options):
    t = visible(raw)
    L = "[" + "ABCDE"[:n_options] + "]"
    m = re.fullmatch(rf"[\s\(\[\*\"']*({L})[\s\)\]\*\.\"':]*", t)
    if m:
        return m.group(1), "R1"
    m = re.match(rf"[\s\(\[\*]*({L})(?:[\.\):\]\*,]|[ \t]*\n|[ \t]*$)", t)
    if m:
        return m.group(1), "R2"
    hits = re.findall(rf"(?i:answer)[\"']?(?:\s+(?i:is))?\s*[:\uff1a]?\s*[\"'\(\[\*]*({L})(?![A-Za-z0-9])", t)
    if hits:
        return hits[-1], "R3"
    c = set()
    for m in re.finditer(rf"(?<![A-Za-z0-9])({L})(?![A-Za-z0-9])", t):
        article = (m.group(1) == "A" and re.match(r" [a-z]", t[m.end():m.end() + 2])
                   and (m.start() == 0 or re.search(r"(?:[.!?]\s+|\n\s*)$", t[:m.start()])))
        if not article:
            c.add(m.group(1))
    if len(c) == 1:
        return c.pop(), "R4"
    return None, "none"


def last_boxed(t):
    i = t.rfind("\\boxed")
    if i < 0:
        return None
    j = t.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(t)):
        if t[k] == "{":
            depth += 1
        elif t[k] == "}":
            depth -= 1
            if depth == 0:
                return t[j + 1:k]
    return None


NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _clean(s):
    s = s.replace("\u2212", "-")
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    s = re.sub(r"\\d?frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}",
               lambda m: repr(float(m.group(1)) / float(m.group(2))) if float(m.group(2)) != 0 else m.group(0), s)
    return s


def last_number(s):
    nums = NUM.findall(_clean(s))
    return float(nums[-1]) if nums else None


def parse_gsm8k(raw):
    t = visible(raw)
    b = last_boxed(t)
    boxed_num = last_number(b) if b is not None else None
    flex = boxed_num if boxed_num is not None else last_number(t)
    return {"boxed_present": b is not None, "boxed_num": boxed_num, "flex_num": flex}


def score_gsm8k(raw, gold):
    p = parse_gsm8k(raw)
    g = float(gold)
    ok = lambda x: x is not None and abs(x - g) < 1e-6  # noqa: E731
    return dict(p, strict=ok(p["boxed_num"]), flexible=ok(p["flex_num"]))


def score_mc(raw, gold, n_options):
    letter, rule = parse_mc(raw, n_options)
    return {"pred": letter, "rule": rule, "correct": letter == gold}


def score(bench, item, reply):
    """Return booleans only. An unfinished thinking block counts as a missing answer."""
    reply = reply or ""
    unclosed = "<think>" in reply and "</think>" not in reply
    if bench in ("mmlu", "arc"):
        z = score_mc(reply, item["gold"], item["n_options"])
        ok, strict, parsed = z["correct"], z["correct"] and z["rule"] == "R1", z["pred"] is not None
    elif bench == "gsm8k":
        z = score_gsm8k(reply, item["gold"])
        ok, strict, parsed = z["flexible"], z["strict"], z["flex_num"] is not None
    else:
        raise ValueError("benchmark")
    return dict(correct=ok and not unclosed, strict=strict and not unclosed, parsed=parsed and not unclosed,
                unclosed=unclosed, legacy_correct=ok)
