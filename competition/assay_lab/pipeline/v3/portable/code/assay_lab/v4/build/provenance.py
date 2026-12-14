"""Numeric provenance of a note (advisor check): every number in a note must (i) appear as a number in the row text BEFORE that turn
(the prompt and the observations), or (ii) be the stated result of an operation ('= x'), or (iii) be a structural constant of the note
grammar ('part 1', 'A3', '1/', '1+p/100', '2^d', 'of 3 values', 'n 4 >= 4' where 4 is the count shown or the rule's minimum), or
(iv) a threshold that the row text states in another unit (x*100, 100-x*100, x/1000, x*1000, (x-1)*100). Returns the offending tokens."""
import re

NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:e[+-]?\d+)?")


def numbers(text):
    out = set()
    for m in NUM.finditer(text):
        try:
            out.add(float(m.group(0)))
        except ValueError:
            pass
    return out


def close_in(x, pool):
    return any(abs(x - y) <= 1e-9 * max(1.0, abs(y)) for y in pool)


def check(note, context):
    pool = numbers(context)
    derived = set()
    for y in pool:
        derived |= {y / 100, 1 - y / 100, 1 + y / 100, y * 1000, y / 1000, y * 100}
    bad = []
    for m in NUM.finditer(note):
        tok, s, e = m.group(0), m.start(), m.end()
        x = float(tok)
        pre = note[max(0, s - 12):s]
        if re.search(r"= (-?[\d.e+-]+, )*$", note[:s]) and re.search(r"= -?[\d.e+-]+(, -?[\d.e+-]+)*$", note[:e]):
            continue        # part of a computed list 'x = a, b, c'
        if pre.endswith("= ") or pre.endswith("part ") or pre.endswith("A") or pre.endswith("1+") or pre.endswith("2^"):
            continue
        if tok in ("1", "100") and (note[e:e + 1] == "/" or pre.endswith("/") or note[e:e + 1] == "+"):
            continue
        if re.search(r"of $", pre) and note[e:e + 7] == " values":
            continue
        if close_in(x, pool) or close_in(x, derived):
            continue
        bad.append(tok)
    return bad
