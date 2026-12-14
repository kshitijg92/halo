"""Build the 1,953 original practice examples appended to the clean recipe.

Pure Python. No model, network, source documents or benchmark data. The optional
clean input must match the exact earlier 13,023-example artifact. With no input
the program emits the new suffix alone. Run under Python 3.11 or 3.12.
"""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import random

BASE = "21ddde0a6d4ae7e312e9a5ff90abf196f17392b2fe47abe746f546252e2a3587"
SEED = 963701
WORDS = ("atlas azure barge basil bay beam bell brass bridge cabin canvas cedar chalk coast coral "
         "cove crown dawn delta dune elm ember fern flint flute fog frost gate glider gold grove "
         "harbor haze hill indigo inlet jade kiln kite lake lamp leaf linen lodge map maple marble "
         "mesa mist moss oak opal orchid paper pearl pine plume pond quartz quiet reef ridge river "
         "rose sand satin sea shade silver slate snow spring stone storm sun surf tide trail violet "
         "wave west willow wind winter wood wren zinc").split()
PLACES = "atrium courtyard gallery rotunda pavilion plaza studio theater lobby mezzanine garden".split()
COLORS = "amber black blue brown cream cyan gold green gray lilac orange pink red silver violet white".split()


def require(cond, key):
    if not cond:
        raise ValueError(key)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(v):
    return json.dumps(v, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def example(kind, certificate, question, answer, system=None):
    # Short, checkable facts computed by this public generator. The visible answer remains distinct.
    require(certificate.strip() and "<think>" not in certificate, "certificate")
    answer = "<think>\n" + certificate + "\n</think>\n\n" + answer
    messages = [{"role": "system", "content": system}] if system else []
    messages.extend([{"role": "user", "content": question}, {"role": "assistant", "content": answer}])
    return kind, {"messages": messages}


def exercise_set(rng):
    a, b, c, d, e, f = rng.sample(WORDS, 6)
    x, y, z = rng.sample(range(12, 99), 3)
    u, v = rng.sample(range(3, 13), 2)
    location, other, extra = rng.sample(PLACES, 3)
    hue, unused, third = rng.sample(COLORS, 3)
    five = rng.sample(range(2, 166), 5)
    ident = a[:2].upper() + "-" + str(x * 10 + v)
    # Visible, short arithmetic answers under distinct delivery instructions.
    n = x * u + y - v
    yield example("inventory", f"{u} × {x} = {u*x}. Net change = {y-v}.",
                  f"The {location} has {u} boxes of {x} badges and {y} loose badges. "
                  f"We give out {v}. Show an equation for the remaining number and state the result with units.",
                  f"{u} × {x} + {y} − {v} = {n}. There are {n} badges left.")
    m = u * x + v
    yield example("capacity", f"{u} × {x} = {u*x} < {m} ≤ {(u+1)*x} = {u+1} × {x}.",
                  f"At the {location}, how many folders are needed for {m} prints if each holds at most {x}? Use only a numeral.",
                  str(u + 1))
    n = z * v
    yield example("unit_price", f"Rate per poster = {z*u}/{u} = {z}.",
                  f"At the {other}, {u} identical posters cost {z * u} credits together. "
                  f"At the same unit price what would {v} cost? Include a short explanation.",
                  f"Each poster costs {z * u} ÷ {u} = {z} credits. The total for {v} is {v} × {z} = {n} credits.")
    start = rng.randrange(7 * 60, 18 * 60)
    mins = x + y
    def hhmm(t):
        return f"{t//60:02d}:{t%60:02d}"
    yield example("clock", f"Elapsed time = {x} + {y} = {mins} minutes. End = {start+mins} minutes past midnight.",
                  f"An event in the {location} starts at {hhmm(start)}. Part one lasts {x} minutes, "
                  f"then part two lasts {y} minutes with no break. Give its end time in 24-hour HH:MM only.",
                  hhmm(start + mins))
    yield example("preference", f"{hue} = {x}+{u}×{z} = {x+u*z}. {unused} = {y}+{v}×{z} = {y+v*z}.",
                  f"On the {hue} pass, admission costs {x} credits once, then {u} per visit. On the {unused} "
                  f"pass, it costs {y} once, then {v} per visit. Which costs less for {z} visits? "
                  "Use the color word or 'tie' and nothing else.",
                  hue if x + u*z < y + v*z else (unused if x + u*z > y + v*z else "tie"))
    candidate_start = rng.randint(10, 40)
    seq = [candidate_start + i*u for i in range(5)]
    answers = rng.sample([seq[-1], seq[-1]+1, seq[-1]-2, seq[-1]+u], 4)
    opts = [f"{key}) {num}" for key, num in zip("WXYZ", answers)]
    yield example("sequence", f"Common difference = {u}. Next value = {seq[-2]} + {u} = {seq[-1]}.",
                  f"A sequence has a fixed step. The first four terms are {', '.join(map(str,seq[:-1]))}. "
                  "Select the fifth term. Give the option label alone.\n" + "\n".join(opts),
                  "WXYZ"[answers.index(seq[-1])])
    # Short text transformations and extraction.
    pieces = [b, e, c, a, d, e, f, c]
    rng.shuffle(pieces)
    yield example("deduplicate", "First positions (one-based) = " + ", ".join(str(pieces.index(w)+1) for w in dict.fromkeys(pieces)) + ".",
                  "Remove repeated words, keeping the first appearance of each. Put one word per line.\n" +
                  " ".join(pieces), "\n".join(dict.fromkeys(pieces)))
    yield example("alphabetize", f"First label = {min(a,b,c,d,e)}. Last label = {max(a,b,c,d,e)}.",
                  "Alphabetize these labels ignoring case, then print them in capitals separated by slashes "
                  "without spaces.\n" + ", ".join([a, b.upper(), c, d.title(), e]),
                  "/".join(sorted(t.upper() for t in [a, b, c, d, e])))
    yield example("correction", f"Room change = {location} to {extra}. Title change = {a.title()} to {b.title()}.",
                  f"Original placard: {a.title()} will open in the {location} at {x%45+10} minutes past noon.\n"
                  f"Correction: The new room is the {extra} and the title is {b.title()}.\n"
                  "Return only the corrected placard. Keep the wording and time unchanged.",
                  f"{b.title()} will open in the {extra} at {x%45+10} minutes past noon.")
    yield example("sorting", "Ascending order = " + ", ".join(str(t) for t in sorted(five)) + ".",
                  "Give the median integer in this list. Respond with the integer only.\n" +
                  ", ".join(str(n) for n in five), str(sorted(five)[2]))
    facts = [(location, x), (other, y), (extra, z)]
    rng.shuffle(facts)
    yield example("lookup", f"Minimum of {x}, {y} and {z} = {min(x,y,z)}.",
                  "Here are the visitor counts for three rooms.\n" +
                  "\n".join(f"{p} = {n}" for p, n in facts) +
                  "\nReturn the room with the smallest count followed by its count, separated by a space.",
                  " ".join(map(str, min(facts, key=lambda item:item[1]))))
    yield example("condition", f"Lengths are {len(a)} for {a} and {len(b)} for {b}.",
                  f"If {a} is longer than {b}, print {c}. Otherwise print {d}. Use only the requested word.",
                  c if len(a) > len(b) else d)
    # Relative order, information boundaries, multiple instructions.
    order = [a.title(), b.title(), c.title(), d.title()]
    constraints = [f"{order[k]} is earlier than {order[k+1]}." for k in range(3)]
    rng.shuffle(constraints)
    yield example("order", f"First event = {a.title()}. Last event = {d.title()}.",
                  " ".join(constraints) + " List the four talks in time order, separated by commas and spaces.",
                  ", ".join(order))
    known = rng.choice([True, False])
    asked = location if known else other
    yield example("abstain", f"Confirmed rooms = {location}, {extra}. Requested room = {asked}.",
                  f"Which poster is in the {asked}?\nPlacements confirmed so far: {a.title()} in the {location}, "
                  f"{b.title()} in the {extra}. Other placements are pending.",
                  a.title() if known else "unknown",
                  "Use the confirmed placements only. Output a title alone or the word unknown.")
    yield example("spanish", f"Iniciales de las dos primeras palabras = {a[0].upper()}, {b[0].upper()}.",
                  f"Escribe solo las iniciales en mayúsculas de «{a} {b} {c} {d}», sin espacios.",
                  "".join(t[0].upper() for t in (a,b,c,d)))
    # Structured records. All actions are fictitious, side-effect free descriptions.
    yield example("record", f"Three strings and one count. Count = {y}.",
                  f"Placard {ident} for the {location} is {hue}. We need {y} copies. "
                  "Convert to a JSON object with fields id, color, room and copies. Use an integer for copies. No prose.",
                  dump(dict(id=ident, color=hue, room=location, copies=y)))
    yield example("nested", f"Two titles, in order = {a.title()}, {d.title()}. Seats = {x}, {y}.",
                  f"Create a JSON array containing two objects, in order. The keys are title and seats. "
                  f"First {a.title()} has {x} seats. Second {d.title()} has {y} seats. "
                  "Use numeric seat counts and return the bare array.",
                  dump([dict(title=a.title(), seats=x), dict(title=d.title(), seats=y)]))
    yield example("revision", f"New stock = {z} + {v} = {z+v}. Label unchanged.",
                  f"Update this record by changing shade to {third} and adding {v} to stock.\n" +
                  dump(dict(label=b, shade=hue, stock=z)), dump(dict(label=b, shade=third, stock=z+v)),
                  "Return only the updated object as valid JSON with the same keys.")
    yield example("route", f"Poster label = {ident}. Width = {x*10} pixels.",
                  f"Available operations are preview_poster(label, width) and check_room(room, seats). "
                  f"I want to preview {ident} at a width of {x*10} pixels. Supply the request as a JSON object "
                  "with name and arguments. Width is an integer. No Markdown.",
                  dump(dict(name="preview_poster", arguments=dict(label=ident, width=x*10))))
    yield example("typed", f"Requested room = {location}. Minimum = {x}.",
                  f"The only request here is a seating query for the {location}, with at least {x} seats. "
                  f"Ignore the adjacent {other} of capacity {y}.",
                  dump(dict(operation="seating", parameters=dict(room=location, minimum=x))),
                  'Return a single JSON object for seating(room: string, minimum: integer). '
                  'Put the operation name under "operation" and its argument object under "parameters".')
    flag = rng.choice([True, False])
    yield example("typed_boolean", f"Shelf = {c}-{ident}. Thumbnails = {str(flag).lower()}.",
                  f"Use view_catalog with shelf {c}-{ident}, page {v}, and thumbnails {'enabled' if flag else 'disabled'}. "
                  "Respond only with JSON. Use function for the name and args for the object with shelf, page and "
                  "thumbnails. These take a string, an integer and a boolean respectively.",
                  dump(dict(function="view_catalog", args=dict(shelf=f"{c}-{ident}", page=v, thumbnails=flag))))


def build():
    rng = random.Random(SEED)
    rows, counts, prompts = [], Counter(), set()
    for _ in range(93):
        for kind, row in exercise_set(rng):
            prompt = row["messages"][-2]["content"]
            require(prompt not in prompts, kind)
            prompts.add(prompt)
            require("<|" not in dump(row) and dump(row).count("<think>")==dump(row).count("</think>")==1, "structure")
            rows.append((dump(row)+"\n").encode())
            counts[kind] += 1
    require(len(counts) == 21 and set(counts.values()) == {93}, "family counts")
    require(len(rows) == len(set(rows)) == 1953, "count")
    rng.shuffle(rows)
    return b"".join(rows), dict(counts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clean", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    clean = b""
    if args.clean:
        clean = args.clean.read_bytes()
        require(sha(clean) == BASE and clean.endswith(b"\n"), "clean training file")
    suffix, counts = build()
    content = clean + suffix
    with args.out.open("xb") as f:
        f.write(content)
    print(dump(dict(rows=content.count(b"\n"), sha256=sha(content), suffix_sha256=sha(suffix), counts=counts)))


if __name__ == "__main__":
    main()
