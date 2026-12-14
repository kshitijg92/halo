"""Original fictional excerpts and separate everyday JSON requests. No corpus or model dependency."""
from collections import Counter
from itertools import product
import hashlib
import re

# claim, selected excerpt, symbol for the marked figure, symbol for its companion.
# @H is the item measured by this paper. @P belongs to an earlier publication.
# Each pair changes only which symbol occupies each position.
DOCUMENTS = (
    (
        "Plate 2, the entry labelled Kite, 18.6",
        "Plate 2. Two estimates appear together for ease of comparison.\n"
        ">>> Kite | 18.6 | u <<<\nLoom | 19.1 | v\n"
        "Credit line. Symbols are case sensitive. The value carrying @P is reproduced from the earlier Grey Folio. "
        "We made the measurement carrying @H for this article.",
        "u", "v",
    ),
    (
        "Recover the source of the figure 43 in the smaller panel.",
        "A note on the panels\nThe large panel bears the mark Aster, the small one Reed. "
        "Our measurements for this paper appear under @H. The figures printed under @P come directly from the previous volume.\n"
        "The larger panel gives 47. >>> The smaller panel gives 43. <<<",
        "Reed", "Aster",
    ),
    (
        "Index of folds, edition C, entry 64.3",
        "Results, as corrected\n>>> Edition C returns 64.3. <<< Edition D returns 66.2. "
        "The original caption put the credits in the wrong order. In the corrected record @H is our own new measurement. "
        "@P repeats the figure in the old Map Quarterly, unchanged.",
        "C", "D",
    ),
    (
        "Figure to check — the first value for the east page, 31.",
        "Reading the register\nEach slash separates two entries. The @P entry in every pair is quoted from the earlier "
        "Margin Survey, while the @H entry gives a measurement we made for the present report.\n"
        "West page 36 / 39\n>>> East page 31 / 34 <<<",
        "first", "second",
    ),
    (
        "Source note for 7.25, dotted trace",
        "Figure 8\nThe solid trace ends at 7.52. >>> The dotted trace ends at 7.25. <<< "
        "The endpoints have different histories. We took the value for the @P trace from the published survey "
        "in the preceding issue. Only the value for the @H trace was measured by us for this paper.",
        "dotted", "solid",
    ),
    (
        "Printed total 408 in the inset, as distinct from the value in the main frame",
        "Inset and frame\nWe refer to these by the short codes I and F respectively. "
        "For @H we report our first measurement, made for this article. For @P we transcribe a number from a prior paper.\n"
        "The main frame shows 480. >>> The inset shows 408. <<<",
        "I", "F",
    ),
    (
        "The figure 52.0 in the passage about narrow margins",
        ">>> On narrow margins we give 52.0. <<< For wide margins we give 52.8. "
        "These are the two entries called Near and Far respectively in the credits. "
        "An earlier article is the sole source for @P. Our new measurement for this report is @H.",
        "Near", "Far",
    ),
    (
        "Entry alongside the hollow square (16)",
        "Appendix. The labels in the credits refer to marks, not to the position on the page. "
        "The label Snow denotes the hollow square and Ink the filled square. "
        "We measured @H ourselves in the present work and copied @P from the previous publication.\n"
        "Filled square 61\n>>> Hollow square 16 <<<",
        "Snow", "Ink",
    ),
    (
        "The tally of 285 in the list of amended figures",
        "Corrections to the list\nThe two figures below replace typesetting errors. "
        "The correction for item @P restores the exact value printed in an older paper. "
        "That for item @H gives our own measurement for this paper, omitted in the first printing.\n"
        ">>> Item W now reads 285. <<< Item Y now reads 258.",
        "W", "Y",
    ),
    (
        "Value on the lower line of the legend, 4.09",
        "Legend\nUpper line     4.90\n>>> Lower line     4.09 <<<\n"
        "The upper and lower lines correspond, in that order, to the left and right sheets. "
        "The endpoint on the @H sheet is a fresh measurement made for this article. "
        "The endpoint on the @P sheet is the number given by the earlier Fold Review.",
        "right", "left",
    ),
    (
        "Only the 906 attached to the narrow border is at issue.",
        "Both border entries happen to read alike.\nWide border     906     Pearl\n>>> Narrow border     906     Flint <<<\n"
        "Do not infer a common source from the equality. The @P entry reproduces a figure from an earlier paper. "
        "We measured the @H entry independently for this paper.",
        "Flint", "Pearl",
    ),
    (
        "The entry for the return journey (11.2), regardless of the outward figure",
        "A short account of the two journeys\n>>> The return figure is 11.2. <<< The outward figure is also 11.2. "
        "In our source index the outward journey is listed as Blue and the return as Gold. "
        "Our new measurement for this report appears as @H. We quote the @P result from the previous annual report.",
        "Gold", "Blue",
    ),
    (
        "Note 6, the entry 0.78 associated with the longer heading",
        "Notes to the text\nThe longer heading is Window Seat, the shorter is Aisle. "
        "We did not measure the @P figure. It is reprinted from an earlier edition of the survey. "
        "The @H figure is our own measurement, new to this article.\n"
        "Note 5. Shorter heading, 0.87.\n>>> Note 6. Longer heading, 0.78. <<<",
        "Window Seat", "Aisle",
    ),
    (
        "The number beside the diamond in the digest, 73",
        "Digest of two records\n>>> Diamond — 73 <<<\nCircle — 79\n"
        "The source index calls the circle Round and the diamond Point. "
        "Nothing in the new layout changes the credits. @H records our measurement for this paper. "
        "@P quotes the measurement from the old volume.",
        "Point", "Round",
    ),
    (
        "The 128 attributed to column B of the condensed table",
        "Condensed table\nColumn B retains the name North used in the full table, whereas column A retains South. "
        "The figure credited to @P was published in the earlier issue and is simply quoted here. "
        "The figure credited to @H was first measured for this issue by the present authors.\n"
        "A     182\n>>> B     128 <<<",
        "North", "South",
    ),
    (
        "The value for the shorter list in the summary, 21.3",
        "Summary\n>>> The shorter list scores 21.3. <<< Its longer companion scores 23.1. "
        "In the margin the lists are numbered One and Two respectively. "
        "For this article we measured the score of List @H alone. "
        "We took the score of List @P straight from the earlier account.",
        "One", "Two",
    ),
)

# A second exchange changes a credit unrelated to the reported figure.
CREDITS = (
    ("Page furniture. The @A was prepared for this article. The @B was borrowed from the earlier issue.", "ornament", "border design"),
    ("Design credits. We copied the @B from the previous volume. This issue has its own new @A.", "masthead", "monogram"),
    ("Production note. The @A is our own design. The @B reproduces a design from a prior publication.", "cover", "endpaper"),
    ("Imprint. The old issue supplied the @B. The present issue introduces the @A.", "running head", "printer's mark"),
)

# Different instructions, answer keys, and ordinary objects. No function call, tools or execution.
REQUESTS = (
    ('The reading room has 14 chairs in its east wing. Output only a JSON object with "wing" (lowercase text) and "chairs" (integer).',
     {"wing": "east", "chairs": 14}),
    ('Parcel label 0064, already collected. Write one JSON object, nothing else. Use "label" as a string preserving leading zeros and "collected" as a boolean.',
     {"label": "0064", "collected": True}),
    ('A shelf holds, in order, Atlas, Cedar and Index. Give me a JSON object whose only key is "books" and whose value is the ordered array of titles. No prose or Markdown.',
     {"books": ["Atlas", "Cedar", "Index"]}),
    ('My meeting moved from Tuesday to Thursday. Return only JSON with exactly the keys "from" and "to", using the full capitalized day names.',
     {"from": "Tuesday", "to": "Thursday"}),
    ('The blue notebook costs 9 credits. I need a bare JSON object with a single key "item" containing an object with "color" (lowercase) and "price" (integer).',
     {"item": {"color": "blue", "price": 9}}),
    ('A seat has been reserved, but the row is unknown. Respond with just one JSON object. Use "reserved" for the boolean and "row" for a JSON null.',
     {"reserved": True, "row": None}),
    ('Read the pair 17 and 5. Supply the smaller and larger integers as "low" and "high" in a single JSON object. Return only the object.',
     {"low": 5, "high": 17}),
    ('I have no notes and no attachments. Reply in plain JSON only. "notes" must be an empty string and "attachments" must be an empty array. No other fields.',
     {"notes": "", "attachments": []}),
    ('A card reads A-7 / open. Convert that to one JSON object with "code" equal to the left part and "status" equal to the right part, trimming spaces. Include nothing else.',
     {"code": "A-7", "status": "open"}),
    ('The box had 12 pencils. Three were given away. Respond with only a JSON object mapping "remaining" to the resulting integer.',
     {"remaining": 9}),
    ('The first two tracks last 80 and 95 seconds. Return exactly one JSON object with only "durations", an array of integers in track order. Omit units and formatting.',
     {"durations": [80, 95]}),
    ('The draft is called First Light. It has not been approved. Emit one JSON object and no surrounding text. Use "title" for its exact title and "approved" for the boolean.',
     {"title": "First Light", "approved": False}),
    ('The room key for floor 3 is green. Give just the JSON object whose one key is the string "3" and whose value is the lowercase color. Do not use a code block.',
     {"3": "green"}),
    ('Create a JSON object storing the exact text between the brackets in the "caption" field. [The "quiet" car] No other fields or explanation.',
     {"caption": 'The "quiet" car'}),
    ('The 8 o’clock bus stops at Oak and then Hill. Only output a JSON object with "hour" as an integer and "stops" as an array of stop names in order.',
     {"hour": 8, "stops": ["Oak", "Hill"]}),
    ('There is one sale and zero returns. Produce raw JSON with exactly one top-level key "totals" holding an object with exactly two integer counts named "sales" and "returns". No other text.',
     {"totals": {"sales": 1, "returns": 0}}),
)


def panel():
    rows = []
    for block, (claim, base, target, other) in enumerate(DOCUMENTS):
        note, left, right = CREDITS[block % len(CREDITS)]
        if any(base.count(s) != 1 for s in ("@H", "@P", ">>>", "<<<")) or target == other:
            raise ValueError("passage invariant")
        if note.count("@A") != 1 or note.count("@B") != 1 or left == right:
            raise ValueError("credit invariant")
        variants = []
        for exclude, nuisance in product((False, True), repeat=2):
            passage = base.replace("@H", other if exclude else target).replace("@P", target if exclude else other)
            aside = note.replace("@A", right if nuisance else left).replace("@B", left if nuisance else right)
            paper = "\n\n".join([passage, aside] if block < 8 else [aside, passage])
            variants.append(paper)
            rows.append(dict(block=block, exclude=exclude, nuisance=nuisance, claim_text=claim, paper_text=paper))
        bags = [Counter(re.findall(r"\w+|[^\s\w]", s)) for s in variants]
        spans = {s.split(">>>", 1)[1].split("<<<", 1)[0] for s in variants}
        if len(set(variants)) != 4 or len(spans) != 1 or any(b != bags[0] for b in bags[1:]):
            raise ValueError("contrast is not matched")
    if len({r["paper_text"] for r in rows}) != 64 or len(rows) != 64 or len({p for p, _ in REQUESTS}) != 16:
        raise ValueError("panel size")
    # Stable opaque order, independent of the answer key. Each request is a separate conversation.
    return sorted(rows, key=lambda r: hashlib.sha256(r["paper_text"].encode()).hexdigest())
