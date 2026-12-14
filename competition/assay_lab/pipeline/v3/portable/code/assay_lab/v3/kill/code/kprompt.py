"""Model-facing text for the kill test. The pilot's PREAMBLE, MENU and FORMAT (prompt.py, frozen copy) are reused verbatim; only what a
mechanic changes is changed:
  M1: the last preamble sentence points to the protocol, and the menu gains `inspect protocol`;
  M4: the menu has only inspect schema / inspect rows (no analysis or control actions), and rows shows up to 30 rows;
  M2, M3: identical to the pilot."""
import prompt as P

PRE_PILOT = P.PREAMBLE
PRE_M1 = P.PREAMBLE.replace("Judge the claim only by the measurement rules given for this case.",
                            "Judge the claim only by the lab's protocol document for this case (its sections are listed in the case; the "
                            "measurement rules are in the protocol, not in this prompt).")
assert PRE_M1 != PRE_PILOT

PROTOCOL_LINE = ("- inspect `protocol`: the text of one section of the lab's protocol document. "
                 "`{\"action\": \"inspect\", \"target\": \"protocol\", \"args\": {\"section\": \"<section number>\"}}`")
MENU_M1 = P.MENU.replace("\n- inspect `rows`", "\n" + PROTOCOL_LINE + "\n- inspect `rows`")
assert MENU_M1 != P.MENU

MENU_M4 = """## Menu (every action costs 1 budget unit)
- inspect `schema`: number of rows and the distinct values of every key column. `{"action": "inspect", "target": "schema"}`
- inspect `rows`: the rows matching a filter (first 30 shown) and their count. `{"action": "inspect", "target": "rows", "args": {"where": {...}}}`
This runner computes no statistics: there are no analysis or control actions. Compute any statistic you need yourself from the rows you inspected.

Filters: `where` maps key-column names to one value or a list of allowed values, e.g. {"compound": "X", "conc_uM": 0.1}. Strings match case-insensitively; numbers match within 1%. Use the table's own units. An empty filter {} selects every row."""

FORMAT_M4 = P.FORMAT.replace(
    "Cite the fields that decide your verdict (for a group statistic the field name includes the group, e.g. \"mean[0.1]\"); copy each value exactly (a value shown as null is cited as null).",
    "Cite the values that decide your verdict: for a statistic you computed, cite every row value it uses, as one citation per column with "
    "the column name as `field` and the list of values copied from the rows as `value`, e.g. {\"ref\": \"rows:...\", \"field\": \"GRvalue\", "
    "\"value\": [0.41, 0.38, 0.45]}; copy each value exactly. Put the statistic you computed in the note.")
assert FORMAT_M4 != P.FORMAT


def first_prompt(mech, claim, desc):
    if mech == "M1":
        return f"{PRE_M1}\n\n## Claim\n{claim}\n\n## Case\n{desc}\n\n{MENU_M1}\n\n{P.FORMAT}"
    if mech == "M4":
        return f"{PRE_PILOT}\n\n## Claim\n{claim}\n\n## Case\n{desc}\n\n{MENU_M4}\n\n{FORMAT_M4}"
    return P.first_prompt(claim, desc)
