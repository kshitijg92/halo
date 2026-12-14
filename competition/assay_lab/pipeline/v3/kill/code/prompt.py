"""Model-facing text for the Assay Lab v2 pilot (identical for every system)."""

PREAMBLE = """# Assay Lab: audit a claim about an assay table

A colleague made a claim about the assay table described below. Investigate it with the actions in the menu (one JSON action per reply), within the budget, then give a verdict with cited evidence. You never see the whole table; a deterministic runner computes each action on it and returns the result. Judge the claim only by the measurement rules given for this case.

## Verdicts
`supported` (under the rules, the table's evidence satisfies the claim), `refuted` (under the rules, the evidence violates the claim), `unresolved` (under the rules, the table cannot settle the claim)."""

MENU = """## Menu (every action costs 1 budget unit)
- inspect `schema`: number of rows and the distinct values of every key column. `{"action": "inspect", "target": "schema"}`
- inspect `rows`: the rows matching a filter (first 12 shown) and their count. `{"action": "inspect", "target": "rows", "args": {"where": {...}}}`
- analysis `summarize`: n, n_null, mean, median, min, max and range (max - min) of one measure column (or a list of measure columns, pooled) over the rows matching a filter. `{"action": "analysis", "name": "summarize", "args": {"where": {...}, "column": "<measure column>"}}`
- analysis `groupby`: the rows matching a filter, split by the values of one key column; for each group g: n[g], mean[g], median[g] and range[g] of one measure column, plus n_groups. `{"action": "analysis", "name": "groupby", "args": {"where": {...}, "by": "<key column>", "column": "<measure column>"}}`
- control `compare`: two row sets a and b (each a filter plus a measure column; the columns may differ): n, mean and median of each, diff_mean = mean_a - mean_b, ratio_mean = mean_a / mean_b, ratio_median = median_a / median_b. `{"action": "control", "name": "compare", "args": {"a": {"where": {...}, "column": "..."}, "b": {"where": {...}, "column": "..."}}}`

Filters: `where` maps key-column names to one value or a list of allowed values, e.g. {"compound": "X", "conc_uM": 0.1}. Strings match case-insensitively; numbers match within 1%. Use the table's own units. An empty filter {} selects every row."""

FORMAT = """## Reply format (JSON only, one object per reply)
- one of the actions above, or
- {"action": "verdict", "verdict": "supported|refuted|unresolved", "evidence": [{"ref": "<ref of an observation you received>", "field": "<field name exactly as shown>", "value": <value copied from it>}], "note": "<one sentence>"}
Every observation starts with its `ref`. Cite the fields that decide your verdict (for a group statistic the field name includes the group, e.g. "mean[0.1]"); copy each value exactly (a value shown as null is cited as null). Every citation must come from an observation you received in this episode. After your last action you get one free verdict turn."""


def first_prompt(claim, desc):
    return f"{PREAMBLE}\n\n## Claim\n{claim}\n\n## Case\n{desc}\n\n{MENU}\n\n{FORMAT}"
