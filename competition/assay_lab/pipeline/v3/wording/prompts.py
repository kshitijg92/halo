"""W2 generator and checker prompt templates. Written by agent code; contains NO claim sentence, dev text or
challenge text: only formal semantics, slot names, style cards and constraints.

Run T (train pool) and Run E (eval pool) use different templates, different style cards, different temperatures
and different seed ranges.
"""

# ---------------------------------------------------------------------------------------------------------------
# growth formal semantics (from the brief): no slots
GROWTH_DEFS_T = (
    "- endpoint: the treated record's live-cell count at the end of the assay (the table's endpoint column).\n"
    "- time_zero: the live-cell count for that same record at time zero, before treatment began (the time_zero control).\n"
    "- vehicle: the end-of-assay live-cell count of the matched untreated (vehicle) control (the vehicle control).")
GROWTH_DEFS_E = (
    "endpoint = cells alive in the treated wells when the assay stops (column `endpoint`)\n"
    "time_zero = cells alive in those same wells at the moment treatment starts (control `time_zero`)\n"
    "vehicle = cells alive at assay stop in the matching untreated wells (control `vehicle`)")
# Run-1 prompts (T-growth-1, E-growth-1) used GROWTH_FORMAL_V1 for both templates. A growth-builder agent frame
# written later (14:44) shares 5-grams with V1's "either" text, so top-up runs use per-template rewordings.
GROWTH_FORMAL_V1 = {
    "loss": "endpoint < time_zero\nBoundary: strict. When endpoint equals time_zero the claim is false.",
    "half": "2 × endpoint ≤ vehicle\nBoundary: inclusive. When 2 × endpoint equals vehicle exactly the claim is true.",
    "both": ("(endpoint < time_zero) AND (2 × endpoint ≤ vehicle)\nBoth comparisons must hold. "
             "Boundaries: the first is strict (a tie makes it false); the second is inclusive (a tie makes it true)."),
    "either": ("(endpoint < time_zero) OR (2 × endpoint ≤ vehicle), an inclusive OR: true when at least one comparison "
               "holds, including when both hold. The inclusiveness must be unmistakable. "
               "Boundaries: the first is strict (a tie makes it false); the second is inclusive (a tie makes it true)."),
}
GROWTH_FORMAL_T = {
    "loss": GROWTH_FORMAL_V1["loss"], "half": GROWTH_FORMAL_V1["half"], "both": GROWTH_FORMAL_V1["both"],
    "either": ("(endpoint < time_zero) OR (2 × endpoint ≤ vehicle), inclusive: the claim is false only when both "
               "comparisons fail, and true in every other case, the case where both succeed included. Make the "
               "inclusiveness unmistakable. Boundaries: the first is strict (a tie makes it false); the second is "
               "inclusive (a tie makes it true)."),
}
GROWTH_FORMAL_E = {
    "loss": "endpoint < time_zero (strict: equality does not satisfy it)",
    "half": "2 × endpoint ≤ vehicle (inclusive: equality satisfies it)",
    "both": "endpoint < time_zero ∧ 2 × endpoint ≤ vehicle (conjunction; first strict, second inclusive)",
    "either": ("endpoint < time_zero ∨ 2 × endpoint ≤ vehicle (inclusive disjunction; false only if neither part is "
               "satisfied; the variant must leave no doubt that satisfying both parts also counts; first part strict, "
               "second part inclusive)"),
}
GROWTH_FORMAL = GROWTH_FORMAL_V1  # claim-type list

# Tag-3 "either" runs (coordinator, JM-R results 14:45: either must read as unmistakably inclusive). A semantic
# requirement only; no sample phrasing.
SHAPE_T = {"clause": ("Write each as a clause, not a full sentence: start with a lowercase word or a placeholder and end "
                      "without a period, because it is inserted into a longer sentence later."),
           "sentence": "Write each as a complete sentence that starts with a capital letter or a placeholder and ends with a period."}
SHAPE_E = {"clause": ("Each variant is a clause rather than a sentence: lowercase start (or a placeholder) and no closing "
                      "period, since it gets embedded later."),
           "sentence": "Each variant is a full sentence beginning with a capital letter or a placeholder and ending in a period."}
TERM_T = "Use the protocol term '{term}' word for word."
TERM_E = "Keep the protocol term '{term}' exactly as written."
NO_META_T = "Do not mention a claim, a rule, a statistic or a verdict as such; state the finding itself."
NO_META_E = "Never refer to the claim, the rule, the statistic or any verdict as objects; just state the finding."
EITHER_EXPLICIT_T = ("The sentence itself must say, in your own words, that one comparison holding on its own is "
                     "sufficient, and that both holding also satisfies the claim.")
EITHER_EXPLICIT_E = ("Each variant must spell out, in its own wording, that satisfying a single part is already enough "
                     "and that satisfying both parts counts as well.")

# ---------------------------------------------------------------------------------------------------------------
# style cards: Run T and Run E use different card texts
CARDS_T = {
    "lab_notebook": "Lab-notebook register: clipped bench-notebook shorthand a scientist writes for themself, still a complete claim.",
    "qc_report": "QC-report register: the neutral voice of a quality-control report line that records a finding.",
    "paper_results": "Paper-results register: one formal sentence from the Results section of a research article.",
    "terse": "Terse register: as few words as possible (at most 12) while staying exact.",
    "symbolic": "Symbolic register: mix words with comparison symbols such as <, ≤ and ×, naming quantities by their table or slot names.",
    "negated_complement": ("Negated-complement register: state the claim by denying its opposite, with exactly the same "
                           "truth conditions; take care with strict versus inclusive boundaries when negating."),
    "clause_order": "Reordered register: open the sentence with the reference quantity or the condition, and put the measured quantity later.",
}
CARDS_E = {
    "plate_review": "Write it as a plate reviewer's sign-off remark summarising what the numbers show.",
    "screen_summary": "Write it like one line of a screening-campaign summary that a project lead circulates.",
    "figure_legend": "Write it in the present tense, as it would read inside a figure legend.",
    "status_field": "Telegraphic: like a status field or a table annotation, with minimal grammar.",
    "inequality": "Semi-formal: put the relation in inline inequality notation, embedded in a short sentence.",
    "complement": ("Phrase it through the complement: say what the measured quantity does not reach or does not exceed, "
                   "keeping identical truth conditions, including what happens at exact ties."),
    "inverted": "Inverted perspective: make the reference quantity the grammatical subject and describe the measured one relative to it.",
}

SYS_T = ("You write claim sentences for a laboratory-assay reasoning dataset. A claim is one declarative statement "
         "that a reader will check against a data table.")
SYS_E = "You draft alternative phrasings of benchmark statements about assay measurements."


def _groups_rule(slots, g, run):
    alt = set().union(*g["one_of"]) if g["one_of"] else set()
    req = [x for x in slots if x not in alt and x not in g["optional"]]
    br = lambda xs: ", ".join("{" + x + "}" for x in xs)  # noqa: E731
    if run == "T":
        out = f"Each sentence must contain each of these placeholders exactly once, copied literally with its braces: {br(req)}."
        for grp in g["one_of"]:
            out += f" It must also contain exactly one of {br(sorted(grp))}, which are alternative forms of the same value."
        if g["optional"]:
            out += f" {br(sorted(g['optional']))} may appear once or be left out."
        return out + " They are filled in later; do not replace them with values, and use no other braces."
    out = f"Keep these placeholders verbatim, braces included, once each per variant: {br(req)}."
    for grp in g["one_of"]:
        out += f" Include exactly one of {br(sorted(grp))} (two forms of one value)."
    if g["optional"]:
        out += f" {br(sorted(g['optional']))} is optional."
    return out + " Never substitute a value for a placeholder; no other braces."


def _slot_rule_t(slots, policy=None):
    if isinstance(policy, dict) and (policy["one_of"] or policy["optional"]):
        return _groups_rule(slots, policy, "T")
    if policy == "threshold_one_of":
        return ("Each sentence must contain exactly one threshold placeholder, copied literally with its braces: either "
                "{T} (the threshold as a fraction) or {Tp} immediately followed by a percent sign (the threshold in whole "
                "percent). Never write a number in its place; use no other braces.")
    if not slots:
        return "Do not use curly braces."
    names = ", ".join("{" + s + "}" for s in slots)
    return (f"Each sentence must contain each of these placeholders exactly once, copied literally with its braces: "
            f"{names}. They are filled in later; do not replace them with values, and use no other braces.")


def _slot_rule_e(slots, policy=None):
    if isinstance(policy, dict) and (policy["one_of"] or policy["optional"]):
        return _groups_rule(slots, policy, "E")
    if policy == "threshold_one_of":
        return ("Carry the threshold through exactly one placeholder, verbatim with braces: {T} for the fractional form, "
                "or {Tp} followed directly by % for the percent form. No literal threshold numbers; no other braces.")
    if not slots:
        return "No curly braces anywhere."
    names = " ".join("{" + s + "}" for s in slots)
    return (f"Keep these placeholders verbatim, braces included, once each per variant: {names}. "
            "Never substitute a value for a placeholder; no other braces.")


def user_t(defs, formal, slots, card, n, direct_counts=True, slot_policy=None, extra=None):
    cons = [
        f"Write {n} different claim sentences. Each must state exactly the formal claim: the same quantities, the same "
        "comparison direction, the same strict or inclusive boundary and the same logical connective. Add no condition "
        "and drop none.",
        "Each is a plain assertion of fact: no question, hedge, instruction or explanation.",
        "Mention no specific cell line, compound, dose, plate or any number the formal claim does not need.",
    ]
    if direct_counts:
        cons.append("Compare the quantities directly, not as ratios or percent changes.")
    if extra:
        cons.append(extra)
    cons += ["Use varied vocabulary and sentence structure across the sentences.", _slot_rule_t(slots, slot_policy)]
    body = "\n".join(f"{i}. {c}" for i, c in enumerate(cons, 1))
    return (f"Definitions:\n{defs}\n\nFormal claim:\n{formal}\n\nStyle card: {card}\n\nConstraints:\n{body}\n\n"
            'Return a JSON object: {"sentences": ["...", "..."]}')


def user_e(defs, formal, slots, card, n, direct_counts=True, slot_policy=None, extra=None):
    rules = [
        f"Give {n} variants. Every variant is one sentence and logically identical to the statement logic: same "
        "quantities, same direction, same boundary handling, same and/or structure.",
        "State it flatly as a finding. No hedging, no questions, no commentary.",
        "No named lines, drugs, doses, plates or extra numbers.",
    ]
    if direct_counts:
        rules.append("Relate the quantities directly rather than through ratios or percentage change.")
    if extra:
        rules.append(extra)
    rules += ["Unless the register says otherwise, describe the quantities in ordinary words.", _slot_rule_e(slots, slot_policy)]
    body = "\n".join("- " + r for r in rules)
    return (f"### Terms\n{defs}\n### Statement logic\n{formal}\n### Register\n{card}\n### Rules\n{body}\n"
            '### Output\nA JSON object of the form {"variants": [{"text": "..."}]}')


RUNS = {
    "T": {"system": SYS_T, "user": user_t, "cards": CARDS_T, "n": 5, "temperature": 0.9, "top_p": 0.95,
          "seed_base": 1000, "max_tokens": 700},
    "E": {"system": SYS_E, "user": user_e, "cards": CARDS_E, "n": 4, "temperature": 1.05, "top_p": 0.9,
          "seed_base": 7000, "max_tokens": 700},
}

# ---------------------------------------------------------------------------------------------------------------
# checkers (blind to the intended claim type)

GROWTH_CHECK_A_SYS = ("You are a careful logician. You formalise exactly what one sentence about a cell-growth assay "
                      "literally asserts. You do not improve or judge the sentence.")
GROWTH_CHECK_A_USER = """Quantities:
E = the treated record's live-cell count at the end of the assay ("endpoint").
B = the live-cell count of that record at time zero, before treatment ("time_zero", the starting or baseline count).
V = the end-of-assay live-cell count of the matched untreated or vehicle control ("vehicle", the control).

Sentence: "{text}"

Write what the sentence asserts as comparisons of the form (left_coef × left_var) op (right_coef × right_var), joined by one connective (single, and, or, xor). Fractions and percentages of a count become coefficients. Be exact about strict versus non-strict comparisons, and about negation.
Set "ambiguous" to true if a reasonable reader could take a different logical form (for example an "or" that could mean exclusive or, a boundary that could be strict or inclusive, or a count that could refer to something else).
Set "representable" to false if the sentence asserts anything that cannot be written this way: an extra condition, a ratio or fold change that would need division, a hedge, or a statement that is not a claim about these counts."""

GROWTH_CHECK_A_SCHEMA = {
    "type": "object",
    "properties": {
        "representable": {"type": "boolean"},
        "ambiguous": {"type": "boolean"},
        "connective": {"type": "string", "enum": ["single", "and", "or", "xor"]},
        "negate_all": {"type": "boolean"},
        "clauses": {"type": "array", "items": {
            "type": "object",
            "properties": {"left_coef": {"type": "number"}, "left_var": {"type": "string", "enum": ["E", "B", "V"]},
                           "op": {"type": "string", "enum": ["<", "<=", ">", ">=", "==", "!="]},
                           "right_coef": {"type": "number"}, "right_var": {"type": "string", "enum": ["E", "B", "V"]},
                           "negated": {"type": "boolean"}},
            "required": ["left_coef", "left_var", "op", "right_coef", "right_var", "negated"],
            "additionalProperties": False}},
    },
    "required": ["representable", "ambiguous", "connective", "negate_all", "clauses"],
    "additionalProperties": False,
}

GROWTH_CHECK_B_SYS = "You convert statements into code. Reply with JSON only."
GROWTH_CHECK_B_USER = """Three numbers describe one treated sample in a cell-counting experiment:
- E: how many cells were counted in the treated sample when the experiment finished;
- B: how many cells that sample had when treatment started (time zero);
- V: how many cells the matching untreated (vehicle) sample had when the experiment finished.

Statement: "{text}"

Translate the statement into ONE Python boolean expression that uses only E, B, V, numeric literals, + - * /, the comparisons < <= > >= == !=, and, or, not, and parentheses. Keep strict and non-strict comparisons exactly as stated. If the statement cannot be written this way, set expr to null.
Reply as {{"expr": "..."}}"""

# Generic checker for slot families (cp, v2, kill): which claim type, and does it keep the comparator direction.
TYPE_CHECK_A_SYS = ("You are a careful logician who classifies claim templates. Placeholders in braces stand for values "
                    "filled in later.")
TYPE_CHECK_A_USER = """These are the formal claim types of one assay family:
{types}

Template: "{text}"

Decide which ONE claim type the template states exactly (same quantities, same comparison direction, same strict or inclusive boundary, same connective), or "none" if it matches none exactly, adds a condition, drops one, or is ambiguous between readings.
Also report, for the type you chose, whether the template's comparison direction is the same as the formal definition's ("same"), reversed ("reversed"), or not applicable ("n/a")."""

TYPE_CHECK_B_SYS = "You match statements to formal definitions. Reply with JSON only."
TYPE_CHECK_B_USER = """Statement template (text in braces is a placeholder for a value):
"{text}"

Candidate formal definitions:
{types}

Which single definition does the template express with exactly the same meaning, including direction and whether the boundary is strict or inclusive? If none matches exactly, answer "none".
Reply as {{"type": "<name or none>", "reason": "<one short clause>"}}"""


def type_check_a_schema(names):
    return {"type": "object",
            "properties": {"claim_type": {"type": "string", "enum": list(names) + ["none"]},
                           "direction": {"type": "string", "enum": ["same", "reversed", "n/a"]},
                           "ambiguous": {"type": "boolean"}},
            "required": ["claim_type", "direction", "ambiguous"], "additionalProperties": False}
