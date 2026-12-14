"""GH-I wording lane: independently generated claim sentences for the four frozen growth intents.

Generator: Nebius `openai/gpt-oss-120b` (Apache-2.0). V3's wording generator was Qwen3-30B-A3B; gpt-oss-120b was only a V3
*checker* and none of its output entered V3 data. The prompts below were written for GH-I by a Claude agent: they hold the
formal semantics only. No V3 prompt text, no V3 claim sentence, no dev/final text and no example sentence is included.

Independent semantic check: two BLIND formal translations (the translator never sees the intended intent), each scored with
the frozen semantics on the exact grid of assay_lab/v3/wording/growth_sem.py (imported read-only; its reference truth is the
FROZEN growth env's decide(), nulls included, Kleene logic). A sentence passes only if BOTH translations match its intended
intent on every grid point (classify == [intent]):
  T1  Qwen/Qwen3-30B-A3B-Instruct-2507 -> Python boolean expression over E, B, V   (growth_sem.eval_expr)
  T2  deepseek-ai/DeepSeek-V4.1-Flash-1017 -> structured clauses                    (growth_sem.eval_structured)
Neither checker is the generator. Checker outputs never enter the data.

Subcommands (python3 -I -B wording_indep.py <cmd> ...):
  gen-req      write generation requests          -> work/nebius/<run>.req.jsonl
  parse-gen    responses -> candidates            -> work/wording/candidates.jsonl
  check-req    candidates -> checker requests     -> work/nebius/<run>.req.jsonl
  eval-check   checker responses -> verdicts      -> work/wording/checked.jsonl
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
GEN_MODEL = "openai/gpt-oss-120b"
T1_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
T2_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
INTENTS = ("loss", "half", "both", "either")

# ------------------------------------------------------------------ generation prompts (formal semantics only)
GEN_SYSTEM = ("You write single-sentence scientific statements about one drug-treated sample in a cell-growth experiment. "
              "You reply with JSON only.")
QUANTITIES = (
    "Three quantities, all about the same treated sample in one growth experiment:\n"
    "- E: the treated sample's measurement at the end of the experiment.\n"
    "- B: the same sample's measurement taken when treatment started (its time-zero baseline).\n"
    "- V: the end-of-experiment measurement of the matched vehicle control (cells that received only the drug solvent).")
FORMAL = {
    "loss": "E < B. The comparison is strict: if E equals B, the statement is false.",
    "half": ("E <= V / 2, i.e. 2 * E <= V. The comparison is inclusive: if E is exactly half of V, the statement is true."),
    "both": ("(E < B) AND (E <= V / 2). Both parts must hold for the statement to be true. The first part is strict "
             "(E equal to B fails it); the second is inclusive (E exactly half of V passes it)."),
    "either": ("(E < B) OR (E <= V / 2), where OR is inclusive: the statement is true when at least one part holds, "
               "including when both hold, and false only when neither holds. A reader must not be able to take it as "
               "'one or the other but not both', nor as requiring both. The first part is strict (E equal to B fails "
               "it); the second is inclusive (E exactly half of V passes it)."),
}
STYLES = {
    "eln": "Register: a line in an electronic lab-notebook entry, written by the scientist who ran the plate.",
    "preprint": "Register: a sentence from the results paragraph of a pharmacology preprint.",
    "mentor": "Register: a plain-language explanation a mentor gives a new rotation student about this sample.",
    "db_note": "Register: a compact annotation field in a compound-screening database; minimal grammar is fine.",
    "reviewer": "Register: a peer reviewer restating, in one sentence, what the authors report for this sample.",
    "slide": ("Register: a bullet on a group-meeting slide about one hit; it may open with the reference measurement "
              "instead of the treated sample."),
}


def gen_user(intent, style, n):
    return (f"{QUANTITIES}\n\nThe statement must be true exactly when: {FORMAL[intent]}\n\n"
            f"Write {n} different sentences, each asserting exactly that condition about the treated sample.\n"
            "Requirements:\n"
            "1. Identical truth conditions to the condition above for every possible value of E, B and V: the same "
            "quantities, the same direction, the same strict or inclusive boundary and the same logical connective. "
            "Add nothing and leave nothing out.\n"
            "2. One sentence each, at most 35 words, in English. Vary the vocabulary and the sentence structure across "
            "the sentences instead of reusing one template.\n"
            "3. Name the quantities in ordinary scientific words, never as the letters E, B or V.\n"
            "4. No placeholders or braces. Do not name a drug, cell line, dose or measured value; a number may appear "
            "only to express the halving (as a factor, fraction or percentage).\n"
            "5. State the finding itself. Do not mention a claim, a hypothesis, a rule, a test outcome or whether "
            "anything is true or false.\n"
            f"{STYLES[style]}\n\n"
            'Reply with JSON only: {"sentences": ["...", "..."]}')


# ------------------------------------------------------------------ checker prompts (blind: no intent shown)
VARS = ("Variables:\n"
        "E = the treated sample's measurement at the end of the experiment\n"
        "B = the same treated sample's measurement when treatment started (time zero)\n"
        "V = the matched vehicle (solvent-only) control's measurement at the end of the experiment")
T1_SYSTEM = "You translate scientific statements into exact logic. You reply with JSON only."
T2_SYSTEM = "You convert scientific statements into exact formal comparisons. You reply with JSON only."


def t1_user(s):
    return (f"{VARS}\n\nTranslate the statement below into ONE Python boolean expression over E, B and V that is true "
            "exactly when the statement is true. Use only E, B, V, numeric constants, + - *, comparison operators "
            "(<, <=, >, >=, ==, !=), and/or/not, and parentheses. Do not divide: for example write 'E is below one third "
            "of B' as 3*E < B. Be exact about strict versus inclusive comparisons and about whether an 'or' allows both "
            "parts to hold. If the statement is ambiguous, or says something that E, B and V cannot express, set "
            "\"ambiguous\" to true.\n\n"
            f"Statement: <<<{s}>>>\n\n"
            'Reply with JSON only: {"expr": "...", "ambiguous": false}')


def t2_user(s):
    return (f"{VARS}\n\nRewrite the statement below as comparisons of the form (left_coef * left_var) op "
            "(right_coef * right_var), with left_var and right_var each one of \"E\", \"B\", \"V\", numeric coefficients, "
            "and op one of \"<\", \"<=\", \">\", \">=\", \"==\", \"!=\"; each clause may be negated. Combine the clauses "
            "with one connective: \"single\" (exactly one clause), \"and\", \"or\" (inclusive: true if at least one "
            "clause holds), or \"xor\" (exactly one clause holds). Set negate_all to true only if the whole combination "
            "is negated. Be exact about strict versus inclusive comparisons. Set \"representable\" to false if the "
            "statement cannot be written this way, and \"ambiguous\" to true if it has more than one reasonable "
            "reading.\n\n"
            f"Statement: <<<{s}>>>\n\n"
            'Reply with JSON only, in this shape (the clause shown is only a format illustration): '
            '{"representable": true, "ambiguous": false, "connective": "single", "negate_all": false, '
            '"clauses": [{"left_coef": 3, "left_var": "E", "op": ">=", "right_coef": 1, "right_var": "V", '
            '"negated": false}]}')


# ------------------------------------------------------------------ helpers
def jl(p):
    p = Path(p)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def wjl(p, rows):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows))


def sid(text):
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def parse_json_obj(text):
    if not isinstance(text, str):
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        return json.loads(t)
    except ValueError:
        m = re.search(r"\{.*\}", t, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except ValueError:
                return None
    return None


PUNCT = str.maketrans({"‐": "-", "‑": "-", "‒": "-", " ": " ", " ": " ",
                       "‘": "'", "’": "'", "“": '"', "”": '"'})


def norm_text(s):
    """Whitespace collapse + typographic hyphens/quotes/no-break spaces to ASCII (deterministic, disclosed)."""
    return " ".join(s.translate(PUNCT).split())


SURFACE_BAD = [
    (re.compile(r"[{}]"), "braces"),
    (re.compile(r"\b(claim|hypothes\w*|verdict|supported|refuted|unresolved|true|false)\b", re.I), "meta_word"),
    (re.compile(r"\b[EBV]\b"), "bare_letter_variable"),
]


def surface_issues(s):
    out = [name for rx, name in SURFACE_BAD if rx.search(s)]
    if len(s.split()) > 40:
        out.append("too_long")
    if not s.strip():
        out.append("empty")
    return out


# ------------------------------------------------------------------ subcommands
def cmd_gen_req(a):
    reqs = []
    for intent in INTENTS:
        for k, style in enumerate(STYLES):
            for rep in range(a.reps):
                rid = f"{a.run}:{intent}:{style}:{rep}"
                reqs.append({"req_id": rid, "model": GEN_MODEL, "max_tokens": a.max_tokens, "temperature": 1.0,
                             "top_p": 0.95, "seed": 20261205 + 100 * k + rep, "reasoning_effort": a.effort,
                             "messages": [{"role": "system", "content": GEN_SYSTEM},
                                          {"role": "user", "content": gen_user(intent, style, a.n)}],
                             "meta": {"intent": intent, "style": style, "rep": rep}})
                if a.limit and len(reqs) >= a.limit:
                    break
            if a.limit and len(reqs) >= a.limit:
                break
        if a.limit and len(reqs) >= a.limit:
            break
    wjl(a.out, reqs)
    print(json.dumps({"requests": len(reqs), "out": a.out}))


def cmd_parse_gen(a):
    reqs = {r["req_id"]: r for f in a.req for r in jl(f)}
    seen, cands, bad = set(), [], []
    for f in a.resp:
        for r in jl(f):
            if r.get("status") != 200:
                bad.append({"req_id": r["req_id"], "why": "status", "status": r.get("status")})
                continue
            meta = reqs[r["req_id"]]["meta"]
            obj = parse_json_obj(r.get("content"))
            sents = obj.get("sentences") if isinstance(obj, dict) else None
            if not isinstance(sents, list):
                bad.append({"req_id": r["req_id"], "why": "unparsable", "finish": r.get("finish_reason")})
                continue
            for j, s in enumerate(sents):
                if not isinstance(s, str):
                    continue
                s = norm_text(s)
                key = s.lower()
                if key in seen:
                    continue
                seen.add(key)
                cands.append({"cand_id": f"{meta['intent']}:{sid(s)}", "intent": meta["intent"], "style": meta["style"],
                              "req_id": r["req_id"], "pos": j, "text": s, "surface_issues": surface_issues(s),
                              "generator": GEN_MODEL})
    wjl(a.out, cands)
    from collections import Counter
    print(json.dumps({"candidates": len(cands), "by_intent": Counter(c["intent"] for c in cands),
                      "surface_flagged": sum(bool(c["surface_issues"]) for c in cands), "bad_responses": bad}))


def cmd_check_req(a):
    cands = [c for c in jl(a.cands) if not c["surface_issues"]]
    if a.only:
        keep = {x.strip() for x in Path(a.only).read_text().split() if x.strip()}
        cands = [c for c in cands if c["cand_id"] in keep]
    reqs = []
    for c in cands:
        if a.which == "t1":
            msgs = [{"role": "system", "content": T1_SYSTEM}, {"role": "user", "content": t1_user(c["text"])}]
            reqs.append({"req_id": f"{a.run}:t1:{c['cand_id']}", "model": T1_MODEL, "max_tokens": 300,
                         "temperature": 0.0, "seed": 7, "messages": msgs, "meta": {"cand_id": c["cand_id"]}})
        else:
            msgs = [{"role": "system", "content": T2_SYSTEM}, {"role": "user", "content": t2_user(c["text"])}]
            reqs.append({"req_id": f"{a.run}:t2:{c['cand_id']}", "model": T2_MODEL, "max_tokens": a.max_tokens,
                         "temperature": 0.0, "seed": 7, "messages": msgs, "meta": {"cand_id": c["cand_id"]}})
        if a.limit and len(reqs) >= a.limit:
            break
    wjl(a.out, reqs)
    print(json.dumps({"requests": len(reqs), "which": a.which, "out": a.out}))


def _load_sem():
    sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3/wording")
    import growth_sem  # noqa: E402  (installs the V3 guard; imports the frozen growth.py read-only)
    return growth_sem


def cmd_eval_check(a):
    S = _load_sem()
    cands = {c["cand_id"]: c for c in jl(a.cands)}
    reqs = {r["req_id"]: r for f in a.req for r in jl(f)}
    res = {"t1": {}, "t2": {}}
    for f in a.resp:
        for r in jl(f):
            if r.get("status") != 200:
                continue
            which = r["req_id"].split(":")[1]
            cid = reqs[r["req_id"]]["meta"]["cand_id"]
            res[which][cid] = r
    out = []
    for cid, c in cands.items():
        row = dict(c)
        for which in ("t1", "t2"):
            r = res[which].get(cid)
            if r is None:
                row[which] = {"status": "missing"}
                continue
            obj = parse_json_obj(r.get("content"))
            if not isinstance(obj, dict):
                row[which] = {"status": "unparsable"}
                continue
            if which == "t1":
                if obj.get("ambiguous"):
                    truth, err = None, "ambiguous"
                else:
                    truth, err = S.eval_expr(obj.get("expr"))
                form = obj.get("expr")
            else:
                truth, err = S.eval_structured(obj)
                form = {k: obj.get(k) for k in ("representable", "ambiguous", "connective", "negate_all", "clauses")}
            cls = S.classify(truth) if err is None else []
            row[which] = {"status": "ok" if err is None else err, "form": form, "classify": cls,
                          "diff_vs_intent": S.diff_count(truth, c["intent"]) if err is None else None,
                          "match": cls == [c["intent"]]}
        row["semantic_pass"] = bool(row["t1"].get("match") and row["t2"].get("match"))
        out.append(row)
    wjl(a.out, out)
    from collections import Counter
    print(json.dumps({"checked": len(out), "t1_match": sum(bool(r["t1"].get("match")) for r in out),
                      "t2_match": sum(bool(r["t2"].get("match")) for r in out),
                      "both_match_by_intent": Counter(r["intent"] for r in out if r["semantic_pass"]),
                      "grid": S.grid_stats()}, default=str))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("gen-req")
    g.add_argument("--run", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--n", type=int, default=12)
    g.add_argument("--reps", type=int, default=1)
    g.add_argument("--max-tokens", type=int, default=6000)
    g.add_argument("--effort", default="medium")
    g.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("parse-gen")
    p.add_argument("--req", nargs="+", required=True)
    p.add_argument("--resp", nargs="+", required=True)
    p.add_argument("--out", required=True)
    c = sp.add_parser("check-req")
    c.add_argument("--run", required=True)
    c.add_argument("--cands", required=True)
    c.add_argument("--which", choices=("t1", "t2"), required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--max-tokens", type=int, default=1500)
    c.add_argument("--limit", type=int, default=0)
    c.add_argument("--only")
    e = sp.add_parser("eval-check")
    e.add_argument("--cands", required=True)
    e.add_argument("--req", nargs="+", required=True)
    e.add_argument("--resp", nargs="+", required=True)
    e.add_argument("--out", required=True)
    a = ap.parse_args()
    {"gen-req": cmd_gen_req, "parse-gen": cmd_parse_gen, "check-req": cmd_check_req, "eval-check": cmd_eval_check}[a.cmd](a)


if __name__ == "__main__":
    main()
