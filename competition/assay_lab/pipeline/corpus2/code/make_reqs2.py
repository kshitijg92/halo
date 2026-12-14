"""corpus2 step 5: Nebius gpt-oss-120b extraction requests from units.jsonl. NOTHING IS SENT HERE.

Prompt and parser contract: SYSTEM, SCHEMA and MODEL are imported from casestudy/code/make_extract_reqs.py (byte-identical);
the user message template is the same as make_extract_reqs.build(). Generalised: the two candidate lists name any cancer cell line
and any drug/compound the unit detectors found (Cellosaurus id + surface spellings + up to 4 Cellosaurus synonyms; drug surface
forms + ALMANAC synonyms when the drug is an ALMANAC drug; the screen-name mapping is optional). Ledger lines are never listed.
Request fields are identical (req_id = unit_id, max_tokens 2000, temperature 0, reasoning_effort low, json_object).

Selection (deterministic): within a paper, units are interleaved round-robin over kinds (body, table_row, fig_caption, abstract)
and ordered by sha256('c2unit|SEED|unit_id') inside a kind; the per-paper cap k is the largest k <= 25 with
sum_p min(n_p, k) <= N; the remainder up to N takes the (k+1)-th unit of papers in sha256('c2paper|SEED|paper') order.
N = min(40,000, the largest N whose estimated cost x 1.3 <= $25), estimated per request as prompt_chars / 3.389 tokens x $0.15/M
+ 408 completion tokens x $0.60/M (3,308-call casestudy ledger: mean 1,117 prompt and 408 completion tokens, 3.389 chars/token).
Smoke file: 20 requests from the selected set (5 per kind where possible, hash order); the full run skips them once answered.
Two request files over ONE selection: extract/requests.req.jsonl (all papers) and extract/requests_epmc.req.jsonl (the subset whose
paper XML came from Europe PMC or the casestudy cache, i.e. not the externally written XML; see code/freeze.py). The smoke file is
drawn from the Europe PMC subset, so it is valid whichever file the coordinator launches.
Run: python3 -I -B code/make_reqs2.py -> extract/requests.req.jsonl, extract/requests_epmc.req.jsonl, extract/smoke.req.jsonl,
     extract/request_stats.json"""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/corpus2/code")
import common2 as C  # noqa: E402

sys.path.insert(0, str(C.AL / "casestudy/code"))
import make_extract_reqs as MX  # noqa: E402  (unchanged; SYSTEM, SCHEMA, MODEL, build)
from aliases import DRUGS, EXCLUDED_LINES, LINES  # noqa: E402

CAP_REQ, CAP_PER_PAPER, BUDGET_USD, MARGIN = 40000, 25, 25.0, 1.3
CHARS_PER_TOKEN, MEAN_COMPL, P_IN, P_OUT = 3.389, 408.0, 0.15e-6, 0.60e-6
KINDS = ["body", "table_row", "fig_caption", "abstract"]
SYN = json.loads((C.C2 / "lexicon/cancer_synonyms.json").read_text())


def cand_lists(u):
    lines = set()
    for x in u["cl_lines"]:
        lines.add(x["surface"])
        if x.get("id"):
            lines.add(x["id"])
        for s in SYN.get(x.get("ac") or "", [])[:5]:
            if not C.ledger_of_name(s):
                lines.add(s)
    for ln in u["lines"]:  # ALMANAC clean lines (original meaning): their alias spellings, as make_extract_reqs did
        lines |= set(LINES[ln])
    lines = {x for x in lines if not C.ledger_of_name(x)}
    drugs = set()
    for d in u["drugs"]:
        drugs.add(d["surface"])
        if d.get("nsc"):
            drugs |= {DRUGS[d["nsc"]][0], *DRUGS[d["nsc"]][1]}
    for n in u["nscs"]:
        drugs |= {DRUGS[n][0], *DRUGS[n][1]}
    # (lower, exact) key: str.lower alone leaves case-variant ties (HeLa / HELA) in set order, which varies per process
    return sorted(lines, key=lambda x: (x.lower(), x)), sorted(drugs, key=lambda x: (x.lower(), x))


def build(u):
    cand_lines, cand_drugs = cand_lists(u)
    ctx = ""
    if u.get("prev"):
        ctx += f"PREVIOUS SENTENCE: {u['prev']}\n"
    ctx += f"FOCUS ({u['kind']}): {u['text']}\n"
    if u.get("next"):
        ctx += f"NEXT SENTENCE: {u['next']}\n"
    if u.get("methods_hint"):
        ctx += f"METHODS HINT (same paper): {u['methods_hint']}\n"
    user = (f"Candidate cell lines (any spelling): {', '.join(cand_lines)}\nCandidate drugs: {', '.join(cand_drugs)}\n\n"
            f"<data>\n{ctx}</data>\n\n{MX.SCHEMA}")
    return {"req_id": u["unit_id"], "model": MX.MODEL, "max_tokens": 2000, "temperature": 0, "reasoning_effort": "low",
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": MX.SYSTEM}, {"role": "user", "content": user}]}


def est_cost(req):
    chars = sum(len(m["content"]) for m in req["messages"])
    return chars / CHARS_PER_TOKEN * P_IN + MEAN_COMPL * P_OUT


def contract_check(units):
    """For units that carry ALMANAC lines/drugs (original meaning), the original builder's request and ours must be identical
    except for the two candidate-list lines. Returns counts."""
    n = same = 0
    for u in units:
        if not (u["lines"] or u["excluded_lines"]) or not u["nscs"]:
            continue
        try:
            a = MX.build(u)
        except KeyError:
            continue
        b = build(u)
        n += 1
        ua, ub = a["messages"][1]["content"].split("\n", 2)[2], b["messages"][1]["content"].split("\n", 2)[2]
        same += (ua == ub and a["messages"][0] == b["messages"][0]
                 and {k: v for k, v in a.items() if k != "messages"} == {k: v for k, v in b.items() if k != "messages"})
        if n >= 300:
            break
    return {"compared": n, "identical_outside_candidate_lists": same}


def select(by_paper, N):
    total = sum(len(v) for v in by_paper.values())
    if total <= N:
        k = CAP_PER_PAPER
    else:
        k = 0
        for kk in range(1, CAP_PER_PAPER + 1):
            if sum(min(len(v), kk) for v in by_paper.values()) <= N:
                k = kk
            else:
                break
    chosen = [u for v in by_paper.values() for u in v[:k]]
    if k < CAP_PER_PAPER:
        for p in sorted(by_paper, key=lambda p: C.h("c2paper", C.SEED, p)):
            if len(chosen) >= N:
                break
            if len(by_paper[p]) > k:
                chosen.append(by_paper[p][k])
    return chosen, k


def main():
    units = C.read(C.C2 / "units.jsonl")
    papers = {p["paper"]: p for p in C.read(C.C2 / "units/papers.jsonl")}
    # final pre-request safety checks (already applied in units2.py; re-applied here)
    ok = [u for u in units if u["cl_lines"] and not C.is_test(u["paper"], papers.get(u["paper"], {}).get("doi"))
          and not papers.get(u["paper"], {}).get("excluded")]
    assert all(not C.ledger_of_name(x["surface"]) for u in ok for x in u["cl_lines"])
    by_paper = defaultdict(list)
    for u in ok:
        by_paper[u["paper"]].append(u)
    for p, us in by_paper.items():
        per_kind = {k: sorted([u for u in us if u["kind"] == k], key=lambda u: C.h("c2unit", C.SEED, u["unit_id"])) for k in KINDS}
        order, i = [], 0
        while len(order) < len(us):
            for k in KINDS:
                if i < len(per_kind[k]):
                    order.append(per_kind[k][i])
            i += 1
        by_paper[p] = order
    N = CAP_REQ
    while True:
        chosen, k = select(by_paper, N)
        reqs = [build(u) for u in chosen]
        cost = sum(est_cost(r) for r in reqs)
        if cost * MARGIN <= BUDGET_USD or N < 1000:
            break
        N = int(N * 0.95)
    ids = [r["req_id"] for r in reqs]
    assert len(ids) == len(set(ids))
    C.write(C.C2 / "extract/requests.req.jsonl", reqs)
    ufs = {u["unit_id"]: u["fetch_source"] for u in chosen}
    reqs_epmc = [r for r in reqs if ufs[r["req_id"]] != "external"]
    C.write(C.C2 / "extract/requests_epmc.req.jsonl", reqs_epmc)
    ukind = {u["unit_id"]: u["kind"] for u in chosen}
    smoke = []
    for kd in KINDS:
        cand = sorted([r for r in reqs_epmc if ukind[r["req_id"]] == kd], key=lambda r: C.h("c2smoke", C.SEED, r["req_id"]))
        smoke += cand[:5]
    if len(smoke) < 20:
        rest = sorted([r for r in reqs_epmc if r not in smoke], key=lambda r: C.h("c2smoke", C.SEED, r["req_id"]))
        smoke += rest[:20 - len(smoke)]
    C.write(C.C2 / "extract/smoke.req.jsonl", smoke[:20])
    chars = sorted(sum(len(m["content"]) for m in r["messages"]) for r in reqs)
    worst = sum(len(json.dumps(r["messages"])) / 2.0 * P_IN + r["max_tokens"] * P_OUT for r in reqs)
    st = {"generated_at": C.date_now(), "units_available": len(ok), "papers_with_units": len(by_paper),
          "requests": len(reqs), "per_paper_cap_k": k, "N_cap_used": N, "papers_in_requests": len({u["paper"] for u in chosen}),
          "requests_by_kind": dict(Counter(u["kind"] for u in chosen)),
          "requests_by_fetch_source": dict(Counter(u["fetch_source"] for u in chosen)),
          "papers_in_requests_by_fetch_source": dict(Counter(fs for _, fs in {(u["paper"], u["fetch_source"]) for u in chosen})),
          "requests_epmc_subset": len(reqs_epmc),
          "est_cost_epmc_subset_usd": round(sum(est_cost(r) for r in reqs_epmc), 2),
          "est_cost_epmc_subset_with_30pct_margin_usd": round(sum(est_cost(r) for r in reqs_epmc) * MARGIN, 2),
          "requests_mixed_ledger_units": sum(u.get("mixed_ledger", False) for u in chosen),
          "requests_by_best_drug_how": dict(Counter(min((d["how"] for d in u["drugs"]), key=["named_almanac", "named_list", "abbrev_defined",
                                                        "named_stem", "code", "compound_id"].index) for u in chosen)),
          "requests_by_pubyear": dict(sorted(Counter(u.get("year") for u in chosen).items(), key=lambda x: str(x[0]))),
          "prompt_chars_median": chars[len(chars) // 2], "prompt_chars_p99": chars[int(len(chars) * 0.99)], "prompt_chars_max": chars[-1],
          "est_prompt_tokens_total": round(sum(chars) / CHARS_PER_TOKEN),
          "est_cost_usd": round(cost, 2), "est_cost_with_30pct_margin_usd": round(cost * MARGIN, 2),
          "est_cost_at_casestudy_mean_per_call_usd": round(len(reqs) * 1.36375455 / 3308, 2),
          "worst_case_cost_usd_all_max_tokens": round(worst, 2), "budget_usd": BUDGET_USD,
          "smoke_requests": len(smoke[:20]), "smoke_by_kind": dict(Counter(ukind[r["req_id"]] for r in smoke[:20])),
          "contract_check": contract_check(ok)}
    (C.C2 / "extract/request_stats.json").write_text(json.dumps(st, indent=1) + "\n")
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
