"""Stage 2 (optional): offline GRPO rows for the Methods reader with a verifiable, graded reward. CPU only, no labels.
Usage:
  make_grpo.py build --sft-meta TRAIN.jsonl.meta.jsonl --sft-rows TRAIN.jsonl --samples GEN.jsonl [GEN2 ...] --out ROWS.jsonl
                     [--format extract|bind] [--drop-tied] [--min-group 4]
  make_grpo.py add-external --rows ROWS.jsonl --scored SCORED.jsonl --weight 0.5 --out ROWS_WC.jsonl
                     the White Circle ablation arm: SCORED = `halo run score-offline-grpo <yaml with only a whitecircle term>
                     --input ROWS.jsonl --output SCORED.jsonl` (the coordinator runs it; this script calls nothing); reward becomes
                     (composite + w * external) / (1 + w); a completion Halo could not score (dropped there) is dropped here
  make_grpo.py selftest        fake samples; reports the tie rate of the binary reward vs the composite reward
The prompts are the SFT train rows' prompts (paper-disjoint from val, test and dev by make_sft.py). SAMPLES are K student
completions per prompt from the stage-1 checkpoint (baseline/run_gen_student.py --n K, the run_gen.py schema with a sample
index in the id). REFERENCE = the teacher's agreed label and fields from the SFT meta and target (never a hidden label).

REWARD (per completion, in [0, 1]; weights fixed here before any sample exists):
  0                       if the reply does not parse (parse_m.parse_extract; bind adds the experiment object)
  else ( 1.00 * [rule verdict == teacher verdict]
       + 0.25 * Jaccard(student failing-rule codes, teacher failing-rule codes)   (both empty -> 1)
       + 0.25 * fraction of the 7 field values equal to the teacher's            (hours: same number / same set)
       + 0.25 * fraction of stated fields whose quote is non-empty and verbatim in the input   (teacher-free)
       + 0.15 * [bind: experiment quote verbatim AND it names the claim's cell line and drug as written]  (bind only)
       ) / (1.75 bind | 1.60 extract)
A binary verdict reward ties whole groups (Halo's own GSM8K offline rows: 1,201 and 1,304 of 1,400 groups tied), and a tied
group carries zero advantage; the graded terms break most ties. Output rows: Halo's offline GRPO schema
{prompt, completions, rewards} (agent-docs/training-methods/grpo/offline.md), one row per prompt (= one group)."""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/methods_train")
import common_mt as C  # noqa: E402

PM, RM = C.PM, C.RM
W_VERDICT, W_REASON, W_FIELDS, W_QUOTES, W_BIND = 1.0, 0.25, 0.25, 0.25, 0.15
THINK_END = ("</think>", "[/THINK]")


def _alnum(s):
    return re.sub(r"[^A-Z0-9]", "", (s or "").upper())


def _hours_eq(a, b):
    if isinstance(a, list) or isinstance(b, list):
        return sorted(a if isinstance(a, list) else [a]) == sorted(b if isinstance(b, list) else [b])
    if a == "not stated" or b == "not stated":
        return a == b
    return abs(float(a) - float(b)) < 1e-6


def parse_student(fmt, visible):
    k = PM.parse_extract(visible)
    if k[0] != "ok":
        return None
    d = k[1]
    if fmt == "bind":
        d["_experiment"] = None
        for o in reversed(PM.json_objects(visible)):
            if isinstance(o.get("experiment"), dict):
                d["_experiment"] = {x: str(o["experiment"].get(x) or "") for x in ("location", "assay", "quote")}
                break
    return d


def reward(fmt, visible, ref, user_text, line=None, drug=None):
    """-> (reward in [0,1], parts). ref = {'scope', 'reasons', 'fields': {field: value}} from the teacher (SFT meta/target)."""
    d = parse_student(fmt, visible)
    if d is None:
        return 0.0, {"parse": False}
    scope, reasons = RM.decide(d)
    parts = {"parse": True, "verdict": float(scope == ref["scope"])}
    a, b = set(reasons), set(ref["reasons"])
    parts["reason"] = 1.0 if not a and not b else len(a & b) / len(a | b)
    eq = [(_hours_eq(d[f], ref["fields"][f]) if f == "exposure_hours" else d[f] == ref["fields"][f]) for f in C.FIELDS]
    parts["fields"] = sum(eq) / len(eq)
    stated = [f for f in C.FIELDS if d[f] != "not stated"]
    parts["quotes"] = (sum(PM.quote_verbatim(d["_quotes"].get(f, ""), user_text) is True for f in stated) / len(stated)) if stated else 1.0
    tot = W_VERDICT * parts["verdict"] + W_REASON * parts["reason"] + W_FIELDS * parts["fields"] + W_QUOTES * parts["quotes"]
    den = W_VERDICT + W_REASON + W_FIELDS + W_QUOTES
    if fmt == "bind":
        e = d.get("_experiment") or {}
        q = e.get("quote", "")
        ok = bool(q) and PM.quote_verbatim(q, user_text) is True and bool(line and drug) and _alnum(line) in _alnum(q) and _alnum(drug) in _alnum(q)
        parts["bind"] = float(ok)
        tot += W_BIND * parts["bind"]
        den += W_BIND
    return round(tot / den, 6), parts


def binary_reward(fmt, visible, ref):
    d = parse_student(fmt, visible)
    return 0.0 if d is None else float(RM.decide(d)[0] == ref["scope"])


def visible_of(g):
    v = g.get("visible")
    if v is not None:
        return v
    if g.get("think_closed") is False:      # an unclosed reasoning block (also one the prompt opened): no answer
        return ""
    raw = g.get("raw", "")
    for m in THINK_END:
        if m in raw:
            return raw[raw.rfind(m) + len(m):].strip()
    return raw.strip()


def ref_from(meta, row):
    tgt = json.loads(row["messages"][-1]["content"])
    fields = {f: (tgt[f]["value"] if not isinstance(tgt[f]["value"], int) else float(tgt[f]["value"])) for f in C.FIELDS}
    return {"scope": meta["teacher_scope"], "reasons": meta["teacher_reasons"], "fields": fields}


def build_rows(metas, rows, samples, fmt, min_group=4, drop_tied=False):
    by_eid = {}
    for g in samples:
        by_eid.setdefault(g["episode_id"], []).append(g)
    out, stats = [], Counter()
    for m, r in zip(metas, rows):
        if m["format"] != fmt or m.get("duplicate_for_balance"):
            continue
        gs = sorted(by_eid.get(m["episode_id"], []), key=lambda g: g["id"])
        if len(gs) < min_group:
            stats["groups_too_small"] += 1
            continue
        ref = ref_from(m, r)
        prompt = r["messages"][:-1]
        user = prompt[-1]["content"]
        comps, rews, bins = [], [], []
        for g in gs:
            vis = visible_of(g)
            rw, _ = reward(fmt, vis, ref, user, m.get("line_as_written"), m.get("drug_as_written"))
            rews.append(rw)
            bins.append(binary_reward(fmt, vis, ref))
            msg = {"role": "assistant", "content": vis}
            think = g.get("raw", "")[:len(g.get("raw", "")) - len(vis)] if g.get("raw") else ""
            if think.strip() and any(t in think for t in THINK_END):
                msg["reasoning_content"] = re.sub(r"^\s*<think>|</think>\s*$", "", think.strip()).strip()
            comps.append([msg])
        tied, tied_bin = len(set(rews)) == 1, len(set(bins)) == 1
        stats["groups"] += 1
        stats["tied_composite"] += tied
        stats["tied_binary"] += tied_bin
        if drop_tied and tied:
            stats["dropped_tied"] += 1
            continue
        out.append({"prompt": prompt, "completions": comps, "rewards": rews})
    return out, dict(stats)


def _ckey(prompt, completion):
    return json.dumps([prompt, completion], sort_keys=True, ensure_ascii=False)


def add_external(rows, scored, weight):
    """Rows whose rewards mix in an external term matched by (prompt, completion); unmatched completions are dropped."""
    ext = {}
    for r in scored:
        for c, x in zip(r["completions"], r["rewards"]):
            ext[_ckey(r["prompt"], c)] = float(x)
    out, st = [], Counter()
    for r in rows:
        comps, rews = [], []
        for c, x in zip(r["completions"], r["rewards"]):
            e = ext.get(_ckey(r["prompt"], c))
            if e is None:
                st["completions_unscored_dropped"] += 1
                continue
            comps.append(c)
            rews.append(round((x + weight * e) / (1 + weight), 6))
            st["external_flagged"] += e < 1.0
        st["completions_kept"] += len(comps)
        if comps:
            out.append({"prompt": r["prompt"], "completions": comps, "rewards": rews})
        else:
            st["rows_dropped_empty"] += 1
    return out, dict(st)


def _fake_reply(ref_fields, rng, line="HCT116", drug="drugA", fmt="extract"):
    f = {k: {"value": v, "quote": ""} for k, v in ref_fields.items()}
    f["exposure_hours"]["quote"] = "for 72 h"
    f["readout"]["quote"] = "MTT assay"
    u = rng.random()
    if u < 0.12:
        return "Sorry, I am not sure."
    if u < 0.35:
        f["exposure_hours"]["value"] = rng.choice([120, 24, "not stated"])
    if u < 0.5:
        f["readout"]["quote"] = "SRB assay"          # not verbatim
    if rng.random() < 0.3:
        f["assay_format"]["value"] = "2d_culture"
        f["assay_format"]["quote"] = rng.choice(["monolayer", ""])
    if fmt == "bind":
        f = dict({"experiment": {"location": "Table 1", "assay": "MTT", "quote": rng.choice([f"{line} | {drug} | 3.1", "IC50 values"])}}, **f)
    return json.dumps(f)


def selftest():
    rng = random.Random(3)
    user = "Cells were exposed for 72 h; viability by MTT assay; cells grown as a monolayer.\n>>> HCT116 | drugA | 3.1"
    ref_fields = {"exposure_hours": 72.0, "exposure_mode": "not stated", "readout": "growth_viability", "assay_format": "not stated",
                  "cell_modification": "not stated", "data_origin": "not stated", "treatment": "not stated"}
    ref = {"scope": "in_scope", "reasons": [], "fields": ref_fields}
    # exact cases
    perfect = json.dumps({k: {"value": (72 if k == "exposure_hours" else v), "quote": {"exposure_hours": "for 72 h", "readout": "MTT assay"}.get(k, "")}
                          for k, v in ref_fields.items()})
    user2 = user.replace("exposed for 72 h", "exposed for 72 h (for 72 h)")
    rw, parts = reward("extract", perfect, ref, user2)
    assert rw == 1.0 and parts["verdict"] == 1.0 and parts["quotes"] == 1.0, (rw, parts)
    assert reward("extract", "nope", ref, user2)[0] == 0.0
    wrong = json.loads(perfect)
    wrong["exposure_hours"]["value"] = 120
    rw2, p2 = reward("extract", json.dumps(wrong), ref, user2)
    assert p2["verdict"] == 0.0 and 0 < rw2 < 0.5, (rw2, p2)
    bind_ok = json.dumps(dict({"experiment": {"location": "Table 1", "assay": "MTT", "quote": "HCT116 | drugA | 3.1"}}, **json.loads(perfect)))
    bind_bad = json.dumps(dict({"experiment": {"location": "Table 1", "assay": "MTT", "quote": "IC50 values"}}, **json.loads(perfect)))
    rb, pb = reward("bind", bind_ok, ref, user2, "HCT116", "drugA")
    rb2, pb2 = reward("bind", bind_bad, ref, user2, "HCT116", "drugA")
    assert rb == 1.0 and pb["bind"] == 1.0 and pb2["bind"] == 0.0 and rb2 < rb, (rb, rb2)
    # tie rates over simulated groups of K = 8
    res = {}
    for fmt in ("extract", "bind"):
        tie_c = tie_b = 0
        G, K = 400, 8
        for _ in range(G):
            reps = [_fake_reply(ref_fields, rng, fmt=fmt) for _ in range(K)]
            c = [reward(fmt, x, ref, user2, "HCT116", "drugA")[0] for x in reps]
            b = [binary_reward(fmt, x, ref) for x in reps]
            tie_c += len(set(c)) == 1
            tie_b += len(set(b)) == 1
        res[fmt] = {"groups": G, "K": K, "tied_binary": tie_b, "tied_composite": tie_c}
        assert tie_c <= tie_b, res
    # build_rows on a two-record fake SFT file
    metas, rows, samples = [], [], []
    for i in range(2):
        eid = f"x{i}"
        tgt = json.loads(perfect)
        metas.append({"episode_id": eid, "format": "extract", "teacher_scope": "in_scope", "teacher_reasons": [], "line_as_written": "HCT116",
                      "drug_as_written": "drugA"})
        rows.append({"messages": [{"role": "user", "content": user2}, {"role": "assistant", "content": json.dumps(tgt)}]})
        for k in range(6):
            samples.append({"id": f"scope_extract|{eid}|1|s{k}", "episode_id": eid, "task": "scope_extract",
                            "visible": _fake_reply(ref_fields, rng), "raw": ""})
    out, st = build_rows(metas, rows, samples, "extract")
    assert len(out) == 2 and all(len(r["completions"]) == len(r["rewards"]) == 6 for r in out), st
    assert all(0.0 <= x <= 1.0 for r in out for x in r["rewards"])
    ext_rows = [{"prompt": [{"role": "user", "content": f"p{i}"}], "completions": [[{"role": "assistant", "content": f"c{i}{k}"}] for k in range(6)],
                 "rewards": [0.1 * k for k in range(6)]} for i in range(2)]
    scored = [dict(ext_rows[0], completions=ext_rows[0]["completions"][:5], rewards=[1, 0, 1, 1, 1]), dict(ext_rows[1], rewards=[1] * 6)]
    mixed, st_ext = add_external(ext_rows, scored, 0.5)
    assert st_ext["completions_unscored_dropped"] == 1 and st_ext["external_flagged"] == 1 and len(mixed[0]["completions"]) == 5, st_ext
    assert abs(mixed[0]["rewards"][1] - 0.1 / 1.5) < 1e-6 and abs(mixed[1]["rewards"][2] - (0.2 + 0.5) / 1.5) < 1e-6, mixed
    summ = {"tie_rates": res, "build_rows": st, "add_external": st_ext, "result": "ok"}
    (C.HERE / "SELFTEST_MAKE_GRPO.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps(summ, indent=1))
    print("make_grpo selftest ok")


def main():
    if sys.argv[1:] == ["selftest"]:
        return selftest()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--sft-meta", required=True)
    b.add_argument("--sft-rows", required=True)
    b.add_argument("--samples", nargs="+", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--format", choices=["extract", "bind"], default="extract")
    b.add_argument("--min-group", type=int, default=4)
    b.add_argument("--drop-tied", action="store_true")
    e = sub.add_parser("add-external")
    e.add_argument("--rows", required=True)
    e.add_argument("--scored", required=True)
    e.add_argument("--weight", type=float, default=0.5)
    e.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "add-external":
        out, st = add_external(C.read(a.rows), C.read(a.scored), a.weight)
        C.write(a.out, out)
        rep = {"rows": len(out), "stats": st, "weight": a.weight, "rows_sha256": C.sha_file(a.rows), "scored_sha256": C.sha_file(a.scored),
               "out_sha256": C.sha_file(a.out)}
        Path(a.out + ".report.json").write_text(json.dumps(rep, indent=1) + "\n")
        return print(json.dumps(rep, indent=1))
    samples = [g for p in a.samples for g in C.read(p)]
    out, st = build_rows(C.read(a.sft_meta), C.read(a.sft_rows), samples, a.format, a.min_group, a.drop_tied)
    C.write(a.out, out)
    rep = {"rows": len(out), "stats": st, "out_sha256": C.sha_file(a.out), "weights": [W_VERDICT, W_REASON, W_FIELDS, W_QUOTES, W_BIND]}
    Path(a.out + ".report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
