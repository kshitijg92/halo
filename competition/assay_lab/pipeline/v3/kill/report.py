import sys; sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3"); import guard; guard.install()  # noqa: E401,E702
"""W5 kill build report: registry + slot spec + independent checks + BUILD_REPORT.json.

  ~/agentenv-posttraining-lab/.venv/bin/python -I -B assay_lab/v3/kill/report.py [--skip-determinism]

Reads train.jsonl / ho_open.jsonl back from disk; writes strings/registry.d/kill.jsonl, slot_spec.json, BUILD_REPORT.json.
Runs: contract/validate.py, ledger.check_episode, strict replay through the frozen kengine copy (every action parsed from JSON text),
registry re-render of claim_render and of every logged prompt string, row-length bound, a determinism rebuild, and the ho_sealed
dry run (counts only)."""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
V3 = HERE.parent
sys.path[:] = [p for p in sys.path if p and Path(p).resolve() != HERE]
sys.path.insert(0, str(HERE / "code"))
import kgen as K  # noqa: E402  (installs the guard)

PY = [sys.executable, "-I", "-B"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def hist(xs):
    return dict(sorted(Counter(xs).items(), key=lambda kv: str(kv[0])))


def tok_bin(t):
    return f"{(t // 250) * 250}-{(t // 250) * 250 + 249}"


SEMANTICS = {
    "M1": "term (potent / inactive / cytotoxic / strongly inhibits / reproducible) as defined in the protocol section for that term, "
          "after applicable amendments in section 6; slots A agent, L cell line, D concentration",
    "atom:level": "summary statistic {st} (mean|median) of GRvalue over the condition's replicate rows compared ({cw}) with {T}",
    "atom:ratio": "mean cell_count / mean cell_count__ctrl over the condition's rows; X = 100 - P; le frames: ratio <= P/100, gt: > P/100",
    "atom:netloss": "mean cell_count / mean cell_count__time0 over the condition's rows; lt frames: below 1, ge frames: 1 or more",
    "atom:replicate": "range of GRvalue over the condition's replicate rows at most {dl} (minimum replicate count from the table rules)",
    "atom:cp_ratio": "{stat} activity of {pert} on {plate} (original imaging run) / same statistic of the plate's negative-control wells; "
                     "ge: at least {T}, lt: below {T}",
    "atom:cp_level": "{st} activity of {pert} on {plate} (original imaging run) compared ({cw}) with {T}",
    "M4:gr_counts": "mean over the condition's rows of GR computed per row from cell_count, cell_count__ctrl, cell_count__time0 "
                    "(formula in the table rules), {wt} {T}",
    "M4:pooled": "mean GRvalue over every row of the line-agent pair (all {n} tested concentrations pooled), compared ({cw}) with {T}",
    "M2:kofn": "AT_LEAST_K (held-out operator): at least {k} of the {n} named lines {nl} have relative count {wt} {P} at {D}",
    "comp": "Kleene composition of the rendered clauses P1..Pn (and: refuted if any part refuted, supported if all supported; "
            "or: supported if any supported, refuted if all refuted; otherwise unresolved)",
}


def slot_spec(recs):
    reg = {e["id"]: e for e in K.registry_entries()}
    by_ct = defaultdict(list)
    for e in reg.values():
        if e["kind"] == "claim_frame":
            by_ct[e["claim_type"]].append(e)
    examples = {}
    for r in recs:
        cr = r["claim_render"]
        for x in ([cr] if isinstance(cr, dict) else cr):
            ct = reg[x["string_id"]]["claim_type"]
            examples.setdefault(ct, {"string_id": x["string_id"], "slots": x["slots"],
                                     "text": K.RG.render(reg[x["string_id"]], x["slots"])})
    out = {}
    for ct, es in sorted(by_ct.items()):
        slots = sorted(set().union(*[K.RG.slots_of(e["text"]) for e in es]))
        sem = SEMANTICS.get(ct) or SEMANTICS.get(ct.split(":")[0]) or ""
        out[ct] = {"slots": slots, "semantics": sem, "frames": {e["id"]: e["pool"] for e in es},
                   "tags": {fid: sorted(tags) for fid, tags in [(f"kill:{f}", t) for f, t in K.FRAMES[ct]] if tags},
                   "example": examples.get(ct)}
    return out


def check_records(recs, reg):
    out = {"strict": 0, "verdict_accuracy": 0, "ledger_violations": [], "claim_render_ok": 0, "strings_render_ok": 0,
           "max_row_chars": 0, "rows_over_bound": 0, "row_tokens": [], "episode_sum_tokens": []}
    for r in recs:
        sc, msgs = K.replay(r["public"], r["hidden"], r["table"], r["trajectory"])
        out["strict"] += int(bool(sc["strict"]))
        out["verdict_accuracy"] += int(bool(sc["verdict_accuracy"]))
        v = K.LG.check_episode(r)
        if v:
            out["ledger_violations"].append({"episode_id": r["episode_id"], "violations": v})
        cr = r["claim_render"]
        ok = (K.RG.render(reg[cr["string_id"]], cr["slots"]) == r["public"]["claim"]) if isinstance(cr, dict) else (
            K.RG.render(reg[cr[0]["string_id"]], cr[0]["slots"]) == r["public"]["claim"] and
            all(K.RG.render(reg[p["string_id"]], p["slots"]) == cr[0]["slots"][p["fills"]] for p in cr[1:]))
        out["claim_render_ok"] += int(ok)
        sr_ok = all(x["string_id"] in reg and K.RG.slots_of(reg[x["string_id"]]["text"]) <= set(x["slots"]) for x in r["strings_render"])
        out["strings_render_ok"] += int(sr_ok)
        rc = K.row_chars(msgs)
        out["max_row_chars"] = max(out["max_row_chars"], max(rc))
        out["rows_over_bound"] += sum(c > K.MAX_ROW_CHARS for c in rc)
        out["row_tokens"] += [round(c / 3.5) for c in rc]
        out["episode_sum_tokens"].append(round(sum(rc) / 3.5))
    return out


def mech_metrics(rs, mech):
    m = {"n": len(rs), "verdicts": hist(r["axes"]["verdict"] for r in rs),
         "verdict_share": {v: round(c / len(rs), 3) for v, c in Counter(r["axes"]["verdict"] for r in rs).items()},
         "subtypes": hist(r["axes"]["subtype"] for r in rs),
         "verdict_by_subtype": {st: hist(r["axes"]["verdict"] for r in rs if r["axes"]["subtype"] == st)
                                for st in sorted({r["axes"]["subtype"] for r in rs})},
         "registry_claim_types": hist(r["claim_spec"]["claim_type"] for r in rs),
         "budget_binds_share": round(sum(bool(r["axes"].get("budget_binds")) for r in rs) / len(rs), 3),
         "trap_share": round(sum(bool(r["axes"].get("trap")) for r in rs) / len(rs), 3),
         "budget_hist": hist(r["axes"]["budget"] for r in rs)}
    if mech == "M1":
        m["unresolved_causes"] = hist(r["axes"].get("unresolved_cause") for r in rs if r["axes"]["verdict"] == "unresolved")
        m["terms"] = hist(r["claim_spec"]["claim_type"] for r in rs)
        m["negated_share"] = round(sum(bool(r["axes"].get("negated")) for r in rs) / len(rs), 3)
        m["claim_frames_used"] = len({(r["claim_render"][1]["string_id"] if isinstance(r["claim_render"], list) else r["claim_render"]["string_id"])
                                      for r in rs})
        m["protocol_variant_sets"] = len({tuple(x["string_id"] for x in r["strings_render"] if ":m1:sec:" in x["string_id"]) for r in rs})
    if mech == "M2":
        m["choice_forced_share"] = round(sum(bool(r["axes"].get("choice_forced")) for r in rs) / len(rs), 3)
        forced = [r for r in rs if r["axes"].get("choice_forced")]
        m["choice_forced_n"] = len(forced)
        m["forced_items_reverse_order_naive_strict"] = sum(bool(r["axes"].get("naive_reverse_strict")) for r in forced)
        m["n_parts"] = hist(r["axes"].get("n_parts") for r in rs)
        m["stat_flip_items"] = sum(bool(r["axes"].get("stat_flip")) for r in rs)
        m["cp_items"] = sum(r["axes"]["schema_id"] == "cp_long" for r in rs)
    if mech == "M3":
        near = [r for r in rs if r["axes"].get("qc_rel_gap") is not None]
        m["qc_forms"] = hist(r["axes"].get("qc_form") for r in rs)
        m["near_threshold_share_of_qc_items"] = round(sum(r["axes"]["qc_rel_gap"] <= 0.10 for r in near) / max(1, len(near)), 3)
        m["unresolved_causes"] = hist(r["axes"].get("unresolved_cause") for r in rs if r["axes"]["verdict"] == "unresolved")
        byl = defaultdict(list)
        for r in rs:
            byl[r["axes"]["line"]].append(r["axes"]["verdict"])
        maj = sum(Counter(v).most_common(1)[0][1] for v in byl.values())
        fail = defaultdict(list)
        for r in near:
            fail[r["axes"]["line"]].append(r["axes"]["verdict"] == "unresolved")
        qmaj = sum(max(sum(v), len(v) - sum(v)) for v in fail.values())
        loo = 0
        for r in near:
            rest = [x for x in fail[r["axes"]["line"]]]
            rest.remove(r["axes"]["verdict"] == "unresolved")
            gl = sum(x["axes"]["verdict"] == "unresolved" for x in near) - (r["axes"]["verdict"] == "unresolved")
            guess = (sum(rest) * 2 > len(rest)) if rest and sum(rest) * 2 != len(rest) else (gl * 2 > len(near) - 1)
            loo += guess == (r["axes"]["verdict"] == "unresolved")
        m["line_predictivity_loo_qc_outcome_accuracy"] = round(loo / max(1, len(near)), 3)
        m["line_predictivity"] = {"n_lines": len(byl), "per_line_majority_verdict_accuracy": round(maj / len(rs), 3),
                                  "per_line_majority_qc_outcome_accuracy": round(qmaj / max(1, len(near)), 3),
                                  "lines_with_1_item": sum(len(v) == 1 for v in byl.values())}
        qc_items = [r for r in near]
        nfail = sum(r["axes"]["verdict"] == "unresolved" for r in qc_items)
        m["line_predictivity"]["global_majority_qc_outcome_share"] = round(max(nfail, len(qc_items) - nfail) / max(1, len(qc_items)), 3)
        auc = {}
        for form in sorted({r["axes"]["qc_form"] for r in qc_items}):
            xs = [(r["hidden"]["qc"]["value"], r["axes"]["verdict"] == "unresolved") for r in qc_items if r["axes"]["qc_form"] == form]
            pos = [v for v, f in xs if f]
            neg = [v for v, f in xs if not f]
            if pos and neg:
                auc[form] = round(sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg)), 3)
        m["qc_threshold_value_auc_for_fail"] = auc
        m["naive_noqc_wrong"] = sum(r["hidden"]["naive_noqc_verdict"] != r["axes"]["verdict"] for r in rs if "naive_noqc_verdict" in r["hidden"])
    if mech == "M4":
        m["row_cap_binds_items"] = sum(bool(r["axes"].get("row_cap_binds")) for r in rs)
        m["pooled_items_strict_with_one_unsplit_rows_call"] = sum(r["axes"].get("naive_unsplit_rows_strict") is True for r in rs)
        m["pooled_items_checked"] = sum(r["axes"].get("naive_unsplit_rows_strict") is not None for r in rs)
        m["unresolved_causes"] = hist(r["axes"].get("unresolved_cause") for r in rs if r["axes"]["verdict"] == "unresolved")
        m["min_rows_hist"] = hist(r["axes"].get("min_rows") for r in rs)
        m["schemas"] = hist(r["axes"]["schema_id"] for r in rs)
        m["condition_rows_hist"] = hist(r["hidden"].get("n_condition_rows") for r in rs)
    return m


def _name_rx(names):
    import re
    return {n: re.compile(r"(?<![A-Za-z0-9])" + re.escape(n) + r"(?![A-Za-z0-9])") for n in names}


_BRCA = {}


def brca_names():
    if not _BRCA:
        d = json.loads(K.BRCA_FILE.read_text())
        _BRCA["lines"] = _name_rx(sorted({r["line"] for r in d["records"]}))
        _BRCA["agents"] = _name_rx(sorted({r["agent"] for r in d["records"]}))
    return _BRCA


def unit_scan(recs):
    """Every BRCA line / agent name (full canon, all splits) shown to the model must be a listed unit; every CP compound in a table must
    be listed (by broad id). Text scanned: first prompt, protocol sections, table rows."""
    nm = brca_names()
    cp = K.CP()
    out = {"episodes_with_unlisted": 0, "unlisted": Counter()}
    for r in recs:
        listed_l = {u["value"] for u in r["units"] if u["type"] == "cell_line"}
        listed_c = {u["value"] for u in r["units"] if u["type"] == "compound"}
        txt = r["public"]["prompt"] + "\n" + json.dumps(r["public"].get("protocol", ""), ensure_ascii=False)
        if r["axes"]["schema_id"] != "cp_long":   # CP rows hold well ids such as E17, which is also a BRCA agent name
            txt += "\n" + json.dumps(r["table"]["rows"], ensure_ascii=False)
        miss = [f"line:{n}" for n, rx in nm["lines"].items() if n not in listed_l and rx.search(txt)]
        miss += [f"agent:{n}" for n, rx in nm["agents"].items() if n not in listed_c and rx.search(txt)]
        if r["axes"]["schema_id"] == "cp_long":
            cols = [c["dim"] for c in r["table"]["schema"]["columns"]]
            j = cols.index("pert")
            for row in r["table"]["rows"]:
                if row[j] != "DMSO" and cp.broad.get(row[j]) not in listed_c:
                    miss.append(f"cp:{row[j]}")
        if miss:
            out["episodes_with_unlisted"] += 1
            out["unlisted"].update(set(miss))
    out["unlisted"] = dict(out["unlisted"].most_common(20))
    return out


def dedup_check(recs):
    seen, coll = {}, []
    for r in recs:
        for k in r["hidden"]["dedup_keys"]:
            k = tuple(k)
            if k in seen:
                coll.append([seen[k], r["episode_id"], list(k)])
            seen[k] = r["episode_id"]
    return {"keys": len(seen), "collisions": len(coll), "examples": coll[:5]}


def action_hist(recs):
    c = Counter()
    for r in recs:
        for a in r["trajectory"]:
            c[a["action"] + ":" + str(a.get("target") or a.get("name") or "")] += 1
    return dict(sorted(c.items()))


_VI = []


def v2_verifier():
    """v2's independent verifier (assay_lab/v2/code/verify_independent.py, read-only import): re-derives a v2-operator spec from rendered rows."""
    if not _VI:
        import importlib.util
        sp = importlib.util.spec_from_file_location("v2_verify_independent", K.ROOT / "assay_lab/v2/code/verify_independent.py")
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
        _VI.append(m)
    return _VI[0]


def rows_dicts(r):
    names = [c["name"] for c in r["table"]["schema"]["columns"]]
    return [dict(zip(names, a)) for a in r["table"]["rows"]]


def kofn_recompute(r):
    """Second implementation (no grammar/kgen evaluation code) of the k-of-n label from the rendered rows."""
    import statistics
    s = r["hidden"]["spec_at_least_k"]
    col = {c["dim"]: c["name"] for c in r["table"]["schema"]["columns"]}
    parts = []
    for g in s["groups"]:
        rs = [x for x in rows_dicts(r) if x[col["line"]] == g and str(x[col["agent"]]).lower() == s["cond"]["agent"].lower()
              and abs(float(x[col["dose"]]) - s["cond"]["dose"]) <= 0.01 * s["cond"]["dose"]]
        a = [x[col["count"]] for x in rs if x[col["count"]] is not None]
        b = [x[col["ctrl"]] for x in rs if x[col["ctrl"]] is not None]
        if not a or not b:
            parts.append("unresolved")
            continue
        v = statistics.fmean(a) / statistics.fmean(b)
        parts.append("supported" if (v <= s["T"] if s["cmp"] == "<=" else v > s["T"]) else "refuted")
    n, k = len(parts), s["k"]
    return "supported" if parts.count("supported") >= k else ("refuted" if parts.count("refuted") > n - k else "unresolved")


def independent(recs):
    """v2's verifier on every M2 hidden spec (the M2 label is the base claim's label) and the k-of-n second implementation."""
    VI = v2_verifier()
    agree, differ, raised = 0, [], 0
    kofn = []
    for r in recs:
        if r["axes"]["mechanic"] != "M2" or "spec" not in r["hidden"]:
            continue
        try:
            v = VI.atom(r["episode_id"], r["table"]["schema"], rows_dicts(r), r["hidden"]["spec"])
        except Exception:
            raised += 1
            continue
        if v == r["hidden"]["verdict"]:
            agree += 1
        else:
            differ.append(r["episode_id"])
        if r["hidden"].get("subtype") == "kofn":
            kofn.append({"episode_id": r["episode_id"], "label": r["hidden"]["verdict"], "second_impl": kofn_recompute(r), "v2_verifier_on_dnf": v})
    return {"m2_v2_verifier": {"agree": agree, "differ": len(differ), "differ_ids": differ[:10], "raised": raised}, "kofn": kofn}


def split_report(recs, reg):
    c = check_records(recs, reg)
    rt = c.pop("row_tokens")
    st = c.pop("episode_sum_tokens")
    mechs = {m: mech_metrics([r for r in recs if r["axes"]["mechanic"] == m], m) for m in ("M1", "M2", "M3", "M4")}
    ax = {k: hist(r["axes"][k] for r in recs) for k in ("claim_type", "operator", "verdict", "schema_id", "column_order_class", "plan_shape",
                                                         "n_actions", "nulls", "wording_pool", "budget")}
    ax["n_rows_bins"] = hist(f"{(r['axes']['n_rows'] // 20) * 20}-{(r['axes']['n_rows'] // 20) * 20 + 19}" for r in recs)
    ax["distinct_column_orders"] = len({tuple(r["axes"]["column_order"]) for r in recs})
    vc = defaultdict(Counter)
    for r in recs:
        vc[r["claim_spec"]["claim_type"]][r["axes"]["verdict"]] += 1
    return {"episodes": len(recs), "oracle_strict_rate": round(c["strict"] / len(recs), 4), "checks": c,
            "row_tokens_est": {"max": max(rt), "n_rows": len(rt), "hist": hist(tok_bin(t) for t in rt),
                               "note": f"chars/3.5 incl. {K.CHAT_WRAP_CHARS} chars chat-template allowance per message"},
            "episode_tokens_est": {"max": max(st), "mean": round(sum(st) / len(st)), "hist": hist(tok_bin(t // 4 * 4) for t in st)},
            "per_mechanic": mechs, "axes": ax, "action_hist": action_hist(recs), "independent_checks": independent(recs),
            "orientation_schema_steps": sum(bool(r["axes"].get("orient_schema")) for r in recs), "unit_scan": unit_scan(recs), "dedup_on_disk": dedup_check(recs), "verdict_mix_per_claim_type": {k: dict(v) for k, v in sorted(vc.items())},
            "units": hist(u["type"] for r in recs for u in r["units"]),
            "operators_used": hist(u["value"] for r in recs for u in r["units"] if u["type"] == "operator")}


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-determinism", action="store_true")
    a = ap.parse_args()
    entries = K.registry_entries()
    cap = Counter((e["claim_type"], e["pool"]) for e in entries if e["kind"] == "claim_frame" and e["author"] == "agent-code:claude")
    over = {f"{k[0]}|{k[1]}": v for k, v in cap.items() if v > 12}
    assert not over, over
    p = K.RG.write_entries("kill", entries)
    reg = K.RG.load()                      # read back from disk (W0 seed + every builder file)
    reg = {k: v for k, v in reg.items() if k.startswith("kill:")}
    files = {s: HERE / f"{s}.jsonl" for s in ("train", "ho_open")}
    recs = {s: [json.loads(l) for l in f.read_text().splitlines()] for s, f in files.items()}
    (HERE / "slot_spec.json").write_text(json.dumps(slot_spec(recs["train"] + recs["ho_open"]), indent=1, ensure_ascii=False))
    val = subprocess.run(PY + [str(V3 / "contract/validate.py"), str(files["train"]), str(files["ho_open"])], capture_output=True, text=True)
    validator = json.loads(val.stdout.strip().splitlines()[-1])
    validator["exit"] = val.returncode
    rep = {"builder": "W5", "family": "kill", "written_at": subprocess.run(["date", "-Iseconds"], capture_output=True, text=True).stdout.strip(),
           "code_sha256": K.code_sha(), "env": K.env_tag(), "validator": validator,
           "files": {s: {"path": str(f.relative_to(V3)), "sha256": sha(f)} for s, f in files.items()}}
    for s in files:
        meta = json.loads(Path(str(files[s]) + ".meta.json").read_text())
        rep[s] = split_report(recs[s], reg)
        rep[s]["generator_runtime_s"] = meta["runtime_s"]
        rep[s]["shortfall"] = len(meta["shortfall"])
        rep[s]["rejections"] = meta["rejections"]
        rep[s]["dedup_rejections"] = meta["rejections"].get("near-duplicate condition", 0)
    # protocol section templates (M1)
    prot = [e for e in entries if e["kind"] == "protocol"]
    sec = [e for e in prot if ":m1:sec:" in e["id"]]
    used = {x["string_id"] for r in recs["train"] for x in r["strings_render"]}
    rep["wording"] = {"registry_file": str(p.relative_to(V3)), "entries": len(entries), "by_kind": hist(e["kind"] for e in entries),
                      "by_pool": hist(e["pool"] for e in entries),
                      "protocol_section_templates": {"distinct_registered": len(sec), "distinct_used_in_train": len({e["id"] for e in sec} & used),
                                                     "all_protocol_strings": len(prot)},
                      "claim_frames_per_claim_type_pool": {f"{k[0]}|{k[1]}": v for k, v in sorted(cap.items())},
                      "max_agent_frames_per_claim_type_pool": max(cap.values()),
                      "eval_pool_strings": sum(e["pool"] == "eval" for e in entries)}
    # determinism: rebuild both splits in fresh processes and compare bytes
    if not a.skip_determinism:
        det = {}
        with tempfile.TemporaryDirectory() as td:
            for s in files:
                out = Path(td) / f"{s}.jsonl"
                subprocess.run(PY + [str(HERE / "gen.py"), "--split", s, "--out", str(out)], check=True, capture_output=True)
                det[s] = sha(out) == rep["files"][s]["sha256"]
        rep["determinism_rebuild_identical"] = det
    # sealed dry run: counts only
    dr = subprocess.run(PY + [str(HERE / "gen.py"), "--split", "ho_sealed", "--out", "/dev/null", "--dry-run"], capture_output=True, text=True,
                        check=True)
    rep["ho_sealed_dry_run_counts"] = json.loads(dr.stdout.strip().splitlines()[-1])
    # other seeds: dry runs (counts only) for every split
    rob = []
    for seed in (1, 2, 3):
        for sp in ("train", "ho_open", "ho_sealed"):
            r_ = subprocess.run(PY + [str(HERE / "gen.py"), "--split", sp, "--out", "/dev/null", "--dry-run", "--seed", str(seed)],
                                capture_output=True, text=True)
            d = json.loads(r_.stdout.strip().splitlines()[-1])
            rob.append({k: d[k] for k in ("split", "seed", "episodes", "strict", "ledger_violations", "shortfall", "verdict_mix")} | {"exit": r_.returncode})
    rep["other_seed_dry_runs"] = rob
    # exact SFT row tokens through W8a's own path (envs/kill_adapter.sft_rows + train/tokens.Halo.encode, HF chat.jinja render), in a
    # separate process so the adapter imports the frozen v2 engine under its own pins (no module sharing with kgen)
    probe = (
        "import sys, json; sys.path.insert(0, %r); import guard; guard.install(); sys.dont_write_bytecode = True\n"
        "sys.path.insert(0, %r); sys.path.insert(0, %r)\n"
        "import kill_adapter as KA, tokens as T\n"
        "H = T.Halo(); out = {}\n"
        "for name, path in json.loads(sys.argv[1]).items():\n"
        "    n = []\n"
        "    for l in open(path):\n"
        "        ep = json.loads(l); (_, row, _m), = KA.sft_rows(ep); n.append(len(H.encode(row['messages'])[1]))\n"
        "    n.sort(); out[name] = {'rows': len(n), 'max': n[-1], 'p95': n[int(0.95 * (len(n) - 1) + 0.5)], 'mean': round(sum(n) / len(n), 1),\n"
        "                          'over_3000': sum(x > 3000 for x in n), 'over_3072': sum(x > 3072 for x in n)}\n"
        "print(json.dumps(out))\n") % (str(V3), str(V3 / "envs"), str(V3 / "train"))
    pr = subprocess.run(PY + ["-c", probe, json.dumps({s_: str(f) for s_, f in files.items()})], capture_output=True, text=True, check=True)
    rep["exact_sft_row_tokens_w8a_path"] = json.loads(pr.stdout.strip().splitlines()[-1])
    for s_ in files:
        meta = json.loads(Path(str(files[s_]) + ".meta.json").read_text())
        rep[s_]["exact_row_tokens_generator_gate"] = {"cap": K.ROW_TOKEN_CAP, "max": meta["max_row_tokens_exact"],
                                                      "replaced_over_length_candidates": meta["replaced_over_length_candidates"],
                                                      "by_mechanic_max": {m: max(r["axes"]["row_tokens_exact"] for r in recs[s_]
                                                                                 if r["axes"]["mechanic"] == m) for m in ("M1", "M2", "M3", "M4")}}
    rep["g0_kofn_note"] = (
        "W6 G0 second check (15:21 run) flagged 7f179fc25a03e252975525d4 (label supported) and cae11e40f2ced80b05f482f8 (label refuted), "
        "the two decided M2 k-of-n items in ho_open. The labels are right; the verifier input was wrong. hidden.spec then held the "
        "AT_LEAST_K form with measure 'relative count' (mean cell_count / mean cell_count__ctrl per named line, as rule kofn_value states) "
        "and no 'stat'. v2's verify_independent.atom reads AT_LEAST_K values from one measure column whose dim equals spec.measure; no column "
        "has dim 'relative count', so every named line had no values and it returned 'unresolved' for all four k-of-n items: it agreed with "
        "the two unresolved labels by accident and differed on both decided ones. A second implementation on the rendered rows reproduces "
        "all four labels (7f179...: 5/5 lines above 0.40, k=3 -> supported; cae11...: 5/5 lines at or below 0.75, more than n-k=2 refuted "
        "-> refuted). Fix: hidden.spec now holds the exact v2-operator equivalent (Kleene OR over every k-subset of an AND of per-line "
        "CTRL_RATIO atoms), which the v2 verifier evaluates; the AT_LEAST_K form moved to hidden.spec_at_least_k. See "
        "<split>.independent_checks.")
    rep["report_runtime_s"] = round(time.time() - t0, 1)
    (HERE / "BUILD_REPORT.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str))
    s_ = {s: {"unit_scan": rep[s]["unit_scan"]["episodes_with_unlisted"], "dedup_collisions": rep[s]["dedup_on_disk"]["collisions"],
              "n": rep[s]["episodes"], "strict": rep[s]["oracle_strict_rate"], "ledger": len(rep[s]["checks"]["ledger_violations"]),
              "render_ok": rep[s]["checks"]["claim_render_ok"], "max_row_tok": rep[s]["row_tokens_est"]["max"]} for s in files}
    print(json.dumps({"validator": validator, "splits": s_, "det": rep.get("determinism_rebuild_identical"),
                      "sealed": rep["ho_sealed_dry_run_counts"]}))


if __name__ == "__main__":
    main()
