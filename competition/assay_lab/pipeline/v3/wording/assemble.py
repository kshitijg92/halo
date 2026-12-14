"""W2 assemble: overlap filters (G1b), registry write and POOLS_REPORT.json.

Stages per (family, claim_type, pool):
  raw -> precheck -> equivalence/type check (exact passes only) -> exact dedup within pool
  -> protected-text filter (both directions, 0.5) -> [eval only] registry-frame filter (W0 + builders' frames)
  -> within-pool near-dedup (per claim type, 0.5) -> cross-pool filter (train vs eval, both directions, 0.5)
Overlap = rigor kit leakage.overlap, threshold 0.5, max_df=1.0, min_content=1, slots/ids/numbers masked on both
sides. Then the gate-shaped default call (max_df 0.5, min_content 5) is re-run on the final pools and reported.

Usage: python3 -I -B wording/assemble.py [--families growth,cp,v2,kill] [--dry-run]
"""
import argparse
import glob
import hashlib
import json
import sys
from collections import Counter, defaultdict

sys.dont_write_bytecode = True
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3")
import guard  # noqa: E402

guard.install()
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3/wording")
import common as C  # noqa: E402
from common import leakage, registry  # noqa: E402

ID_MAP = C.W / "id_map.json"
TARGETS = {"growth": (30, 12), "cp": (20, 8), "v2": (8, 4), "kill": (4, 2)}


def key(t):
    return " ".join(leakage.tokens(t))


def _rr(items):
    """Deterministic round-robin over style cards (keeps register diversity when greedy dedup keeps the first)."""
    by = defaultdict(list)
    for c in sorted(items, key=lambda c: hashlib.sha256(c["cand_id"].encode()).hexdigest()):
        by[c["card"]].append(c)
    out, cards = [], sorted(by)
    while any(by[k] for k in cards):
        for k in cards:
            if by[k]:
                out.append(by[k].pop(0))
    return out


def load_passed(families):
    pools = {"train": [], "eval": []}
    raw = Counter()
    pre_ok = Counter()
    chk_ok = Counter()
    runs = {}
    superseded = Counter()
    for f in sorted(glob.glob(str(C.RUNS / "*.checked.jsonl"))):
        run_id = C.Path(f).name.replace(".checked.jsonl", "")
        pool = "train" if run_id.startswith("T-") else "eval"
        meta = json.loads((C.RUNS / f"{run_id}.meta.json").read_text())
        if meta["family"] not in families:
            continue
        runs[run_id] = {k: meta[k] for k in ("pool", "template", "family", "created_at", "generator", "temperature",
                                             "top_p", "seed_base", "calls_per_type", "sentences_per_call",
                                             "slot_spec_sha256", "requests")}
        runs[run_id]["style_cards"] = sorted(meta["style_cards"])
        import pipeline as PL
        valid = set(PL.claim_types(meta["family"])[0])
        for r in C.jl(f):
            if r["claim_type"] not in valid:  # superseded generation type (kill atoms before the direction split)
                superseded[(r["family"], r["claim_type"], pool)] += 1
                continue
            k3 = (r["family"], r["claim_type"], pool)
            raw[k3] += 1
            if r["stage"] != "precheck":
                pre_ok[k3] += 1
            if r["passed"]:
                chk_ok[k3] += 1
                pools[pool].append(r)
    return pools, raw, pre_ok, chk_ok, runs, superseded


def connective_labels():
    """Coordinator request (JM-R results, 14:45): label every growth either/both candidate OR / AND / ambiguous and drop
    mismatches. Label A = gpt-oss-120b's blind formalisation (connective, ambiguous flag); label B = the Qwen checker's
    expression classified on the grid. The equivalence stage already drops every mismatch; these are the counts."""
    out = {}
    want = {"either": "OR", "both": "AND"}
    for f in sorted(glob.glob(str(C.RUNS / "*-growth-*.checked.jsonl"))):
        pool = "train" if C.Path(f).name.startswith("T-") else "eval"
        for r in C.jl(f):
            if r["claim_type"] not in want or r["stage"] == "precheck":
                continue
            ja = r.get("check_A")
            if not isinstance(ja, dict):
                la = "unparseable"
            elif ja.get("ambiguous"):
                la = "ambiguous"
            else:
                la = {"or": "OR", "and": "AND", "xor": "XOR", "single": "SINGLE"}.get(ja.get("connective"), "other")
            bm = r.get("B_matches") or []
            lb = {"either": "OR", "both": "AND", "loss": "SINGLE", "half": "SINGLE"}.get(bm[0], "other") if bm else \
                ("unparseable" if r.get("B_err") else "other")
            d = out.setdefault(f"{r['claim_type']}|{pool}", Counter())
            d[f"A:{la}"] += 1
            d[f"B:{lb}"] += 1
            ok = la == want[r["claim_type"]] and lb == want[r["claim_type"]]
            d["kept_label_match" if ok else "dropped_label_mismatch"] += 1
            if ok and not r["passed"]:
                d["label_ok_but_dropped_on_grid"] += 1
    return {k: dict(v) for k, v in sorted(out.items())}


NAME_SLOTS = {"A", "L", "S", "P", "pert", "plate", "D", "T", "Tp", "Tpct", "X", "Tx", "k", "n"}


def entry_tags(c, info):
    """Generation-type tags (kill M1 polarity pos/neg, kill atom direction ge/lt/le/gt) plus position tags used by
    rerender.py for kill: init (an atom that can open a sentence: starts with a name/value slot or a capital) and
    init1 (a composite that starts with {P1})."""
    tags = list(info.get("tags") or [])
    t = c["text"]
    if c["family"] == "kill" and c["claim_type"].startswith("atom:"):
        if t[:1].isupper() or (t.startswith("{") and t[1:t.index("}")] in NAME_SLOTS):
            tags.append("init")
    if c["family"] == "kill" and c["claim_type"].startswith("comp:") and t.startswith("{P1}"):
        tags.append("init1")
    return sorted(set(tags))


def _is_comp(c):
    ct = c["claim_type"].split("@")[0]
    return (c["family"] == "v2" and ct in ("AND", "OR")) or (c["family"] == "kill" and ct.startswith("comp:"))


def _ov_text(c, gate_norm=None):
    """text used by the within-/cross-pool overlap: masked with slots kept, except composite frames (or gate_norm=True),
    whose slots are removed as in the gate's G1b normalisation."""
    if gate_norm or (gate_norm is None and _is_comp(c)):
        return C.mask(C.SLOT_RE.sub(" ", c["text"]))
    return C.mask(c["text"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="growth,cp,v2,kill")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    families = a.families.split(",")
    pools, raw, pre_ok, chk_ok, runs, superseded = load_passed(families)
    stage = defaultdict(Counter)  # stage -> Counter[(family, ct, pool)]
    for k3, n in raw.items():
        stage["1_raw"][k3] = n
        stage["2_precheck_pass"][k3] = pre_ok[k3]
        stage["3_equivalence_pass"][k3] = chk_ok[k3]

    drops = Counter()

    def cnt(name, items, pool):
        for c in items:
            stage[name][(c["family"], c["claim_type"], pool)] += 1

    # 3a. format rules (added after the first v2/kill checks; also in precheck): percent-valued slots carry '%' or
    # 'percent' exactly once; v2 LEVEL_TERM frames read correctly for every term word
    import pipeline as PL
    for pool in pools:
        keep = []
        for c in pools[pool]:
            why = PL.format_rules(c)
            if why:
                drops[(why, pool)] += 1
            else:
                keep.append(c)
        pools[pool] = keep
        cnt("3a_format_rules", keep, pool)

    # 3b. meta-language: sentences that talk about the task instead of stating the claim (echoes of the prompt's
    # "claim(T) := ..., judged by the published measurement rule" or verdict words) are dropped.
    import re
    meta = re.compile(r"\bthe claim\b|\bthis claim\b|\bclaim\(|measurement rule|statement logic|\bverdict\b|"
                      r"\bsupported\b|\brefuted\b|\bunresolved\b|\bcriterion\b|\bcriteria\b", re.I)
    for pool in pools:
        keep = []
        for c in pools[pool]:
            if meta.search(c["text"]):
                drops[("meta_language", pool)] += 1
            else:
                keep.append(c)
        pools[pool] = keep
        cnt("3b_meta_language", keep, pool)

    # 3c. prompt echo (v2, kill): a string that copies the formal block of the prompt it was generated from (spec
    # semantics plus the W2-written clarifications, some claim-shaped and shared by the T and E prompts) is dropped.
    # The block is read back from the run's own request file, so each run is screened against what it was shown.
    import re as _re
    formal_m = {}

    def formal_refs(run_id, ct):
        if (run_id, ct) not in formal_m:
            lines = set()
            for r in C.jl(C.RUNS / f"{run_id}.req.jsonl"):
                if r["req_id"].split(":", 1)[1].rsplit(":", 1)[0] != ct:
                    continue
                u = r["messages"][-1]["content"]
                m = _re.search(r"Formal claim:\n(.*?)\n\s*\nStyle card:", u, _re.S) or \
                    _re.search(r"### Statement logic\n(.*?)\n### ", u, _re.S)
                if m:
                    lines |= {x for x in m.group(1).split("\n") if x.strip()}
            formal_m[(run_id, ct)] = [C.mask(x) for x in sorted(lines)]
        return formal_m[(run_id, ct)]

    no_block = Counter()
    for pool in pools:
        keep = []
        for c in pools[pool]:
            if c["family"] in ("v2", "kill"):
                refs = formal_refs(c["run_id"], c["claim_type"])
                no_block[c["run_id"]] += not refs
                if refs and C.overlap_one(refs, C.mask(c["text"]))["flag"]:
                    drops[("prompt_echo", pool)] += 1
                    continue
            keep.append(c)
        pools[pool] = keep
        cnt("3c_prompt_echo", keep, pool)
    if sum(no_block.values()):
        raise SystemExit(f"prompt-echo screen: formal block not found for {dict(no_block)}")

    # 4. exact dedup within pool (normalised tokens), across runs of the same pool
    for pool in pools:
        seen, keep = set(), []
        for c in _rr(pools[pool]):
            k = key(c["text"])
            if k not in seen:
                seen.add(k)
                keep.append(c)
        pools[pool] = keep
        cnt("4_exact_dedup", keep, pool)

    # 5. protected texts
    prot, prot_notes = C.protected_texts()
    prot_m = [C.mask(t) for _, t in prot]
    for pool in pools:
        keep = []
        for c in pools[pool]:
            r = C.overlap_one(prot_m, C.mask(c["text"]))
            if r["flag"]:
                drops[("protected", pool)] += 1
            else:
                keep.append(c)
        pools[pool] = keep
        cnt("5a_protected_filter", keep, pool)

    # 5b. JM-R near-dup rule vs the challenge sentences and growth dev paraphrases (every pool, every family)
    jrefs = C.jmr_refs()
    for pool in pools:
        keep = []
        for c in pools[pool]:
            hit = C.jmr_rule_hit(jrefs, c["text"])
            if hit:
                drops[(f"jmr_rule_{hit}", pool)] += 1
            else:
                keep.append(c)
        pools[pool] = keep
        cnt("5b_jmr_rule_challenge_devpara", keep, pool)

    # 5c. both pools vs registry strings that are on the protected list (v2 test wording)
    _reg = C.registry.load()
    prot_reg = [C.mask(e[1]) for e in C.registry_frames() if "protected" in (_reg[e[0]].get("note") or "").lower()]
    for pool in pools:
        keep = []
        for c in pools[pool]:
            if prot_reg and C.overlap_one(prot_reg, C.mask(c["text"]))["flag"]:
                drops[("protected_registry_strings", pool)] += 1
            else:
                keep.append(c)
        pools[pool] = keep
        cnt("5c_protected_registry_strings", keep, pool)

    # 6. eval pool vs every non-W2 registry frame (W0 frozen + builders' agent frames)
    frames = C.registry_frames()
    fr_m = [C.mask(t) for _, t, _, _ in frames]
    keep = []
    for c in pools["eval"]:
        if C.overlap_one(fr_m, C.mask(c["text"]))["flag"]:
            drops[("registry_frames", "eval")] += 1
        else:
            keep.append(c)
    pools["eval"] = keep
    cnt("6_eval_vs_registry_frames", pools["eval"], "eval")
    cnt("6_eval_vs_registry_frames", pools["train"], "train")

    # 7. within-pool near-dedup per (family, claim_type), greedy in round-robin card order
    for pool in pools:
        groups = defaultdict(list)
        for c in pools[pool]:
            groups[(c["family"], c["claim_type"])].append(c)
        keep = []
        for g, items in sorted(groups.items()):
            kept = []
            for c in _rr(items):
                if kept and C.overlap_one([_ov_text(x) for x in kept], _ov_text(c))["flag"]:
                    drops[("within_pool", pool)] += 1
                    continue
                kept.append(c)
            keep += kept
        pools[pool] = keep
        cnt("7_within_pool_dedup", keep, pool)

    # 7b. composite skeletons (connective-only frames, rule 3a) come out of the T and E runs alike ("both {c1} and {c2}
    # hold"), so stage 8 would hand every shared skeleton to eval. A skeleton (gate normalisation: slots and numbers
    # removed) found in both pools goes to exactly one of them, chosen by its sha256 (first hex digit 0-7 -> train), so
    # the shared skeletons split about evenly; stage 8 then handles near (5-gram) overlaps as usual.
    import hashlib as _hl
    import g1b_replica as GR

    def _skel(c):
        return " ".join(GR.gate_tokens(c["text"]))
    seen_in = defaultdict(set)
    for pool in pools:
        for c in pools[pool]:
            if _is_comp(c):
                seen_in[_skel(c)].add(pool)
    for pool in pools:
        keep = []
        for c in pools[pool]:
            if _is_comp(c) and len(seen_in[_skel(c)]) > 1:
                owner = "train" if _hl.sha256(_skel(c).encode()).hexdigest()[0] in "01234567" else "eval"
                if owner != pool:
                    drops[("composite_skeleton_split", pool)] += 1
                    continue
            keep.append(c)
        pools[pool] = keep
        cnt("7b_composite_skeleton_split", keep, pool)

    # 8. cross-pool, both directions, to a fixpoint. Eval is scarcer, so train items yield first.
    # Composite frames (v2 AND/OR, kill comp:*) are connective-only by rule 3a, so with slots kept as tokens every
    # "{a} and {b} ..." frame shares its one 5-gram with every other; they are compared at the gate's normalisation
    # (slots removed) against the other pool's texts at that normalisation. All other frames: masked, slots kept.
    # Train items are compared only with eval items that stage 8b keeps (>= 3 real words at gate normalisation): a
    # skeleton-only eval frame is dropped there anyway and must not take a train frame with it.
    import g1b_replica as GR
    for _ in range(10):
        ev_live = [c for c in pools["eval"] if len(GR.gate_tokens(c["text"])) >= 3]
        ev_m = [C.mask(c["text"]) for c in ev_live]
        ev_g = [_ov_text(c, True) for c in ev_live]
        tr_keep = []
        for c in pools["train"]:
            if C.overlap_one(ev_g if _is_comp(c) else ev_m, _ov_text(c))["flag"]:
                drops[("cross_pool", "train")] += 1
            else:
                tr_keep.append(c)
        tr_m = [C.mask(c["text"]) for c in tr_keep]
        tr_g = [_ov_text(c, True) for c in tr_keep]
        ev_keep = []
        for c in pools["eval"]:
            if C.overlap_one(tr_g if _is_comp(c) else tr_m, _ov_text(c))["flag"]:
                drops[("cross_pool", "eval")] += 1
            else:
                ev_keep.append(c)
        changed = len(tr_keep) != len(pools["train"]) or len(ev_keep) != len(pools["eval"])
        pools["train"], pools["eval"] = tr_keep, ev_keep
        if not changed:
            break
    cnt("8_cross_pool", pools["train"], "train")
    cnt("8_cross_pool", pools["eval"], "eval")

    # 8b-8d. the gate's own G1b normalisation (slots and numbers removed entirely, so slot order no longer separates two
    # frames; g1b_replica.py mirrors gate/run_gates.py), after the first gate run flagged 2 exact skeletons + ~10 near
    import g1b_replica as GR
    TN = GR.TN
    # 8b. eval frames that are almost all slots carry too little wording to separate train from eval: >= 3 real words
    keep = []
    for c in pools["eval"]:
        if len(GR.gate_tokens(c["text"])) < 3:
            drops[("eval_skeleton_only", "eval")] += 1
        else:
            keep.append(c)
    pools["eval"] = keep
    cnt("8b_eval_skeleton", pools["eval"], "eval")
    cnt("8b_eval_skeleton", pools["train"], "train")
    # 8c. both pools vs protected texts, gate normalisation, both directions
    gp = list(GR.gate_protected())
    for pool in pools:
        keys = [TN.normalise(c["text"]) for c in pools[pool]]
        bad = {j for j, _, _ in GR.kit_flags(gp, keys)} | {i for _, i, _ in GR.kit_flags(keys, gp) if i is not None}
        drops[("gate_protected", pool)] += len(bad)
        pools[pool] = [c for j, c in enumerate(pools[pool]) if j not in bad]
        cnt("8c_gate_protected", pools[pool], pool)
    # 8d. train side (every non-W2 registry string the gate counts as train, jmr_pool included, plus W2 train) vs the
    # W2 eval pool, both directions, to a fixpoint. A flagged pair drops the W2 train string when it is W2's, else the
    # eval string.
    fixed = GR.fixed_train_side()
    for _ in range(20):
        tkeys = list(fixed) + [TN.normalise(c["text"]) for c in pools["train"]]
        nfix = len(fixed)
        ekeys = [TN.normalise(c["text"]) for c in pools["eval"]]
        drop_e, drop_t = set(), set()
        for j, i, _k in GR.kit_flags(tkeys, ekeys):
            drop_e.add(j)
        for j, i, _k in GR.kit_flags(ekeys, tkeys):
            if j >= nfix:
                drop_t.add(j - nfix)
            elif i is not None:
                drop_e.add(i)
        if not drop_e and not drop_t:
            break
        drops[("gate_train_vs_eval", "eval")] += len(drop_e)
        drops[("gate_train_vs_eval", "train")] += len(drop_t)
        pools["eval"] = [c for j, c in enumerate(pools["eval"]) if j not in drop_e]
        pools["train"] = [c for j, c in enumerate(pools["train"]) if j not in drop_t]
    else:
        raise SystemExit("gate-replica train-vs-eval did not reach a fixpoint")
    cnt("8d_gate_train_vs_eval", pools["train"], "train")
    cnt("8d_gate_train_vs_eval", pools["eval"], "eval")

    # 9. gate-shaped verification on the final pools (defaults except threshold 0.5), per family and overall
    gate = {}
    T = [c["text"] for c in pools["train"]]
    E = [c["text"] for c in pools["eval"]]
    gate["train_vs_eval_all"] = C.gate_shaped(T, E)
    gate["eval_vs_train_all"] = C.gate_shaped(E, T)
    gate["protected_vs_train_all"] = C.gate_shaped([t for _, t in prot], T)
    gate["protected_vs_eval_all"] = C.gate_shaped([t for _, t in prot], E)
    gate["registry_frames_vs_eval_all"] = C.gate_shaped([t for _, t, _, _ in frames], E)
    for fam in families:
        Tf = [c["text"] for c in pools["train"] if c["family"] == fam]
        Ef = [c["text"] for c in pools["eval"] if c["family"] == fam]
        if Tf and Ef:
            gate[f"train_vs_eval_{fam}"] = C.gate_shaped(Tf, Ef)
            gate[f"eval_vs_train_{fam}"] = C.gate_shaped(Ef, Tf)
            gate[f"protected_vs_train_{fam}"] = C.gate_shaped([t for _, t in prot], Tf)
            gate[f"protected_vs_eval_{fam}"] = C.gate_shaped([t for _, t in prot], Ef)
    # gate-replica re-run on the final pools (must be all zero)
    tk = list(GR.fixed_train_side()) + [TN.normalise(c["text"]) for c in pools["train"]]
    ek = [TN.normalise(c["text"]) for c in pools["eval"]]
    gate["g1b_replica_final"] = {"train_side": len(tk), "eval_side": len(ek),
                                 "eval_in_train_flags": len(GR.kit_flags(tk, ek)),
                                 "train_in_eval_flags": len(GR.kit_flags(ek, tk)),
                                 "protected_flags": sum(len(GR.kit_flags(gp, k)) + len(GR.kit_flags(k, gp)) for k in (tk[-len(pools["train"]):], ek))}
    # the strict wrapper re-run on final pools (must be all zero)
    strict = Counter()
    ev_m = [C.mask(c["text"]) for c in pools["eval"]]
    ev_g = [_ov_text(c, True) for c in pools["eval"]]
    for c in pools["train"]:  # composite frames at gate normalisation, as in stage 8
        strict["train_flagged_vs_eval"] += C.overlap_one(ev_g if _is_comp(c) else ev_m, _ov_text(c))["flag"]
    for c in pools["train"] + pools["eval"]:
        strict["flagged_vs_protected"] += C.overlap_one(prot_m, C.mask(c["text"]))["flag"]
    for c in pools["eval"]:
        strict["eval_flagged_vs_registry_frames"] += C.overlap_one(fr_m, C.mask(c["text"]))["flag"]

    # 10. registry entries with stable ids
    idmap = json.loads(ID_MAP.read_text()) if ID_MAP.exists() else {}
    used = defaultdict(int)
    for v in idmap.values():  # wording:<family>:<claim_type (may contain ':')>:<pool>:<n>
        parts = v.split(":")
        fam, ct, pool, n = parts[1], ":".join(parts[2:-2]), parts[-2], int(parts[-1])
        used[(fam, ct, pool)] = max(used[(fam, ct, pool)], n)
    import pipeline as PL
    cinfo = {fam: PL.claim_types(fam)[0] for fam in families}
    # keep entries of families not assembled this time
    old = {e["id"]: e for e in C.jl(C.V3 + "/strings/registry.d/wording.jsonl")}
    entries = [e for e in old.values() if e["family"] not in families]
    for pool in ("train", "eval"):
        for c in sorted(pools[pool], key=lambda c: (c["family"], c["claim_type"], c["run_id"], c["cand_id"])):
            info = cinfo[c["family"]][c["claim_type"]]
            rct = info["registry_ct"]
            mk = f"{pool}|{c['family']}|{c['claim_type']}|{c['text']}"
            if mk not in idmap:
                used[(c["family"], rct, pool)] += 1
                idmap[mk] = f"wording:{c['family']}:{rct}:{pool}:{used[(c['family'], rct, pool)]}"
            entries.append({
                "id": idmap[mk], "text": c["text"], "author": C.AUTHOR, "kind": "claim_frame", "pool": pool,
                "family": c["family"], "claim_type": rct, "tags": entry_tags(c, info),
                "generation_type": c["claim_type"],
                "source_file": f"assay_lab/v3/wording/runs/{c['run_id']}.cands.jsonl#{c['cand_id']}",
                "note": (f"Nebius Token Factory {C.QWEN} (Apache-2.0), run {c['run_id']} (template {c['run_id'][0]}, "
                         f"style card {c['card']}); verbatim output, whitespace-stripped; {c['reason']}; "
                         "G1b overlap filters passed at 0.5"),
                "run_id": c["run_id"], "style_card": c["card"]})
    entries.sort(key=lambda e: e["id"])
    reg_counts = Counter((e["family"], e.get("generation_type", e["claim_type"]), e["pool"]) for e in entries)

    # 11. spend
    led = C.jl(C.W / "nebius_ledger.jsonl")
    spend = {"calls": len(led), "prompt_tokens": sum(r["prompt_tokens"] or 0 for r in led),
             "completion_tokens": sum(r["completion_tokens"] or 0 for r in led),
             "cost_usd": round(sum(r["cost_usd"] for r in led), 6),
             "by_model": {m: {"calls": sum(1 for r in led if r["model"] == m),
                              "cost_usd": round(sum(r["cost_usd"] for r in led if r["model"] == m), 6)}
                          for m in sorted({r["model"] for r in led})},
             "non_200": sum(1 for r in led if r["status"] != 200), "cap_usd": 10.0, "stop_usd": 9.0}

    # report
    import growth_sem as G
    k3s = sorted(set(stage["1_raw"]))
    table = {}
    for fam, ct, pool in k3s:
        row = {s: stage[s][(fam, ct, pool)] for s in sorted(stage)}
        row["registered"] = reg_counts[(fam, ct, pool)]
        tgt = TARGETS[fam][0 if pool == "train" else 1]
        row["target"] = tgt
        row["meets_target"] = row["registered"] >= tgt
        row["equivalence_pass_rate"] = round(row["3_equivalence_pass"] / row["2_precheck_pass"], 3) \
            if row["2_precheck_pass"] else None
        table.setdefault(fam, {}).setdefault(ct, {})[pool] = row
    # the brief's targets are per family claim type (registry claim_type); generation sub-types (#pos/#neg, #ge/#lt,
    # @X, @non) are reported in "counts_by_generation_type" but are not targets
    rc = Counter((e["family"], e["claim_type"], e["pool"]) for e in entries)
    targets = {}
    for fam in families:
        for rct in sorted({i["registry_ct"] for i in cinfo[fam].values()}):
            for pool, ti in (("train", 0), ("eval", 1)):
                targets.setdefault(fam, {}).setdefault(rct, {})[pool] = {
                    "registered": rc[(fam, rct, pool)], "target": TARGETS[fam][ti],
                    "meets_target": rc[(fam, rct, pool)] >= TARGETS[fam][ti]}
    spec_sha = {}
    for fam in families:
        p = C.Path(C.V3) / fam / "slot_spec.json"
        spec_sha[fam] = C.sha256_file(p) if p.exists() else None
    report = {
        "written_at": C.date(), "builder": "W2 wording pipeline", "generator": C.QWEN, "checker_models": [C.OSS, C.QWEN],
        "author": C.AUTHOR, "families": families, "slot_spec_sha256": spec_sha,
        "targets_by_claim_type": targets, "counts_by_generation_type": table, "drops": {f"{a}|{b}": n for (a, b), n in sorted(drops.items())},
        "overlap_method": "rigor_kit leakage.overlap, word 5-gram, threshold 0.5, max_df 1.0, min_content 1, both "
                          "directions, slots/BRD ids/numbers masked on both sides",
        "gate_shaped_overlap_final_pools": gate, "strict_wrapper_final_pools": dict(strict),
        "protected_texts": {"n": len(prot), "by_source": dict(Counter(s for s, _ in prot)), "notes": prot_notes},
        "registry_frames_checked_against_eval": len(frames),
        "protected_registry_strings_checked_against_both_pools": len(prot_reg),
        "growth_grid": G.grid_stats(), "runs": runs, "nebius_spend": spend,
        "either_both_connective_check": connective_labels(),
        "superseded_generation_types": {"|".join(k): n for k, n in sorted(superseded.items())},
    }
    if a.dry_run:
        (C.W / "POOLS_REPORT.dryrun.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
        print(json.dumps({"targets_missed": {f: {ct: {p: (v["registered"], v["target"]) for p, v in d.items()
                                                       if not v["meets_target"]} for ct, d in t.items()
                                                  if not all(v["meets_target"] for v in d.values())}
                                             for f, t in targets.items()},
                          "drops": report["drops"], "strict": dict(strict)}, indent=0))
        return
    registry.write_entries("wording", entries)
    registry.load()  # duplicate-id / field check across all registry files
    ID_MAP.write_text(json.dumps(idmap, indent=0, ensure_ascii=False, sort_keys=True))
    (C.W / "POOLS_REPORT.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps({"registered": len(entries), "by": {f"{a}|{b}|{c}": n for (a, b, c), n in sorted(reg_counts.items())},
                      "drops": report["drops"], "strict": dict(strict), "spend_usd": spend["cost_usd"]}, indent=0))


if __name__ == "__main__":
    main()
