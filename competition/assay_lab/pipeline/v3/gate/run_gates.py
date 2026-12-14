"""V3 gate runner (W6): checks G0-G7 over every V3 family output and writes gate/GATES.json. Exit 1 on any gate failure.

Full run (real builder outputs v3/{growth,cp,v2,kill}/{train,ho_open}.jsonl):
  systemd-run --user --scope -p MemoryMax=8G python3 -I -B assay_lab/v3/gate/run_gates.py
Fixtures:     python3 -I -B assay_lab/v3/gate/run_gates.py --fixtures --out assay_lab/v3/gate/GATES_fixtures.json
Interim (some builder files missing): add --allow-missing (missing families are reported; overall = incomplete, exit 3).

Gates (DESIGN_V3.md section 3; details in GATES.json 'checks' text):
  G0  replay through the frozen scorers (100% strict) + independent verdicts (100% agree; CP raw recompute on a sample)
  G1a ledger.check_episode = 0 violations      G1b wording overlap (rigor-kit overlap at 0.5; CP final via sealed subprocess)
  G1c episode overlap vs held-out + dev files   G1d inferability = 0, duplicate prompts <= 1%
  G1e judge proxy (char 5-gram TF-IDF cosine > 0.95 cross-split; Halo MiniLM command written for W8)
  G2  guard refusals = 0, sealed-access purposes allowed, no banned/final units, no ho_sealed outside sealed/
  G3  action coverage per menu, v2 action shares   G4 regression status (never fails)
  G5  claim re-render, registry ids and authors, agent-code frame cap, generated_with
  G6  estimated tokens <= 2,800 per row (exact tokenizer + render parity pending W8)
  G7  verdict shares, claim_type x verdict cells, rigor-kit hidden-field, quota table"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

guard = common.setup()
import ledger  # noqa: E402
import registry as REG  # noqa: E402
import textnorm as TN  # noqa: E402
from halo_rigor.checks import leakage  # noqa: E402  (rigor kit, imported read-only)

C = common
FAM_VERDICTS = ("supported", "refuted", "unresolved")
QUOTAS = json.loads((C.V3 / "contract/quotas.json").read_text())
ALLOWED_PURPOSE = re.compile(r"^\s*(w0[ _-]?)?(selftest|seal|w7|g1b|final[ _-]?run)", re.I)
SOURCE_NAME_PAT = re.compile(r"Screen2025[678]|hms[ _-]?lincs[ _-]?2025[678]|HMS LINCS[^\"]{0,12}2025[678]|Center 1A|center1A", re.I)
BARCODE_PAT = re.compile(r"BR00\d{6}")
DEV_FILES = [
    ("cp_dev_public", C.LAB / "cellpainting/cases/dev_public.jsonl"),
    ("cp_dev_para_public", C.LAB / "cellpainting/cases/dev_para_public.jsonl"),
    # protected_sources.json names growth_paraphrase_dev/data/dev/public.jsonl, which does not exist; paraphrase.jsonl is that public file
    ("growth_paraphrase_dev", C.LAB / "growth_paraphrase_dev/data/dev/paraphrase.jsonl"),
    ("growth_dev_regular", C.ROOT / "overnight_assay/growth_stage0/dev/regular.jsonl"),
    ("growth_dev_challenge", C.ROOT / "overnight_assay/growth_stage0/dev/challenge.jsonl"),
    ("v2_test", C.LAB / "v2/pilot/test_public.jsonl"),
    ("v2_ext", C.LAB / "v2/sft/ext/test_public.jsonl"),
] + [(f"kill_test_{m}", C.LAB / f"v2/kill/items/{m}/test_public.jsonl") for m in ("M1", "M2", "M3", "M4")]
REPORT_ONLY = {f"dev:kill_test_{m}" for m in ("M1", "M2", "M3", "M4")}  # kill-test eval items: not in the shipped eval; reported


def G(status, metrics=None, examples=None, notes=None, **kw):
    d = {"status": status, "metrics": metrics or {}, "examples": list(examples or [])[:20]}
    if notes:
        d["notes"] = notes
    d.update(kw)
    return d


def now():
    return subprocess.run(["date"], capture_output=True, text=True).stdout.strip()


def eid(ep):
    return ep.get("episode_id") or f"{Path(ep.get('_file', '?')).parent.name}:{ep.get('_line')}"


def memoise_leakage():
    """leakage.tokens / leakage.shingles are pure; memoise them so the (identical) training side is hashed once across
    the many overlap() calls. The rigor kit's algorithm and results are unchanged; its files are not touched."""
    tok, sh = {}, {}
    ot, osh = leakage.tokens, leakage.shingles

    def tokens(s):
        r = tok.get(s)
        if r is None:
            r = tok[s] = ot(s)
        return r

    def shingles(toks, n):
        k = (id(toks), n)
        r = sh.get(k)
        if r is None:
            r = sh[k] = (toks, osh(toks, n))
        return r[1]
    leakage.tokens, leakage.shingles = tokens, shingles


# ------------------------------------------------------------------------------------------------ inputs
def load_inputs(files):
    eps, bad = [], []
    for fam, d in files.items():
        for sp, p in d.items():
            recs, nbad = C.load_jsonl(p)
            for r in recs:
                r["_family_dir"] = fam
                r["_file_split"] = sp
            eps += recs
            if nbad:
                bad.append(f"{p}: {nbad} unparseable lines")
    return eps, bad


def load_registry(extra):
    reg = REG.load()  # validates fields and id uniqueness across registry.jsonl + registry.d/*.jsonl
    for f in [REG.HERE / "registry.jsonl"] + sorted((REG.HERE / "registry.d").glob("*.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                i = json.loads(line)["id"]
                if i in reg:
                    reg[i] = dict(reg[i], _src=f.name)
    for p in extra:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                e = json.loads(line)
                if e["id"] in reg:
                    raise ValueError(f"duplicate string id {e['id']} in {p}")
                reg[e["id"]] = dict(e, _src=Path(p).name)
    return reg


# ------------------------------------------------------------------------------------------------ G1a
def order_violations(ep):
    """Held-out column layouts never in train: growth CHALLENGE_ORDER (the dev + final challenge layout) explicitly, and any
    order whose contract/axes.py class is 'heldout' (growth_order_class / generic_order_class); column_order_class must match."""
    import axes as AX
    ax = ep.get("axes") or {}
    order = ax.get("column_order")
    if not order:
        return []
    out = []
    try:
        if ep.get("family") == "growth":
            cls = AX.growth_order_class(order)
            if tuple(order) == AX.CHALLENGE_ORDER and ep.get("split") == "train":
                out.append("train episode uses growth CHALLENGE_ORDER")
        else:
            cls = AX.generic_order_class(ax.get("schema_id", ""), order)
    except Exception as e:
        return [f"column_order not classifiable ({type(e).__name__})"]
    if ep.get("split") == "train" and cls == "heldout":
        out.append("train episode uses a held-out column order")
    if ax.get("column_order_class") not in (None, cls):
        out.append(f"column_order_class {ax.get('column_order_class')} != axes.py class {cls}")
    return out


def g1a(eps):
    viol, msgs, per = [], Counter(), Counter()
    shared = Counter()
    for ep in eps:
        v = ledger.check_episode(ep)
        if ep.get("split") != ep["_file_split"]:
            v = v + [f"episode split {ep.get('split')} in a {ep['_file_split']} file"]
        if ep.get("family") != ep["_family_dir"]:
            v = v + [f"family {ep.get('family')} in the {ep['_family_dir']} folder"]
        per[(ep["_family_dir"], ep["_file_split"])] += 1
        v = v + order_violations(ep)
        for u in ep.get("units") or []:
            if ledger.label(u, ep.get("family")) == "shared":
                shared[f"{ep.get('family')}:{u.get('type')}"] += 1
        if v:
            viol.append(eid(ep))
            for m in v:
                msgs[re.sub(r"\d+(\.\d+)?", "#", m)[:90]] += 1
    import axes as AX
    n_ch = sum(1 for ep in eps if ep.get("split") == "train" and ep.get("family") == "growth"
               and tuple((ep.get("axes") or {}).get("column_order") or ()) == AX.CHALLENGE_ORDER)
    return G("pass" if not viol else "fail",
             {"episodes_checked": {f"{a}/{b}": n for (a, b), n in sorted(per.items())}, "episodes_with_violations": len(viol),
              "growth_train_with_CHALLENGE_ORDER": n_ch,
              "violation_kinds": dict(msgs.most_common(15)), "shared_unit_mentions": dict(shared)}, viol,
             notes=["ledger/ledger.py:check_episode on every train and ho_open episode, plus held-out column orders "
                    "(contract/axes.py; growth CHALLENGE_ORDER asserted absent from train); ho_sealed is checked by W7 at the seal step "
                    "(counts only) and by --sealed-purpose in the single final run."])


def _unacked_refusals(refusal_log):
    """Refusal-log lines not acknowledged in gate/guard_refusals_ack.jsonl (driver rulings, matched by the line's sha256)."""
    import hashlib as _h
    ackf = Path(__file__).resolve().parent / "guard_refusals_ack.jsonl"
    acked = {json.loads(x)["line_sha256"] for x in ackf.read_text().splitlines() if x.strip()} if ackf.is_file() else set()
    lines = [l for l in Path(refusal_log).read_text().splitlines() if l.strip()] if Path(refusal_log).is_file() else []
    return sum(1 for l in lines if _h.sha256(l.encode()).hexdigest() not in acked), len(lines)


# ------------------------------------------------------------------------------------------------ G2
def g2(eps, refusal_log, sealed_log, scan_root):
    m, ex, fails = {}, [], []
    n_ref, n_all = _unacked_refusals(refusal_log)
    m["guard_refusals_logged"] = n_all
    m["guard_refusals_acknowledged"] = n_all - n_ref
    m["guard_refusals_unacknowledged"] = n_ref
    m["guard_refusals_this_process"] = guard.refusals()
    if n_ref or guard.refusals():
        fails.append("guard refusals")
    purposes, bad_p = Counter(), []
    if Path(sealed_log).is_file():
        for line in Path(sealed_log).read_text().splitlines():
            if not line.strip():
                continue
            try:
                p = json.loads(line).get("purpose", "")
            except ValueError:
                p = "<unparseable>"
            purposes[p] += 1
            if not ALLOWED_PURPOSE.search(str(p)):
                bad_p.append(p)
    m["sealed_access_entries"] = dict(purposes)
    m["sealed_access_disallowed"] = sorted(set(bad_p))
    if bad_p:
        fails.append("sealed access with a disallowed purpose")
    banned_eps = []
    for ep in eps:
        why = []
        for u in ep.get("units") or []:
            lab = ledger.label(u, ep.get("family"))
            if u.get("type") in ("lab", "cp_barcode", "cell_line") and lab in ("banned", "final_existing", "dev_existing"):
                why.append(f"{u.get('type')}:{u.get('value')}={lab}")
            if SOURCE_NAME_PAT.search(str(u.get("value"))) or str(u.get("value")) in ("mc_center1A_in_merged_csv", "mc_blank_center"):
                why.append(f"unit names a banned source {u.get('value')}")
        blob = C.compact([ep.get("public"), ep.get("hidden"), ep.get("units")])
        for bc in set(BARCODE_PAT.findall(blob)):
            lab = ledger.label({"type": "cp_barcode", "value": bc}, "cp")
            if lab in ("final_existing", "dev_existing", "banned"):
                why.append(f"text names CP barcode {bc} ({lab})")
        if SOURCE_NAME_PAT.search(blob):
            why.append("text names a banned source (Screen2025x / HMS LINCS 2025x / Center 1A)")
        if why:
            banned_eps.append((eid(ep), why[:3]))
    m["episodes_naming_banned_or_final_units"] = len(banned_eps)
    if banned_eps:
        fails.append("banned or final units")
        ex += [e for e, _ in banned_eps]
        m["banned_unit_examples"] = [w for _, w in banned_eps[:5]]
    sealed_dir = (C.V3 / "sealed").resolve()
    hits, scanned = [], 0
    for p in sorted(Path(scan_root).rglob("*.jsonl")):
        rp = p.resolve()
        if sealed_dir in rp.parents or guard.denied(str(rp)):
            continue
        scanned += 1
        data = rp.read_bytes()
        if b"ho_sealed" not in data:
            continue
        for line in data.decode("utf-8", "replace").splitlines():
            if '"ho_sealed"' not in line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if isinstance(r, dict) and r.get("split") == "ho_sealed" and ("episode_id" in r or "public" in r):
                hits.append(str(rp.relative_to(C.ROOT)))
                break
    m["jsonl_files_scanned_outside_sealed"] = scanned
    m["files_holding_ho_sealed_episodes"] = sorted(set(hits))
    if hits:
        fails.append("ho_sealed episodes outside sealed/")
    return G("fail" if fails else "pass", m, ex, failed=fails,
             notes=[f"refusal log {refusal_log} (gate/selftest_refusals.jsonl is W0's selftest log and is ignored)",
                    "allowed sealed-access purposes: selftest, seal*, W7*, G1b*, final_run*"])


# ------------------------------------------------------------------------------------------------ G5
def g5(eps, reg):
    allow = REG.allowlist()
    allowed = set(allow["allowed_authors"])
    bad_render, missing, bad_author, prompt_mismatch, free_text = [], [], [], [], []
    authors_used = Counter()
    for ep in eps:
        cr = ep.get("claim_render")
        crs = cr if isinstance(cr, list) else [cr]
        pieces, ok, state = [], True, {"missing": False, "bad_author": False, "nested_bad": False, "free_text": False}

        def lc(v):
            return v[:1].lower() + v[1:]

        def node(c, filled=()):
            """Render one claim_render node. A node may carry 'parts' (v2 composition): each part is rendered recursively and its
            text must be one of the node's slot values (first letter's case may differ: sentence-initial capital)."""
            if not isinstance(c, dict) or c.get("string_id") not in reg:
                state["missing"] = True
                raise KeyError("unknown string id")
            e = reg[c["string_id"]]
            authors_used[e["author"]] += 1
            if e["author"] not in allowed:
                state["bad_author"] = True
            sl = c.get("slots") or {}
            vals = [v for v in sl.values() if isinstance(v, str)]
            texts = [lc(node(part)) for part in c.get("parts") or []]
            for t in texts:
                if not any(lc(v) == t for v in vals):
                    state["nested_bad"] = True
            # provenance: a slot value of >= 8 words must be the render of a registered part (or be filled by a 'fills' item)
            for k, v in sl.items():
                if isinstance(v, str) and len(v.split()) >= 8 and k not in filled and lc(v) not in texts:
                    state["free_text"] = True
            return REG.render(e, sl)
        # list form with 'fills' (kill): items carrying "fills": "<slot>" render the named slot of the composite item(s)
        tops = [c for c in crs if not (isinstance(c, dict) and "fills" in c)]
        fills = [c for c in crs if isinstance(c, dict) and "fills" in c]
        try:
            fill_keys = {f["fills"] for f in fills}
            for c in tops:
                pieces.append(node(c, fill_keys))
            for f in fills:
                t = node(f)
                tgt = [c["slots"][f["fills"]] for c in tops if isinstance(c.get("slots"), dict) and f["fills"] in c["slots"]]
                if not any(isinstance(v, str) and (v[:1].lower() + v[1:]) == (t[:1].lower() + t[1:]) for v in tgt):
                    state["nested_bad"] = True
        except Exception:
            ok = False
        if state["missing"]:
            missing.append(eid(ep))
        if state["bad_author"]:
            bad_author.append(eid(ep))
        if state["free_text"]:
            free_text.append(eid(ep))
        claim = (ep.get("public") or {}).get("claim")
        if not state["missing"] and (not ok or state["nested_bad"] or claim not in {" ".join(pieces), "".join(pieces)}):
            bad_render.append(eid(ep))
        pr = (ep.get("public") or {}).get("prompt")
        if isinstance(pr, str) and isinstance(claim, str) and claim not in pr:
            prompt_mismatch.append(eid(ep))
    # agent-code cap per writer run (= registry file), per (family, claim_type, pool), pool frozen excluded. Exception
    # (allowlist.json jmr_pool_ruling, coordinator 14:45): registry.d/jmr_pool.jsonl <= 18 per claim_type, growth/train only.
    cap = Counter()
    jmr_bad = []
    for e in reg.values():
        if str(e.get("author", "")).startswith("agent-code:") and e.get("kind") == "claim_frame" and e.get("pool") != "frozen":
            src = e.get("_src", "?")
            cap[(src, e["family"], e["claim_type"], e["pool"])] += 1
            if src == "jmr_pool.jsonl" and (e["family"], e["pool"]) != ("growth", "train"):
                jmr_bad.append(e["id"])
    over = {f"{s_}:{a}/{b}/{c}": n for (s_, a, b, c), n in cap.items() if n > (18 if s_ == "jmr_pool.jsonl" else 12)}
    if jmr_bad:
        over["jmr_pool.jsonl outside growth/train"] = len(jmr_bad)
    reg_bad_auth = sorted({e["author"] for e in reg.values() if e["author"] not in allowed})
    gen_with = sorted({allow.get("generated_with_map", {}).get(a, a) for a in authors_used
                       if not a.startswith("agent-code:") and a != "source-metadata"})
    fails = [k for k, v in (("re-render mismatch", bad_render), ("unknown string id", missing), ("author not allowed", bad_author),
                            ("claim missing from prompt", prompt_mismatch), ("agent-code frame cap", over),
                            ("free-text slot without a registered part", free_text),
                            ("registry author not allowed", reg_bad_auth)) if v]
    return G("fail" if fails else "pass",
             {"episodes": len(eps), "rerender_mismatch": len(bad_render), "unknown_string_ids": len(missing),
              "episodes_with_disallowed_author": len(bad_author), "claim_not_in_public_prompt": len(prompt_mismatch),
              "free_text_slots_without_part (>= 8 words)": len(free_text),
              "registry_entries": len(reg), "registry_disallowed_authors": reg_bad_auth,
              "agent_code_frames_per_writer_family_type_pool": {f"{s_}:{a}/{b}/{c}": n for (s_, a, b, c), n in sorted(cap.items())},
              "agent_code_cap_exceeded": over, "authors_used": dict(authors_used)},
             bad_render[:8] + missing[:6] + bad_author[:3] + prompt_mismatch[:3] + free_text[:3], failed=fails, generated_with=gen_with,
             notes=["claim_render forms: {string_id, slots}; a list (joined); nested 'parts' (each part's render must be one of the "
                    "node's slot values); list items with 'fills' (render must equal the named slot of the composite). Slot values "
                    ">= 8 words must come from a registered part/fill."])


# ------------------------------------------------------------------------------------------------ G1b
def protected_texts():
    out, notes = [], []

    def add(name, texts):
        n0 = len(out)
        out.extend((name, t) for t in texts if isinstance(t, str) and t.strip())
        notes.append(f"{name}: {len(out) - n0}")
    d = json.loads((C.ROOT / "overnight_assay/growth_stage0/design.json").read_text())
    cw = d["challenge_wording"]
    add("growth challenge sentences", list(cw.values()) if isinstance(cw, dict) else cw)
    add("growth dev paraphrase candidates", [json.loads(l).get("text") for l in
                                             (C.LAB / "growth_paraphrase_dev/data/candidates.jsonl").read_text().splitlines() if l.strip()])
    add("growth dev paraphrases assigned (public claims)", [json.loads(l).get("claim") for l in
                                                           (C.LAB / "growth_paraphrase_dev/data/dev/paraphrase.jsonl").read_text().splitlines() if l.strip()])
    import importlib.util
    spec = importlib.util.spec_from_file_location("_cp_templates_dev", C.LAB / "cellpainting/code/templates_dev.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    lits = []

    def walk(x):
        if isinstance(x, str):
            lits.append(x)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
    for k, v in vars(mod).items():
        if not k.startswith("__"):
            walk(v)
    add("CP dev templates", lits)
    paras = []
    for l in (C.LAB / "cellpainting/paraphrase/all_paraphrases.jsonl").read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            paras += [r.get("paraphrase"), r.get("original")]
    add("CP dev paraphrases", paras)
    add("CP dev public claims", [json.loads(l).get("claim") for l in (C.LAB / "cellpainting/cases/dev_public.jsonl").read_text().splitlines() if l.strip()])
    add("CP dev paraphrase public claims", [json.loads(l).get("claim") for l in
                                           (C.LAB / "cellpainting/cases/dev_para_public.jsonl").read_text().splitlines() if l.strip()])
    add("v2 test + ext claims", [json.loads(l).get("claim") for p in (C.LAB / "v2/pilot/test_public.jsonl", C.LAB / "v2/sft/ext/test_public.jsonl")
                                 for l in p.read_text().splitlines() if l.strip()])
    return out, notes


def used_string_ids(eps):
    """Every registry id an episode uses: claim_render (nested 'parts', lists, 'fills'), strings_render (kill), strings (v2)."""
    used = set()

    def walk(x):
        if isinstance(x, dict):
            if isinstance(x.get("string_id"), str):
                used.add(x["string_id"])
            for v in x.values():
                if isinstance(v, (dict, list)):
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                if isinstance(v, str):
                    used.add(v)
                else:
                    walk(v)
    for ep in eps:
        walk(ep.get("claim_render"))
        walk(ep.get("strings_render"))
        walk(ep.get("strings"))
    return used


def pools(reg, eps):
    """Train side: registry pool 'train' entries, pool 'frozen' entries that some episode uses, and train/frozen-wording episode
    claims. Eval side: pool 'eval' entries, strings/eval_pool.jsonl, eval-wording episode claims. Unused frozen entries (e.g. W4's
    v2 test-wording copies, registered for reference and never rendered) are skipped and counted."""
    tr, ev = {}, {}
    used = used_string_ids(eps)
    pools.skipped_frozen_unused = 0
    for e in reg.values():
        if e.get("kind") not in (None, "claim_frame", "lexicon", "rule", "protocol", "description"):
            continue
        if e.get("pool") == "frozen" and e["id"] not in used:
            pools.skipped_frozen_unused += 1
            continue
        (ev if e.get("pool") == "eval" else tr)[TN.normalise(e["text"])] = f"registry:{e['id']}"
    for ep in eps:
        c = (ep.get("public") or {}).get("claim")
        if isinstance(c, str):
            pool = (ep.get("axes") or {}).get("wording_pool")
            (ev if pool == "eval" else tr).setdefault(TN.normalise(c), f"episode:{eid(ep)}")
    tp = C.V3 / "strings/train_pool.jsonl"
    if tp.is_file():
        for l in tp.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                if r.get("text"):
                    tr.setdefault(TN.normalise(r["text"]), f"train_pool:{r.get('id')}")
    extra = C.V3 / "strings/eval_pool.jsonl"
    if extra.is_file():
        for l in extra.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                if r.get("text"):
                    ev.setdefault(TN.normalise(r["text"]), f"eval_pool:{r.get('id')}")
    return tr, ev


def _ov(a, b, label):
    """overlap both ways at threshold 0.5 (min_content 1 so short frames are measured). a, b: {normalised text: id}."""
    A = [{"t": t, "id": i} for t, i in a.items()]
    B = [{"t": t, "id": i} for t, i in b.items()]
    out = {}
    for name, tr, evl in (("b_in_a", A, B), ("a_in_b", B, A)):
        r = leakage.overlap(tr, evl, train_field="t", eval_field="t", eval_id_field="id", threshold=0.5, min_content=1, label=label)
        mm = r.metrics
        ex = [x for f in r.findings if f.code in ("LEAK_EXACT_OVERLAP", "LEAK_EVAL_CONTAINED_IN_TRAIN", "LEAK_NEAR_DUPLICATE")
              for x in (f.evidence.get("examples") or [])]
        out[name] = {k: mm.get(k) for k in ("n_train_rows", "n_eval", "exact_duplicates", "contained_in_a_training_prompt",
                                             "near_duplicates", "containment_p90", "containment_max", "template_shingles_dropped")}
        out[name]["examples"] = [x if isinstance(x, str) else x[0] for x in ex][:10]
    bad = sum(out[k]["exact_duplicates"] + out[k]["contained_in_a_training_prompt"] + out[k]["near_duplicates"] for k in out)
    return bad, out


def g1b(reg, eps, sealed_counts_path, hp):
    tr, ev = pools(reg, eps)
    prot, pnotes = protected_texts()
    P = {TN.normalise(t): f"protected:{name}#{i}" for i, (name, t) in enumerate(prot)}
    m = {"train_side_strings": len(tr), "eval_side_strings": len(ev), "protected_strings": len(P), "protected_sources": pnotes,
         "frozen_registry_entries_unused_skipped": pools.skipped_frozen_unused}
    fails, ex = [], []
    bad, m["train_vs_protected"] = _ov(P, tr, "train pool vs protected")
    if bad:
        fails.append("train vs protected")
        ex += m["train_vs_protected"]["b_in_a"]["examples"] + m["train_vs_protected"]["a_in_b"]["examples"]
    pend = []
    if ev:
        bad, m["train_vs_eval"] = _ov(tr, ev, "train pool vs eval pool")
        if bad:
            fails.append("train vs eval")
            ex += m["train_vs_eval"]["b_in_a"]["examples"]
        bad, m["eval_vs_protected"] = _ov(P, ev, "eval pool vs protected")
        if bad:
            fails.append("eval vs protected")
            ex += m["eval_vs_protected"]["b_in_a"]["examples"]
    else:
        pend.append("eval pool (W2) not written yet: train-vs-eval and eval-vs-protected pending")
    # pool hashes for the sealed CP-final compare (hashes only)
    export = {"pools": {"train": [{"full": TN.full_hash(t), "sh": sorted(TN.shingles(t))} for t in tr],
                        "eval": [{"full": TN.full_hash(t), "sh": sorted(TN.shingles(t))} for t in ev]}}
    raw = json.dumps(export).encode()
    hp.write_bytes(raw)
    import hashlib
    psha = hashlib.sha256(raw).hexdigest()
    sealed = {"status": "pending_driver", "pool_hashes_file": str(hp), "pool_hashes_sha256": psha,
              "command": f"python3 -I -B -W ignore {C.GATE}/sealed_hash_compare.py --target {C.LAB}/cellpainting/code/templates_final.py "
                         f"--pools {hp} --purpose 'g1b_sealed_hash_compare: driver single run' --out {sealed_counts_path}"}
    if Path(sealed_counts_path).is_file():
        sc = json.loads(Path(sealed_counts_path).read_text())
        sealed["counts"] = sc
        if "error" in sc:
            sealed["status"] = "fail"
        else:
            worst = [(p["exact_matches"], max(p["max_containment_literal_in_pool"], p["max_containment_pool_in_literal"]))
                     for p in sc.get("pools", {}).values()]
            sealed["status"] = "fail" if any(e or c >= 0.5 for e, c in worst) else "pass"
            if sc.get("pools_sha256") != psha:
                sealed["stale"] = "counts were computed against an older pool export; the driver re-runs after the final re-render"
                if sealed["status"] == "pass":
                    sealed["status"] = "pending_driver"  # a pass against an older export does not count
    if sealed["status"] == "fail":
        fails.append("CP final templates")
    m["cp_final_sealed_compare"] = sealed
    status = "fail" if fails else ("pending_driver" if sealed["status"] == "pending_driver" or pend else "pass")
    return G(status, m, ex, failed=fails, pending=pend + (["CP final templates: sealed subprocess run once by the driver"]
                                                          if sealed["status"] == "pending_driver" else []),
             notes=["texts normalised (NFKC, casefold, numbers and {slots} -> #) then rigor-kit overlap at threshold 0.5, both "
                    "directions, min_content 1; train side = registry 'train' strings + 'frozen' strings some episode uses + claims of "
                    "train/frozen-wording episodes. The sealed CP-final compare is valid only for the pool export of the same inputs "
                    "(pools_sha256 must match); run it once eval wording (W2) and the final files are in place."])


# ------------------------------------------------------------------------------------------------ G1c
def load_rendered(rdir):
    """W2 renders: <family>_<split>.jsonl in --rendered-dir (files starting with '_' are probes and skipped)."""
    out, files = [], {}
    if rdir is None or not Path(rdir).is_dir():
        return out, files
    for p in sorted(Path(rdir).glob("*.jsonl")):
        if p.name.startswith("_"):
            continue
        fam, _, sp = p.stem.partition("_")
        if fam not in C.FAMILIES or sp not in ("train", "ho_open"):
            continue
        recs, _ = C.load_jsonl(p)
        for r in recs:
            r["_family_dir"], r["_file_split"], r["_rendered"] = fam, sp, p.name
        out += recs
        files[p.name] = p
    return out, files


def _prompt_overlap(train, rows, name):
    r = leakage.overlap(train, rows, threshold=0.8, label=name)
    mm = r.metrics
    d = {k: mm.get(k) for k in ("n_eval", "exact_duplicates", "contained_in_a_training_prompt", "near_duplicates",
                                "too_little_content", "containment_median", "containment_p90", "containment_max", "template_shingles_dropped")}
    ids = [str(x if isinstance(x, str) else x[0]) for f in r.findings
           if f.code in ("LEAK_EXACT_OVERLAP", "LEAK_EVAL_CONTAINED_IN_TRAIN", "LEAK_NEAR_DUPLICATE") for x in f.evidence.get("examples", [])]
    return d, mm["exact_duplicates"] + mm["contained_in_a_training_prompt"] + mm["near_duplicates"], ids


def g1c(eps, by_file, rendered=()):
    """Prompt level (item text = public case JSON, ID fields dropped; threshold 0.8): dev:* files are GATED, held-out V3 files
    (and W2's rendered held-out files) are REPORTED here; the held-out gate is content-aware (g1c_content, after the replays)."""
    train = [dict(ep["public"]) for ep in list(eps) + [r for r in rendered if r["_file_split"] == "train"]
             if ep.get("split") == "train" and isinstance(ep.get("public"), dict)]
    cid2eid = {str((ep.get("public") or {}).get("case_id")): eid(ep) for ep in eps}
    m, ex, fails, small, flagged = {}, [], [], [], []
    ho = [(f"{fam}/{sp}", [e["public"] for e in recs]) for (fam, sp), recs in by_file.items() if sp != "train"]
    rg = defaultdict(list)
    for r in rendered:
        if r["_file_split"] != "train":
            rg[f"rendered:{r['_rendered']}"].append(r["public"])
    ho += sorted(rg.items())
    dev = [(f"dev:{name}", [json.loads(l) for l in p.read_text().splitlines() if l.strip()]) for name, p in DEV_FILES if p.is_file()]
    for name, rows in ho + dev:
        if not rows or not train:
            continue
        if len(rows) < 20:
            small.append(name)
        d, n_bad, ids = _prompt_overlap(train, rows, name)
        if not name.startswith("dev:"):
            m[name] = {"prompt_level (report only)": d}
            continue
        m[name] = d
        if n_bad and name in REPORT_ONLY:
            flagged.append(f"{name}: {n_bad} overlapping items (report only)")
        elif n_bad:
            fails.append(name)
            ex += [cid2eid.get(i, i) for i in ids]
    return G("fail" if fails else "pass", {"n_train_items": len(train), "per_file": m, "files_under_20_items": small}, ex, failed=fails,
             flags=flagged, notes=["dev:* files: prompt level (public case JSON, ID fields dropped), threshold 0.8, gated; kill-test "
                                   "items (v2/kill/items/M*/test) reported only. Held-out V3 files: prompt level reported; GATED on "
                                   "case content (see content_gate)."])


def g1c_content(g, eps, replay, rendered=()):
    """Content-aware held-out gate. Case content = claim slot values + case data in the prompt (growth condition and table rows)
    + the frozen-env observations along the oracle trajectory (inspect:protocol excluded); the fixed description, menu, rules
    and protocol never enter by construction; content lines found in >= 1% of the family's train items (min 3: field
    lines, runner bookkeeping, design counts) are dropped, and shingles in > 50% of a side's items are dropped as template
    (rigor-kit max_df 0.5). Compared per family against that family's train items: any held-out item with case content exact-equal to,
    or >= 0.8 contained in (or Jaccard >= 0.8 with), a train item fails; so does an item sharing >= 50% (and >= 2) of its
    distinctive data lines (prompt rows, observation lines) with one train item."""
    content = {}
    for fam, rep in replay.items():
        for e in rep["episodes"]:
            if e.get("episode_id") and "case_content" in e:
                content[(fam, e["episode_id"])] = e["case_content"]
    by_case = {(ep["_family_dir"], str(ep["public"].get("case_id"))): eid(ep) for ep in eps if ep.get("split") != "train"}
    groups = defaultdict(list)  # name -> [(id, content)]
    train = defaultdict(list)
    for ep in eps:
        c = content.get((ep["_family_dir"], eid(ep)))
        if c is None:
            continue
        (train[ep["_family_dir"]] if ep.get("split") == "train" else groups[f"{ep['_family_dir']}/{ep['_file_split']}"]).append((eid(ep), c))
    unmatched = Counter()
    for r in rendered:
        if r["_file_split"] == "train":
            continue
        fam = r["_family_dir"]
        src = by_case.get((fam, str(r["public"].get("case_id"))))
        c = content.get((fam, src)) if src else None
        if c is None:
            unmatched[r["_rendered"]] += 1
            continue
        body = c.split("\n", 1)[1] if "\n" in c else ""
        groups[f"rendered:{r['_rendered']}"].append((r.get("episode_id"), " ; ".join(C.slot_values(r.get("claim_render"))) + "\n" + body))
    def shared_rows(tr, items):
        """Row level: content lines (prompt rows, observation lines; slot line excluded) that occur in <= 2 train items of the
        family are the item's distinctive data lines; an item fails when >= 50% of them (and >= 2) occur in ONE train item."""
        tr_lines = [set(c.split("\n")[1:]) for _, c in tr]
        df_l = Counter(x for ls in tr_lines for x in ls)
        idx = defaultdict(list)
        for i, ls in enumerate(tr_lines):
            for x in ls:
                if df_l[x] <= 2:
                    idx[x].append(i)
        hits, worst = [], 0.0
        for iid, c in items:
            lines = {x for x in c.split("\n")[1:] if x.strip() and df_l.get(x, 0) <= 2}
            if not lines:
                continue
            cnt = Counter(i for x in lines for i in idx.get(x, ()))
            if cnt:
                i, k = cnt.most_common(1)[0]
                worst = max(worst, k / len(lines))
                if k >= 2 and k / len(lines) >= 0.5:
                    hits.append(iid)
        return hits, round(worst, 4)

    res, ex, fails, thin = {}, [], [], {}
    # line-level template removal per family: a content line (observation field line, runner bookkeeping such as
    # "action: layout (cost 1); budget left: 2", a design count such as "n_perturbations: 20") that occurs in >= 1% of the
    # family's train items (min 3) is not case-specific and is dropped on both sides before the shingle comparison
    common_cap, line_df = {}, {}
    for fam, tr in train.items():
        line_df[fam] = Counter(x for _, c in tr for x in set(c.split("\n")[1:]))
        common_cap[fam] = 3

    def distinctive(fam, c):
        ls = c.split("\n")
        return "\n".join([ls[0]] + [x for x in ls[1:] if x.strip() and line_df[fam].get(x, 0) < common_cap[fam]])
    train = {fam: [(i, distinctive(fam, c)) for i, c in tr] for fam, tr in train.items()}
    for name, items in sorted(groups.items()):
        fam = name.split(":")[-1].split("/")[0].split("_")[0]
        tr = train.get(fam) or []
        if not tr:
            res[name] = {"status": "no train content for this family"}
            continue
        items = [(i, distinctive(fam, c)) for i, c in items]
        r = leakage.overlap([{"t": c} for _, c in tr], [{"t": c, "id": i} for i, c in items], train_field="t", eval_field="t",
                            eval_id_field="id", threshold=0.8, label=f"content {name}")
        mm = r.metrics
        res[name] = {k: mm.get(k) for k in ("n_eval", "n_train_unique", "exact_duplicates", "contained_in_a_training_prompt", "near_duplicates",
                                            "too_little_content", "containment_median", "containment_p90", "containment_max",
                                            "template_shingles_dropped")}
        res[name]["common_line_cap (train items)"] = common_cap[fam]
        rows_hit, rows_worst = shared_rows(tr, items)
        res[name]["items_sharing_half_their_data_lines_with_one_train_item"] = len(rows_hit)
        res[name]["max_share_of_data_lines_in_one_train_item"] = rows_worst
        n_bad = mm["exact_duplicates"] + mm["contained_in_a_training_prompt"] + mm["near_duplicates"] + len(rows_hit)
        ex += rows_hit[:10]
        if n_bad:
            fails.append(f"{name} (content)")
            ex += [str(x if isinstance(x, str) else x[0]) for f in r.findings
                   if f.code in ("LEAK_EXACT_OVERLAP", "LEAK_EVAL_CONTAINED_IN_TRAIN", "LEAK_NEAR_DUPLICATE") for x in f.evidence.get("examples", [])]
        if mm["too_little_content"]:
            thin[name] = mm["too_little_content"]
    g["metrics"]["content_gate"] = {"per_file": res, "rendered_unmatched_to_ho_case": dict(unmatched),
                                    "items_with_under_5_distinctive_shingles": thin}
    if fails:
        g["status"] = "fail"
        g.setdefault("failed", []).extend(fails)
        g["examples"] = (ex + g.get("examples", []))[:20]
    if thin:
        g.setdefault("flags", []).append(f"content too thin to measure (reported): {thin}")
    if unmatched:
        g.setdefault("flags", []).append(f"rendered held-out episodes with no matching ho case: {dict(unmatched)}")
    g.setdefault("notes", []).append(g1c_content.__doc__.split("\n    ")[0] + " " + " ".join(x.strip() for x in g1c_content.__doc__.split("\n")[1:]))
    return g


# ------------------------------------------------------------------------------------------------ G7
def _hidden_field(recs, title):
    pubs, hids = [], []
    for ep in recs:
        p = C.strip_ids(ep["public"])
        if isinstance(p.get("prompt"), str):  # prompt = fixed preamble + claim + description: scan only its remainder
            rest = p.pop("prompt")
            for k in ("claim", "description"):
                if isinstance(p.get(k), str):
                    rest = rest.replace(p[k], " ")
            p["prompt_remainder"] = rest
        grp = str((ep.get("hidden") or {}).get("pair_id") or ep.get("pair_key") or eid(ep))
        key = f"{grp}#{eid(ep)}"
        p["_key"] = key
        pubs.append(p)
        hids.append({"_key": key, "verdict": ep["axes"]["verdict"]})
    # long fields (mean > 64 tokens): keep only the tokens that vary across rows (drop tokens in >= 90% of rows: boilerplate),
    # so the token naive Bayes scores the variable content at bounded cost; exact-value lookup then compares those token sets
    flat = [leakage.flatten(p) for p in pubs]
    reduced = []
    for f in sorted({k for r_ in flat for k in r_} - {"_key"}):
        toks = [frozenset(leakage.tokens(leakage.normalize(r_.get(f, "")))) for r_ in flat]
        if sum(len(t) for t in toks) / max(1, len(toks)) <= 64:
            continue
        df = Counter(x for t in toks for x in t)
        keep = {x for x, c in df.items() if c < 0.9 * len(toks)}
        for r_, t in zip(flat, toks):
            r_[f] = " ".join(sorted(t & keep))
        reduced.append(f)
    pubs = flat
    # pass 1: every field scored, no permutations (cheap); LEAK_LABEL_LITERAL still fires here
    r = leakage.hidden_field(pubs, hids, key="_key", label="verdict", group_regex=r"#.*$", permutations=0, title=title)
    leaks = sorted({f.evidence.get("field") for f in r.findings if f.code == "LEAK_LABEL_LITERAL"})
    table = r.tables[0].rows if r.tables else []
    cands = [row[0] for row in sorted(table, key=lambda x: -x[5]) if isinstance(row[5], (int, float)) and row[5] >= 0.15
             and row[1] != "task input"]
    tested = {}
    if len(cands) > 6:  # bound the run time: untested candidates count as leaks (conservative)
        for f in cands[6:]:
            tested[f] = {"permutations": 0, "leak": True, "why": "lift >= 0.15, not permutation-tested (cap of 6 per file)"}
            leaks.append(f)
        cands = cands[:6]
    # pass 2: permutation test (99 permutations, rigor-kit alpha 0.01, min_lift 0.15) only for fields at or above the lift
    # threshold, one field at a time
    fields_all = {f for row in table for f in [row[0]]}
    for f in cands:
        perms, alpha = 99, 0.01
        r2 = leakage.hidden_field(pubs, hids, key="_key", label="verdict", group_regex=r"#.*$", permutations=perms, alpha=alpha,
                                  ignore=sorted(fields_all - {f}), title=title)
        hit = f in (r2.metrics.get("leaking_fields") or [])
        tested[f] = {"permutations": perms, "alpha": alpha, "leak": hit,
                     "row": next((x for x in (r2.tables[0].rows if r2.tables else []) if x[0] == f), None)}
        if hit:
            leaks.append(f)
    m = dict(r.metrics)
    m["fields_over_min_lift"] = tested
    m["long_fields_reduced_to_variable_tokens"] = reduced
    m["top_lift"] = sorted(([row[0], row[5]] for row in table), key=lambda x: -x[1])[:5]
    return sorted(set(leaks)), m


def _growth_state(e):
    """Gate's own reading of a growth episode from the public table, hidden controls and the oracle trajectory:
    (rule, loss, half, opened) with loss/half in T/F/null (null = that control is null for the target row)."""
    h = e["hidden"]
    c = (h.get("controls") or {}).get(h.get("target"), {})
    tab = e["public"]["description"]["table"]
    rows_ = {r["ref"]: r for r in [dict(zip(tab[0], x)) for x in tab[1:]]}
    end = rows_[h["target"]]["endpoint"]

    def st(k, f):
        return "null" if c.get(k) is None else ("T" if f(end, c[k]) else "F")
    opened = frozenset(a.get("name") for a in e.get("trajectory") or [] if a.get("action") == "control")
    return h["rule"], st("time_zero", lambda a, b: a < b), st("vehicle", lambda a, b: 2 * a <= b), opened


BOTH_OPEN = frozenset({"time_zero", "vehicle"})
# quotas.json growth class_b_state_min keys (W1's labels) -> the gate's own predicate on _growth_state; unknown keys fall back to
# the builder's axes.class_b_state count and are flagged
GROWTH_CLASS_B = {
    "1_both_lossF_vehNull_seen": lambda r, lo, ha, op: r == "both" and lo == "F" and ha == "null" and op == BOTH_OPEN,
    "2_either_lossT_vehNull_seen": lambda r, lo, ha, op: r == "either" and lo == "T" and ha == "null" and op == BOTH_OPEN,
    "3_both_t0Null_halfT": lambda r, lo, ha, op: r == "both" and lo == "null" and ha == "T",
    "4_both_t0Null_halfF_seen": lambda r, lo, ha, op: r == "both" and lo == "null" and ha == "F" and op == BOTH_OPEN,
    "5_either_bothT_complete": lambda r, lo, ha, op: r == "either" and lo == "T" and ha == "T" and op == BOTH_OPEN,
}


def quota_table(fam, recs, rep):
    """Train quota table, read from contract/quotas.json at run time (keys are not hard-coded: a key the gate has no check for is
    listed under keys_not_checked_by_gate and flagged)."""
    q = QUOTAS["train"].get(fam, {})
    rows, short, handled = {}, [], {"mechanics"}
    n = len(recs)

    def chk(name, actual, target, ok):
        handled.add(name)
        rows[name] = {"actual": actual, "target": target, "ok": ok}
        if ok is False:
            short.append(name)
    if "episodes" in q:
        chk("episodes", n, q["episodes"], n >= q["episodes"])
    if fam == "growth":
        cells = Counter((e["axes"]["claim_type"], e["axes"]["verdict"]) for e in recs)
        if "per_intent_verdict_min" in q:
            chk("per_intent_verdict_min", min((cells[(i, v)] for i in ledger.load()["growth_intents"] for v in FAM_VERDICTS), default=0),
                q["per_intent_verdict_min"], None)
        if "centers2to5_max" in q:
            mc = sum(any(u.get("type") == "lab" and str(u.get("value", "")).startswith("mc_center") for u in e["units"]) for e in recs)
            chk("centers2to5_max", mc, q["centers2to5_max"], mc <= q["centers2to5_max"])
        shapes = Counter(e["axes"]["plan_shape"] for e in recs)
        share = {k: round(v / n, 3) for k, v in shapes.items()} if n else {}
        if "plan_shape_share" in q:
            chk("plan_shape_share", share, q["plan_shape_share"],
                all(abs(shapes.get(k, 0) / n - t) <= 0.05 for k, t in q["plan_shape_share"].items()) if n else False)
        if "plan_shape_share_min" in q:
            chk("plan_shape_share_min", share, q["plan_shape_share_min"],
                all(shapes.get(k, 0) / n >= t for k, t in q["plan_shape_share_min"].items()) if n else False)
        sts, unread = [], 0
        for e in recs:
            try:
                sts.append((e, _growth_state(e)))
            except Exception:
                unread += 1
        states = Counter(x[:3] for _, x in sts)
        if "target_null_share" in q:
            tz = sum(lo == "null" for _, (r, lo, ha, op) in sts)
            vh = sum(ha == "null" for _, (r, lo, ha, op) in sts)
            chk("target_null_share", {"time_zero": round(tz / n, 3), "vehicle": round(vh / n, 3)} if n else {}, q["target_null_share"],
                bool(n) and tz / n >= q["target_null_share"]["time_zero"] - 0.02 and vh / n >= q["target_null_share"]["vehicle"] - 0.02)
        if "class_b_state_min" in q:
            qb = q["class_b_state_min"]
            builder = Counter(e["axes"].get("class_b_state") for e in recs if e["axes"].get("class_b_state"))
            if isinstance(qb, dict):
                got, fallback = {}, []
                for k in qb:
                    if k in GROWTH_CLASS_B:
                        got[k] = sum(GROWTH_CLASS_B[k](*x) for _, x in sts)
                    else:
                        got[k] = builder.get(k, 0)
                        fallback.append(k)
                chk("class_b_state_min", got, qb, all(got[k] >= v for k, v in qb.items()))
                if fallback:
                    rows["class_b_state_min"]["builder_label_counts_used_for (no gate predicate)"] = fallback
            else:  # older form: one minimum over the four GAP class-B states
                got = {"both/F/null": states[("both", "F", "null")], "both/null/F": states[("both", "null", "F")],
                       "either/T/null": states[("either", "T", "null")], "either/null/T": states[("either", "null", "T")]}
                chk("class_b_state_min", got, qb, all(v >= qb for v in got.values()))
            rows["class_b_state_min"]["builder_labels (report only)"] = dict(sorted(builder.items()))
        if "or_and_discriminative_share_min" in q:
            # two-control episodes (both controls non-null and both opened) in either x supported and both x refuted: the OR and
            # AND readings differ exactly when one clause holds and the other fails
            two = [(r, lo, ha) for e, (r, lo, ha, op) in sts if op == BOTH_OPEN and "null" not in (lo, ha)
                   and (r, e["axes"]["verdict"]) in (("either", "supported"), ("both", "refuted"))]
            sh = sum(lo != ha for _, lo, ha in two) / len(two) if two else None
            chk("or_and_discriminative_share_min", {"share": round(sh, 3) if sh is not None else None, "n_two_control": len(two)},
                q["or_and_discriminative_share_min"], (sh >= q["or_and_discriminative_share_min"]) if two else False)
        nr = [e["axes"]["n_rows"] for e in recs]
        if "n_rows" in q:
            chk("n_rows", [min(nr, default=None), max(nr, default=None)], q["n_rows"],
                bool(nr) and min(nr) >= q["n_rows"][0] and max(nr) <= q["n_rows"][1])
        if "two_row_share_min" in q:
            two_r = sum(x == 2 for x in nr) / n if n else 0
            chk("two_row_share_min", round(two_r, 3), q["two_row_share_min"], two_r >= q["two_row_share_min"])
        if "distinct_train_column_orders_min" in q:
            orders = {tuple(e["axes"]["column_order"]) for e in recs}
            chk("distinct_train_column_orders_min", len(orders), q["distinct_train_column_orders_min"],
                len(orders) >= q["distinct_train_column_orders_min"])
        if "full_7_columns_share_min" in q:
            f7 = sum(len(e["axes"].get("columns_shown") or e["axes"]["column_order"]) == 7 for e in recs) / n if n else 0
            chk("full_7_columns_share_min", round(f7, 3), q["full_7_columns_share_min"], f7 >= q["full_7_columns_share_min"])
        rows["state_counts_intent_tz_vehicle"] = {"actual": {"/".join(k): v for k, v in sorted(states.items())},
                                                  "episodes_not_readable": unread, "target": None, "ok": None}
    elif fam == "cp":
        if "pairs_per_fm" in q:
            pairs = defaultdict(set)
            for e in recs:
                pairs[e["hidden"].get("fm")].add(e["hidden"].get("pair_id") or e.get("pair_key"))
            chk("pairs_per_fm", {k: len(v) for k, v in sorted(pairs.items(), key=str)}, q["pairs_per_fm"],
                bool(pairs) and all(len(v) >= q["pairs_per_fm"] for v in pairs.values()))
        if "builder_seeds" in q:
            seeds = sorted({str((e.get("generator") or {}).get("seed")) for e in recs})
            chk("builder_seeds", seeds, q["builder_seeds"], None)
        if "trap_order_share_min" in q:
            # denominator as W3 defines it: replicate-claim episodes whose oracle runs `retrieval`; numerator: axes.trap_first
            den = [e for e in recs if e["axes"].get("claim_type") == "replicate"
                   and any(a.get("action") == "analysis" and a.get("name") == "retrieval" for a in e.get("trajectory") or [])]
            if den and all("trap_first" in e["axes"] for e in den):
                sh = sum(bool(e["axes"]["trap_first"]) for e in den) / len(den)
                chk("trap_order_share_min", {"share": round(sh, 3), "n": len(den), "basis": "axes.trap_first (builder flag)"},
                    q["trap_order_share_min"], sh >= q["trap_order_share_min"])
            else:
                chk("trap_order_share_min", "axes.trap_first absent (W3 reports)", q["trap_order_share_min"], None)
        if "all_13_actions" in q:
            tc = (rep.get("g3") or {}).get("target_counts", {})
            used = sorted(a for a in tc if a != "verdict")
            chk("all_13_actions", len(used), 13, len(used) >= 13)
    elif fam == "v2":
        if "per_train_operator_min" in q:
            ops = Counter(e["axes"].get("operator") or e["axes"]["claim_type"] for e in recs)
            train_ops = [k for k, v in ledger.load()["operators"]["v2"].items() if v == "train"]
            chk("per_train_operator_min", {o: ops.get(o, 0) for o in train_ops}, q["per_train_operator_min"],
                all(ops.get(o, 0) >= q["per_train_operator_min"] for o in train_ops))
        acts = rep.get("actions_by_episode", {})
        if acts:
            def share_(f):
                return round(sum(1 for a in acts.values() if f(a)) / len(acts), 3)
            for name, f in (("groupby_episode_share_min", lambda a: "analysis:groupby" in a),
                            ("inspect_episode_share_min", lambda a: any(x.startswith("inspect:") for x in a)),
                            ("rows_episode_share_min", lambda a: "inspect:rows" in a),
                            ("multi_summarize_share_min", lambda a: a.count("analysis:summarize") >= 2)):
                if name in q:
                    s_ = share_(f)
                    chk(name, s_, q[name], s_ >= q[name])
        if "recovery_row_share_max" in q:
            rr = rep.get("invalid_history_steps", 0) / max(1, rep.get("n_train_rows", 1))
            chk("recovery_row_share_max", round(rr, 4), q["recovery_row_share_max"], rr <= q["recovery_row_share_max"])
    elif fam == "kill":
        if "per_mechanic" in q:
            mech = Counter(e["axes"].get("mechanic") or e["axes"]["claim_type"] for e in recs)
            def mcount(k):  # quotas name M3 'M3_growth_qc'; axes.mechanic says 'M3'
                return mech.get(k, mech.get(k.split("_")[0], 0))
            chk("per_mechanic", dict(mech), q["per_mechanic"], all(mcount(k) >= q["per_mechanic"] for k in q.get("mechanics", mech)))
        for name, flag in (("m1_budget_binds_share_min", "budget_binds"), ("m2_choice_forced_share_min", "choice_forced")):
            if name in q:
                xs = [e["axes"].get(flag) for e in recs if flag in e["axes"]]
                chk(name, round(sum(bool(x) for x in xs) / len(xs), 3) if xs else f"axes.{flag} absent (W5 reports)", q[name],
                    (sum(bool(x) for x in xs) / len(xs) >= q[name]) if xs else None)
    unknown = sorted(set(q) - handled)
    if unknown:
        rows["keys_not_checked_by_gate"] = {"actual": unknown, "target": None, "ok": None}
    return rows, short


def g7(by_file, replay):
    lo, hi = QUOTAS["verdict_share_per_family"]
    m, ex, fails, flags = {}, [], [], []
    for (fam, sp), recs in sorted(by_file.items()):
        if not recs:
            continue
        vc = Counter(e["axes"]["verdict"] for e in recs)
        shares = {v: round(vc.get(v, 0) / len(recs), 4) for v in FAM_VERDICTS}
        d = m.setdefault(fam, {})
        d[f"{sp}_verdict_share"] = shares
        flo, fhi = QUOTAS.get("verdict_share_per_family_exceptions", {}).get(fam, {}).get("range", (lo, hi))
        if (flo, fhi) != (lo, hi):
            d["verdict_share_exception"] = [flo, fhi]
        if sp == "train" and any(not flo <= s <= fhi for s in shares.values()):
            fails.append(f"{fam} verdict share")
        if fam == "kill":
            per = defaultdict(Counter)
            for e in recs:
                per[e["axes"].get("mechanic") or e["axes"]["claim_type"]][e["axes"]["verdict"]] += 1
            d[f"{sp}_verdict_share_per_mechanic"] = {k: {v: round(c.get(v, 0) / sum(c.values()), 3) for v in FAM_VERDICTS} for k, c in per.items()}
            out = [k for k, c in per.items() if any(not lo <= c.get(v, 0) / sum(c.values()) <= hi for v in FAM_VERDICTS)]
            if out:
                flags.append(f"kill {sp} mechanics outside {lo}-{hi}: {sorted(out)}")
        if sp == "train":
            cells = Counter((e["axes"]["claim_type"], e["axes"]["verdict"]) for e in recs)
            types = sorted({e["axes"]["claim_type"] for e in recs} | (set(ledger.load()["growth_intents"]) if fam == "growth" else set()))
            need = QUOTAS["train"]["growth"]["per_intent_verdict_min"] if fam == "growth" else QUOTAS["cell_min_per_claim_type_verdict"]
            low = {f"{t}/{v}": cells.get((t, v), 0) for t in types for v in FAM_VERDICTS if cells.get((t, v), 0) < need}
            d["cells_min"] = need
            d["cells_below_min"] = low
            if low:
                fails.append(f"{fam} cells below {need}")
            rows, short = quota_table(fam, recs, replay.get(fam, {}))
            d["quota_table"] = rows
            if short:
                flags.append(f"{fam} quota shortfalls: {short}")
        leaks, hm = _hidden_field(recs, f"{fam}/{sp}")
        d[f"{sp}_hidden_field"] = {"leaking_fields": leaks, "chance_correct": hm.get("chance_correct"), "n": hm.get("n"),
                                   "label_counts": hm.get("label_counts"), "fields_over_min_lift": hm.get("fields_over_min_lift"),
                                   "top_lift": hm.get("top_lift"), "long_fields_reduced": hm.get("long_fields_reduced_to_variable_tokens")}
        if leaks:
            fails.append(f"{fam}/{sp} hidden-field leak: {leaks}")
            ex += [f"{fam}/{sp}:field:{f}" for f in leaks]
    return G("fail" if fails else "pass", m, ex, failed=fails, flags=flags,
             notes=["verdict share and cell minimums gate the train files; ho_open shares are reported. Quota shortfalls are "
                    "listed under flags (the contract allows a shortfall reported with its cause); the driver decides."])


# ------------------------------------------------------------------------------------------------ G1e proxy
def _grams(s, n=5):
    s = " ".join(unicodedata.normalize("NFKC", s).casefold().split())
    return Counter(s[i:i + n] for i in range(max(1, len(s) - n + 1)))


def tfidf_cross(train_docs, probe_docs, t=0.95):
    """All (probe, train) pairs with char 5-gram TF-IDF cosine > t, exact via prefix filtering (rarest-first features: a pair
    can reach t only if it shares a feature in the probe's prefix, the shortest prefix whose remaining norm is < t)."""
    tr = [_grams(x) for _, x in train_docs]
    pr = [_grams(x) for _, x in probe_docs]
    df = Counter()
    for g in tr + pr:
        df.update(g.keys())
    N = len(tr) + len(pr)

    def vec(c):
        w = {g: (1 + math.log(tf)) * (math.log((N + 1) / (df[g] + 1)) + 1) for g, tf in c.items()}
        z = math.sqrt(sum(v * v for v in w.values())) or 1.0
        return {g: v / z for g, v in w.items()}
    trv = [vec(c) for c in tr]
    index = defaultdict(list)
    for i, v in enumerate(trv):
        for g in v:
            index[g].append(i)
    pairs, best = [], []
    for j, c in enumerate(pr):
        v = vec(c)
        feats = sorted(v.items(), key=lambda kv: (df[kv[0]], kv[0]))
        suffix = sum(w * w for _, w in feats)
        cands = set()
        for g, w in feats:
            if suffix < t * t:
                break
            cands.update(index.get(g, ()))
            suffix -= w * w
        bj = 0.0
        for i in cands:
            a, b = (v, trv[i]) if len(v) < len(trv[i]) else (trv[i], v)
            cos = sum(w * b.get(g, 0.0) for g, w in a.items())
            bj = max(bj, cos)
            if cos > t:
                pairs.append((probe_docs[j][0], train_docs[i][0], round(cos, 4)))
        best.append(bj)
    return pairs, best


def item_text(ep, rep_extra):
    pub = ep.get("public") or {}
    fam = ep.get("family")
    if fam == "growth":
        d = pub.get("description") or {}
        s = f"{pub.get('claim', '')}\n{C.compact(d.get('condition'))}\n{C.compact(d.get('table'))}"
    else:
        s = f"{pub.get('claim', '')}\n{rep_extra or ''}"
    return s[:2000]


def g1e(by_file, extras, out_dir, cmd_file):
    m, ex, fails = {}, [], []
    out_dir.mkdir(parents=True, exist_ok=True)
    for fam in C.FAMILIES:
        train = by_file.get((fam, "train"), [])
        for (f2, sp), recs in by_file.items():
            if f2 != fam or sp == "train" or not recs or not train:
                continue
            td = [(eid(e), item_text(e, extras.get(eid(e)))) for e in train]
            pd_ = [(eid(e), item_text(e, extras.get(eid(e)))) for e in recs]
            pairs, best = tfidf_cross(td, pd_)
            m[f"{fam}/{sp}"] = {"n_train": len(td), "n_probe": len(pd_), "pairs_over_0.95": len(pairs),
                               "max_cosine": round(max(best), 4) if best else None, "p90_best_cosine": C.pct(best, 90)}
            if pairs:
                fails.append(f"{fam}/{sp}")
                ex += [p[0] for p in pairs]
            with open(out_dir / f"{fam}_{sp}_union_item_text.jsonl", "w") as f:
                for i, t in td:
                    f.write(json.dumps({"id": i, "split": "train", "item_text": t}, ensure_ascii=False) + "\n")
                for i, t in pd_:
                    f.write(json.dumps({"id": i, "split": sp, "item_text": t}, ensure_ascii=False) + "\n")
    cmd = []
    for p in sorted(out_dir.glob("*_union_item_text.jsonl")):
        rel = p.relative_to(C.ROOT)
        cmd.append(f"docker run --rm -v {C.ROOT}:/workspace -w /workspace/submission/halo halo:hopper python "
                   f"scripts/before_training/deduplicate_dataset.py --dataset /workspace/{rel} --output_path /workspace/{rel}.dedup.jsonl "
                   f"--text_field item_text --keep_fields id split --similarity_threshold 0.95 --model_max_length 512 --device cpu "
                   f"--dedup_steps 1")
    Path(cmd_file).write_text(
        "#!/bin/sh\n# G1e (W8): Halo MiniLM dedup, field (1) item_text (gated: 0 cross-split pairs > 0.95). An id present in the "
        "union file but missing from its .dedup.jsonl\n# whose partner is in the other split is a cross-split duplicate; run each "
        "split alone too and subtract the within-split drops.\n# Field (2), the full rendered prompt, is reported only: run the "
        "same command on W8's rendered rows with --text_field prompt.\n# No docker in this WSL distro at gate time (`docker images` "
        "failed), so these were not run.\n" + "\n".join(cmd) + "\n")
    status = "fail" if fails else "proxy_only"
    return G(status, m, ex, failed=fails, halo_command_file=str(cmd_file),
             notes=["docker / halo:hopper|blackwell image not available in this WSL distro: stdlib proxy = char 5-gram TF-IDF cosine "
                    "(sublinear tf, smoothed idf over train+probe), threshold 0.95, train vs each held-out file of the same family "
                    "(cross-family pairs not computed). item_text: growth = claim + condition + table; CP = claim + the acquisitions "
                    "observation; v2/kill = claim + first 200 table rows; truncated to 2,000 chars (MiniLM reads 512 tokens). "
                    "Field (2), the full prompt, is left to the Halo command (W8)."])


# ------------------------------------------------------------------------------------------------ G0, G1d, G3, G6 from replays
def contract_check(eps):
    """contract/validate.py on every record + episode_id unique across all files + pair_key rule (reported)."""
    import validate as VAL
    bad, seen, dup, pk = [], set(), [], []
    for ep in eps:
        if VAL.validate_episode({k: v for k, v in ep.items() if not k.startswith("_")}):
            bad.append(eid(ep))
        if ep.get("episode_id") in seen:
            dup.append(eid(ep))
        seen.add(ep.get("episode_id"))
        if ep.get("split") == "train" and ep.get("pair_key") != ep.get("episode_id"):
            pk.append(eid(ep))
    return {"validator_invalid": len(bad), "duplicate_episode_ids": len(dup), "train_pair_key_not_episode_id": len(pk),
            "examples": (bad + dup)[:10], "pair_key_examples": pk[:3]}


def g0(replay, recompute, files, contract):
    m, ex, fails = {"contract": contract}, [], []
    if contract["validator_invalid"] or contract["duplicate_episode_ids"]:
        fails.append(f"validator: {contract['validator_invalid']} invalid, {contract['duplicate_episode_ids']} duplicate ids")
        ex += contract["examples"]
    for fam, rep in replay.items():
        eps = [e for e in rep["episodes"]]
        n = len(eps)
        strict = [e for e in eps if e.get("strict") and e.get("verdict_ok") and e.get("oracle_field_strict")]
        env_bad = [e for e in eps if not (e.get("score") or {}).get("env_sha_match")]
        sec = [e for e in eps if (e.get("second") or {}).get("available")]
        sec_bad = [e for e in sec if not e["second"].get("agree")]
        m[fam] = {"episodes": n, "strict_ok": len(strict), "strict_rate": round(len(strict) / n, 4) if n else None,
                  "env_sha_mismatch": len(env_bad), "second_available": len(sec), "second_agree": len(sec) - len(sec_bad),
                  "second_disagree_reasons": Counter(r for e in sec_bad for r in e["second"].get("why", [])[:1]).most_common(5),
                  "errors": Counter(str(e.get("error"))[:80] for e in eps if e.get("error")).most_common(5),
                  "env_file": rep.get("env_file"), "env_sha256": rep.get("env_sha256")}
        if fam == "kill":
            m[fam]["second_note"] = "no independent implementation of the kill mechanics exists (DESIGN_V3 lists none)"
            ba = defaultdict(Counter)
            for e in eps:
                sc2 = e.get("second") or {}
                if "base_atom_agree" in sc2:
                    ba[str((e.get("score") or {}).get("mech"))][bool(sc2["base_atom_agree"])] += 1
            m[fam]["v2_atom_on_base_claim_agrees_with_label (report only)"] = {k: {"agree": v[True], "differ": v[False]} for k, v in sorted(ba.items())}
            # expected differences: label 'unresolved' set by the mechanic (M3 qc_fail, M4 detection floor). Anything else is open.
            odd = [e.get("episode_id") for e in eps if (e.get("second") or {}).get("base_atom_agree") is False
                   and e.get("replay_verdict") != "unresolved"]
            m[fam]["v2_atom_differs_on_a_decided_label (open, report to W5)"] = {"n": len(odd), "ids": odd[:10]}
        if len(strict) < n:
            fails.append(f"{fam} strict {len(strict)}/{n}")
            ex += [e.get("episode_id") or e.get("file") for e in eps if e not in strict]
        if env_bad:
            fails.append(f"{fam} env sha mismatch {len(env_bad)}")
            ex += [e.get("episode_id") for e in env_bad]
        if sec_bad:
            fails.append(f"{fam} second implementation disagrees {len(sec_bad)}")
            ex += [e.get("episode_id") for e in sec_bad]
    if recompute is not None:
        m["cp_raw_recompute"] = {k: recompute.get(k) for k in ("n_members", "n_agree", "cells", "sources_file", "error")}
        if recompute.get("error") or not recompute.get("n_members") or recompute.get("n_agree") != recompute.get("n_members"):
            fails.append("cp raw recompute")
            ex += [r["episode_id"] for r in recompute.get("rows", []) if not r.get("ok")]
    elif "cp" in replay:
        m["cp_raw_recompute"] = "skipped"
    flags = [f"{contract['train_pair_key_not_episode_id']} train episodes have pair_key != episode_id (CONTRACT: equal for train)"] \
        if contract["train_pair_key_not_episode_id"] else []
    return G("fail" if fails else "pass", m, ex, failed=fails, flags=flags,
             notes=["contract/validate.py re-run on every record; strict = frozen-scorer replay strict AND verdict correct AND oracle.strict field true; env sha in the episode's "
                    "env tag must prefix the scorer file used; growth second = gate's own Fraction decide (full-information + cited-facts "
                    "verdicts); CP second = rule re-derivation from outputs on every episode + raw-profile recompute on a stratified "
                    "sample; v2 second = v2/code/verify_independent.atom"])


def g1d(replay):
    m, ex, fails = {}, [], []
    tot_rows = tot_dup = 0
    for fam, rep in replay.items():
        d = rep.get("g1d", {})
        raw = None
        if rep.get("sft_rows"):  # gate the deduplicated rows W8 trains on; keep the raw decision rows as a report
            raw = {"n_rows": d.get("n_rows"), "duplicate_prompt_rows": d.get("duplicate_prompt_rows"),
                   "conflicting_prompts": (d.get("inferability") or {}).get("conflicting_prompts")}
            d = dict(rep["sft_rows"]["g1d"], n_rows=rep["sft_rows"]["n_rows"])
        inf = d.get("inferability") or {}
        m[fam] = {"n_rows": d.get("n_rows"), "conflicting_prompts": inf.get("conflicting_prompts"), "rows_in_conflict": inf.get("rows_in_conflict"),
                  "duplicate_prompt_rows": d.get("duplicate_prompt_rows"), "duplicate_prompt_share": d.get("duplicate_prompt_share"),
                  "duplicate_full_rows": d.get("duplicate_full_rows"),
                  "duplicate_faithful_prompt_rows (report only)": d.get("duplicate_faithful_prompt_rows")}
        if raw:
            m[fam]["rows_source"] = rep["sft_rows"]["file"]
            m[fam]["raw_decision_rows_simple_render (report only)"] = raw
        tot_rows += d.get("n_rows") or 0
        tot_dup += d.get("duplicate_prompt_rows") or 0
        if inf.get("conflicting_prompts"):
            fails.append(f"{fam} inferability {inf['conflicting_prompts']} conflicting prompts")
            ex += d.get("conflict_examples", [])
        if (d.get("duplicate_prompt_share") or 0) > 0.01:
            ex += d.get("duplicate_examples", [])[:5]
    share = tot_dup / tot_rows if tot_rows else 0
    m["all_families"] = {"n_rows": tot_rows, "duplicate_prompt_rows": tot_dup, "duplicate_prompt_share": round(share, 5), "cap": 0.01}
    if share > 0.01:
        fails.append(f"duplicate prompts {share:.2%} > 1%")
    return G("fail" if fails else "pass", m, ex, failed=fails,
             notes=["decision rows = one per trajectory prefix; prompt = simple JSON {case: public minus ID fields, history: [action, "
                    "observation]...}, target = next action (exact rendering is W8's). The 1% duplicate cap is gated on this ID-stripped "
                    "render (stricter); duplicates of the faithful frozen-env prompt (keeps case ids) are reported. Examples are "
                    "<episode_id>#<step>."])


def sft_rows_file(fam):
    """A builder's deduplicated SFT row file (what W8 renders and trains on), if one exists: G1d/G3/G6 gate it instead of the raw
    decision rows (coordinator 15:14: CP trains on cp/work/sft_rows_train_dedup.jsonl)."""
    # driver 2026-12-04 18:40: the final CP training rows are W8's train/rows/cp_train.jsonl (rendered from W2's re-worded cp_train, deduplicated);
    # single-turn format like W3's rows, so G1d/G3 judge exactly what is trained on. v2/kill rows are multi-turn: not used here.
    cands = ([C.V3 / "train/rows/cp_train.jsonl"] if fam == "cp" else []) + [C.V3 / fam / "work/sft_rows_train_dedup.jsonl",
                                                                          C.V3 / fam / "sft_rows_train_dedup.jsonl"]
    for p in cands:
        if p.is_file():
            return p
    return None


def sft_rows_metrics(fam, path):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    inf = leakage.inferability(rows, label=fam)
    prompts = [C.compact(r["messages"][:-1]) for r in rows]
    c = Counter(prompts)
    full = Counter(C.compact(r["messages"]) for r in rows)
    tc, toks, bad = Counter(), [], 0
    for i, r in enumerate(rows):
        try:
            tc[C.action_name(json.loads(r["messages"][-1]["content"]))] += 1
        except ValueError:
            bad += 1
        toks.append((sum(len(m_["content"]) for m_ in r["messages"]) / C.CHARS_PER_TOKEN, i))
    over = sorted([t for t in toks if t[0] > C.MAX_EST_TOKENS], reverse=True)
    return {"file": str(path), "sha256": C.file_sha(path), "n_rows": len(rows),
            "g1d": {"inferability": inf.metrics["normalized"], "duplicate_prompt_rows": sum(v - 1 for v in c.values() if v > 1),
                    "duplicate_prompt_share": round(sum(v - 1 for v in c.values() if v > 1) / max(1, len(rows)), 5),
                    "duplicate_full_rows": sum(v - 1 for v in full.values() if v > 1)},
            "g3": {"target_counts": dict(tc), "unparseable_targets": bad},
            "g6": {"n_rows": len(toks), "max_est_tokens": round(max(t for t, _ in toks), 1) if toks else None,
                   "p99": C.pct([t for t, _ in toks], 99), "n_over": len(over), "over_examples": [f"row{i}" for _, i in over[:10]],
                   "limit": C.MAX_EST_TOKENS, "chars_per_token": C.CHARS_PER_TOKEN}}


def g3(replay):
    m, ex, fails = {}, [], []
    for fam, rep in replay.items():
        n_rows = rep["g3"]["n_train_rows"]
        tc = rep["g3"]["target_counts"]
        sft = rep.get("sft_rows")
        if sft:  # gate the deduplicated rows W8 trains on; the raw decision rows are reported
            n_rows, tc = sft["n_rows"], sft["g3"]["target_counts"]
        need = max(40, math.ceil(0.02 * n_rows))
        low = {a: tc.get(a, 0) for a in rep["menu"] if tc.get(a, 0) < need}
        off = {a: c for a, c in tc.items() if a not in rep["menu"]}
        d = {"n_train_rows": n_rows, "min_per_action": need, "target_counts": tc, "below_min": low, "not_in_menu": off}
        if sft:
            d["rows_source"] = sft["file"]
            d["raw_decision_rows (report only)"] = {"n": rep["g3"]["n_train_rows"], "target_counts": rep["g3"]["target_counts"]}
        if fam == "cp":
            roles = rep.get("action_roles")
            d["action_roles_file"] = rep.get("action_roles_file")
            d["action_class"] = roles if roles is not None else "pending_W3 (cp/action_roles.json not written)"
        if fam == "v2":
            acts = rep.get("actions_by_episode", {})
            q = QUOTAS["train"]["v2"]
            if acts:
                n = len(acts)
                sh = {"groupby": sum("analysis:groupby" in a for a in acts.values()) / n,
                      "inspect": sum(any(x.startswith("inspect:") for x in a) for a in acts.values()) / n,
                      "rows": sum("inspect:rows" in a for a in acts.values()) / n}
                d["episode_shares"] = {k: round(v, 3) for k, v in sh.items()}
                for k, key in (("groupby", "groupby_episode_share_min"), ("inspect", "inspect_episode_share_min"), ("rows", "rows_episode_share_min")):
                    if sh[k] < q[key]:
                        fails.append(f"v2 {k} share {sh[k]:.3f} < {q[key]}")
        if low:
            fails.append(f"{fam} actions below {need}: {sorted(low)}")
            ex += [f"{fam}:{a}" for a in sorted(low)]
        if off:
            fails.append(f"{fam} targets outside the menu: {sorted(off)}")
        m[fam] = d
    return G("fail" if fails else "pass", m, ex, failed=fails)


def g6(replay):
    m, ex, fails = {}, [], []
    for fam, rep in replay.items():
        m[fam] = dict(rep["g6"])
        if rep["g6"]["n_over"]:
            fails.append(f"{fam} {rep['g6']['n_over']} rows over {C.MAX_EST_TOKENS} est. tokens")
            ex += rep["g6"]["over_examples"]
        sft = rep.get("sft_rows")
        if sft:
            m[fam]["builder_sft_rows"] = sft["g6"]
            if sft["g6"]["n_over"]:
                fails.append(f"{fam} {sft['g6']['n_over']} builder SFT rows over {C.MAX_EST_TOKENS} est. tokens")
    # Driver 2026-12-04 19:05: integrate W8's exact results. G6 passes only if, for every family, the rows W8 rendered (train/rows/
    # <fam>_train.jsonl) are the files TOKENS.json and PARITY.json describe (sha256 match, recomputed here), TOKENS has 0 rows over
    # 3,072 (and over 3,000), PARITY passes, and the render manifest's input is the W2-rendered train file at its current sha256.
    w8 = {}
    try:
        tk = json.loads((C.V3 / "train/TOKENS.json").read_text())
        pa = json.loads((C.V3 / "train/PARITY.json").read_text())
        rm = json.loads((C.V3 / "train/rows/RENDER_MANIFEST_train.json").read_text())
        for fam in ("growth", "cp", "v2", "kill"):
            rows_f = C.V3 / "train/rows" / f"{fam}_train.jsonl"
            cur = C.file_sha(rows_f) if rows_f.is_file() else None
            t, pf, r = tk["families"].get(fam, {}), pa["families"].get(fam, {}), rm["families"].get(fam, {})
            inp = C.ROOT / r.get("input", "") if r.get("input") else None
            d = {"rows_sha256": cur, "tokens_describes_rows": t.get("rows_sha256") == cur, "parity_describes_rows": pf.get("rows_sha256") == cur,
                 "rows_over_3072": t.get("rows_over_3072"), "rows_over_3000": t.get("rows_over_3000"), "parity_pass": pf.get("pass"),
                 "render_input": r.get("input"), "render_input_current": bool(inp and inp.is_file() and C.file_sha(inp) == r.get("input_sha256")),
                 "parity_input_matches_render_input": pf.get("input") == r.get("input")}
            ok = (cur and d["tokens_describes_rows"] and d["parity_describes_rows"] and d["rows_over_3072"] == 0 and d["rows_over_3000"] == 0
                  and d["parity_pass"] is True and d["render_input_current"] and d["parity_input_matches_render_input"])
            d["ok"] = bool(ok)
            w8[fam] = d
            if not ok:
                fails.append(f"{fam} W8 exact length/parity check")
    except (OSError, KeyError, ValueError) as e:
        fails.append(f"W8 results unreadable: {type(e).__name__}")
    m["w8_exact"] = w8
    w8_ok = bool(w8) and all(v["ok"] for v in w8.values())
    return G("fail" if fails else ("pass" if w8_ok else "pending_W8"), m, ex, failed=fails,
             exact_tokenizer="W8 train/TOKENS.json" if w8_ok else "pending_W8", render_parity="W8 train/PARITY.json" if w8_ok else "pending_W8",
             notes=["estimate = (all prompt message chars + target chars) / 3.5 on the family's own render (growth prompt(); CP "
                    "first_prompt + multi-turn; v2/kill public prompt + multi-turn). Exact Qwen tokenizer count, the 3,072 cap with zero "
                    "rows filtered, the completion boundary and render parity are W8's (and W3's for CP)."])


REGRESS_FROZEN = ["ITEMS_MANIFEST.json", "analyze_regress.py", "parse_regress.py", "REGRESS_RESULTS.md"]


def g4():
    """Coordinator (2026-12-04): G4 cannot run in the build phase (no V3 checkpoint). Record the frozen baseline's files by sha256 and
    the post-training rerun recipe; status deferred_needs_checkpoint is kept out of the pass count (and does not fail the build).
    No model is run here."""
    d = C.LAB / "regress"
    shas = {f: (C.file_sha(d / f) if (d / f).is_file() else None) for f in REGRESS_FROZEN}
    if any(v is None for v in shas.values()):
        return G("pending", {"files_sha256": shas}, notes=["regress baseline files missing; G4 never fails the run"])
    txt = (d / "REGRESS_RESULTS.md").read_text()
    m = re.search(r"## Rerunning as a guard[^\n]*\n(.*?)(?=\n## )", txt, re.S)
    recipe = [l.strip() for l in (m.group(1) if m else "").splitlines() if l.strip()]
    cmd = ("APP=assay-lab-regress-v3 REGRESS_TIMEOUT_S=<s> modal run <copy of assay_lab/modal/lab_regress.py with the V3 adapter in "
           "SEEDS/ADAPTER/EXPECT>::main --deadline-s <s>; then score_ifeval (several passes, report the range); then "
           "<python with numpy> -I -B assay_lab/regress/analyze_regress.py <run>")
    return G("deferred_needs_checkpoint",
             {"files_sha256": shas, "benchmarks": "MMLU 400, ARC-C 400, GSM8K 400, IFEval 300 (greedy, thinking off; items = ITEMS_MANIFEST.json)",
              "blocks_ship_if": "distinguishable drop vs base (95% bootstrap upper bound < 0) on any of the four benchmarks",
              "post_training_command": cmd, "recipe_from_REGRESS_RESULTS": recipe},
             notes=["No V3 checkpoint exists in the build phase: deferred, not counted as a pass (coordinator). G4 never fails the run; "
                    "the driver runs the recipe on the V3 checkpoint and reads analyze_regress.py's pre-stated reading."])


def pin_files(files, extra_reg, sft_paths=()):
    """sha256 of every file the run checked (hashed at start and end; a mid-run change fails the run): episode files, the registry
    (registry.jsonl, registry.d/*, extra registries), W2 wording pools, W7 open renders, CP replay data, allowlist and
    protected_sources. W8 asserts it renders exactly these hashes."""
    V3 = C.V3
    paths = [p for d in files.values() for p in d.values()]
    paths += [REG.HERE / "registry.jsonl"] + sorted((REG.HERE / "registry.d").glob("*.jsonl")) + [Path(p) for p in extra_reg]
    # W2 outputs (DESIGN_V3 §7: v3/strings/{train_pool,eval_pool}.jsonl), W7 open eval renders (v3/eval/open/*), allowlist, protected list
    paths += [V3 / "strings/train_pool.jsonl", V3 / "strings/eval_pool.jsonl", V3 / "strings/allowlist.json",
              V3 / "strings/protected_sources.json"]
    paths += sorted((V3 / "eval/open").glob("*.jsonl")) if (V3 / "eval/open").is_dir() else []
    # data the replays read outside the episode files: CP items/outputs (W3 work/data) and any external v2/kill tables
    paths += sorted((V3 / "cp/work/data").glob("items_*.jsonl")) + sorted((V3 / "cp/work/data").glob("outputs_*.json"))
    for fam in ("v2", "kill"):
        paths += sorted((V3 / fam / "tables").rglob("*.json")) if (V3 / fam / "tables").is_dir() else []
    paths += list(sft_paths)  # builder SFT rows gated by G1d/G3/G6
    out = {}
    for p in paths:
        p = Path(p)
        if p.is_file():
            k = str(p.resolve().relative_to(C.ROOT)) if p.resolve().is_relative_to(C.ROOT) else str(p)
            out[k] = C.file_sha(p)
    return out


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(C.V3), help="directory holding <family>/{train,ho_open}.jsonl")
    ap.add_argument("--fixtures", action="store_true", help="use gate/fixtures (+ its fixture registry)")
    ap.add_argument("--extra-registry", nargs="*", default=[])
    ap.add_argument("--out", default=str(C.GATE / "GATES.json"))
    ap.add_argument("--tag", default=None, help="prefix for gate/work files")
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--skip-cp-recompute", action="store_true")
    ap.add_argument("--refusal-log", default=None)
    ap.add_argument("--sealed-log", default=str(C.GATE / "sealed_access.log"))
    ap.add_argument("--scan-root", default=str(C.V3))
    ap.add_argument("--sealed-counts", default=str(C.GATE / "g1b_sealed_counts.json"))
    ap.add_argument("--rendered-dir", default=None,
                    help="W2 renders (<family>_<split>.jsonl) checked by G1b/G1c; default v3/wording/rendered for the real V3 root; 'none' disables")
    a = ap.parse_args()
    t0 = time.time()
    started = now()
    root = Path(C.FIXTURES if a.fixtures else a.root)
    extra_reg = list(a.extra_registry) + ([str(C.FIXTURES / "registry_fixture.jsonl")] if a.fixtures else [])
    tag = a.tag or ("fixtures" if a.fixtures else "real")
    refusal_log = a.refusal_log or os.environ.get("V3_GATE_REFUSAL_LOG") or guard._LOG
    C.WORK.mkdir(parents=True, exist_ok=True)
    files = C.family_files(root)
    if a.rendered_dir and a.rendered_dir.lower() != "none":
        rdir = Path(a.rendered_dir)
    elif a.rendered_dir is None and root.resolve() == C.V3.resolve():
        rdir = C.V3 / "wording/rendered"
    else:
        rdir = None
    rendered, rendered_files = load_rendered(rdir)
    missing = [f for f in C.FAMILIES if "train" not in files.get(f, {})]
    # builder SFT row files apply only to the real V3 outputs (not to fixture / selftest / scale roots)
    sft_paths = {f: sft_rows_file(f) for f in files} if root.resolve() == C.V3.resolve() else {}
    sft_paths = {f: p for f, p in sft_paths.items() if p is not None and "train" in files[f]}
    pins_start = pin_files(files, extra_reg, list(sft_paths.values()) + list(rendered_files.values()))  # compared with the end-of-run hashes: a file changed mid-run fails the run
    # --- launch replays (one process per family: the four envs share module names) and the CP raw recompute
    procs = {}
    env = dict(os.environ, V3_GATE_REFUSAL_LOG=refusal_log)
    for fam, d in files.items():
        out = C.WORK / f"{tag}_{fam}.replay.json"
        cmd = [sys.executable, "-I", "-B", str(C.GATE / f"replay_{fam}.py"), "--out", str(out)] + [f"{p}={sp}" for sp, p in d.items()]
        procs[fam] = (subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env), out)
    rc_proc = None
    if "cp" in files and not a.skip_cp_recompute:
        out = C.WORK / f"{tag}_cp_recompute.json"
        cmd = ["uv", "run", "--offline", "--no-project", "--with", "pandas", "--with", "scipy", "--with", "numpy", "python", "-I", "-B",
               str(C.GATE / "verify_cp_recompute.py"), "--out", str(out)] + [f"{p}={sp}" for sp, p in files["cp"].items()]
        rc_proc = (subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, cwd=str(C.GATE)), out)
    # --- in-process gates
    eps, bad_lines = load_inputs(files)
    by_file = defaultdict(list)
    for ep in eps:
        by_file[(ep["_family_dir"], ep["_file_split"])].append(ep)
    reg = load_registry(extra_reg)
    memoise_leakage()
    gates, timing = {}, {}

    def timed(name, fn, *args):
        t = time.time()
        gates[name] = fn(*args)
        timing[name] = round(time.time() - t, 1)
        print(f"[gates] {name} {gates[name]['status']} {timing[name]}s (t+{round(time.time() - t0)}s)", file=sys.stderr, flush=True)
    timed("G1a", g1a, eps)
    timed("G5", g5, eps, reg)
    real = tag == "real"
    timed("G1b", g1b, reg, eps + rendered, a.sealed_counts, C.WORK / ("g1b_pool_hashes.json" if real else f"{tag}_g1b_pool_hashes.json"))
    timed("G1c", g1c, eps, by_file, rendered)
    # --- collect replays
    replay, errs = {}, {}
    for fam, (p, out) in procs.items():
        so, se = p.communicate()
        if p.returncode != 0 or not out.is_file():
            errs[fam] = (se or so)[-800:]
            continue
        replay[fam] = json.loads(out.read_text())
        replay[fam]["actions_by_episode"] = {e["episode_id"]: e.get("actions", []) for e in replay[fam]["episodes"]
                                             if e.get("split") == "train" and e.get("episode_id")}
        replay[fam]["n_train_rows"] = replay[fam]["g3"]["n_train_rows"]
        replay[fam]["invalid_history_steps"] = replay[fam]["g3"]["invalid_history_steps"]
    for fam, f_ in sft_paths.items():
        if fam in replay:
            replay[fam]["sft_rows"] = sft_rows_metrics(fam, f_)
    recompute = None
    if rc_proc:
        so, se = rc_proc[0].communicate()
        recompute = json.loads(rc_proc[1].read_text()) if rc_proc[0].returncode == 0 and rc_proc[1].is_file() else \
            {"error": (se or so)[-500:], "n_members": 0, "n_agree": 0}
    timing["replays_wait"] = round(time.time() - t0, 1)
    extras = {e["episode_id"]: e.get("item_extra", "") for rep in replay.values() for e in rep["episodes"] if e.get("episode_id")}
    timed("G0", g0, replay, recompute, files, contract_check(eps))
    timed("G1c", g1c_content, gates["G1c"], eps, replay, rendered)
    if errs:
        gates["G0"]["status"] = "fail"
        gates["G0"].setdefault("failed", []).append(f"replay crashed: {sorted(errs)}")
        gates["G0"]["metrics"]["replay_errors"] = errs
    timed("G1d", g1d, replay)
    timed("G1e", g1e, by_file, extras, C.WORK / ("g1e" if real else f"{tag}_g1e"),
          C.GATE / "g1e_halo_commands.sh" if real else C.WORK / f"{tag}_g1e_halo_commands.sh")
    timed("G2", g2, eps, refusal_log, a.sealed_log, a.scan_root)
    timed("G3", g3, replay)
    gates["G4"] = g4()
    timed("G6", g6, replay)
    timed("G7", g7, by_file, replay)
    # G2 again at the very end: the refusal log must still be empty after every subprocess ran
    n_ref, _ = _unacked_refusals(refusal_log)
    if n_ref and gates["G2"]["status"] != "fail":
        gates["G2"]["status"] = "fail"
        gates["G2"].setdefault("failed", []).append("guard refusals logged during the run")
    gates["G2"]["metrics"]["guard_refusals_logged_at_end"] = n_ref
    order = ["G0", "G1a", "G1b", "G1c", "G1d", "G1e", "G2", "G3", "G4", "G5", "G6", "G7"]
    gates = {k: gates[k] for k in order}
    statuses = {k: v["status"] for k, v in gates.items()}
    if any(s == "fail" for s in statuses.values()) or bad_lines:
        overall = "fail"
    elif missing and a.allow_missing:
        overall = "incomplete"
    elif missing:
        overall = "fail"
    elif any(s not in ("pass", "info") for k, s in statuses.items() if k != "G4"):
        overall = "pass_with_pending"
    else:
        overall = "pass"
    build = {k: s for k, s in statuses.items() if k != "G4"}
    n_pass = sum(s in ("pass", "info") for s in build.values())
    if overall == "pass":
        summary = "all build-phase gates pass; G4 deferred"
    else:
        summary = (f"{n_pass}/{len(build)} build-phase gates pass; " +
                   "; ".join(f"{k} {s}" for k, s in build.items() if s not in ("pass", "info")) + f"; G4 {statuses['G4']}")
    pins = pin_files(files, extra_reg, list(sft_paths.values()) + list(rendered_files.values()))
    changed = sorted(k for k in set(pins) | set(pins_start) if pins.get(k) != pins_start.get(k))
    if changed:
        overall = "fail"
        summary = f"inputs changed during the run ({len(changed)} files); rerun. " + summary
    res = {"overall": overall, "summary": summary, "build_phase_pass_count": f"{n_pass}/{len(build)} (G4 excluded)", "date": now(), "started": started, "runtime_s": round(time.time() - t0, 1), "root": str(root),
           "inputs": {fam: {sp: {"path": str(p), "episodes": len(by_file.get((fam, sp), [])), "sha256": C.file_sha(p)} for sp, p in d.items()}
                      for fam, d in files.items()},
           "missing_families": missing, "unparseable": bad_lines, "statuses": statuses, "gates": gates, "timing_s": timing,
           "registry_extra": extra_reg, "rendered_dir": str(rdir) if rdir else None,
           "rendered_files": {k: sum(1 for r in rendered if r["_rendered"] == k) for k in rendered_files}, "pinned_sha256": pins, "inputs_changed_during_run": changed}
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({"overall": overall, "summary": summary, "statuses": statuses, "missing": missing, "runtime_s": res["runtime_s"], "out": a.out}))
    sys.exit({"pass": 0, "pass_with_pending": 0, "incomplete": 3}.get(overall, 1))


if __name__ == "__main__":
    main()
