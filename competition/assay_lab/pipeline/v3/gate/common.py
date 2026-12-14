"""Shared helpers for the V3 gate runner (W6). Import after guard.install() (setup() does it).

Every gate script runs as `python3 -I -B`. Nothing here opens sealed paths: the guard refuses them."""
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("/workspace/participant/halo-assay-investigator")
LAB = ROOT / "assay_lab"
V3 = LAB / "v3"
GATE = V3 / "gate"
WORK = GATE / "work"
FIXTURES = GATE / "fixtures"
RIGOR = LAB / "rigor_kit"
FAMILIES = ("growth", "cp", "v2", "kill")
OPEN_SPLITS = ("train", "ho_open")
MAX_EST_TOKENS = 2800
CHARS_PER_TOKEN = 3.5
ID_FIELDS = ("case_id", "item_id", "pair_id", "id", "uid", "row_id", "episode_id")


def setup():
    sys.dont_write_bytecode = True
    for p in (str(V3), str(V3 / "ledger"), str(V3 / "strings"), str(V3 / "contract"), str(GATE), str(RIGOR)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import guard  # noqa: E402
    guard.install()
    if os.environ.get("V3_GATE_REFUSAL_LOG"):  # selftest only: keep planted refusals out of the real log
        guard._LOG = os.environ["V3_GATE_REFUSAL_LOG"]
    return guard


def compact(obj) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, sort_keys=False, default=str)


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def file_sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_jsonl(path):
    """-> (records, n_bad_lines). Records keep their source line under '_line'."""
    out, bad = [], 0
    for i, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if isinstance(r, dict):
            r["_line"] = i
            r["_file"] = str(path)
            out.append(r)
        else:
            bad += 1
    return out, bad


def family_files(root: Path, splits=OPEN_SPLITS) -> dict:
    """{family: {split: path}} for files that exist under root/<family>/<split>.jsonl."""
    out = {}
    for fam in FAMILIES:
        for sp in splits:
            p = Path(root) / fam / f"{sp}.jsonl"
            if p.is_file():
                out.setdefault(fam, {})[sp] = p
    return out


def strip_ids(obj):
    if isinstance(obj, dict):
        return {k: strip_ids(v) for k, v in obj.items() if k not in ID_FIELDS}
    if isinstance(obj, list):
        return [strip_ids(v) for v in obj]
    return obj


def action_name(a) -> str:
    if not isinstance(a, dict):
        return "invalid:not_object"
    k = a.get("action")
    if k == "verdict":
        return "verdict"
    if k == "inspect":
        return f"inspect:{a.get('target')}"
    if k in ("analysis", "control"):
        return f"{k}:{a.get('name')}"
    return f"invalid:{k}"


def est_tokens(messages, target_text) -> float:
    return (sum(len(str(m.get("content", ""))) for m in messages) + len(target_text)) / CHARS_PER_TOKEN


def pct(xs, q):
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * q / 100.0
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return round(s[f] + (s[c] - s[f]) * (k - f), 4)


def slot_values(cr):
    """Leaf slot values of a claim_render (the case data the claim names: compound, dose, line, threshold, ...). Composite slots
    (a node with 'parts', a slot filled by a 'fills' item) hold rendered clauses, not data, and are skipped."""
    out = []

    def node(c, filled=()):
        if not isinstance(c, dict):
            return
        parts = c.get("parts") or []
        if not parts:
            out.extend(str(v) for k, v in (c.get("slots") or {}).items() if k not in filled and v is not None)
        for p in parts:
            node(p)
    if isinstance(cr, list):
        fills = {x.get("fills") for x in cr if isinstance(x, dict) and "fills" in x}
        for x in cr:
            node(x, () if (isinstance(x, dict) and "fills" in x) else fills)
    else:
        node(cr)
    return out


NON_CASE_ACTIONS = {"inspect:protocol"}  # fixed protocol text (kill), excluded from case content by construction


def case_content(ep, states):
    """G1c case content: claim slot values + every case datum the model sees: data in the prompt (growth condition and table
    rows; the fixed description, menu, rules and protocol are left out) + the env observations along the oracle trajectory
    (from the frozen-env replay; inspect:protocol observations excluded)."""
    parts = [" ; ".join(slot_values(ep.get("claim_render")))]
    desc = (ep.get("public") or {}).get("description")
    if isinstance(desc, dict):
        if desc.get("condition") is not None:
            parts.append(compact(desc["condition"]))
        tab = desc.get("table")
        if isinstance(tab, list) and len(tab) > 1:
            parts += [compact(r) for r in tab[1:]]  # data rows; the header row is fixed
    if states:
        try:
            last = json.loads(states[-1]["simple"][0]["content"])
        except (ValueError, KeyError, IndexError, TypeError):
            last = {}
        for h in last.get("history") or last.get("observations") or []:
            if action_name(h.get("action")) in NON_CASE_ACTIONS:
                continue
            o = h.get("observation")
            parts.append(o if isinstance(o, str) else compact(o))
    return "\n".join([parts[0]] + [p for p in parts[1:] if p])  # line 1 = slot values (always present, may be empty)


def run_family(family, files, replay_fn, menu, out_path, extra_meta=None):
    """Replay every episode of a family's files and aggregate G0/G1d/G3/G6 inputs. Writes out_path (JSON).

    replay_fn(ep) -> {strict: bool, verdict_ok: bool, replay_verdict, score: dict, second: {available, agree, why},
                      states: [{faithful: [msgs], simple: [msgs], target: action, valid: bool}], item_extra: str}
    """
    from halo_rigor.checks import leakage  # rigor kit, imported read-only
    eps_out, rows_simple, row_ids, tok_rows, faithful_keys = [], [], [], [], []
    target_counts = Counter()
    n_train_rows = 0
    invalid_history = 0
    for split, path in files.items():
        recs, bad = load_jsonl(path)
        for ep in recs:
            eid = ep.get("episode_id")
            rec = {"episode_id": eid, "split": ep.get("split"), "file_split": split, "file": str(path), "line": ep.get("_line")}
            try:
                r = replay_fn(ep)
            except Exception as e:  # a replay crash is a G0 failure for that episode
                rec.update(strict=False, verdict_ok=False, error=f"{type(e).__name__}: {str(e)[:200]}", second={"available": False})
                eps_out.append(rec)
                continue
            rec.update(strict=bool(r["strict"]), verdict_ok=bool(r["verdict_ok"]), replay_verdict=r.get("replay_verdict"),
                       oracle_field_strict=(ep.get("oracle") or {}).get("strict") is True, second=r.get("second", {"available": False}),
                       score={k: v for k, v in (r.get("score") or {}).items() if isinstance(v, (int, float, bool, str, type(None)))},
                       item_extra=r.get("item_extra", ""), case_content=case_content(ep, r["states"]))
            toks = []
            for k, st in enumerate(r["states"]):
                if not st.get("valid", True):
                    invalid_history += 1
                    continue  # an invalid step stays in history; it is never a training target
                tgt = compact(st["target"])
                t = est_tokens(st["faithful"], tgt)
                toks.append(t)
                tok_rows.append((t, eid, k))
                if ep.get("split") == "train":
                    n_train_rows += 1
                    target_counts[action_name(st["target"])] += 1
                    rows_simple.append({"messages": st["simple"] + [{"role": "assistant", "content": tgt}]})
                    row_ids.append(f"{eid}#{k}")
                    faithful_keys.append(sha(compact(st["faithful"])))
            rec["n_rows"] = len(toks)
            rec["max_est_tokens"] = round(max(toks), 1) if toks else 0
            rec["actions"] = [action_name(st["target"]) for st in r["states"] if st.get("valid", True)]
            eps_out.append(rec)
        if bad:
            eps_out.append({"episode_id": None, "file": str(path), "error": f"{bad} unparseable lines", "strict": False, "verdict_ok": False,
                            "second": {"available": False}})
    # G1d on train decision rows (simple JSON rendering, IDs stripped)
    g1d = {"n_rows": len(rows_simple)}
    if rows_simple:
        inf = leakage.inferability(rows_simple, label=family)
        g1d["inferability"] = inf.metrics["normalized"]
        g1d["inferability_exact"] = inf.metrics["exact"]
        prompts = [compact(r["messages"][:-1]) for r in rows_simple]
        c = Counter(prompts)
        dup_rows = sum(v - 1 for v in c.values() if v > 1)
        g1d["duplicate_prompt_rows"] = dup_rows
        g1d["duplicate_prompt_share"] = round(dup_rows / len(prompts), 5)
        full = Counter(compact(r["messages"]) for r in rows_simple)
        g1d["duplicate_full_rows"] = sum(v - 1 for v in full.values() if v > 1)
        fc = Counter(faithful_keys)  # report only: the faithful prompt keeps case ids, so near-identical rows can differ there
        g1d["duplicate_faithful_prompt_rows"] = sum(v - 1 for v in fc.values() if v > 1)
        conflict_ids = []
        if inf.metrics["normalized"]["conflicting_prompts"]:
            tg = {}
            for p, r, rid in zip(prompts, rows_simple, row_ids):
                tg.setdefault(p, set()).add(r["messages"][-1]["content"])
            bad_p = {p for p, s in tg.items() if len(s) > 1}
            conflict_ids = [rid for p, rid in zip(prompts, row_ids) if p in bad_p][:10]
        g1d["conflict_examples"] = conflict_ids
        dup_ids = [rid for p, rid in zip(prompts, row_ids) if c[p] > 1][:10]
        g1d["duplicate_examples"] = dup_ids
    toks_all = [t for t, _, _ in tok_rows]
    over = sorted([(t, e, k) for t, e, k in tok_rows if t > MAX_EST_TOKENS], reverse=True)
    g6 = {"n_rows": len(toks_all), "max_est_tokens": round(max(toks_all), 1) if toks_all else None,
          "p50": pct(toks_all, 50), "p99": pct(toks_all, 99), "n_over": len(over),
          "over_examples": [f"{e}#{k}" for _, e, k in over[:10]], "limit": MAX_EST_TOKENS, "chars_per_token": CHARS_PER_TOKEN}
    out = {"family": family, "files": {k: str(v) for k, v in files.items()}, "menu": menu, "episodes": eps_out,
           "g1d": g1d, "g3": {"n_train_rows": n_train_rows, "target_counts": dict(target_counts), "invalid_history_steps": invalid_history},
           "g6": g6}
    if extra_meta:
        out.update(extra_meta)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out))
    return out


def find_table(ep, family):
    """Engine table for a v2/kill episode: inline (hidden/public 'table'), else <episode dir>/tables/<case_id>.json,
    else <episode dir>/tables/<split>/<case_id>.json, else v3/<family>/tables/... ."""
    for src in (ep.get("table"), (ep.get("hidden") or {}).get("table"), (ep.get("public") or {}).get("table")):
        if isinstance(src, dict) and "rows" in src and "schema" in src:
            return src
    cid = ep["public"]["case_id"]
    bases = []
    if ep.get("_file"):
        bases.append(Path(ep["_file"]).parent)
    bases.append(V3 / family)
    for b in bases:
        for p in (b / "tables" / f"{cid}.json", b / "tables" / str(ep.get("split")) / f"{cid}.json", b / "data" / "tables" / f"{cid}.json"):
            if p.is_file():
                return json.loads(p.read_text())
    raise FileNotFoundError(f"no table for {cid}")


def engine_table(E, t):
    """engine.Table from a stored table. Two stored forms: {schema, rows (dicts), cells [[i, col, fact]]} (v2 pilot / v2 V3) and the
    compact V3 kill form {schema, rows (lists in schema column order), rids}, whose fact ids are '<rid>|<dim>' on every non-null
    measure cell (data-format rule copied from v3/kill/code/kgen.py:table_obj; no verdict logic)."""
    names = [c["name"] for c in t["schema"]["columns"]]
    rows = [r if isinstance(r, dict) else dict(zip(names, r)) for r in t["rows"]]
    if "cells" in t:
        cells = {(i, c): v for i, c, v in t["cells"]}
    elif "rids" in t:
        cells = {(i, c["name"]): f"{rid}|{c['dim']}" for i, (rid, r) in enumerate(zip(t["rids"], rows))
                 for c in t["schema"]["columns"] if c["kind"] == "measure" and r[c["name"]] is not None}
    else:
        raise KeyError("table has neither cells nor rids")
    return E.Table(t["schema"], rows, cells)


def replay_cli(family, replay_fn_factory, menu_fn):
    """CLI shared by replay_<family>.py:  --out PATH  FILE[:split] ..."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("files", nargs="+", help="path or path=split")
    a = ap.parse_args()
    files = {}
    for f in a.files:
        p, _, sp = f.partition("=")
        files[sp or Path(p).stem] = Path(p)
    replay_fn, meta = replay_fn_factory(files)
    out = run_family(family, files, replay_fn, menu_fn(), a.out, extra_meta=meta)
    n = len([e for e in out["episodes"] if e.get("episode_id")])
    s = sum(1 for e in out["episodes"] if e.get("strict"))
    print(json.dumps({"family": family, "episodes": n, "strict": s}))
