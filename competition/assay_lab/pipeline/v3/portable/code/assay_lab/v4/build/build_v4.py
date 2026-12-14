"""V4 training file = V3T's file with the v2 and kill rows rewritten note-first in place, the over-ceiling ones dropped, and the extra kill
rows inserted at seeded positions. Growth, CP and the 1,993 tool-use rehearsal rows are copied byte for byte and keep their order.

Inputs (relative to assay_lab/):
  v3/tooluse_fix/v3t_sft.jsonl (+ .meta.jsonl)   V3T's mix (sha 437ab428...)
  v3/train/v3_sft.jsonl.meta.jsonl               V3's sidecar: family and episode_id of every V3 row (V3T's meta points into it)
  v3/wording/rendered/{v2,kill}_train.jsonl      the episodes V3's v2/kill rows were rendered from
  v4/data/kill_extra_train.jsonl                 extra kill episodes (gen_kill_extra.py, then v3/wording/rerender.py --mode train)
Per v2/kill row: the V3 render of its episode must equal the V3T line byte for byte (proves the mapping), then episode_v4.rewrite gives
the note-first row; every target is replayed through the frozen rollout (strict) by rewrite itself.
Ceilings (checked on every v2/kill row, old and new): each assistant turn <= TURN_CEIL tokens including <|im_end|> (the eval generates
at most 400 new tokens per turn: run_v3_eval.MAX_NEW, eval_v2sft --max-new; 20 tokens of slack for the model's own note), and the row
<= MAX_LEN tokens (Halo max_length; Halo drops longer rows). Order of attempts: full notes; compact AND/OR notes (decisive part only);
else the episode is dropped and listed.
Row count: the extra kill rows are trimmed (fewest rows, seeded choice) until schedule_v3.plan(N) is exactly 3.0 passes (even updates
per pass), which the reused V3T checkpoint checks require.
Insertion of the extra kill rows: N = rows kept + K; slots = random.Random(SEED).sample(range(N), K); the extra rows go into the slots in
rng.shuffle order of their file order; every other slot takes the next kept V3T row (V3T's scheme, mix_v3t.py).
Checks: removing the v2/kill/extra lines from V3T and from V4 leaves the same bytes; no duplicate line; Halo token count of every row
(string-level chat.jinja + Qwen3 tokenizer; the per-family totals of the untouched rows must equal V3's TOKENS.json and V3T's manifest).
Writes --out-dir/v4_sft.jsonl, v4_sft.jsonl.meta.jsonl, V4_SFT_MANIFEST.json, V4_DROPPED.json.
Run: <py> -I -B build_v4.py --out-dir <dir> [--date-free]   (deterministic; --date-free omits the run date so the manifest is byte-stable)"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import episode_v4 as X  # noqa: E402
import provenance as P  # noqa: E402

L = X.L
LAB = L.LAB
V3 = L.V3
sys.path.insert(0, str(V3 / "train"))
from schedule_v3 import plan  # noqa: E402

SEED = 20261206
TURN_CEIL = 380
MAX_LEN = 3072
V3T_FILE, V3T_SHA, V3T_ROWS = V3 / "tooluse_fix/v3t_sft.jsonl", "437ab428770ba47ad76acb7e04fdb94b211acd6d4b4889a2ffe9ea4a32529b9c", 13984
V3T_META_SHA = "b5a2b16c3b4adbc638fb12153ed697ba094cb8b242f903406cd3c8bf69605d74"
V3_META, V3_META_SHA = V3 / "train/v3_sft.jsonl.meta.jsonl", "05fd790604eaea9f4270f916eeddb21d219e6520de141d9647a98365eb2d559f"
RENDERED = {"v2": (V3 / "wording/rendered/v2_train.jsonl", "1e54a8cbf556f3ad930166abddd2e7b62774f75cd38a5b6d0c2057602fda5878"),
            "kill": (V3 / "wording/rendered/kill_train.jsonl", "f47560c967f13b62c5c3b533645720f0878dbbb181ec789271b5b58aa38df489")}
EXTRA = LAB / "v4/data/kill_extra_train.jsonl"
V3_FAMILY_TOKENS = {"growth": 3624480, "cp": 7783184, "v2": 3222994, "kill": 1221352}
V3T_REHEARSAL_TOKENS = 1247053


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    return sha_bytes(Path(p).read_bytes())


def lines_of(p):
    return Path(p).read_text().split("\n")[:-1]


def rewrite_fit(fam, ep):
    """note-first row within the ceilings: (result, variant) or (None, reason)."""
    last = None
    for compact in (False, True):
        r = X.rewrite(fam, ep, compact=compact)
        turns = [L.ntok_target(t) for t in r["targets"]]
        n = L.ntok_row(r["messages"])
        r.update(turn_tokens=turns, row_tokens=n)
        if max(turns) <= TURN_CEIL and n <= MAX_LEN:
            return r, ("compact" if compact else "full")
        last = f"turn max {max(turns)} / row {n}"
    return None, last


def provenance_bad(r):
    bad = []
    for k, t in enumerate(r["targets"]):
        ctx = "\n".join(x["content"] for x in r["messages"][:2 * k + 1] if x["role"] == "user")
        b = P.check(json.loads(t)["note"], ctx)
        if b:
            bad.append((k, b))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--date-free", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = V3T_FILE.read_bytes()
    assert sha_bytes(raw) == V3T_SHA, "v3t_sft.jsonl sha256"
    assert sha_file(str(V3T_FILE) + ".meta.jsonl") == V3T_META_SHA, "v3t meta sha256"
    assert sha_file(V3_META) == V3_META_SHA, "v3 meta sha256"
    v3t = raw.decode().split("\n")[:-1]
    v3t_meta = [json.loads(x) for x in lines_of(str(V3T_FILE) + ".meta.jsonl")]
    v3_meta = [json.loads(x) for x in lines_of(V3_META)]
    assert len(v3t) == len(v3t_meta) == V3T_ROWS
    eps = {}
    for fam, (p, h) in RENDERED.items():
        assert sha_file(p) == h, f"{p} sha256"
        for x in lines_of(p):
            e = json.loads(x)
            eps[e["episode_id"]] = (fam, e)
    kept, metas, dropped = [], [], []
    stats = defaultdict(Counter)
    tok_rows = []
    note_kinds = Counter()
    prov_bad = 0
    for i, (line, m) in enumerate(zip(v3t, v3t_meta)):
        if m.get("source") == "v3":
            vm = v3_meta[m["v3_line"]]
            fam = vm["family"]
        else:
            vm, fam = m, "rehearsal"
        if fam not in ("v2", "kill"):
            kept.append(line)
            metas.append({"source": "v3t", "v3t_line": i, "family": fam, "change": "unchanged"})
            continue
        f2, ep = eps[vm["episode_id"]]
        assert f2 == fam
        v3row = L.FAM[fam].sft_rows(ep)[0][0]
        assert v3row == line, f"V3T line {i} is not the V3 render of episode {ep['episode_id']}"
        r, how = rewrite_fit(fam, ep)
        sub = ep["axes"].get("mechanic") or ep["axes"]["claim_type"]
        if r is None:
            dropped.append({"v3t_line": i, "family": fam, "episode_id": ep["episode_id"], "type": sub,
                            "subtype": ep["hidden"].get("subtype"), "reason": how})
            stats[fam]["dropped"] += 1
            continue
        pb = provenance_bad(r)
        if pb:
            raise SystemExit(f"provenance check failed on {ep['episode_id']}: {pb}")
        stats[fam][how] += 1
        stats[fam]["dup_removed"] += r["n_dup_removed"] > 0
        note_kinds.update(f"{fam}|{k.split(':')[0]}" for k in r["kinds"])
        new = json.dumps({"messages": r["messages"]}, ensure_ascii=False)
        kept.append(new)
        metas.append({"source": "v3t", "v3t_line": i, "family": fam, "episode_id": ep["episode_id"], "type": sub,
                      "subtype": ep["hidden"].get("subtype"), "change": "note_first_" + how, "turn_tokens": r["turn_tokens"],
                      "row_tokens": r["row_tokens"], "n_dup_removed": r["n_dup_removed"], "note_kinds": r["kinds"]})
    # extra kill rows
    extra_lines, extra_meta = [], []
    xe = [json.loads(x) for x in lines_of(EXTRA)]
    for ep in xe:
        assert ep["split"] == "train" and ep["episode_id"] not in eps
        r, how = rewrite_fit("kill", ep)
        if r is None:
            dropped.append({"extra": True, "family": "kill", "episode_id": ep["episode_id"], "type": ep["axes"]["mechanic"],
                            "subtype": ep["hidden"].get("subtype"), "reason": how})
            stats["kill_extra"]["dropped"] += 1
            continue
        pb = provenance_bad(r)
        if pb:
            raise SystemExit(f"provenance check failed on {ep['episode_id']}: {pb}")
        stats["kill_extra"][how] += 1
        note_kinds.update(f"kill_extra|{k.split(':')[0]}" for k in r["kinds"])
        extra_lines.append(json.dumps({"messages": r["messages"]}, ensure_ascii=False))
        extra_meta.append({"source": "kill_extra", "family": "kill", "episode_id": ep["episode_id"], "type": ep["axes"]["mechanic"],
                           "subtype": ep["hidden"].get("subtype"), "change": "new_note_first_" + how, "turn_tokens": r["turn_tokens"],
                           "row_tokens": r["row_tokens"], "n_dup_removed": r["n_dup_removed"], "note_kinds": r["kinds"]})
    # even updates per pass: schedule_v3.plan then puts the last checkpoint at exactly 3.0 passes, which the reused V3T checks
    # (eval_v3t_check.py, gen_tooluse_v3t.py) require. Trim the fewest extra kill rows (seeded choice) to get there.
    n_all = len(kept) + len(extra_lines)
    N = n_all
    while plan(N)["total_passes"] != 3.0:
        N -= 1
    trim = sorted(random.Random(f"{SEED}|trim").sample(range(len(extra_lines)), n_all - N)) if N < n_all else []
    for j in trim:
        dropped.append({"extra": True, "family": "kill", "episode_id": extra_meta[j]["episode_id"], "type": extra_meta[j]["type"],
                        "subtype": extra_meta[j]["subtype"], "reason": "trimmed: even updates per pass (exactly 3.0 passes)"})
        stats["kill_extra"]["trimmed"] += 1
        stats["kill_extra"][extra_meta[j]["change"].replace("new_note_first_", "")] -= 1
    keep_x = [j for j in range(len(extra_lines)) if j not in set(trim)]
    extra_lines = [extra_lines[j] for j in keep_x]
    extra_meta = [extra_meta[j] for j in keep_x]
    note_kinds = Counter()
    for mt in metas + extra_meta:
        if "note_kinds" in mt:
            note_kinds.update(f"{'kill_extra' if mt['source'] == 'kill_extra' else mt['family']}|{k.split(':')[0]}" for k in mt["note_kinds"])
    K = len(extra_lines)
    assert len(kept) + K == N and plan(N)["total_passes"] == 3.0
    rng = random.Random(SEED)
    slots = set(rng.sample(range(N), K))
    order = list(range(K))
    rng.shuffle(order)
    final, fmeta = [], []
    it_k, it_x = iter(zip(kept, metas)), iter(order)
    for pos in range(N):
        if pos in slots:
            j = next(it_x)
            final.append(extra_lines[j])
            fmeta.append(dict(extra_meta[j], v4_pos=pos, extra_index=j))
        else:
            ln, mt = next(it_k)
            final.append(ln)
            fmeta.append(dict(mt, v4_pos=pos))
    # byte identity of everything that is not v2/kill
    keep_v3t = "\n".join(l for l, m in zip(v3t, v3t_meta) if (v3_meta[m["v3_line"]]["family"] if m.get("source") == "v3" else "rehearsal")
                         not in ("v2", "kill"))
    keep_v4 = "\n".join(l for l, m in zip(final, fmeta) if m["family"] not in ("v2", "kill"))
    assert keep_v3t == keep_v4, "growth/CP/rehearsal rows are not byte-identical and in order"
    assert len(set(final)) == len(final), "duplicate line"
    # Halo token counts of every row (validated against V3/V3T totals for the untouched families)
    fam_tok = Counter()
    for ln, m in zip(final, fmeta):
        n = L.ntok_row(json.loads(ln)["messages"])
        tok_rows.append(n)
        fam_tok[m["family"] if m["source"] == "v3t" else "kill_extra"] += n
    for fam in ("growth", "cp"):
        assert fam_tok[fam] == V3_FAMILY_TOKENS[fam], (fam, fam_tok[fam], V3_FAMILY_TOKENS[fam])
    assert fam_tok["rehearsal"] == V3T_REHEARSAL_TOKENS, (fam_tok["rehearsal"], V3T_REHEARSAL_TOKENS)
    assert max(tok_rows) <= MAX_LEN
    assert plan(len(final))["total_passes"] == 3.0 and plan(len(final))["updates_per_pass"] % 2 == 0
    data = "".join(x + "\n" for x in final)
    (out / "v4_sft.jsonl").write_text(data)
    meta_text = "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in fmeta)
    (out / "v4_sft.jsonl.meta.jsonl").write_text(meta_text)
    (out / "V4_DROPPED.json").write_text(json.dumps(dropped, indent=1))
    turn_all = [t for m in fmeta if "turn_tokens" in m for t in m["turn_tokens"]]
    verdict_turn = [m["turn_tokens"][-1] for m in fmeta if "turn_tokens" in m]
    fam_rows = Counter(m["family"] if m["source"] == "v3t" else "kill_extra" for m in fmeta)
    man = {"tool": "assay_lab/v4/build/build_v4.py", "tool_sha256": sha_file(__file__),
           "code_sha256": {p.name: sha_file(p) for p in sorted(HERE.glob("*.py"))},
           "date": None if a.date_free else subprocess.run(["date"], capture_output=True, text=True).stdout.strip(),
           "seed": SEED, "turn_ceiling_tokens": TURN_CEIL, "max_length": MAX_LEN,
           "inputs_sha256": {"v3t_sft.jsonl": V3T_SHA, "v3t_sft.jsonl.meta.jsonl": V3T_META_SHA, "v3_sft.jsonl.meta.jsonl": V3_META_SHA,
                             **{f"wording/rendered/{f}_train.jsonl": h for f, (_, h) in RENDERED.items()},
                             "v4/data/kill_extra_train.jsonl": sha_file(EXTRA)},
           "file": "assay_lab/v4/data/v4_sft.jsonl", "sha256": sha_bytes(data.encode()), "meta_sha256": sha_bytes(meta_text.encode()),
           "rows": len(final), "rows_v3t": V3T_ROWS, "rows_by_family": dict(sorted(fam_rows.items())),
           "row_tokens_total": sum(tok_rows), "row_tokens_by_family": dict(sorted(fam_tok.items())),
           "row_tokens_max": max(tok_rows), "rows_over_max_length": 0,
           "rewrite": {k: dict(v) for k, v in sorted(stats.items())}, "dropped": len(dropped),
           "dropped_by_type": dict(Counter(f"{d['family']}|{d['type']}|{d.get('subtype')}" + ("|extra" if d.get("extra") else "")
                                           for d in dropped)),
           "note_kinds": dict(sorted(note_kinds.items())),
           "turn_tokens_v2_kill": {"n": len(turn_all), "max": max(turn_all), "mean": round(statistics.fmean(turn_all), 1),
                                   "over_ceiling": sum(t > TURN_CEIL for t in turn_all), "over_400": sum(t > 400 for t in turn_all)},
           "verdict_turn_tokens": {"max": max(verdict_turn), "mean": round(statistics.fmean(verdict_turn), 1),
                                   "p95": sorted(verdict_turn)[int(0.95 * len(verdict_turn))]},
           "non_v2_kill_rows_byte_identical_in_order": True, "duplicate_lines": 0,
           "extra_kill": {"rows": K, "slots_first_last": [min(slots), max(slots)] if slots else None},
           "schedule": plan(len(final)), "runtime_s": None if a.date_free else round(time.time() - t0, 1)}
    (out / "V4_SFT_MANIFEST.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k: man[k] for k in ("sha256", "rows", "rows_by_family", "row_tokens_total", "dropped", "dropped_by_type",
                                          "turn_tokens_v2_kill", "verdict_turn_tokens", "rewrite")}, indent=1))
    print("schedule", json.dumps(man["schedule"]), "runtime", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
