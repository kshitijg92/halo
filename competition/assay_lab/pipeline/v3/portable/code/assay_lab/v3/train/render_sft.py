"""V3 SFT renderer (W8). Episode files -> Halo SFT rows in JM's row format per family, via the family adapters in v3/envs/ (each rolls the
episode's oracle trajectory through the FROZEN env, exactly as that family's eval rollout loop builds its prompts, and refuses a non-strict
episode).

Row format per family (rows carry only "messages", as JM's files do; Halo's handling of extra columns is unverified, so the metadata is a
line-aligned sidecar <out>.meta.jsonl):
  growth : one single-turn row per decision, [system, user, assistant] (assay_lab/eval/jm/jm_growth.jsonl format, growth.compact lines)
  cp     : one single-turn row per decision, [user (history embedded with literal role markers), assistant]
           (cellpainting/sft/executor_variant/sft_singleturn.jsonl format; W3's cp/sft_render.py row_of)
  v2/kill: default 'multiturn' = one row per episode (assay_lab/v2/sft/make_v2sft.py shape); see envs/_engine.py for why.
           --format perdecision_qwen3 renders CP-style single-turn rows (token accounting only; needs a Qwen3-template eval).
Exact-duplicate rows (identical messages, i.e. identical prompt and target) are dropped within each output file, first occurrence kept
(driver decision, Dec 4: CP members of a pair share their first prompt); counts are reported. --no-dedupe keeps them.
Meta per row: row, episode_id, family, split, case_id, pair_key, turn (None for a multi-turn row), turns_in_row, n_decisions, string_ids,
cluster, claim_type, verdict, target_actions, eval_prompt_sha256 (per turn), row_key.
--pins GATES.json: refuse to render unless every input file's sha256 equals its pin (GATES.json 'pinned_sha256' by repo-relative path, else
'inputs/<family>/<split>/sha256'); an input with no pin is refused too.

Usage: python3 -I -B render_sft.py --in growth=../growth/train.jsonl [--in cp=...] --out-dir rows [--pins ../gate/GATES.json]
       [--format multiturn|perdecision_qwen3] [--no-dedupe] [--tag train]
Writes <out-dir>/<family>_<tag>.jsonl (+ .meta.jsonl) and <out-dir>/RENDER_MANIFEST_<tag>.json."""
import sys
sys.dont_write_bytecode = True
V3 = str(__import__("pathlib").Path(__file__).resolve().parents[1])  # PORTABLE (path)
sys.path.insert(0, V3)
import guard  # noqa: E402
guard.install()
sys.path.insert(0, V3 + "/envs")
import _common as C  # noqa: E402

import argparse  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

FAMILIES = ("growth", "cp", "v2", "kill")


def adapter(fam):
    return importlib.import_module(f"{fam}_adapter")


def check_pins(inputs, pins_path):
    g = json.loads(Path(pins_path).read_text())
    pinned = dict(g.get("pinned_sha256") or {})
    for fam, sp in ((f, s) for f, v in (g.get("inputs") or {}).items() if isinstance(v, dict) for s in v):
        rec = g["inputs"][fam][sp]
        if isinstance(rec, dict) and rec.get("sha256"):
            pinned.setdefault(f"assay_lab/v3/{fam}/{sp}.jsonl", rec["sha256"])
    report = []
    for fam, path in inputs:
        rel = str(Path(path).resolve().relative_to(C.ROOT))
        want = pinned.get(rel)
        got = C.file_sha(path)
        report.append({"family": fam, "file": rel, "sha256": got, "pin": want, "ok": want == got})
    bad = [r for r in report if not r["ok"]]
    if bad:
        raise SystemExit("REFUSED: input sha256 differs from its pin (or has no pin): " + json.dumps(bad, indent=1))
    return report


def target_names(row):
    out = []
    for m in row["messages"]:
        if m["role"] == "assistant":
            try:
                a = json.loads(m["content"])
                out.append(a.get("target") or a.get("name") or a.get("action"))
            except ValueError:
                out.append(None)
    return out


def render_family(fam, path, fmt, dedupe, split_tag):
    A = adapter(fam)
    eps = C.load_jsonl(path)
    ids = [e["episode_id"] for e in eps]
    assert len(set(ids)) == len(ids), f"{path}: duplicate episode_id"
    lines, metas, seen = [], [], set()
    c = Counter()
    for ep in eps:
        assert ep["family"] == fam, (ep["episode_id"], ep["family"], fam)
        rows = A.sft_rows(ep, fmt) if fam in ("v2", "kill") else A.sft_rows(ep)
        c["episodes"] += 1
        for line, row, m in rows:
            c["rows_raw"] += 1
            key = C.row_key(row["messages"])
            if key in seen:
                c["rows_duplicate"] += 1
                if dedupe:
                    continue
            seen.add(key)
            meta = {"row": len(lines), "episode_id": ep["episode_id"], "family": fam, "split": ep["split"], "case_id": ep["public"]["case_id"],
                    "pair_key": ep.get("pair_key"), **m, "string_ids": C.string_ids(ep), "cluster": C.cluster_id(ep),
                    "claim_type": (ep.get("axes") or {}).get("claim_type"), "verdict": (ep.get("axes") or {}).get("verdict"),
                    "target_actions": target_names(row), "row_key": key}
            lines.append(line)
            metas.append(meta)
    # Driver 2026-12-04 19:00: resolve target conflicts (G1d inferability). After W2's re-wording, some CP turn-0 prompts (claim +
    # fixed description, no data yet) became identical across episodes whose oracle routes start differently (both valid strict
    # routes). Keep, per identical context, only the rows whose target is the most frequent one (tie: smallest sha256 of the target
    # text); drop the rest and count them. Deterministic; no-op when no context has two targets.
    import hashlib as _h
    groups = {}
    for i, line in enumerate(lines):
        msgs = json.loads(line)["messages"]
        ctx = _h.sha256(json.dumps(msgs[:-1], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        groups.setdefault(ctx, []).append((i, msgs[-1]["content"]))
    drop = set()
    for ctx, members in groups.items():
        tc = Counter(t for _, t in members)
        if len(tc) > 1:
            c["conflict_contexts"] += 1
            best = sorted(tc.items(), key=lambda kv: (-kv[1], _h.sha256(kv[0].encode()).hexdigest()))[0][0]
            drop |= {i for i, t in members if t != best}
    if drop:
        c["rows_conflict_dropped"] = len(drop)
        keep = [i for i in range(len(lines)) if i not in drop]
        lines = [lines[i] for i in keep]
        metas = [dict(metas[i], row=j) for j, i in enumerate(keep)]
    c["rows_written"] = len(lines)
    c["decisions_trained"] = sum(len(m["turns_in_row"]) for m in metas)
    return lines, metas, dict(c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inputs", action="append", required=True, help="family=path")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pins")
    ap.add_argument("--format", default="multiturn", choices=["multiturn", "perdecision_qwen3"], help="v2/kill row format")
    ap.add_argument("--no-dedupe", action="store_true")
    ap.add_argument("--tag", default="train")
    a = ap.parse_args()
    t0 = time.time()
    inputs = []
    for s in a.inputs:
        fam, _, p = s.partition("=")
        assert fam in FAMILIES and p, s
        assert "final" not in p and "/sealed/" not in str(Path(p).resolve()), p
        inputs.append((fam, str(Path(p).resolve())))
    pin_report = check_pins(inputs, a.pins) if a.pins else None
    out = Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    started = subprocess.run(["date"], capture_output=True, text=True).stdout.strip()
    man = {"tool": "assay_lab/v3/train/render_sft.py", "tool_sha256": C.file_sha(__file__), "started": started, "tag": a.tag,
           "dedupe": not a.no_dedupe, "v2_kill_format": a.format, "pins": a.pins, "pin_report": pin_report,
           "adapters_sha256": {p.name: C.file_sha(p) for p in sorted(Path(V3, "envs").glob("*.py"))},
           "frozen_sha256": C.PINS, "w3_cp_sft_render_sha256": C.file_sha(C.CP_SFT_RENDER), "families": {}}
    for fam, p in inputs:
        lines, metas, counts = render_family(fam, p, a.format, not a.no_dedupe, a.tag)
        suffix = "" if fam in ("growth", "cp") or a.format == "multiturn" else "_" + a.format
        rp = out / f"{fam}_{a.tag}{suffix}.jsonl"
        data = "".join(x + "\n" for x in lines)
        rp.write_text(data)
        (out / f"{fam}_{a.tag}{suffix}.jsonl.meta.jsonl").write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in metas))
        man["families"][fam] = {"input": str(Path(p).relative_to(C.ROOT)), "input_sha256": C.file_sha(p), "output": str(rp.relative_to(C.ROOT)),
                                "output_sha256": C.text_sha(data), "row_format": adapter(fam).ROW_FORMAT if suffix == "" else a.format,
                                **counts}
        print(fam, json.dumps(counts), flush=True)
    man["finished"] = subprocess.run(["date"], capture_output=True, text=True).stdout.strip()
    man["runtime_s"] = round(time.time() - t0, 1)
    (out / f"RENDER_MANIFEST_{a.tag}{'' if a.format == 'multiturn' else '_' + a.format}.json").write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
