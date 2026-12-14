"""V3T step 4 (local CPU; agentenv venv for the tokenizer): keep a candidate only when base Qwen3-8B's own greedy output agrees with the intended answer.

Inputs: candidates/v3t_candidates.jsonl (the items gen_targets.py ran on), the fetched targets (targets_raw/targets/base/targets.jsonl) and
their validity.json. Nothing from V3 or JM, and nothing from the A5 items or the holdout, is read.

A candidate is KEPT iff
  - a target row exists, finish == "eos" (a target cut at 512 new tokens is dropped), the output is non-empty,
    does not start with whitespace and holds no <think>/</think>;
  - call items (simple, multiple, parallel, parallel_multiple): regress/tooluse/bfcl_ast.score_item(item, raw) is correct, i.e. the ported
    BFCL AST checker accepts base's output against the ground truth built from the intended answer (functions_check: BFCL types);
  - irrelevance items: the output holds no "<tool_call>" at all (stricter than BFCL's decoder-success rule) and no bare JSON object
    (bfcl_ast.diagnostics bare_json_no_tag);
  - and the training row passes the token round trip (v3t_common.roundtrip): chat.jinja(system = sliced tools block, user, assistant =
    base's raw output) re-tokenises to exactly the eval prompt ids + base's generated ids + <|im_end|> (+ newline), with loss exactly on
    the marker + generated ids + <|im_end|>, built from the CONTAINER's prompt text (prompt_text; the local render is a cross-check,
    counted as container_prompt_differs_from_local_render). Agreement is counted before this check; a failure is counted separately as
    roundtrip_drop_<reason> (checked before selection, so the selected count is final).
Agreement rate per category = kept / items with an eos target (and also / all candidates).

Selection (seeded, documented): plan shares simple .10, multiple .15, parallel .15, parallel_multiple .30, irrelevance .30. K = the largest
total <= --max-total for which every category can fill round(K x share) from its kept pool, lowered until the mixed file's
updates_per_pass (schedule_v3.updates_per_pass(11,991 + K)) is EVEN, so the last checkpoint is exactly 3.0 passes. Per category the rows
are random.Random(SEED).sample(sorted kept ids, n) and then sorted by id. If K < --min-total the script stops and reports instead.
Writes: rows/kept_items.jsonl (item + target fields), FILTER_REPORT.json.
Run: /workspace/participant/agentenv-posttraining-lab/.venv/bin/python -I -B filter_targets.py --targets targets_raw/targets/base/targets.jsonl --validity targets_raw/targets/validity.json"""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3")
import guard  # noqa: E402
guard.install()
import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import subprocess  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = Path("/workspace/participant/halo-assay-investigator")
sys.path.insert(0, str(ROOT / "assay_lab/regress/tooluse"))
sys.path.insert(0, str(ROOT / "assay_lab/v3/train"))
import bfcl_ast  # noqa: E402
from schedule_v3 import updates_per_pass  # noqa: E402
sys.path.insert(0, str(HERE))
import v3t_common as V  # noqa: E402

SEED = 20261202
V3_ROWS = 11991
SHARES = {"simple": 0.10, "multiple": 0.15, "parallel": 0.15, "parallel_multiple": 0.30, "irrelevance": 0.30}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def judge(item, t):
    raw = t["raw"]
    if t["finish"] != "eos":
        return "drop_finish_length"
    if not raw.strip():
        return "drop_empty"
    if raw[0].isspace():
        return "drop_leading_whitespace"
    if "<think>" in raw or "</think>" in raw:
        return "drop_think_tag"
    if item["category"] == "irrelevance":
        if "<tool_call>" in raw:
            return "disagree_called_a_tool"
        if bfcl_ast.diagnostics(raw)["bare_json_no_tag"]:
            return "disagree_bare_json"
        return "keep"
    sc = bfcl_ast.score_item({"category": item["category"], "functions": item["functions_check"], "ground_truth": item["ground_truth"]}, raw)
    return "keep" if sc["correct"] else f"disagree_{sc['error_type']}"


def choose_k(kept, max_total, min_total):
    k = min(max_total, min(int(len(kept[c]) / s) for c, s in SHARES.items()))
    while k >= min_total:
        n = {c: round(k * s) for c, s in SHARES.items()}
        tot = sum(n.values())
        if all(n[c] <= len(kept[c]) for c in SHARES) and updates_per_pass(V3_ROWS + tot) % 2 == 0:
            return k, n
        k -= 1
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=str(HERE / "candidates/v3t_candidates.jsonl"))
    ap.add_argument("--targets", required=True)
    ap.add_argument("--validity", required=True)
    ap.add_argument("--out", default=str(HERE / "rows/kept_items.jsonl"))
    ap.add_argument("--report", default=str(HERE / "FILTER_REPORT.json"))
    ap.add_argument("--max-total", type=int, default=2000)
    ap.add_argument("--min-total", type=int, default=1500)
    a = ap.parse_args()
    items = {it["id"]: it for it in (json.loads(x) for x in Path(a.items).read_text().splitlines() if x.strip())}
    tg = {}
    for x in Path(a.targets).read_text().splitlines():
        if x.strip():
            t = json.loads(x)
            assert t["id"] not in tg, f"duplicate target {t['id']}"
            tg[t["id"]] = t
    val = json.loads(Path(a.validity).read_text())
    H = V.halo()
    per, kept = {c: Counter() for c in SHARES}, {c: [] for c in SHARES}
    for iid, it in sorted(items.items()):
        c = it["category"]
        per[c]["candidates"] += 1
        t = tg.get(iid)
        if t is None:
            per[c]["no_target"] += 1
            continue
        per[c]["with_target"] += 1
        per[c]["eos"] += t["finish"] == "eos"
        per[c]["container_prompt_differs_from_local_render"] += not t.get("prompt_matches_local", False)
        v = judge(it, t)
        per[c][v] += 1
        if v == "keep":
            per[c]["agree"] += 1
            _, rt = V.roundtrip(H, it, t)
            if not rt["ok"]:
                per[c]["roundtrip_drop_" + rt["reason"]] += 1
                continue
            kept[c].append(iid)
    rates = {c: {"candidates": per[c]["candidates"], "eos_targets": per[c]["eos"], "agree": per[c]["agree"],
                 "agreement_of_eos": round(per[c]["agree"] / max(1, per[c]["eos"]), 4),
                 "agreement_of_candidates": round(per[c]["agree"] / max(1, per[c]["candidates"]), 4),
                 "roundtrip_drops": per[c]["agree"] - len(kept[c]), "kept": len(kept[c])} for c in SHARES}
    k, n = choose_k(kept, a.max_total, a.min_total)
    rep = {"tool": "assay_lab/v3/tooluse_fix/filter_targets.py", "tool_sha256": sha(__file__),
           "date": subprocess.run(["date"], capture_output=True, text=True).stdout.strip(),
           "items": a.items, "items_sha256": sha(a.items), "targets": a.targets, "targets_sha256": sha(a.targets),
           "validity_summary": {k2: val.get(k2) for k2 in ("prompts_sha256_match", "prompt_mismatch_vs_local", "rows_written", "skipped_by_deadline",
                                                           "versions", "tokenizer_sha256")},
           "bfcl_ast_sha256": sha(ROOT / "assay_lab/regress/tooluse/bfcl_ast.py"),
           "per_category_counts": {c: dict(v) for c, v in per.items()}, "agreement": rates,
           "selection": {"seed": SEED, "shares": SHARES, "max_total": a.max_total, "min_total": a.min_total, "K": k, "per_category": n}}
    if k is None:
        Path(a.report).write_text(json.dumps(rep, indent=1))
        raise SystemExit(f"STOP: kept pools {{{', '.join(f'{c}: {len(kept[c])}' for c in SHARES)}}} cannot fill >= {a.min_total} rows at the plan shares")
    sel = []
    for c in SHARES:
        ids = sorted(random.Random(SEED).sample(sorted(kept[c]), n[c]))
        for iid in ids:
            t = tg[iid]
            sel.append({**items[iid], "target": {k2: t[k2] for k2 in ("raw", "gen_ids", "eos_id", "finish", "new_tokens", "n_prompt", "prompt_sha256",
                                                                      "prompt_text", "prompt_matches_local")}})
    sel.sort(key=lambda r: r["id"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sel))
    tot = sum(n.values())
    rep["selection"].update(total=tot, mixed_rows=V3_ROWS + tot, updates_per_pass=updates_per_pass(V3_ROWS + tot),
                            output=a.out, output_sha256=sha(a.out),
                            selected_share={c: round(n[c] / tot, 4) for c in SHARES},
                            target_new_tokens_mean={c: round(sum(r["target"]["new_tokens"] for r in sel if r["category"] == c) / max(1, n[c]), 1) for c in SHARES})
    Path(a.report).write_text(json.dumps(rep, indent=1))
    print(json.dumps({"agreement": rates, "selection": rep["selection"]}, indent=1))


if __name__ == "__main__":
    main()
