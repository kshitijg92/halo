"""V3T step 2: decontaminate the rehearsal candidates against ALL BFCL v3 rows (CPU).

BFCL rows: every category file in assay_lab/regress/bfcl_raw/gh_data/ (simple 400, multiple 200, parallel 200, parallel_multiple 200,
irrelevance 240 = 1,240 rows; sha256 pinned as in regress/tooluse/build_items_tooluse.py). This covers the A5 eval subset, the smoke set and
the 380-item holdout, which are all drawn from these files. Function names come from every row's function docs and from the ground-truth
keys of the possible_answer files.

A candidate is dropped if
  (a) its query has cosine > 0.85 to any BFCL question, with all-MiniLM-L6-v2 embedded exactly as Halo's dedup embeds
      (halo/data/deduplication.py embed_texts: tokenizer max length 512, padding + truncation, mean pooling over the attention mask,
      L2-normalised rows), on CPU; or
  (b) any of its function names equals a BFCL function name, exactly or after normalisation (lower case, only [a-z0-9] kept; so
      "Get_Weather" and "get.weather" both match "get_weather"). Both counts are reported; the normalised rule is the one applied.
Then, among the survivors, near-duplicate candidates (query cosine > 0.95, Halo's default dedup threshold) are dropped, keeping the
earlier id; reported separately.

Run (MiniLM venv of the G1e gate, Hub offline):
  W=/workspace/participant/halo-assay-investigator/assay_lab/v3/gate/work/g1e_halo
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$W/runs/cache/hf $W/venv/bin/python -I -B decontam.py \
      --in work/candidates_raw.jsonl --out candidates/v3t_candidates.jsonl
"""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3")
import guard  # noqa: E402
guard.install()
import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = Path("/workspace/participant/halo-assay-investigator")
RAW = ROOT / "assay_lab/regress/bfcl_raw/gh_data"
MODEL = ROOT / "assay_lab/v3/gate/work/g1e_halo/model/all-MiniLM-L6-v2"
QUERY_COS, DUP_COS = 0.85, 0.95
SOURCES = {  # category: (file sha256, answer file sha256 or None, rows) -- as regress/tooluse/build_items_tooluse.py
    "simple": ("fbc37b2ad252bf9af985582e0e07b456173fe627d957491472ea9cef5fb83158",
               "2911a2bc00df82c4f999ffa64fedb0164cb88e96212ffa5972087eb91fd496ee", 400),
    "multiple": ("aef168155ebd74b7ac2401198b201343bc7d16d7a3d7e0d4e6d8ee82c6969b2a",
                 "244e00ce9395df948bcafc7bee64e8f9c87ef70887587d83cae45b13699f3047", 200),
    "parallel": ("fad375d68295776efb63e5aa331dd884f8635e7bb50e05908113c74f14281c3c",
                 "3af54bf04e5b7640b03a9b6a82440f52474feb24b398f94435fd2b155c7727de", 200),
    "parallel_multiple": ("8863ea8433239f55c5f016154cf0830853c89f693c6ea270396a2fa121960579",
                          "5ebf24f458c1f16300c05505d83d6f0a1b68b79be273a033febd0d4f840507e3", 200),
    "irrelevance": ("8237162db28f3cf2e3f7d0b0380333fdf829c2ff15234506b0f2205399c8c655", None, 240),
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_rows(rel, want):
    b = (RAW / rel).read_bytes()
    assert hashlib.sha256(b).hexdigest() == want, rel
    return [json.loads(x) for x in b.decode().splitlines() if x.strip()]


def norm_name(n):
    return re.sub(r"[^a-z0-9]", "", n.lower())


def embed(texts, tok, model, torch, bs=32):
    import numpy as np
    out = []
    for i in range(0, len(texts), bs):
        batch = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True)
        mask = batch["attention_mask"]
        with torch.inference_mode():
            hidden = model(**batch).last_hidden_state.masked_fill(~mask[..., None].bool(), 0.0)
            pooled = hidden.sum(dim=1) / mask.sum(dim=1)[..., None]
        out.append(pooled.cpu())
    e = torch.cat(out, 0).numpy()
    return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    started = subprocess.run(["date"], capture_output=True, text=True).stdout.strip()
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer
    torch.manual_seed(0)
    bq, bnames, bnorm, per_file = [], set(), {}, {}
    for cat, (fsha, asha, n) in SOURCES.items():
        rows = load_rows(f"BFCL_v3_{cat}.json", fsha)
        assert len(rows) == n, (cat, len(rows))
        per_file[cat] = len(rows)
        for r in rows:
            q = "\n".join(m["content"] for turn in r["question"] for m in turn if m["role"] == "user")
            bq.append((r["id"], q))
            for f in r["function"]:
                bnames.add(f["name"])
        if asha:
            for r in load_rows(f"possible_answer/BFCL_v3_{cat}.json", asha):
                for call in r["ground_truth"]:
                    bnames.update(call.keys())
    assert len(bq) == 1240, len(bq)
    for n in bnames:
        bnorm.setdefault(norm_name(n), n)

    cands = [json.loads(x) for x in Path(a.inp).read_text().splitlines() if x.strip()]
    tok = AutoTokenizer.from_pretrained(str(MODEL))
    tok.model_max_length = 512
    model = AutoModel.from_pretrained(str(MODEL)).eval()
    eb = embed([q for _, q in bq], tok, model, torch)
    ec = embed([c["messages"][0]["content"] for c in cands], tok, model, torch)
    # sanity: identical text -> cosine 1
    chk = embed([bq[0][1], bq[0][1] + " "], tok, model, torch)
    sanity = float(chk[0] @ chk[1])
    # positive control: 40 BFCL questions with every digit changed (d -> (d+3) mod 10) must stay above the threshold
    pc_src = [q for _, q in bq if re.search(r"\d", q)][::25][:40]
    pc_mod = [re.sub(r"\d", lambda m: str((int(m.group()) + 3) % 10), q) for q in pc_src]
    e1, e2 = embed(pc_src, tok, model, torch), embed(pc_mod, tok, model, torch)
    pc_cos = [float(x @ y) for x, y in zip(e1, e2)]
    sims = ec @ eb.T
    best = sims.argmax(1)
    bestv = sims.max(1)

    c = Counter()
    keep, report_rows = [], []
    for i, cd in enumerate(cands):
        names = [f["name"] for f in cd["functions_check"]]
        exact = [n for n in names if n in bnames]
        normm = [n for n in names if norm_name(n) in bnorm]
        cos_drop = bool(bestv[i] > QUERY_COS)
        c["exact_name_match"] += bool(exact)
        c["normalised_name_match"] += bool(normm)
        c["normalised_only_name_match"] += bool(normm) and not exact
        c["query_cos_gt_0.85"] += cos_drop
        c["both"] += cos_drop and bool(normm)
        drop = cos_drop or bool(normm)
        c[f"drop_{cd['category']}"] += drop
        rec = {"id": cd["id"], "category": cd["category"], "max_cos": round(float(bestv[i]), 4), "nearest_bfcl": bq[best[i]][0],
               "name_matches": normm, "dropped": drop}
        report_rows.append(rec)
        if not drop:
            keep.append(i)
    # near-duplicates among the survivors
    ek = ec[keep]
    ss = ek @ ek.T
    dup_drop = set()
    for x in range(len(keep)):
        if x in dup_drop:
            continue
        for y in np.nonzero(ss[x, x + 1:] > DUP_COS)[0]:
            dup_drop.add(x + 1 + int(y))
    final = [cands[keep[x]] for x in range(len(keep)) if x not in dup_drop]
    for x in dup_drop:
        report_rows[keep[x]]["near_dup_dropped"] = True
    outp = Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in final))
    hist = Counter(min(9, int(v * 10)) / 10 for v in bestv)
    top = sorted(range(len(cands)), key=lambda i: -bestv[i])[:25]
    rep = {"tool": "assay_lab/v3/tooluse_fix/decontam.py", "tool_sha256": sha(__file__), "started": started,
           "finished": subprocess.run(["date"], capture_output=True, text=True).stdout.strip(),
           "torch": torch.__version__, "transformers": transformers.__version__,
           "model": str(MODEL.relative_to(ROOT)), "model_safetensors_sha256": sha(MODEL / "model.safetensors"),
           "embedding": "Halo embed_texts: max_length 512, padding+truncation, attention-masked mean pooling, L2 normalised; CPU",
           "sanity_cos_identical_text": round(sanity, 6),
           "positive_control_digits_changed": {"n": len(pc_cos), "min_cos": round(min(pc_cos), 4), "mean_cos": round(sum(pc_cos) / len(pc_cos), 4),
                                               "share_above_threshold": round(sum(x > QUERY_COS for x in pc_cos) / len(pc_cos), 3)},
           "bfcl_rows": per_file, "bfcl_rows_total": len(bq), "bfcl_function_names": len(bnames),
           "input": a.inp, "input_sha256": sha(a.inp), "candidates_in": len(cands), "thresholds": {"query_cos": QUERY_COS, "near_dup_cos": DUP_COS},
           "counts": dict(c), "dropped_contamination": sum(r["dropped"] for r in report_rows), "near_dup_dropped": len(dup_drop),
           "kept": len(final), "kept_by_category": dict(Counter(x["category"] for x in final)),
           "in_by_category": dict(Counter(x["category"] for x in cands)),
           "max_cos_histogram_floor_tenths": {str(k): v for k, v in sorted(hist.items())},
           "max_cos_quantiles": {q: round(float(np.quantile(bestv, q)), 4) for q in (0.5, 0.9, 0.99)} if len(cands) else {},
           "top25_nearest": [{"id": cands[i]["id"], "cos": round(float(bestv[i]), 4), "bfcl_id": bq[best[i]][0],
                              "query": cands[i]["messages"][0]["content"][:200], "bfcl_question": bq[best[i]][1][:200]} for i in top],
           "output": str(outp), "output_sha256": sha(outp)}
    (HERE / "DECONTAM_REPORT.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    (HERE / "work/decontam_rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in report_rows))
    print(json.dumps({k: rep[k] for k in ("candidates_in", "counts", "dropped_contamination", "near_dup_dropped", "kept", "kept_by_category",
                                         "sanity_cos_identical_text", "positive_control_digits_changed", "max_cos_quantiles")}))


if __name__ == "__main__":
    main()
