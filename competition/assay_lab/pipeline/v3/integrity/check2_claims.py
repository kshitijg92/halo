"""Check 2: would removing the verbatim growth claim sentences from V3 train clear Halo's near-duplicate flags on growth dev regular?

Inputs (read-only): G1e-Halo's A_item union (V3 train items + the 11 dev files) and the embeddings the unchanged Halo tool saved for it
(gate/work/g1e_halo/runs/A_item/union_s1.dedup.jsonl.embeddings.npy; MiniLM-L6-v2, mean-pooled, L2-normalised); the V3 rendered growth
train file (claim_spec.claim_type = intent); the V3 SFT meta (rows per episode).
  (i)  mask every V3 train item whose claim is one of the 4 regular-layout sentences -> recount flags (cosine strictly > 0.95), from the
       saved embeddings only.
  (ii) also mask train items whose CLAIM SENTENCE has cosine > 0.95 to one of the 4 sentences. Claim-only embeddings are not saved, so
       claims are embedded here on CPU with the same local model and the same pooling as halo/data/deduplication.embed_texts (mean over
       the attention mask, L2 norm, max_length 512). That module is not imported (its import chain opens a path containing 'final');
       the pooling is re-implemented and checked against the saved tool embeddings.
  (iii) attribution for flags that survive: claim-stripped item texts (the JSON case block only) and claim-only texts are embedded the
       same way and the surviving pairs are re-scored on each part.
Usage: gate/work/g1e_halo/venv/bin/python -I -B check2_claims.py -> integrity/check2_claims.json (+ .npy caches under integrity/emb/)"""
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

INTEG = Path("/workspace/participant/halo-assay-investigator/assay_lab/v3/integrity")
for d in ("cache/hf", "tmp", "emb"):
    (INTEG / d).mkdir(parents=True, exist_ok=True)
os.environ.update(HF_HOME=str(INTEG / "cache/hf"), XDG_CACHE_HOME=str(INTEG / "cache"), TMPDIR=str(INTEG / "tmp"),
                  HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                  TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="")
sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

sys.path.insert(0, str(INTEG))
import _guard  # noqa: E402

V3 = Path("/workspace/participant/halo-assay-investigator/assay_lab/v3")
W = V3 / "gate/work/g1e_halo"
MODEL = W / "model/all-MiniLM-L6-v2"
THR = 0.95
torch.set_num_threads(max(1, (os.cpu_count() or 2) - 2))
_tok = AutoTokenizer.from_pretrained(str(MODEL))
_model = AutoModel.from_pretrained(str(MODEL))
_model.eval()
_tok.model_max_length = 512
_guard.install()


def jl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def embed(texts, cache_name, bs=32):
    """Same pooling as halo.data.deduplication.embed_texts (CPU)."""
    cp = INTEG / "emb" / f"{cache_name}.npy"
    meta = INTEG / "emb" / f"{cache_name}.texts.json"
    if cp.is_file() and meta.is_file() and json.loads(meta.read_text()) == texts:
        return np.load(cp)
    out = []
    t0 = time.time()
    for i in range(0, len(texts), bs):
        b = _tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True)
        mask = b["attention_mask"]
        with torch.inference_mode():
            h = _model(**b).last_hidden_state.masked_fill(~mask[..., None].bool(), 0.0)
            out.append((h.sum(dim=1) / mask.sum(dim=1)[..., None]).cpu())
    e = torch.cat(out).numpy().astype(np.float32)
    e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
    np.save(cp, e)
    meta.write_text(json.dumps(texts))
    print(f"embedded {len(texts)} texts ({cache_name}) in {time.time() - t0:.1f}s", flush=True)
    return e


def ntok(text):
    return len(_tok(text, truncation=False)["input_ids"])


# ------------------------------------------------------------------------------------------------ data
rows = jl(W / "data/A_item_union.jsonl")
E = np.load(W / "runs/A_item/union_s1.dedup.jsonl.embeddings.npy").astype(np.float32)
assert E.shape[0] == len(rows)
split = np.array([r["split"] for r in rows])
n_tr = int((split == "train").sum())
assert (split[:n_tr] == "train").all()
texts = [r["item_text"] for r in rows]
ids = [r["id"] for r in rows]
claims = [t.split("\n", 1)[0] for t in texts]
Etr, Eev = E[:n_tr], E[n_tr:]
ev_split = split[n_tr:]
S = Eev @ Etr.T                                   # 1,575 x 5,800 cosine (tool embeddings)

reg_idx = np.flatnonzero(ev_split == "growth_dev_regular")
CANON = sorted({claims[n_tr + i] for i in reg_idx})
assert len(CANON) == 4, CANON

# intents and SFT rows for V3 growth train items
intent = {}
for r in jl(V3 / "wording/rendered/growth_train.jsonl"):
    intent[r["episode_id"]] = (r["claim_spec"]["claim_type"], r["public"]["claim"])
sft_rows = Counter(m["episode_id"] for m in jl(V3 / "train/v3_sft.jsonl.meta.jsonl"))
tr_fam = [ids[j].split(":")[1] for j in range(n_tr)]
tr_eid = [ids[j].split(":")[2] for j in range(n_tr)]
tr_intent = [intent[e][0] if f == "growth" else None for f, e in zip(tr_fam, tr_eid)]
mism = sum(1 for j in range(n_tr) if tr_fam[j] == "growth" and intent[tr_eid[j]][1] != claims[j])
assert mism == 0, mism
canon_intent = {}
for j in range(n_tr):
    if claims[j] in CANON:
        canon_intent.setdefault(claims[j], set()).add(tr_intent[j])
assert all(len(v) == 1 for v in canon_intent.values()), canon_intent
canon_intent = {k: next(iter(v)) for k, v in canon_intent.items()}
dev_intent = {i: canon_intent[claims[n_tr + i]] for i in reg_idx}


def flags(keep_mask):
    """Per eval item: best cosine over kept train items, flagged if > THR. Returns (best, arg) for all 1,575 eval items."""
    Sm = np.where(keep_mask[None, :], S, -2.0)
    arg = Sm.argmax(1)
    return Sm[np.arange(len(Sm)), arg], arg


def count_block(keep_mask, label):
    best, arg = flags(keep_mask)
    fl = best > THR
    by_file = {f: int(fl[ev_split == f].sum()) for f in dict.fromkeys(ev_split)}
    reg = reg_idx[fl[reg_idx]]
    resid = []
    for i in reg[np.argsort(-best[reg])]:
        j = int(arg[i])
        resid.append({"dev_id": ids[n_tr + i], "dev_intent": dev_intent[i], "cosine": round(float(best[i]), 4),
                      "partner": ids[j], "partner_family": tr_fam[j], "partner_intent": tr_intent[j], "partner_claim": claims[j],
                      "partner_claim_is_canonical": claims[j] in CANON,
                      "n_kept_partners_over_thr": int((S[i] > THR)[keep_mask].sum())})
    dropped = ~keep_mask
    return {"label": label, "train_items_kept": int(keep_mask.sum()), "train_items_dropped": int(dropped.sum()),
            "dropped_by_intent_items": dict(Counter(tr_intent[j] for j in np.flatnonzero(dropped))),
            "dropped_by_intent_sft_rows": {k: sum(sft_rows[tr_eid[j]] for j in np.flatnonzero(dropped) if tr_intent[j] == k)
                                           for k in ("loss", "half", "both", "either")},
            "dropped_sft_rows_total": int(sum(sft_rows[tr_eid[j]] for j in np.flatnonzero(dropped))),
            "dev_regular_flagged": int(fl[reg_idx].sum()), "dev_regular_n": len(reg_idx),
            "dev_regular_flagged_by_intent": dict(Counter(dev_intent[i] for i in reg)),
            "dev_regular_max_cosine": round(float(best[reg_idx].max()), 4),
            "all_dev_flagged": int(fl.sum()), "all_dev_flagged_by_file": {k: v for k, v in by_file.items() if v},
            "surviving_flags": resid}, best, arg


out = {"threshold": THR, "canonical_sentences": {c: canon_intent[c] for c in CANON},
       "dev_regular_items_by_intent": dict(Counter(dev_intent.values()))}

# baseline (must reproduce G1E_HALO: 30 of 56 regular, 36 of 1,575 dev)
keep0 = np.ones(n_tr, bool)
base, best0, arg0 = count_block(keep0, "baseline (no removal)")
assert base["dev_regular_flagged"] == 30 and base["all_dev_flagged"] == 36, (base["dev_regular_flagged"], base["all_dev_flagged"])
out["baseline"] = base

# (i) verbatim removal
verb = np.array([c in CANON for c in claims[:n_tr]])
keep1 = ~verb
r1, best1, arg1 = count_block(keep1, "(i) drop train items whose claim is one of the 4 verbatim sentences")
out["i_verbatim"] = r1

# (ii) near-verbatim removal: claim-only embeddings
tr_claims_unique = sorted(set(claims[:n_tr]))
Ec = embed(tr_claims_unique + CANON, "claims_train_plus_canon")
Ecl, Ecan = Ec[:len(tr_claims_unique)], Ec[len(tr_claims_unique):]
csim = Ecl @ Ecan.T                                  # unique train claim x 4 canonical
near_claims = {c: (CANON[int(csim[k].argmax())], float(csim[k].max())) for k, c in enumerate(tr_claims_unique)
               if csim[k].max() > THR and c not in CANON}
near = np.array([c in near_claims for c in claims[:n_tr]])
keep2 = ~(verb | near)
r2, best2, arg2 = count_block(keep2, "(ii) also drop train items whose claim sentence is > 0.95 cosine to one of the 4")
r2["near_verbatim_variants"] = [{"claim": c, "closest_canonical": cc, "cosine": round(s, 4), "intent": canon_intent[cc],
                                 "train_items": int(sum(1 for x in claims[:n_tr] if x == c))}
                                for c, (cc, s) in sorted(near_claims.items(), key=lambda kv: -kv[1][1])]
r2["near_verbatim_items_dropped_beyond_i"] = int(near.sum())
# claim-level similarity profile: how close does any non-canonical train claim get to each canonical sentence?
top = {}
for q, cc in enumerate(CANON):
    order = np.argsort(-csim[:, q])
    top[cc] = [(tr_claims_unique[k], round(float(csim[k, q]), 4)) for k in order if tr_claims_unique[k] not in CANON][:3]
r2["closest_noncanonical_train_claims"] = top
out["ii_near_verbatim"] = r2

# (iii) attribution: re-score the regular items against growth train on the claim alone and on the case block alone
g_tr = [j for j in range(n_tr) if tr_fam[j] == "growth"]
reg_texts = [texts[n_tr + i] for i in reg_idx]
content = lambda t: t.split("\n", 1)[1] if "\n" in t else ""
Ecase_tr = embed([content(texts[j]) for j in g_tr], "case_block_growth_train")
Ecase_dev = embed([content(t) for t in reg_texts], "case_block_dev_regular")
Eclaim_tr = Ecl[[tr_claims_unique.index(claims[j]) for j in g_tr]]
Eclaim_dev = Ecan[[CANON.index(claims[n_tr + i]) for i in reg_idx]]
# self-check: CPU re-embedding of full item texts matches the tool's saved (GPU) embeddings
chk_idx = list(reg_idx[:20]) + []
Echk = embed(reg_texts[:20] + [texts[j] for j in g_tr[:20]], "selfcheck_full_items")
ref = np.vstack([Eev[reg_idx[:20]], Etr[g_tr[:20]]])
out["embedding_selfcheck"] = {"n": 40, "max_abs_diff_vs_tool_embeddings": float(np.abs(Echk - ref).max()),
                              "min_cosine_vs_tool_embeddings": float((Echk * ref).sum(1).min())}

S_case = Ecase_dev @ Ecase_tr.T
S_claim = Eclaim_dev @ Eclaim_tr.T
S_full = S[np.ix_(reg_idx, g_tr)]
gpos = {j: k for k, j in enumerate(g_tr)}
g_keep2 = keep2[g_tr]
att = {"case_block_only": {}, "claim_only": {}}
for name, M in (("case_block_only", S_case), ("claim_only", S_claim), ("full_item", S_full)):
    Mk = np.where(g_keep2[None, :], M, -2.0)
    b = Mk.max(1)
    att.setdefault(name, {})
    att[name].update({"dev_regular_best_over_kept_growth_train_gt_0.95": int((b > THR).sum()), "max": round(float(b.max()), 4),
                      "median_best": round(float(np.median(b)), 4)})
    Mall = M.max(1)
    att[name]["no_removal_gt_0.95"] = int((Mall > THR).sum())
pairs = []
for rr in r2["surviving_flags"]:
    i = int(np.flatnonzero(np.array(ids[n_tr:]) == rr["dev_id"])[0])
    k = int(np.flatnonzero(reg_idx == i)[0])
    g = gpos.get(ids.index(rr["partner"]))
    pairs.append({**{x: rr[x] for x in ("dev_id", "partner", "cosine", "dev_intent", "partner_intent")},
                  "case_block_cosine": round(float(S_case[k, g]), 4) if g is not None else None,
                  "claim_cosine": round(float(S_claim[k, g]), 4) if g is not None else None})
att["surviving_pairs_after_ii"] = pairs
# where the item-text tokens go: claim vs case block, MiniLM tokens
tok_claim = [ntok(claims[n_tr + i]) - 2 for i in reg_idx]
tok_full = [ntok(t) for t in reg_texts]
att["dev_regular_tokens"] = {"claim_median": int(np.median(tok_claim)), "item_median": int(np.median(tok_full)),
                             "claim_share_median": round(float(np.median(np.array(tok_claim) / np.array(tok_full))), 3),
                             "any_item_over_512": int(sum(t > 512 for t in tok_full))}
out["iii_attribution"] = att
# threshold margin on growth dev regular (full item text, tool embeddings) after each removal
marg = {}
for name, keep in (("baseline", keep0), ("i", keep1), ("ii", keep2)):
    b = np.where(keep[None, :], S[reg_idx], -2.0).max(1)
    marg[name] = {f"gt_{t}": int((b > t).sum()) for t in (0.90, 0.93, 0.94, 0.945, 0.95)}
    marg[name].update(max=round(float(b.max()), 4), median=round(float(np.median(b)), 4))
out["dev_regular_threshold_margin"] = marg
out["guard_refusals"] = list(_guard.REFUSED)
(INTEG / "check2_claims.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
for k in ("baseline", "i_verbatim", "ii_near_verbatim"):
    r = out[k]
    print(k, {x: r[x] for x in ("train_items_dropped", "dropped_by_intent_items", "dropped_sft_rows_total", "dev_regular_flagged",
                                "dev_regular_flagged_by_intent", "dev_regular_max_cosine", "all_dev_flagged")})
print(json.dumps(out["embedding_selfcheck"]))
print(json.dumps({k: v for k, v in att.items() if k != "surviving_pairs_after_ii"}, indent=1))
