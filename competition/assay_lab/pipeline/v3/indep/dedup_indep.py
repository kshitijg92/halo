"""GH-I near-duplicate check with Halo's own MiniLM tool (the G1e tool and venv: assay_lab/v3/gate/work/g1e_halo/).

Embeddings come from submission/halo/halo/data/deduplication.py compute_embeddings (sentence-transformers/all-MiniLM-L6-v2,
local copy, mean-pooled over the attention mask, L2-normalised, max_length 512) - the function deduplicate_dataset.py uses.
Cosine = dot product of normalised embeddings. Gate: every kept GH-I sentence has cosine <= 0.95 to EVERY V3 training claim.

References (text only enters memory; nothing from B/C is printed or written, only counts and maxima):
  A  V3 training claims: unique public.claim of wording/rendered/{growth,cp,v2,kill}_train.jsonl, plus every registry string
     (strings/registry.jsonl + strings/registry.d/*.jsonl, all pools) as a superset of the wording pools.
  B  V3 held-out growth wording: unique public.claim of wording/rendered/growth_ho_open.jsonl (both renders; informational).
  C  protected dev texts (wording/common.protected_texts(): growth dev/challenge sentences and paraphrases, CP dev templates
     and paraphrases, v2 test/extension claims; informational, counts only).

Run (g1e venv, CPU):  source g1e_halo/tools/env.sh; $W/venv/bin/python -I -B dedup_indep.py --cands ... --out ...
"""
import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
V3 = Path("/workspace/participant/halo-assay-investigator/assay_lab/v3")
sys.path.insert(0, str(V3))
import guard  # noqa: E402

guard.install()
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/submission/halo")
import numpy as np  # noqa: E402
import torch  # noqa: E402

from halo.data.deduplication import compute_embeddings  # noqa: E402

MODEL = str(V3 / "gate/work/g1e_halo/model/all-MiniLM-L6-v2")
THRESH = 0.95


def jl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def ref_a():
    texts = set()
    for fam in ("growth", "cp", "v2", "kill"):
        for line in open(V3 / f"wording/rendered/{fam}_train.jsonl"):
            c = json.loads(line)["public"].get("claim")
            if isinstance(c, str) and c.strip():
                texts.add(c)
    n_claims = len(texts)
    for p in [V3 / "strings/registry.jsonl"] + sorted((V3 / "strings/registry.d").glob("*.jsonl")):
        for e in jl(p):
            if isinstance(e.get("text"), str) and e["text"].strip():
                texts.add(e["text"])
    return sorted(texts), n_claims


def ref_b():
    return sorted({json.loads(x)["public"]["claim"] for x in open(V3 / "wording/rendered/growth_ho_open.jsonl")})


def ref_c():
    sys.path.insert(0, str(V3 / "wording"))
    import common  # noqa: E402
    items, _ = common.protected_texts()
    return sorted({t for _, t in items})


def emb(texts):
    return compute_embeddings(texts=list(texts), model_name=MODEL, device=torch.device("cpu"), batch_size=64,
                              max_length=512, save_path=None, trust_remote_code=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", required=True)
    a = ap.parse_args()
    cands = jl(a.cands)
    ctext = [c["text"] for c in cands]
    A, n_claims = ref_a()
    B, C = ref_b(), ref_c()
    E = emb(ctext)
    res = {}
    for name, ref in (("A", A), ("B", B), ("C", C)):
        R = emb(ref)
        S = E @ R.T
        res[name] = {"max": S.max(axis=1), "n_over": (S > THRESH).sum(axis=1), "argmax": S.argmax(axis=1)}
    S_self = E @ E.T
    np.fill_diagonal(S_self, -1.0)
    out = []
    for i, c in enumerate(cands):
        row = dict(c)
        row["minilm"] = {"max_cos_v3_train": round(float(res["A"]["max"][i]), 4),
                         "n_v3_train_over_0.95": int(res["A"]["n_over"][i]),
                         "max_cos_v3_heldout_growth_wording": round(float(res["B"]["max"][i]), 4),
                         "max_cos_protected_dev": round(float(res["C"]["max"][i]), 4),
                         "max_cos_other_candidate": round(float(S_self[i].max()), 4)}
        row["dedup_pass"] = bool(res["A"]["max"][i] <= THRESH)
        out.append(row)
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in out))
    summ = {"model": MODEL, "threshold": THRESH, "candidates": len(cands),
            "refs": {"A_v3_train_claims_plus_registry": len(A), "A_of_which_rendered_train_claims": n_claims,
                     "B_v3_heldout_growth_claims": len(B), "C_protected_dev_texts": len(C)},
            "fail_A": int(sum(not r["dedup_pass"] for r in out)),
            "max_cos_A": round(float(res["A"]["max"].max()), 4), "max_cos_B": round(float(res["B"]["max"].max()), 4),
            "max_cos_C": round(float(res["C"]["max"].max()), 4),
            "over_0.95_B": int((res["B"]["max"] > THRESH).sum()), "over_0.95_C": int((res["C"]["max"] > THRESH).sum())}
    Path(a.summary).write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
