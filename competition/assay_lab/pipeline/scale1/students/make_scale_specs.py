"""SCALE-1 S3 student specs (PLAN_SCALE1.md section 3). CPU only.
p1:  split ../work/prompts_nem_p1.jsonl (8,834 records = 4,417 claims x direct + extract, selection order) into 4 chunk files by
     claim (prompts_c1..c4.jsonl) and write 8 specs (r3, base x 4 chunks) into methods_train/baseline/specs, indexed with H100:2.
     Specs are copies of the test's base thinking-on template (baseline/specs/lightning_methods_p1.json); only --model (r3),
     --label, --out and --prompts change, exactly as test/make_specs.py did for r3. Decoding = the test's: thinking on, seed
     20261214, temperature 0.6, top-p 0.95, top-k 20, max-new 16,384, TP2.
p2 MODEL: one retry spec for MODEL (r3 | base) over work_local/prompts_MODEL_p2.jsonl.
Usage: make_scale_specs.py p1 | p2 MODEL"""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
B = Path("/workspace/participant/halo-assay-investigator/assay_lab/methods_train/baseline")
MODELS = {"r3": "/vol/runs/METHODS_lightning_r3_s20261215/checkpoint-66", "base": "/vol/nemotron-3.5-lightning-30b-a3b-bf16"}
OUT = "/vol/out/scale1"
NCH = 4


def spec(model, label, prompts):
    item = json.load(open(B / "specs/lightning_methods_p1.json"))[0]
    c = item["cmd"]
    assert c[c.index("--thinking") + 1] == "on" and c[c.index("--seed") + 1] == "20261214" and c[c.index("--tp") + 1] == "2"
    assert c[c.index("--model") + 1] == MODELS["base"]
    c[c.index("--model") + 1] = MODELS[model]
    c[c.index("--label") + 1] = label
    c[c.index("--out") + 1] = OUT
    c[c.index("--prompts") + 1] = str(prompts)
    for f in ("--max-new", "--temperature", "--top-p", "--top-k"):
        assert f not in c   # runner defaults: 16384, 0.6, 0.95, 20 (the test's)
    json.dump([item], open(B / f"specs/{label}.json", "w"), indent=1)
    idx = json.load(open(B / "specs/INDEX.json"))
    if not any(x["spec"] == f"{label}.json" for x in idx):
        idx.append({"spec": f"{label}.json", "gpu": "H100:2"})
        json.dump(idx, open(B / "specs/INDEX.json", "w"), indent=1)
    return f"{label}.json"


def p1():
    lines = [x for x in (HERE.parent / "work/prompts_nem_p1.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    claims = []
    for ln in lines:
        e = json.loads(ln)["episode_id"]
        if not claims or claims[-1][0] != e:
            claims.append((e, []))
        claims[-1][1].append(ln)
    assert len(claims) == 4417 and all(len(v) == 2 for _, v in claims), len(claims)
    size = -(-len(claims) // NCH)
    names = []
    for k in range(NCH):
        part = claims[k * size:(k + 1) * size]
        p = HERE / f"prompts_c{k + 1}.jsonl"
        p.write_text("\n".join(ln for _, v in part for ln in v) + "\n", encoding="utf-8")
        for m in MODELS:
            names.append(spec(m, f"scale1_{m}_c{k + 1}_p1", p))
    print("specs:", " ".join(names))


def p2(model):
    p = HERE / f"work_local/prompts_{model}_p2.jsonl"
    assert p.is_file() and p.stat().st_size > 0, p
    print("specs:", spec(model, f"scale1_{model}_p2", p))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["p1"]:
        p1()
    elif len(a) == 2 and a[0] == "p2" and a[1] in MODELS:
        p2(a[1])
    else:
        raise SystemExit(__doc__)
