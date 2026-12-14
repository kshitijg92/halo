"""Write the four test specs (r3 / r2a x p1 / p2) from the Dec 8 base test specs (TEST_PROTOCOL.md §1).
Usage: make_specs.py OUTDIR [--index]   (--index also adds them to baseline/specs/INDEX.json with gpu H100:2)."""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
from pathlib import Path  # noqa: E402
B = Path("/workspace/participant/halo-assay-investigator/assay_lab/methods_train/baseline")
MODELS = {"r3": ("lightning_methods", "/vol/runs/METHODS_lightning_r3_s20261215/checkpoint-66", ["--max-new", "16384"]),
          "r2a": ("lightning_off_methods", "/vol/runs/METHODS_lightning_r2a_s20261215/checkpoint-52", ["--temperature", "0"])}
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
names = []
for cand, (tmpl, model, extra) in MODELS.items():
    for p in ("p1", "p2"):
        item = json.load(open(B / f"specs/{tmpl}_{p}.json"))[0]; c = item["cmd"]
        c[c.index("--model") + 1] = model
        lab = f"lightning_{cand}_methods_{p}"; c[c.index("--label") + 1] = lab
        c[c.index("--out") + 1] = "/vol/out/methods_students/lightning_run1"
        if p == "p2":
            c[c.index("--prompts") + 1] = str(B / f"out/lightning_run1/prompts_{cand}_methods_p2.jsonl")
        for i in range(0, len(extra), 2):
            if extra[i] in c:
                c[c.index(extra[i]) + 1] = extra[i + 1]
            else:
                c += extra[i:i + 2]
        assert (cand, c[c.index("--thinking") + 1]) in (("r3", "on"), ("r2a", "off"))
        json.dump([item], open(out / f"{lab}.json", "w"), indent=1); names.append(f"{lab}.json")
if "--index" in sys.argv:
    idx = json.load(open(B / "specs/INDEX.json"))
    for n in names:
        if not any(x["spec"] == n for x in idx):
            idx.append({"spec": n, "gpu": "H100:2"})
    json.dump(idx, open(B / "specs/INDEX.json", "w"), indent=1)
print("specs:", " ".join(names))
