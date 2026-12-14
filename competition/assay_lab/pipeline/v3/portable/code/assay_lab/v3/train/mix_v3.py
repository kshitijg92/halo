"""V3 SFT mixed file (W8): train/v3_sft.jsonl = every rendered row of every family exactly once per pass (no upsampling), in a
deterministic family-interleaved order (seed 20261202): each family's rows are shuffled, row j of a family of n rows gets the key
(j + u) / n with u ~ U(0,1), and all rows are merged by key (ties by family order growth, cp, v2, kill), so every family is spread
evenly through the file. Halo shuffles again with the run seed; the order only fixes the file's sha256.
Inputs: train/rows/<fam>_train.jsonl (+ .meta.jsonl) from render_sft.py; TOKENS.json must describe exactly those files (sha256).
Outputs: train/v3_sft.jsonl, train/v3_sft.jsonl.meta.jsonl (line-aligned: the row's meta + family_row + mix_pos),
         train/V3_SFT_MANIFEST.json (per-family rows, tokens, max, source sha256; mixed sha256; permutation check; schedule).
Usage: python3 -I -B mix_v3.py"""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))  # PORTABLE (path)
import guard  # noqa: E402  (V3 path guard: first action)
guard.install()
import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import subprocess  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

V3 = Path(str(__import__("pathlib").Path(__file__).resolve().parents[1]))  # PORTABLE (path)
sys.path.insert(0, str(V3 / "train"))
from schedule_v3 import plan  # noqa: E402

FAMS = ("growth", "cp", "v2", "kill")
SEED = 20261202
OUT = V3 / "train/v3_sft.jsonl"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    tok = json.loads((V3 / "train/TOKENS.json").read_text())
    rman = json.loads((V3 / "train/rows/RENDER_MANIFEST_train.json").read_text())
    rng = random.Random(SEED)
    keyed, fam_info = [], {}
    for fi, fam in enumerate(FAMS):
        p = V3 / f"train/rows/{fam}_train.jsonl"
        lines = [x for x in p.read_text().splitlines() if x.strip()]
        metas = [x for x in Path(str(p) + ".meta.jsonl").read_text().splitlines() if x.strip()]
        assert len(lines) == len(metas), fam
        t = tok["families"][fam]
        assert t["rows_sha256"] == sha(p) and t["rows"] == len(lines), f"TOKENS.json does not describe {p}"
        assert rman["families"][fam]["output_sha256"] == sha(p), f"RENDER_MANIFEST does not describe {p}"
        order = list(range(len(lines)))
        rng.shuffle(order)
        n = len(lines)
        for j, i in enumerate(order):
            keyed.append(((j + rng.random()) / n, fi, i, fam, lines[i], metas[i]))
        fam_info[fam] = {"rows": n, "source": str(p.relative_to(V3.parent.parent)), "source_sha256": sha(p),
                         "episode_input": rman["families"][fam]["input"], "episode_input_sha256": rman["families"][fam]["input_sha256"],
                         "row_tokens_total": t["row_tokens"]["total"], "row_tokens_mean": t["row_tokens"]["mean"],
                         "row_tokens_max": t["row_tokens"]["max"], "rows_over_3000": t.get("rows_over_3000"), "rows_over_3072": t["rows_over_3072"],
                         "decisions_trained": t["decisions_trained"]}
    keyed.sort(key=lambda r: (r[0], r[1]))
    with open(OUT, "w") as f, open(str(OUT) + ".meta.jsonl", "w") as g:
        for pos, (_k, _fi, i, fam, line, meta) in enumerate(keyed):
            f.write(line + "\n")
            m = json.loads(meta)
            m.update(family_row=i, mix_pos=pos)
            g.write(json.dumps(m, ensure_ascii=False) + "\n")
    # verification: the mixed file is a permutation of the family files
    mixed = Counter(x for x in OUT.read_text().splitlines() if x.strip())
    src = Counter(x for fam in FAMS for x in (V3 / f"train/rows/{fam}_train.jsonl").read_text().splitlines() if x.strip())
    assert mixed == src and max(mixed.values()) == 1, "mixed file is not a duplicate-free permutation of the family files"
    n = sum(mixed.values())
    tot = sum(v["row_tokens_total"] for v in fam_info.values())
    fam_pos = {fam: [k for k, r in enumerate(keyed) if r[3] == fam] for fam in FAMS}
    man = {"tool": "assay_lab/v3/train/mix_v3.py", "tool_sha256": sha(__file__),
           "date": subprocess.run(["date"], capture_output=True, text=True).stdout.strip(), "seed": SEED,
           "method": "per-family shuffle + stratified key (j+u)/n merge; every row once per pass; no upsampling",
           "file": str(OUT.relative_to(V3.parent.parent)), "sha256": sha(OUT), "meta_sha256": sha(str(OUT) + ".meta.jsonl"),
           "rows": n, "row_tokens_total": tot, "permutation_of_family_files": True, "duplicate_lines": 0,
           "families": fam_info, "family_token_share": {k: round(v["row_tokens_total"] / tot, 4) for k, v in fam_info.items()},
           "family_first_last_pos": {k: [v[0], v[-1]] for k, v in fam_pos.items()},
           "tokens_json_sha256": sha(V3 / "train/TOKENS.json"), "render_manifest_sha256": sha(V3 / "train/rows/RENDER_MANIFEST_train.json"),
           "render_pins": rman.get("pins"), "schedule": plan(n)}
    (V3 / "train/V3_SFT_MANIFEST.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k: man[k] for k in ("rows", "row_tokens_total", "sha256", "family_token_share")}), json.dumps(man["schedule"]), sep="\n")


if __name__ == "__main__":
    main()
