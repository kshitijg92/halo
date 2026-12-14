"""Train-fit probe (W8; DESIGN_V3 section 5): train/probe400.jsonl = 100 TRAINING episodes per family, taken from the W2-rendered train files
(the episodes the SFT rows were rendered from), stratified by claim_type x verdict, seed 20261202.
Allocation per family: every stratum gets max(1, round-down of its proportional share) and the remaining slots go to the largest
remainders (ties by stratum name), so small strata are represented; within a stratum, episodes are drawn with random.Random(seed).sample
over the stratum's episodes in file order. Episode lines are copied verbatim (same JSON as the train file).
Outputs: train/probe400.jsonl and train/PROBE400_MANIFEST.json (episode ids per family, strata sizes/allocation, input and output sha256).
Usage: python3 -I -B make_probe.py"""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3")
import guard  # noqa: E402  (V3 path guard: first action)
guard.install()
import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import subprocess  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

V3 = Path("/workspace/participant/halo-assay-investigator/assay_lab/v3")
FAMS = ("growth", "cp", "v2", "kill")
SEED, PER_FAM = 20261202, 100
OUT = V3 / "train/probe400.jsonl"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def allocate(sizes, k):
    tot = sum(sizes.values())
    base = {s: min(n, max(1, int(k * n / tot))) for s, n in sizes.items()}
    while sum(base.values()) > k:  # only if there are more strata than slots
        s = max(base, key=lambda x: (base[x], x))
        base[s] -= 1
    rem = sorted(sizes, key=lambda s: (-(k * sizes[s] / tot - int(k * sizes[s] / tot)), s))
    i = 0
    while sum(base.values()) < k:
        s = rem[i % len(rem)]
        if base[s] < sizes[s]:
            base[s] += 1
        i += 1
    return base


def main():
    rng = random.Random(SEED)
    out_lines, man = [], {"tool": "assay_lab/v3/train/make_probe.py", "tool_sha256": sha(__file__), "seed": SEED, "per_family": PER_FAM,
                          "date": subprocess.run(["date"], capture_output=True, text=True).stdout.strip(), "families": {}}
    for fam in FAMS:
        p = V3 / f"wording/rendered/{fam}_train.jsonl"
        lines = [x for x in p.read_text().splitlines() if x.strip()]
        strata = defaultdict(list)
        for i, x in enumerate(lines):
            e = json.loads(x)
            assert e["family"] == fam and e["split"] == "train", (fam, e["episode_id"])
            strata[f"{(e.get('axes') or {}).get('claim_type')}|{e['hidden']['verdict']}"].append(i)
        alloc = allocate({s: len(v) for s, v in strata.items()}, PER_FAM)
        picked = []
        for s in sorted(strata):
            picked += sorted(rng.sample(strata[s], alloc[s]))
        assert len(picked) == PER_FAM == len(set(picked))
        out_lines += [lines[i] for i in picked]
        ids = [json.loads(lines[i])["episode_id"] for i in picked]
        man["families"][fam] = {"input": str(p.relative_to(V3.parent.parent)), "input_sha256": sha(p), "episodes_in_input": len(lines),
                                "strata": {s: {"size": len(strata[s]), "picked": alloc[s]} for s in sorted(strata)}, "episode_ids": ids}
    OUT.write_text("\n".join(out_lines) + "\n")
    man["file"] = str(OUT.relative_to(V3.parent.parent))
    man["sha256"] = sha(OUT)
    man["episodes"] = len(out_lines)
    (V3 / "train/PROBE400_MANIFEST.json").write_text(json.dumps(man, indent=1))
    for fam, v in man["families"].items():
        print(fam, json.dumps({s: f"{d['picked']}/{d['size']}" for s, d in v["strata"].items()}))
    print("probe400", man["episodes"], man["sha256"])


if __name__ == "__main__":
    main()
