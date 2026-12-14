"""Independent CPU re-scoring of every growth repair trajectory (results_repair/growth/*.jsonl, including the train-fit runs).
Re-parses each saved visible output with model_dev's strict json.loads, replays it through the frozen growth.Episode (sha-checked) with the
case's public record and hidden label (dev, paraphrase or train split), and compares observations, strict and verdict_accuracy with the
saved row. Writes results_repair/verify.json. Usage: python3 -I -B verify_repair.py"""
import glob, hashlib, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
RES = HERE / "results_repair"
SRC = Path("/workspace/participant/halo-assay-investigator/overnight_assay/growth_stage0")
GP = Path("/workspace/participant/halo-assay-investigator/assay_lab/growth_paraphrase_dev/data/dev")
assert hashlib.sha256((SRC / "growth.py").read_bytes()).hexdigest() == "1ab33e1ea8bb504f1bdf8c916fea2924f05e7526d6d425b648318980fc8b2235"
sys.dont_write_bytecode = True
sys.path.insert(0, str(SRC))
from growth import Episode  # noqa: E402
PATHS = {"challenge": (SRC / "dev/challenge.jsonl", SRC / "dev/hidden.jsonl"), "regular": (SRC / "dev/regular.jsonl", SRC / "dev/hidden.jsonl"),
         "paraphrase": (GP / "paraphrase.jsonl", GP / "hidden.jsonl"), "train": (SRC / "train/regular.jsonl", SRC / "train/hidden.jsonl")}
out = {}
for f in sorted(glob.glob(str(RES / "growth" / "*.jsonl"))):
    name = Path(f).stem
    if name.startswith("gens_"):
        continue
    layout = name.rsplit("_", 1)[1]
    pub_path, hid_path = PATHS[layout]
    assert "final" not in str(pub_path) + str(hid_path)
    pubs = {json.loads(l)["case_id"]: json.loads(l) for l in pub_path.read_text().splitlines()}
    hid = {json.loads(l)["case_id"]: json.loads(l) for l in hid_path.read_text().splitlines()}
    n = strict = va = obs_mm = score_mm = 0
    for line in Path(f).read_text().splitlines():
        r = json.loads(line)
        ep = Episode(pubs[r["case_id"]], hid[r["case_id"]])
        for t in r["turns"]:
            try:
                action = json.loads(t["raw"])
            except (ValueError, TypeError):
                action = None
            obs = ep.step(action)
            obs_mm += json.dumps(obs, sort_keys=True, default=str) != json.dumps(t["observation"], sort_keys=True, default=str)
            if ep.done:
                break
        s = ep.score(); n += 1; strict += bool(s["strict"]); va += bool(s["verdict_accuracy"])
        score_mm += (bool(s["strict"]) != bool(r["strict"])) + (bool(s["verdict_accuracy"]) != bool(r["verdict_accuracy"]))
    out[name] = {"n": n, "expected_n": len(pubs), "strict": strict, "verdict_accuracy": va, "obs_mismatches": obs_mm, "score_mismatches_vs_saved": score_mm}
(RES / "verify.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
