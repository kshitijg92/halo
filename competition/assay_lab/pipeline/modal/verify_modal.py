"""Independent CPU re-scoring of every downloaded Stage 1 trajectory (results/), never reading final files.
Growth: re-parse each saved visible output with model_dev's strict json.loads, replay through the frozen growth.Episode (sha-checked),
compare observations and strict/verdict with the saved row. Cell Painting: replay each saved action through the frozen env
(env.py sha 510dc8ce...) with fresh observations from the frozen tables, compare observations and strict with the saved record.
Writes results/verify.json. Usage: python3 -I -B verify_modal.py"""
import glob, hashlib, json, os, sys
from collections import defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent
RES = HERE / "results"
SRC = Path("/workspace/participant/halo-assay-investigator/overnight_assay/growth_stage0")
GP = Path("/workspace/participant/halo-assay-investigator/assay_lab/growth_paraphrase_dev/data/dev")
CP = "/workspace/participant/halo-assay-investigator/assay_lab/cellpainting"
assert hashlib.sha256((SRC / "growth.py").read_bytes()).hexdigest() == "1ab33e1ea8bb504f1bdf8c916fea2924f05e7526d6d425b648318980fc8b2235"
assert hashlib.sha256(open(CP + "/code/env.py", "rb").read()).hexdigest().startswith("510dc8ce")
sys.dont_write_bytecode = True
sys.path.insert(0, str(SRC))
from growth import Episode  # noqa: E402
sys.path.insert(0, CP + "/code")
import env as E  # noqa: E402

out = {"growth": {}, "cp": {}}
for f in sorted(glob.glob(str(RES / "growth" / "*.jsonl"))):
    name = Path(f).stem
    if name.startswith("gens_"):
        continue
    layout = next(l for l in ("challenge", "regular", "paraphrase") if f"_{l}" in name)
    pub_path = GP / "paraphrase.jsonl" if layout == "paraphrase" else SRC / "dev" / f"{layout}.jsonl"
    hid_path = GP / "hidden.jsonl" if layout == "paraphrase" else SRC / "dev" / "hidden.jsonl"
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
    out["growth"][name] = {"n": n, "strict": strict, "verdict_accuracy": va, "obs_mismatches": obs_mm, "score_mismatches_vs_saved": score_mm}

# run_base.parse_action, extracted from the frozen runner source (sha 7bd82059...) without importing torch
import ast, re  # noqa: E402
_src = open(CP + "/code/run_base.py").read()
assert hashlib.sha256(_src.encode()).hexdigest().startswith("7bd82059")
_tree = ast.parse(_src)
_ns = {"json": json, "re": re}
for node in _tree.body:
    if (isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "_DEC" for t in node.targets)) or \
            (isinstance(node, ast.FunctionDef) and node.name == "parse_action"):
        exec(compile(ast.Module([node], []), "run_base.py", "exec"), _ns)
parse_action = _ns["parse_action"]
os.chdir(CP + "/code")
for d in sorted(p for p in (RES / "cp").glob("*") if p.is_dir()):
    files = sorted(f for f in d.rglob("*.json") if not f.name.startswith("_"))
    if not files:
        continue
    split = "dev_para" if "para" in d.name else "dev"
    env = E.AssayLabEnv(cases_path=f"{CP}/cases/{split}_public.jsonl", hidden_path=f"{CP}/cases/{split}_hidden.jsonl")
    hid = {json.loads(l)["case_id"]: json.loads(l) for l in open(f"{CP}/cases/{split}_hidden.jsonl")}
    member, obs_mm, score_mm, reparse_mm, turns_n = {}, 0, 0, 0, 0
    for f in files:
        r = json.loads(f.read_text())
        cid = r["case_id"]
        assert not cid.startswith("final")
        for t in r["turns"]:
            turns_n += 1
            reparse_mm += json.dumps(parse_action(t["visible"]), sort_keys=True) != json.dumps(t["action"], sort_keys=True)
        env.reset(cid)
        for s in r["trajectory"]:
            env.step(s["action"])
            if s["kind"] != "verdict" and env.trajectory[-1].get("output") != s.get("output"):
                obs_mm += 1
            if env.done:
                break
        sc = env.score()
        score_mm += bool(sc["strict"]) != bool(r["score"]["strict"])
        member[cid] = sc
    units = defaultdict(list)
    for cid, sc in member.items():
        h = hid[cid]
        units[(h["pair_id"], h.get("paraphrase_style") or "")].append(bool(sc["strict"]))
    out["cp"][d.name] = {"members": len(member), "units": len(units), "strict_units": sum(len(v) == 2 and all(v) for v in units.values()),
                         "member_strict": sum(bool(s["strict"]) for s in member.values()), "obs_mismatches": obs_mm,
                         "turns": turns_n, "reparse_mismatches": reparse_mm,
                         "score_mismatches_vs_saved": score_mm}
(RES / "verify.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
