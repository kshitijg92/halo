"""Spec JSONs for the student baselines (lab_student.py; lab.job_body's spec form). Writes files only: no Modal, no GPU.

Per candidate:
  download_<cand>.json      snapshot_download of the base weights into /vol (HF_HUB_OFFLINE=0 for that step only)
  <cand>_<set>_p1.json      run_gen_student.py on the existing p1 prompt files, unchanged:
                            methods = gateA_methods/prompts_methods_p1.jsonl (163 claims x direct + extract)
                            dev     = methods_dev/prompts_dev_base_p1.jsonl (50 x direct + extract + bind)
                            ext     = methods_dev/prompts_ext_base_p1.jsonl (36 x direct + extract + bind)
Phase 2 (the retry prompts) follows methods_dev's flow: fetch p1, `build_prompts_dev.py p2` (or the Methods equivalent) -> a p2
prompt file (it embeds that candidate's p1 replies, so it is that candidate's only), then
`mkspec_baseline.py p2 --cand lightning --set-name dev --set-file <p2 file>` -> specs/lightning_dev_p2.json, merged into INDEX.json
(writes <cand>_<set>_p2__gen.jsonl, the name exec_dev.py / exec_methods.py are given next).
Qwen3-8B's base arm (thinking on, same decoding) has already run on all three sets through pilots/v2b/run_gen.py. The qwen3_8b specs
here are for a thinking-off arm or a same-runner rerun only.
Run: python3 -I -B baseline/mkspec_baseline.py p1 [--out-dir baseline/specs]
     python3 -I -B baseline/mkspec_baseline.py p2 --cand C --set-name S --set-file P2.jsonl [--out-dir baseline/specs]
     python3 -I -B baseline/mkspec_baseline.py selftest"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
R = Path("/workspace/participant/halo-assay-investigator")
RUNNER = HERE / "run_gen_student.py"
SEED = 20261214                      # methods_dev's generation seed
SETS = {"methods": R / "assay_lab/gateA_methods/prompts_methods_p1.jsonl",
        "dev": R / "assay_lab/methods_dev/prompts_dev_base_p1.jsonl",
        "ext": R / "assay_lab/methods_dev/prompts_ext_base_p1.jsonl"}
SYSTEM_MINISTRAL = HERE / "system_ministral.txt"
CANDS = {
    "qwen3_8b": {"repo": "Qwen/Qwen3-8B", "vol": "/vol/qwen3-8b", "gpu": "H100", "tp": 1, "thinking": "on", "extra": [],
                 "download": False, "licence": "Apache-2.0"},
    "ministral3_8b": {"repo": "mistralai/Ministral-3-8B-Instruct-2512-BF16", "vol": "/vol/ministral-3-8b-instruct-2512-bf16",
                      "gpu": "H100", "tp": 1, "thinking": "off", "extra": ["--system", str(SYSTEM_MINISTRAL)], "download": True,
                      "licence": "Apache-2.0"},
    "lightning": {"repo": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "vol": "/vol/nemotron-3.5-lightning-30b-a3b-bf16",
                  "gpu": "H100:2", "tp": 2, "thinking": "on", "extra": ["--trust-remote-code", "--mamba-ssm-cache-dtype", "float32"],
                  "download": True, "licence": "NVIDIA open model licence (check the hub card before download)"},
    "gemma4_26b_a4b": {"repo": "google/gemma-4-26B-A4B-it", "vol": "/vol/gemma-4-26b-a4b-it", "gpu": "H100:2", "tp": 2,
                       "thinking": "on", "extra": [], "download": True, "licence": "Gemma terms (gated on the hub: needs an accepted licence + token)"},
}


def gen_spec(cand, set_name, prompts, label_suffix="p1"):
    c = CANDS[cand]
    label = f"{cand}_{set_name}_{label_suffix}"
    cmd = ["PY", "-u", "-I", "-B", str(RUNNER), "--model", c["vol"], "--label", label, "--out", f"/vol/out/methods_students/{cand}",
           "--prompts", str(prompts), "--seed", str(SEED), "--thinking", c["thinking"], "--tp", str(c["tp"])] + c["extra"]
    return label, [{"cmd": cmd, "cwd": "/tmp", "limit": 10800, "stall": 3000}]


def download_spec(cand):
    c = CANDS[cand]
    code = f"from huggingface_hub import snapshot_download; print(snapshot_download({c['repo']!r}, local_dir={c['vol']!r}))"
    return [{"cmd": ["PY", "-u", "-c", code], "cwd": "/tmp", "limit": 3600, "stall": 1800, "env": {"HF_HUB_OFFLINE": "0"}}]


def _index_merge(out_dir, entries):
    p = Path(out_dir) / "INDEX.json"
    old = json.loads(p.read_text()) if p.is_file() else []
    names = {e["spec"] for e in entries}
    merged = [e for e in old if e["spec"] not in names] + entries
    p.write_text(json.dumps(merged, indent=1) + "\n")
    return merged


def _prompts_ok(prompts):
    prompts = Path(prompts).resolve()
    assert prompts.is_file(), prompts
    assert prompts.is_relative_to(R), f"{prompts} is outside {R}: launch_student.sh ships files by their path under the repo"
    assert "final" not in str(prompts) and "/sealed/" not in str(prompts), prompts
    return prompts


def build_p1(out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for cand, c in CANDS.items():
        if c["download"]:
            p = out_dir / f"download_{cand}.json"
            p.write_text(json.dumps(download_spec(cand), indent=1) + "\n")
            entries.append({"spec": p.name, "gpu": "H100", "kind": "download", "repo": c["repo"], "licence": c["licence"]})
        for s, prompts in SETS.items():
            prompts = _prompts_ok(prompts)
            label, spec = gen_spec(cand, s, prompts, "p1")
            p = out_dir / f"{label}.json"
            p.write_text(json.dumps(spec, indent=1) + "\n")
            entries.append({"spec": p.name, "gpu": c["gpu"], "kind": "generate", "prompts": str(prompts.relative_to(R)),
                            "records": sum(1 for x in prompts.read_text().splitlines() if x.strip())})
    return _index_merge(out_dir, entries)


def build_p2(out_dir, cand, set_name, set_file):
    """One candidate's retry-round spec from its own p2 prompt file (which embeds that candidate's p1 replies)."""
    assert cand in CANDS and set_name in SETS, (cand, set_name)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = _prompts_ok(set_file)
    label, spec = gen_spec(cand, set_name, prompts, "p2")
    p = out_dir / f"{label}.json"
    p.write_text(json.dumps(spec, indent=1) + "\n")
    return _index_merge(out_dir, [{"spec": p.name, "gpu": CANDS[cand]["gpu"], "kind": "generate", "prompts": str(prompts.relative_to(R)),
                                   "records": sum(1 for x in prompts.read_text().splitlines() if x.strip())}])


def selftest():
    td = HERE / "_selftest_specs"
    try:
        idx = build_p1(td)
        assert sum(1 for i in idx if i["kind"] == "generate") == 3 * len(CANDS)
        assert sum(1 for i in idx if i["kind"] == "download") == 3
        spec = json.loads((td / "lightning_methods_p1.json").read_text())
        cmd = spec[0]["cmd"]
        assert cmd[cmd.index("--tp") + 1] == "2" and "--trust-remote-code" in cmd and cmd[cmd.index("--model") + 1].startswith("/vol/")
        m = json.loads((td / "ministral3_8b_dev_p1.json").read_text())[0]["cmd"]
        assert m[m.index("--system") + 1] == str(SYSTEM_MINISTRAL) and SYSTEM_MINISTRAL.is_file()
        d = json.loads((td / "download_lightning.json").read_text())[0]
        assert d["env"] == {"HF_HUB_OFFLINE": "0"}
        recs = {i["spec"]: i.get("records") for i in idx}
        assert recs["qwen3_8b_methods_p1.json"] == 326 and recs["qwen3_8b_dev_p1.json"] == 150 and recs["qwen3_8b_ext_p1.json"] == 108
        # p2: a relative path, one candidate, merged into the index (p1 entries kept), label <cand>_<set>_p2
        fake_p2 = td / "prompts_dev_p2.jsonl"
        fake_p2.write_text(json.dumps({"id": "scope_extract|d1|2", "task": "scope_extract", "episode_id": "d1", "attempt": 2,
                                       "messages": [{"role": "user", "content": "u"}]}) + "\n")
        rel = Path(fake_p2).relative_to(Path.cwd()) if Path(fake_p2).is_relative_to(Path.cwd()) else fake_p2
        idx2 = build_p2(td, "lightning", "dev", str(rel))
        names = {i["spec"] for i in idx2}
        assert "lightning_dev_p2.json" in names and "lightning_methods_p1.json" in names and len(idx2) == len(idx) + 1, names
        assert not any(n.startswith("qwen3_8b_dev_p2") for n in names)
        c2 = json.loads((td / "lightning_dev_p2.json").read_text())[0]["cmd"]
        assert c2[c2.index("--label") + 1] == "lightning_dev_p2" and Path(c2[c2.index("--prompts") + 1]).is_absolute()
        build_p2(td, "lightning", "dev", str(fake_p2))          # rerun replaces, never duplicates
        assert len(json.loads((td / "INDEX.json").read_text())) == len(idx) + 1
    finally:
        for f in td.glob("*"):
            f.unlink()
        if td.exists():
            td.rmdir()
    print(json.dumps({"selftest": "pass", "generate_specs": 3 * len(CANDS), "download_specs": 3, "p2_merge": "ok"}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("p1")
    a1.add_argument("--out-dir", default=str(HERE / "specs"))
    a2 = sub.add_parser("p2")
    a2.add_argument("--out-dir", default=str(HERE / "specs"))
    a2.add_argument("--cand", required=True, choices=sorted(CANDS))
    a2.add_argument("--set-name", required=True, choices=sorted(SETS))
    a2.add_argument("--set-file", required=True)
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    idx = build_p1(a.out_dir) if a.cmd == "p1" else build_p2(a.out_dir, a.cand, a.set_name, a.set_file)
    print(json.dumps(idx, indent=1))


if __name__ == "__main__":
    main()
