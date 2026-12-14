"""Job spec for the V3 run (DESIGN_V3 section 5), one H100 container per seed, for train/lab_v3.py::job (lab.py with an 8 h timeout).
NOT launched by W8. Writes, for --seed (default 20261202):
  train/spec_v3_s<seed>.json       the lab.py-style step list (cmd with "PY", cwd, limit, stall, continue_on_error):
    0. preflight  run_v3_eval.py (HF, base model, --limit 2 per family) so a runner fault stops the job before training
    1. train      train_halo_v3.py on train/v3_sft.jsonl (mix_v3.py): JM recipe, cosine over 3 passes, saves every half pass (schedule_v3.plan)
    2. probe x5   run_v3_eval.py on the train-fit probe (train/probe400.jsonl, make_probe.py) at each required save (1.0 ... 3.0 passes),
                  explicit /vol/runs/V3_s<seed>/checkpoint-<step> paths
    3. select     eval/select_ckpt_v3.py: earliest checkpoint with probe strict >= 95% growth/CP and >= 90% v2/kill, else 3.0 passes
                  (provisional until PREREG_V3); copies its adapter to /vol/runs/V3_s<seed>_SEL/checkpoint-<step>
    4. dev x5     the existing dev evals EXACTLY as mkspec_jmr.py (modal/mkspec.py growth()/cp(): growth challenge/regular/paraphrase,
                  CP dev/dev_para, budget A, unmerged adapter), on LATEST:/vol/runs/V3_s<seed>_SEL = the selected checkpoint
    5. open x4    run_v3_eval.py on W7's open held-out sets (v3/eval/open/<family>.jsonl, both renders per case), selected checkpoint
    6. G4 gen     eval/g4_regress_v3.py gen (REGRESS items through modal/gen_regress.py) on the selected checkpoint; scoring is local
                  (g4_regress_v3.py score; IFEval via lab_regress.py::score_ifeval)
  train/spec_v3_open_refs.json     base and JM s02/s03/s04 on the same open held-out sets (the ship-rule comparison; separate job)
  train/extra_files_v3.txt         EXTRA_FILES for lab_v3.py (V3 code + data + frozen modules lab.py's FILES lacks; traced, see below)
  train/spec_v3_s<seed>.meta.json  data sha256s, row count, schedule, readiness (pins, TOKENS, PARITY, probe, open sets, image files), time and $ estimates
The image file list = the repo files opened by a scripted run_v3_eval.py over every train and ho_open episode plus the HF-path imports
(train/work/image_files_traced.json), plus the trainer/selector/G4 files, minus what lab.py already adds. Asserts no command or file
contains 'final' or '/sealed/'. Usage: python3 -I -B mkspec_v3.py [--seed 20261202] [--data f1,f2,...]"""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3")
import guard  # noqa: E402  (V3 path guard: first action)
guard.install()
import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

R = "/workspace/participant/halo-assay-investigator"
V3 = f"{R}/assay_lab/v3"
sys.path.insert(0, f"{R}/assay_lab/modal")
sys.path.insert(0, f"{V3}/train")
from mkspec import RD, M, cp, growth  # noqa: E402  (read-only import, bytecode off: the JM-R dev-eval command builders)
from schedule_v3 import plan  # noqa: E402

FAMS = ("growth", "cp", "v2", "kill")
DEFAULT_DATA = [f"{V3}/train/v3_sft.jsonl"]                        # mix_v3.py: every rendered row once per pass
PROBE = f"{V3}/train/probe400.jsonl"                               # make_probe.py: 100 train episodes/family, claim_type x verdict
OPEN = {f: f"{V3}/eval/open/{f}.jsonl" for f in FAMS}                # W7's open held-out sets (both renders per case)
EVAL = f"{V3}/eval/run_v3_eval.py"
BASE = "/vol/qwen3-8b"
MAXLEN, ROW_CAP = 3072, 3000
JM_TOK_PER_S = 2 * 2968492 / 1070    # JM: 2 epochs x 2.97M row tokens in ~1,070 s of training (DESIGN section 5)
EVAL_S = {"growth": 0.25, "cp": 0.6, "v2": 2.5, "kill": 2.5}  # s per episode, H100 HF (DESIGN section 4 measured rates)
LOAD_S = 90                          # model load per run_v3_eval command
DEV_S = 610                          # existing dev evals ~ $0.8 at $4.7/h (DESIGN section 5)
G4_S = 420                           # REGRESS: ~275 s generation per adapter (regress/raw/main/validity.json) + base load and probe
H100_USD_PER_H = 4.7                 # DESIGN section 5: JM container ~1,760 s ~ $2.3
LAB_FILES_SRC = f"{R}/assay_lab/modal/lab.py"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def n_lines(p):
    return sum(1 for x in Path(p).read_text().splitlines() if x.strip()) if Path(p).is_file() else None


def ev(label, episodes, family, out, adapter, limit, stall=300, coe=True):
    # -u: -I ignores PYTHONUNBUFFERED, and the stall limits need live output
    cmd = ["PY", "-u", "-I", "-B", EVAL, "--episodes", episodes, "--family", family, "--out", out, "--label", label, "--model", BASE] + M
    if adapter:
        cmd += ["--adapter", adapter]
    return {"cmd": cmd, "cwd": RD, "limit": limit, "stall": stall, "continue_on_error": coe}


def lab_files():
    """FILES + MINE of modal/lab.py, read from its source (not imported: it builds a Modal image on import)."""
    import ast
    tree = ast.parse(Path(LAB_FILES_SRC).read_text())
    files = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "FILES":
            files = [c.value for c in node.value.elts if isinstance(c, ast.Constant)]
    mine = ["assay_lab/modal/" + f for f in ("train_halo.py", "unmerged.py", "halo_dump_sft.py", "vllm_gen.py", "probe.py", "compat.py")
            if (Path(R) / "assay_lab/modal" / f).exists()]
    return set(files) | set(mine)


def jl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def readiness(data, rows, open_n):
    """Every launch precondition, each with its evidence; READY_TO_LAUNCH = all ok."""
    chk = {}
    g = json.loads(Path(f"{V3}/gate/GATES.json").read_text())
    rman = json.loads(Path(f"{V3}/train/rows/RENDER_MANIFEST_train.json").read_text())
    tok = json.loads(Path(f"{V3}/train/TOKENS.json").read_text())
    par = json.loads(Path(f"{V3}/train/PARITY.json").read_text()) if Path(f"{V3}/train/PARITY.json").exists() else {"families": {}}
    pins = g.get("pinned_sha256", {})
    # 1. pins: rendered episode inputs = GATES.json pins = what render_sft rendered (render_sft ran with --pins)
    pin_ok = {}
    for f in FAMS:
        rel = f"assay_lab/v3/wording/rendered/{f}_train.jsonl"
        cur = sha(f"{R}/{rel}")
        pin_ok[f] = (pins.get(rel) == cur and rman["families"][f]["input"] == rel and rman["families"][f]["input_sha256"] == cur
                     and parse_ok(par, f, rel, cur))
    chk["pins"] = {"ok": all(pin_ok.values()) and bool(rman.get("pins")) and all(r["ok"] for r in rman.get("pin_report") or [{"ok": False}]),
                   "gates_date": g.get("date"), "gates_overall": g.get("overall"), "per_family": pin_ok}
    # 2. mixed file = manifest = TOKENS rows files = current rows files
    man = json.loads(Path(f"{V3}/train/V3_SFT_MANIFEST.json").read_text())
    rows_ok = {f: (man["families"][f]["source_sha256"] == sha(f"{V3}/train/rows/{f}_train.jsonl") == tok["families"][f]["rows_sha256"])
               for f in FAMS}
    chk["data"] = {"ok": data == DEFAULT_DATA and man["sha256"] == sha(data[0]) and man["rows"] == rows and all(rows_ok.values()),
                   "file": data, "sha256": sha(data[0]), "rows": rows, "rows_files_match": rows_ok}
    # 3. tokens: 0 rows over max_length, every row <= ROW_CAP, JM validation, tokenizer as recorded
    jv = tok["jm_validation"]
    chk["tokens"] = {"ok": tok["all_rows_over_3072"] == 0 and tok.get("all_rows_over_3000") == 0 and tok["tokenizer"]["matches_recorded"]
                     and jv["dump_input_ids_equal_a_row"] == jv["dump_labels_equal_computed_labels"] == jv["collator_dump_examples"] == 32,
                     "over_3072": tok["all_rows_over_3072"], "over_3000": tok.get("all_rows_over_3000"),
                     "max": {f: tok["families"][f]["row_tokens"]["max"] for f in FAMS}}
    # 4. parity: full runs, all families pass, on exactly these rows
    pf = par.get("families", {})
    chk["parity"] = {"ok": all(f in pf and pf[f]["pass"] and pf[f].get("limit") is None
                               and pf[f].get("rows_sha256") == sha(f"{V3}/train/rows/{f}_train.jsonl") for f in FAMS),
                     "per_family": {f: pf.get(f, {}).get("pass") for f in FAMS}}
    # 5. probe
    pm = json.loads(Path(f"{V3}/train/PROBE400_MANIFEST.json").read_text()) if Path(f"{V3}/train/PROBE400_MANIFEST.json").exists() else {}
    chk["probe"] = {"ok": Path(PROBE).is_file() and pm.get("sha256") == sha(PROBE) and pm.get("episodes") == 400
                    and all(pm["families"][f]["input_sha256"] == sha(f"{V3}/wording/rendered/{f}_train.jsonl") for f in FAMS),
                    "sha256": pm.get("sha256")}
    # 6. open held-out sets: present, both renders per case, heldout_set on every episode
    op = {}
    for f in FAMS:
        if not Path(OPEN[f]).is_file():
            op[f] = "missing"
            continue
        eps = jl(OPEN[f])
        renders = {}
        for e in eps:
            renders.setdefault(e["public"]["case_id"], set()).add(e.get("render"))
        bad = [e["episode_id"] for e in eps if e.get("family") != f or e.get("render") not in ("train_wording", "eval_wording")
               or (e.get("axes") or {}).get("heldout_set") is None or e.get("split") == "ho_sealed"]
        one = [c for c, r in renders.items() if r != {"train_wording", "eval_wording"}]
        op[f] = "ok" if eps and not bad and not one else f"bad episodes {len(bad)}, cases without both renders {len(one)}"
    chk["open_sets"] = {"ok": all(v == "ok" for v in op.values()), "per_family": op, "episodes": open_n}
    return chk


def parse_ok(par, f, rel, cur):
    p = par.get("families", {}).get(f)
    return bool(p) and p.get("input") == rel and p.get("input_sha256") == cur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--data", default=",".join(DEFAULT_DATA))
    a = ap.parse_args()
    sd, data = a.seed, a.data.split(",")
    run, sel = f"/vol/runs/V3_s{sd}", f"/vol/runs/V3_s{sd}_SEL"
    selj = f"/vol/out/v3/selected_s{sd}.json"
    for d in data:
        assert Path(d).is_file() and Path(d).resolve().is_relative_to(f"{V3}/train"), d
    rows = sum(n_lines(d) for d in data)
    sch = plan(rows)
    man = json.loads(Path(f"{V3}/train/V3_SFT_MANIFEST.json").read_text())
    tokens_per_pass = man["row_tokens_total"] if data == DEFAULT_DATA and man["sha256"] == sha(data[0]) else None
    est_train_s = round(tokens_per_pass * sch["max_steps"] / sch["updates_per_pass"] / JM_TOK_PER_S) if tokens_per_pass else 3 * 3600
    limit_s = int(math.ceil(2 * est_train_s / 600) * 600)
    open_n = {f: n_lines(OPEN[f]) or n_lines(f"{V3}/wording/rendered/{f}_ho_open.jsonl") for f in FAMS}
    open_s = {f: LOAD_S + open_n[f] * EVAL_S[f] for f in FAMS}
    probe_s = LOAD_S + sum(100 * EVAL_S[f] for f in FAMS)

    # 0. preflight (~3 min, before the long train): the HF path of run_v3_eval.py on the base model, 2 probe episodes per family;
    #    a failure stops the job before any training is paid for.
    s = [ev("V3_preflight_base", PROBE, "all", f"/vol/out/v3/preflight/V3_s{sd}", None, limit=900, coe=False)]
    s[0]["cmd"] += ["--limit", "2"]
    s += [{"cmd": ["PY", f"{V3}/train/train_halo_v3.py", run, str(sd), str(MAXLEN), ",".join(data), f"expect_rows={rows}", f"limit_s={limit_s}"],
           "cwd": "/workspace", "limit": limit_s + 900, "stall": 600}]
    for step in sch["required_checkpoints"]:
        s.append(ev(f"V3_s{sd}_c{step}", PROBE, "all", f"/vol/out/v3/probe/V3_s{sd}/ckpt-{step}", f"{run}/checkpoint-{step}",
                    limit=int(3 * probe_s)))
    s.append({"cmd": ["PY", "-I", "-B", f"{V3}/eval/select_ckpt_v3.py", "--probe-root", f"/vol/out/v3/probe/V3_s{sd}", "--run-dir", run,
                      "--out", selj, "--materialize", sel], "cwd": RD, "limit": 600, "stall": 300})
    s += [dict(growth(f"V3_s{sd}_A", "A", lay, adapter=f"LATEST:{sel}", out="/vol/out/v3/growth", limit=300), stall=240)
          for lay in ("challenge", "regular", "paraphrase")]
    s += [dict(cp(f"V3_s{sd}_A", "A", "dev", f"/vol/out/cp/V3_s{sd}_A_dev", adapter=f"LATEST:{sel}", limit=400), stall=240),
          dict(cp(f"V3_s{sd}_A", "A", "dev_para", f"/vol/out/cp/V3_s{sd}_A_para", adapter=f"LATEST:{sel}", limit=800), stall=240)]
    for f in FAMS:
        s.append(ev(f"V3_s{sd}_sel", OPEN[f], f, f"/vol/out/v3/open/V3_s{sd}", f"SELECTED:{selj}", limit=int(max(600, 3 * open_s[f]))))
    # G4 generation (the scorer, local, applies the REGRESS pre-stated reading: any primary V3-base upper bound < 0 blocks; missing fails)
    s.append({"cmd": ["PY", "-u", "-I", "-B", f"{V3}/eval/g4_regress_v3.py", "gen", "--label", f"V3_s{sd}", "--adapter", f"SELECTED:{selj}",
                      "--run-dir", run, "--out", f"/vol/out/v3/regress/V3_s{sd}", "--deadline-s", "2400"],
              "cwd": "/workspace", "limit": 2700, "stall": 600, "continue_on_error": True})

    refs = []
    for label, adapter in [("base", None)] + [(f"JM_s{x}", f"/vol/runs/JM_s{x}/checkpoint-334") for x in (20261202, 20261203, 20261204)]:
        for f in FAMS:
            refs.append(ev(label, OPEN[f], f, f"/vol/out/v3/open/{label}", adapter, limit=int(max(600, 3 * open_s[f]))))

    for spec in (s, refs):
        for it in spec:
            j = " ".join(it["cmd"])
            assert "final" not in j and "/sealed/" not in j, j

    # image files
    tr = json.loads(Path(f"{V3}/train/work/image_files_traced.json").read_text())
    traced, ep_inputs = (tr["files"], tr["episode_inputs"]) if isinstance(tr, dict) else (tr, [])
    code = [f"assay_lab/v3/{p}" for p in ("guard.py", "train/train_halo_v3.py", "train/schedule_v3.py", "eval/run_v3_eval.py",
                                          "eval/select_ckpt_v3.py", "eval/g4_regress_v3.py")]
    code += [str(p.relative_to(R)) for p in sorted(Path(V3, "envs").glob("*.py"))]
    frozen = ["assay_lab/modal/gen_regress.py"] + [f"assay_lab/regress/items/{b}.jsonl" for b in ("mmlu", "arc", "gsm8k", "ifeval")]
    datafiles = [str(Path(d).relative_to(R)) for d in data] + [str(Path(PROBE).relative_to(R))] + [str(Path(OPEN[f]).relative_to(R)) for f in FAMS]
    want = [t for t in traced if not t.startswith("day1_tests/") and t not in ep_inputs]
    extra = sorted(set(want + code + frozen + datafiles) - lab_files())
    assert not any("final" in x or "/sealed/" in x for x in extra), extra
    missing = [x for x in extra if not (Path(R) / x).is_file() or (Path(R) / x).stat().st_size == 0]

    ready = readiness(data, rows, open_n)
    ready["image_files"] = {"ok": not missing, "missing": missing}
    ready["trace_covers_open_sets"] = {"ok": all(str(Path(OPEN[f]).relative_to(R)) in ep_inputs for f in FAMS),
                                       "traced_episode_inputs": ep_inputs}
    est = {"preflight": 150, "train": est_train_s, "probes": round(5 * probe_s), "select": 30, "dev": DEV_S,
           "open": round(sum(open_s.values())), "g4_gen": G4_S}
    cont_s = sum(est.values())
    refs_s = round(4 * sum(open_s.values()))
    out = Path(f"{V3}/train")
    (out / f"spec_v3_s{sd}.json").write_text(json.dumps(s, indent=1))
    (out / "spec_v3_open_refs.json").write_text(json.dumps(refs, indent=1))
    (out / "extra_files_v3.txt").write_text(",".join(extra) + "\n")
    meta = {"tool": "mkspec_v3.py", "tool_sha256": sha(__file__), "date": subprocess.run(["date"], capture_output=True, text=True).stdout.strip(),
            "seed": sd, "data": {d: sha(d) for d in data}, "rows": rows, "schedule": sch, "max_length": MAXLEN,
            "tokens_per_pass": tokens_per_pass, "train_tok_per_s_assumed": round(JM_TOK_PER_S), "est_s": est, "est_container_s": cont_s,
            "est_container_h": round(cont_s / 3600, 2), "est_usd": round(cont_s / 3600 * H100_USD_PER_H, 2),
            "est_refs_job_s": refs_s, "est_refs_job_usd": round(refs_s / 3600 * H100_USD_PER_H, 2), "usd_per_h": H100_USD_PER_H,
            "train_limit_s": limit_s, "lab_v3_timeout_s": 28800, "open_episodes": open_n,
            "spec_sha256": sha(out / f"spec_v3_s{sd}.json"), "refs_spec_sha256": sha(out / "spec_v3_open_refs.json"),
            "extra_files_sha256": sha(out / "extra_files_v3.txt"), "g4_wrapper_sha256": sha(f"{V3}/eval/g4_regress_v3.py"),
            "ready": ready, "READY_TO_LAUNCH": all(v["ok"] for v in ready.values()),
            "not_ready_because": [k for k, v in ready.items() if not v["ok"]],
            "launch": f"EXTRA_FILES=$(cat {V3}/train/extra_files_v3.txt) APP=assay-lab-v3 modal run {V3}/train/lab_v3.py::job "
                      f"--label V3_s{sd} --spec {V3}/train/spec_v3_s{sd}.json   (NOT run by W8)",
            "steps": [" ".join(it["cmd"][:4]) + (" ... " + it["cmd"][-1] if len(it["cmd"]) > 4 else "") for it in s]}
    (out / f"spec_v3_s{sd}.meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("rows", "tokens_per_pass", "est_container_h", "est_usd", "est_refs_job_usd", "spec_sha256",
                                           "READY_TO_LAUNCH", "not_ready_because")}),
          json.dumps(sch), f"{len(s)} steps, {len(refs)} ref steps, {len(extra)} extra files", sep="\n")


if __name__ == "__main__":
    main()
