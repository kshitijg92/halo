"""E2 summary (numbers only): per-seed and mean out_of_scope F1 (extract arm, key P, rule_m.decide; invalid = wrong), base vs ours,
every run listed, the one-time test result beside them. Reads fetched job summaries (fetch_evalrun.sh) and writes
evalrun/E2_RESULTS.json and evalrun/E2_RESULTS.md.
Rules (DEVIATION_E2_2026-12-08.md):
  - the mean is over seeds 1, 2, 3 only; ours at seed 20261214 is E1 and is listed apart, outside the mean;
  - a run counts as complete only if its status is ok, partial is false and n == 163 (every NC claim rebuilt). Failed, partial
    and not-run seeds are listed and kept out of the means; each mean shows its n;
  - re-runs: pass the re-run job dirs after the original (default: out/<role> then out/<role>_rerun*). For each seed the first
    complete run in that order is used; any other complete run of the same seed is listed as not used.
Usage: python3 -I -B summarise_e2.py [--ours DIR ...] [--base DIR ...] [--out-dir DIR]"""
import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

EV = Path(__file__).resolve().parent
SCORE = EV.parents[2] / "methods_train/test/SCORE_TEST.json"
MEAN_SEEDS = (1, 2, 3)
E1_SEED = 20261214
N_TOTAL = 163
RUN_KEYS = ("seed", "status", "exit_code", "f1", "f1_ci95", "tp", "fp", "fn", "invalid", "n", "partial", "nc_rebuilt",
            "nc_expected", "mean_new_tokens", "retries", "wall_s", "reason")


def default_dirs(role):
    d = [EV / "out" / role] + sorted(EV.glob(f"out/{role}_rerun*"))
    return [p for p in d if (p / "job_summary.json").is_file()]


def r4(x):
    return None if x is None else round(x, 4)


def stats(vals):
    if not vals:
        return {"n": 0, "mean_f1": None, "sd_f1": None, "min_f1": None, "max_f1": None}
    return {"n": len(vals), "mean_f1": r4(statistics.mean(vals)), "sd_f1": r4(statistics.stdev(vals)) if len(vals) > 1 else None,
            "min_f1": r4(min(vals)), "max_f1": r4(max(vals))}


def load_jobs(dirs, role):
    jobs = []
    for d in dirs:
        p = Path(d) / "job_summary.json"
        s = json.loads(p.read_text())
        if s.get("role") != role:
            raise SystemExit(f"{p}: role {s.get('role')!r}, expected {role!r}")
        jobs.append((p, s))
    return jobs


def collect(jobs, role):
    runs = []
    for p, s in jobs:
        for r in s.get("seeds", []):
            row = {"label": s["label"], "role": role, **{k: r.get(k) for k in RUN_KEYS}}
            row["complete"] = r.get("status") == "ok" and r.get("partial") is False and r.get("n") == N_TOTAL
            runs.append(row)
        for sd in s.get("seeds_requested", []):            # a job that died before writing a seed record still lists it
            if not any(r.get("seed") == sd for r in s.get("seeds", [])):
                runs.append({"label": s["label"], "role": role, "seed": sd, "status": "missing", "complete": False,
                             "reason": f"no seed record (job status {s.get('status')})"})
    used = {}
    for row in runs:
        key = row["seed"]
        if not row["complete"]:
            row["used"] = "no: " + ("incomplete (partial or n < 163)" if row.get("status") == "ok" else str(row.get("status")))
        elif key in used:
            row["used"] = f"no: duplicate complete run (seed {key} taken from {used[key]})"
        elif key in MEAN_SEEDS:
            used[key] = row["label"]
            row["used"] = "mean"
        elif key == E1_SEED and role == "ours":
            used[key] = row["label"]
            row["used"] = "E1"
        else:
            row["used"] = "no: seed outside the E2 mean"
    per_seed = {str(s): next((r["f1"] for r in runs if r["seed"] == s and r["used"] == "mean"), None) for s in MEAN_SEEDS}
    return runs, per_seed


def one_time():
    arms = json.loads(SCORE.read_text())["keys"]["P"]["arms"]
    out = {}
    for name in ("r3_extract", "base_on_extract"):
        a = arms[name]
        out[name] = {"f1": r4(a["f1"]), "f1_ci95": [a["f1_lo"], a["f1_hi"]], "tp": a["tp"], "fp": a["fp"], "fn": a["fn"],
                     "invalid": a["invalid"], "n": a["n"], "mean_new_tokens": a["mean_new_tokens"]}
    out["diff_r3_minus_base_on"] = r4(arms["r3_extract"]["f1"] - arms["base_on_extract"]["f1"])
    out["source"] = "methods_train/test/SCORE_TEST.json keys.P.arms (RESULTS_TEST.md)"
    return out


def fmt(x, nd=4):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    if isinstance(x, list):
        return "[" + ", ".join(fmt(v, nd) for v in x) + "]"
    return str(x)


def markdown(res):
    L = [f"# E2 results: out_of_scope F1, extract arm, key P (generated {res['generated_at']})", "",
         "Sources: " + ", ".join(f"`{i['path']}`" for i in res["inputs"]), "",
         "## Mean F1 over seeds 1, 2, 3", "", "| model | seed 1 | seed 2 | seed 3 | mean | sd | n |", "|---|---|---|---|---|---|---|"]
    for role, name in (("base", "base (Lightning bf16)"), ("ours", "ours (r3 checkpoint-66)")):
        m = res[role]
        L.append(f"| {name} | " + " | ".join(fmt(m["per_seed"][str(s)]) for s in MEAN_SEEDS)
                 + f" | {fmt(m['mean_f1'])} | {fmt(m['sd_f1'])} | {m['n']} |")
    L.append(f"| ours − base | | | | {fmt(res['diff_mean_f1_ours_minus_base'])} | | |")
    e1 = res["e1_ours_seed_20261214"]
    L += ["", "## E1: ours at seed 20261214 (outside the mean)", "", "| F1 | CI95 | tp | fp | fn | invalid | n |", "|---|---|---|---|---|---|---|",
          ("| " + " | ".join(fmt(e1.get(k)) for k in ("f1", "f1_ci95", "tp", "fp", "fn", "invalid", "n")) + " |") if e1 else "| — | | | | | | |"]
    o = res["one_time_test"]
    L += ["", "## One-time test (primary result, unchanged)", "", "| arm | F1 | CI95 | tp | fp | fn | invalid | n |", "|---|---|---|---|---|---|---|---|"]
    for k in ("r3_extract", "base_on_extract"):
        a = o[k]
        L.append(f"| {k} | " + " | ".join(fmt(a[x]) for x in ("f1", "f1_ci95", "tp", "fp", "fn", "invalid", "n")) + " |")
    L.append(f"| r3 − base_on | {fmt(o['diff_r3_minus_base_on'])} | | | | | | |")
    L += ["", "## Every run", "", "| label | role | seed | status | exit | F1 | CI95 | tp | fp | fn | invalid | n | NC rebuilt | mean tokens | retries | wall s | used |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["runs"]:
        nc = f"{fmt(r.get('nc_rebuilt'))}/{fmt(r.get('nc_expected'))}"
        L.append("| " + " | ".join([r["label"], r["role"], str(r["seed"]), str(r.get("status")), fmt(r.get("exit_code")), fmt(r.get("f1")),
                                     fmt(r.get("f1_ci95")), fmt(r.get("tp")), fmt(r.get("fp")), fmt(r.get("fn")), fmt(r.get("invalid")),
                                     fmt(r.get("n")), nc, fmt(r.get("mean_new_tokens"), 1), fmt(r.get("retries")), fmt(r.get("wall_s"), 1),
                                     r["used"]]) + " |")
    L += ["", "## Jobs", "", "| label | role | status | vLLM | parity match | wall s |", "|---|---|---|---|---|---|"]
    for j in res["jobs"]:
        L.append(f"| {j['label']} | {j['role']} | {j['status']} | {fmt(j['vllm'])} | {fmt(j['parity_match'])} | {fmt(j['wall_s'], 1)} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ours", nargs="+")
    ap.add_argument("--base", nargs="+")
    ap.add_argument("--out-dir", default=str(EV))
    a = ap.parse_args(argv)
    res = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "metric": "out_of_scope F1, extract arm, key P, 163 claims",
           "mean_seeds": list(MEAN_SEEDS), "complete_rule": "status ok, partial false, n == 163", "inputs": [], "jobs": [], "runs": []}
    for role in ("base", "ours"):
        dirs = getattr(a, role) or default_dirs(role)
        if not dirs:
            raise SystemExit(f"no job summary for {role}: run fetch_evalrun.sh first or pass --{role}")
        jobs = load_jobs(dirs, role)
        for p, s in jobs:
            for bad in (str(p),):
                if "final" in bad.lower() or "/sealed/" in bad:
                    raise SystemExit(f"refusing {bad}")
            res["inputs"].append({"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
            res["jobs"].append({"label": s["label"], "role": role, "status": s.get("status"), "wall_s": s.get("wall_s"),
                                "vllm": (s.get("server") or {}).get("version_endpoint") or s.get("vllm_package_version"),
                                "parity_match": (s.get("parity") or {}).get("match")})
        runs, per_seed = collect(jobs, role)
        res["runs"] += runs
        res[role] = {"per_seed": per_seed, **stats([v for v in per_seed.values() if v is not None])}
    mb, mo = res["base"]["mean_f1"], res["ours"]["mean_f1"]
    res["diff_mean_f1_ours_minus_base"] = r4(mo - mb) if mb is not None and mo is not None else None
    e1 = next((r for r in res["runs"] if r["role"] == "ours" and r["used"] == "E1"), None)
    res["e1_ours_seed_20261214"] = {k: e1.get(k) for k in ("label", "f1", "f1_ci95", "tp", "fp", "fn", "invalid", "n")} if e1 else None
    res["one_time_test"] = one_time()
    out = Path(a.out_dir)
    (out / "E2_RESULTS.json").write_text(json.dumps(res, indent=1) + "\n")
    (out / "E2_RESULTS.md").write_text(markdown(res))
    print(json.dumps({"base_mean": mb, "ours_mean": mo, "diff": res["diff_mean_f1_ours_minus_base"], "n_base": res["base"]["n"],
                      "n_ours": res["ours"]["n"], "out": str(out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
