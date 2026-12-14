"""W7 seal: writes v3/sealed/SHA256SUMS (sha256 of every sealed file) and v3/sealed/SEALED.stamp (JSON: `date`; per-file sha256, bytes
and episode counts by family x [set] x render x verdict; generator / renderer / W7 driver sha256s; interpreters; this run's sealed-access
log lines, counted; guard refusals, counted; the counts-only results of the sealed write, replay, ledger and overlap steps).
Runs inside guard.sealed_access over every file it opens under v3/sealed/. Prints counts and hashes only.

  python3 -I -B assay_lab/v3/eval/w7/stamp.py --runs <seal_runs.json> --checks <check_sealed_growth.json> ... --log-lines-before 14"""
import sys
sys.dont_write_bytecode = True
V3 = "/workspace/participant/halo-assay-investigator/assay_lab/v3"
sys.path.insert(0, V3)
import guard  # noqa: E402
guard.install()
import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

SEALED = Path(V3) / "sealed"
ROOT = Path(V3).parent.parent
CODE = ["growth/gen.py", "cp/gen.py", "cp/routes.py", "cp/frames_train.py", "v2/gen.py", "kill/gen.py", "kill/code/kgen.py", "wording/rerender.py",
        "wording/eval_retry.json", "eval/run_v3_eval.py", "guard.py", "gate/run_gates.py", "gate/common.py", "ledger/ledger.py"] + \
       [f"eval/w7/{p.name}" for p in sorted((Path(V3) / "eval/w7").glob("*.py"))]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--checks", nargs="+", required=True)
    ap.add_argument("--log-lines-before", type=int, required=True)
    ap.add_argument("--refusals-before", type=int, default=0)
    ap.add_argument("--version", type=int, default=1)
    ap.add_argument("--why", default=None, help="why this stamp version replaces the previous one")
    ap.add_argument("--previous-stamp-sha256", default=None)
    a = ap.parse_args()
    files = []
    for root, _, fs in os.walk(SEALED):
        for f in fs:
            p = Path(root) / f
            if p.name not in ("SHA256SUMS", "SEALED.stamp"):
                files.append(p)
    files.sort()
    out_sums, out_stamp = SEALED / "SHA256SUMS", SEALED / "SEALED.stamp"
    runs = json.loads(Path(a.runs).read_text())
    checks = {}
    for c in a.checks:
        d = json.loads(Path(c).read_text())
        checks[d["family"]] = d
    with guard.sealed_access([str(p) for p in files] + [str(out_sums), str(out_stamp)], "W7 seal step: SHA256SUMS + SEALED.stamp (counts and hashes only)"):
        log = Path(V3) / "gate/sealed_access.log"
        log_lines = sum(1 for l in log.read_text().splitlines() if l.strip())
        w7_lines = sum(1 for l in log.read_text().splitlines() if '"purpose": "W7 seal step' in l)
        ref = Path(V3) / "gate/guard_refusals.jsonl"
        refusals = sum(1 for l in ref.read_text().splitlines() if l.strip()) if ref.is_file() else 0
        per_file = {}
        for p in files:
            rel = str(p.relative_to(SEALED))
            raw = p.read_bytes()
            rec = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
            if p.suffix == ".jsonl" and not rel.startswith("cp_work/"):
                eps = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]
                c = defaultdict(lambda: defaultdict(Counter))
                for e in eps:
                    fam = e.get("family")
                    key = f"{fam}|{(e.get('axes') or {}).get('heldout_set') or '-'}|{e.get('render')}"
                    c[key][(e.get("axes") or {}).get("verdict")]["n"] += 1
                rec["episodes"] = len(eps)
                rec["splits"] = dict(Counter(e.get("split") for e in eps))
                rec["counts_family_set_render_verdict"] = {k: {v: n["n"] for v, n in sorted(vv.items())} for k, vv in sorted(c.items())}
                rec["generator_code_sha256"] = sorted({(e.get("generator") or {}).get("code_sha256") for e in eps} - {None})
            elif p.suffix == ".jsonl":
                rec["lines"] = sum(1 for l in raw.decode().splitlines() if l.strip())
            per_file[rel] = rec
        sums = "".join(f"{per_file[str(p.relative_to(SEALED))]['sha256']}  {p.relative_to(SEALED)}\n" for p in files)
        out_sums.write_text(sums)
        date = subprocess.run(["date"], capture_output=True, text=True).stdout.strip()
        stamp = {
            "stamp": "V3 sealed held-out sets (ho_sealed), written and stamped by W7. Never opened for reading except through "
                     "guard.sealed_access by the seal step and the single final run.",
            "date": date,
            "stamp_version": a.version, "why_this_version": a.why, "previous_stamp_sha256": a.previous_stamp_sha256,
            "sha256sums_file": "assay_lab/v3/sealed/SHA256SUMS", "sha256sums_sha256": hashlib.sha256(sums.encode()).hexdigest(),
            "n_files": len(files), "files": per_file,
            "eval_files": {f: f"rendered/{f}_ho_sealed.jsonl" for f in ("growth", "cp", "v2", "kill")},
            "cp_data_root": "assay_lab/v3/sealed/cp_work (items_v3hs / outputs_v3hs / v3hs cases; run_v3_eval --cp-data-root for the CP sealed eval)",
            "code_sha256": {c: sha(Path(V3) / c) for c in CODE},
            "interpreters": {
                "growth gen.py": "uv run --offline --no-project --with openpyxl==3.1.5 python -I -B (uv 0.10.4; ephemeral env over "
                                 "/workspace/participant/.local/share/uv/python/cpython-3.14.3-linux-x86_64-gnu, Python 3.14.3)",
                "cp seal_cp.py (cp/gen.py build)": "/workspace/participant/assay-agent-eval/.venv/bin/python -I -B (CPython 3.11.14)",
                "v2/kill seal_gen.py (their gen.py), replay_sealed.py, open-set run_v3_eval": "/workspace/participant/agentenv-posttraining-lab/.venv/bin/python -I -B (CPython 3.11.14)",
                "rerender_sealed.py (wording/rerender.py), check_sealed.py, stamp.py": "/usr/bin/python3 -I -B (CPython 3.12.3)"},
            "sealed_access_log": {"lines_before_this_run": a.log_lines_before, "lines_now_incl_this_stamp": log_lines,
                                  "lines_added_since_start": log_lines - a.log_lines_before, "lines_with_W7_seal_purpose": w7_lines,
                                  "lines_added_by_others_since_start": log_lines - a.log_lines_before - w7_lines},
            "guard_refusals_log": {"lines_before_this_run": a.refusals_before, "lines_now": refusals,
                                   "note": "3 refusals at 18:43:35 PST: shutil.rmtree opened the replay work directories sealed/replay_w7/{cp,v2,kill} "
                                           "(directory paths only; no file content read); fixed (os.unlink/os.rmdir) and the replays re-run"},
            "seal_runs": runs,
            "checks_counts_only": checks,
        }
        out_stamp.write_text(json.dumps(stamp, indent=1, ensure_ascii=False) + "\n")
        st = sha(out_stamp)
        sums_ok = all(per_file[str(p.relative_to(SEALED))]["sha256"] == sha(p) for p in files)
    print(json.dumps({"n_files": len(files), "sha256sums_sha256": stamp["sha256sums_sha256"], "sealed_stamp_sha256": st,
                      "episodes": {k: v.get("episodes") for k, v in per_file.items() if "episodes" in v},
                      "log_lines_w7": w7_lines, "log_lines_others_since_start": log_lines - a.log_lines_before - w7_lines, "refusals_now": refusals, "sums_recheck_ok": sums_ok}))


if __name__ == "__main__":
    main()
