"""Full reference panel driver (Claude, 2026-12-05). Called by panel_modal.py::panel; never run by the lane that wrote it.

Refuses to start unless the coordinator's hash file (default PREREG_BASETEN_PANEL.sha256 in this folder) exists and every file it lists
still matches, and it lists a PREREG_*.md and the panel code. Then, per model in parallel (Baseten rate limits are per model), the sets
run in ORDER, each through the frozen loop named in SETS; one Baseten ledger with the $70.00 hard stop covers the whole panel (the
smoke's spend is already in it). A budget stop ends every model's run: finished chunks / sets stand, the interrupted set is reported
partial (budget-stopped chunk quarantined), nothing is re-run. An infrastructure failure (InfraFailure, crash) stops that model; a rerun
of the same command resumes from finished chunks and the request cache.
Outputs: out/<run_id>/<model>/..., out/<run_id>/PANEL_STATUS.json.
"""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_v3_api as R  # noqa: E402
import run_dev_api as D  # noqa: E402
import apigen  # noqa: E402
import providers as PV  # noqa: E402
from ledger import Ledger  # noqa: E402

V3 = Path("/workspace/participant/halo-assay-investigator/assay_lab/v3")
SETS = {
    "growth_dev": {"kind": "dev_growth", "expect": 56},
    "cp_dev": {"kind": "dev_cp", "expect": 160},  # pairs (320 members)
    "ghi": {"kind": "v3", "path": V3 / "indep/growth_indep.jsonl", "family": "growth", "render": "indep_wording", "expect": 288},
    "open_kill": {"kind": "v3", "path": V3 / "eval/open/kill.jsonl", "family": "kill", "render": "eval_wording", "expect": 100},
    "open_v2": {"kind": "v3", "path": V3 / "eval/open/v2.jsonl", "family": "v2", "render": "eval_wording", "expect": 525},
}
ORDER = ("growth_dev", "cp_dev", "ghi", "open_kill", "open_v2")
CODE = ("providers.py", "ledger.py", "apigen.py", "run_v3_api.py", "run_dev_api.py", "panel.py", "panel_modal.py")


def date():
    return subprocess.run(["date"], capture_output=True, text=True).stdout.strip()


def run_one(name, client, outdir, label):
    s = SETS[name]
    if s["kind"] == "dev_growth":
        return D.run_growth_layout(client, D.dev_growth_path(), outdir, label, set_name=name, expect_n=s["expect"])
    if s["kind"] == "dev_cp":
        root, public, hidden = D.dev_cp_paths()
        return D.run_cp_set(client, root, public, hidden, "dev", outdir, label, set_name=name, expect_pairs=s["expect"])
    return R.run_set(name, s["path"], s["family"], client, outdir, label, render=s["render"], expect_n=s["expect"])


def check_hash_file(hf):
    hf = HERE / hf
    if not hf.is_file():
        raise SystemExit(f"refusing to launch: {hf.name} not found (the coordinator hashes the pre-registration first)")
    listed = {}
    for line in hf.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and len(parts[0]) == 64:
            listed[parts[1]] = parts[0]
    bad = [f for f, want in listed.items() if hashlib.sha256((HERE / f).read_bytes()).hexdigest() != want]
    if bad:
        raise SystemExit(f"refusing to launch: changed since hashing: {bad}")
    if not any(f.startswith("PREREG_") and f.endswith(".md") for f in listed) or not set(CODE) <= set(listed):
        raise SystemExit(f"refusing to launch: {hf.name} must list a PREREG_*.md and {CODE}")
    return listed


def main(transport, run_id, models, sets="", max_inflight=48, prereg_hash_file="PREREG_BASETEN_PANEL.sha256"):
    listed = check_hash_file(prereg_hash_file)
    names = [x for x in sets.split(",") if x] or list(ORDER)
    assert all(n in SETS for n in names), names
    names = [n for n in ORDER if n in names]
    for k in models:
        assert k in PV.PANEL, f"{k} is not a panel model"
    out = R.check_path(HERE / "out" / run_id)
    out.mkdir(parents=True, exist_ok=True)
    ledger = Ledger("baseten", PV.PROVIDERS["baseten"], PV.PROVIDERS["baseten"]["hard_stop_usd"])
    overrides = {}
    if (HERE / "panel_overrides.json").is_file():  # request changes (e.g. drop seed) only if hashed with the pre-registration
        if "panel_overrides.json" not in listed:
            raise SystemExit("refusing to launch: panel_overrides.json exists but is not in the hash file")
        overrides = json.loads((HERE / "panel_overrides.json").read_text())
    status = {"run_id": run_id, "start": date(), "hash_file": prereg_hash_file, "hashed_files": listed, "models": models, "sets": names,
              "overrides": overrides, "ledger_at_start": ledger.spent(), "per_model": {}}

    def write_status():
        status["ledger_now"] = ledger.spent()
        (out / "PANEL_STATUS.json").write_text(json.dumps(status, indent=1, default=str))

    def work(k):
        m = PV.model(k)
        c = apigen.Client(k, m, PV.PROVIDERS[m["provider"]], transport, ledger, run_id, PV.DECODING, max_inflight=max_inflight,
                          overrides=overrides.get(k))
        st = status["per_model"].setdefault(k, {"sets": {}})
        for n in names:
            if c.stopped:
                st["sets"][n] = "not run: budget stop"
                continue
            t0 = time.time()
            try:
                s = run_one(n, c, out / k, k)
                st["sets"][n] = {"n": s.get("n"), "partial": s.get("partial"), "strict": s.get("strict"), "usd": s["api"]["usd"],
                                 "minutes": round((time.time() - t0) / 60, 1)}
            except Exception as e:  # infrastructure failure: stop this model; rerun resumes
                st["sets"][n] = f"FAILED: {type(e).__name__}: {str(e)[:500]}"
                st["traceback"] = traceback.format_exc()[-3000:]
                break
            finally:
                st["client_stats"] = c.stats
                st["pacer"] = {"rpm": c.pacer.rpm, "tpm": c.pacer.tpm, "limits_seen": c.pacer.limits_seen, "penalties": c.pacer.penalties}
                write_status()
        st["budget_stop"] = c.stopped

    write_status()
    th = [threading.Thread(target=work, args=(k,)) for k in models]
    for t in th:
        t.start()
    for t in th:
        t.join()
    status["end"] = date()
    write_status()
    print(json.dumps({"ledger": status["ledger_now"], "per_model": {k: v["sets"] for k, v in status["per_model"].items()}}, indent=1))
