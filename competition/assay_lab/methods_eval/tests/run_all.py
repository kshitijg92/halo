"""Run every offline check of the package (owner's machine; CPU; no network). Prints one JSON line; exit 0 iff all pass.
  vendor_check     build_vendor.py --check (vendored copies == repo originals)
  data_check       build_eval_data.py --check-only (checks A-G, nothing written)
  units            tests/test_units.py
  server_parity    tests/test_server_parity.py (fake tokenizer; the real-tokenizer part runs only where transformers imports)
  nc_fetched_xml   rebuild_nc.py on the XML fetched from Europe PMC on Dec 8 (_local_do_not_ship/nc_live1/nc_xml), if present
  dry_run          tests/dry_run.py (r3 and base replays, failure path)
  judge_path       tests/judge_path.py (the documented command only, data from a fake HF endpoint, NC from a fake Europe PMC,
                   repo reads outside eval_pkg/ refused; rerun into the same --out)
Usage: python3 -I -B tests/run_all.py"""
import json
import subprocess
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
PY = [sys.executable, "-I", "-B"]
FETCHED = PKG / "_local_do_not_ship/nc_live1/nc_xml"
STEPS = [("vendor_check", [str(PKG / "build_vendor.py"), "--check"]),
         ("data_check", [str(PKG / "build_eval_data.py"), "--check-only"]),
         ("units", [str(PKG / "tests/test_units.py")]),
         ("server_parity", [str(PKG / "tests/test_server_parity.py")])]
if FETCHED.is_dir():
    STEPS.append(("nc_fetched_xml", [str(PKG / "rebuild_nc.py"), "--data", str(PKG / "data"), "--out",
                                     str(PKG / "_local_do_not_ship/nc_fetched_recheck"), "--xml-dir", str(FETCHED)]))
STEPS.append(("dry_run", [str(PKG / "tests/dry_run.py")]))
if FETCHED.is_dir():
    STEPS.append(("judge_path", [str(PKG / "tests/judge_path.py")]))


def main():
    out, ok = {}, True
    for name, cmd in STEPS:
        r = subprocess.run(PY + cmd, capture_output=True, text=True, timeout=3600)
        last = (r.stdout.strip().splitlines() or [""])[-1]
        good = r.returncode == 0
        if name == "nc_fetched_xml":
            good = good and json.loads(last).get("nc_reproduced") == 23
        out[name] = {"pass": good, "last_line": last[:300]}
        if not good:
            out[name]["stderr_tail"] = r.stderr[-800:]
        ok &= good
    print(json.dumps({"all_pass": ok, **{k: v["pass"] for k, v in out.items()}}))
    (PKG / "tests/RUN_ALL_RESULT.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
