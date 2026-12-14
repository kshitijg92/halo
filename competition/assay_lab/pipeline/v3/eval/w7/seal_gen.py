"""W7 seal step for the v2 and kill generators, whose ho_sealed write uses a plain open(--out) (the guard would refuse it).
Runs the builder's own gen.py unchanged, as __main__ (runpy, sys.path[0] = its folder, as the CLI would), inside
guard.sealed_access([--out (+ --out.meta.json for kill)]). The generator's stdout/stderr are captured, never echoed; this prints counts
and hashes only, and exception class names only.

  ~/agentenv-posttraining-lab/.venv/bin/python -I -B assay_lab/v3/eval/w7/seal_gen.py v2   --out assay_lab/v3/sealed/v2_ho_sealed.jsonl
  ~/agentenv-posttraining-lab/.venv/bin/python -I -B assay_lab/v3/eval/w7/seal_gen.py kill --out assay_lab/v3/sealed/kill_ho_sealed.jsonl
  --split ho_open --out <scratch path> : rehearsal on open data (no sealed_access needed, output compared with the builder's file)."""
import sys
sys.dont_write_bytecode = True
V3 = "/workspace/participant/halo-assay-investigator/assay_lab/v3"
sys.path.insert(0, V3)
import guard  # noqa: E402
guard.install()
sys.path.insert(0, V3 + "/eval/w7")
import argparse  # noqa: E402
import contextlib  # noqa: E402
import json  # noqa: E402
import runpy  # noqa: E402
from pathlib import Path  # noqa: E402

import sealio as S  # noqa: E402

GEN = {"v2": Path(V3) / "v2/gen.py", "kill": Path(V3) / "kill/gen.py"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("family", choices=sorted(GEN))
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="ho_sealed", choices=["ho_sealed", "ho_open"])
    a = ap.parse_args()
    out = Path(a.out).resolve()
    sealed = a.split == "ho_sealed"
    if sealed:
        assert str(out).startswith(V3 + "/sealed/"), "sealed output must be under v3/sealed/"
    paths = [str(out)] + ([str(out) + ".meta.json"] if a.family == "kill" else [])
    gen = GEN[a.family]

    def run():
        sys.argv = [str(gen), "--split", a.split, "--out", str(out)]
        sys.path[0] = str(gen.parent)
        runpy.run_path(str(gen), run_name="__main__")

    ctx = guard.sealed_access(paths, f"W7 seal step: {a.family} ho_sealed write via its gen.py (counts only)") if sealed \
        else contextlib.nullcontext()
    with ctx:
        ok, exc, _, so, n_err = S.quiet(run)
        res = {"family": a.family, "split": a.split, "ok": ok, "exception": exc, "stderr_lines": n_err}
        d = S.last_json(so) or {}
        res.update(S.nums(d, ["episodes", "seed", "max_exact_tokens", "max_row_tokens_exact", "replaced_over_length_candidates",
                              "seconds", "runtime_s", "sha256", "code_sha256", "length_gate"]))
        sh = d.get("shortfall")
        res["shortfall_total"] = sum(sh.values()) if isinstance(sh, dict) else sh if isinstance(sh, int) else None
        if out.is_file():
            res["file_sha256"] = S.sha(out)
            res["file_lines"] = sum(1 for _ in open(out))
    print(json.dumps(res))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
