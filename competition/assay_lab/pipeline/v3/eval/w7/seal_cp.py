"""W7 seal step for CP. W3's gen.py has no non-dry ho_sealed CLI path (main() refuses it), and build(dry=False) writes the env's
items/outputs/case files into WORK = v3/cp/work. This driver imports gen.py unchanged and redirects its two data-root globals
(gen.WORK, and gen.FE.CP, the frozen env's data root that file_env reads back) to a root under v3/sealed/, then calls
gen.build(split, DEFAULT_SEED[split], dry=False, quiet=True) inside guard.sealed_access([the 4 env files + --out]) and writes the episodes
exactly as main() does (json.dumps(e, ensure_ascii=False) per line). No build_report is written (main() would put it in cp/).
Prints counts and hashes only; exception class names only.

  /workspace/participant/assay-agent-eval/.venv/bin/python -I -B assay_lab/v3/eval/w7/seal_cp.py --root assay_lab/v3/sealed/cp_work \
      --out assay_lab/v3/sealed/cp_ho_sealed.jsonl
  --split ho_open --root <scratch>/work --out <scratch>/ho_open.jsonl : rehearsal (must reproduce cp/ho_open.jsonl and cp/work/*v3ho*)."""
import sys
sys.dont_write_bytecode = True
V3 = "/workspace/participant/halo-assay-investigator/assay_lab/v3"
sys.path.insert(0, V3)
import guard  # noqa: E402
guard.install()
sys.path.insert(0, V3 + "/eval/w7")
import argparse  # noqa: E402
import contextlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import sealio as S  # noqa: E402


def env_files(root, prefix):
    return [root / f"data/items_{prefix}.jsonl", root / f"data/outputs_{prefix}.json",
            root / f"cases/{prefix}_public.jsonl", root / f"cases/{prefix}_hidden.jsonl"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="ho_sealed", choices=["ho_sealed", "ho_open"])
    a = ap.parse_args()
    root, out = Path(a.root).resolve(), Path(a.out).resolve()
    sealed = a.split == "ho_sealed"
    if sealed:
        assert str(root).startswith(V3 + "/sealed/") and str(out).startswith(V3 + "/sealed/"), "sealed outputs go under v3/sealed/"
    res = {"split": a.split}

    def load_gen():
        spec = importlib.util.spec_from_file_location("w7_cp_gen", Path(V3) / "cp/gen.py")
        G = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(G)
        return G
    ok, exc, G, _, n_err = S.quiet(load_gen)
    if not ok:
        print(json.dumps(dict(res, ok=False, stage="import", exception=exc)))
        return 1
    prefix = G.PREFIX[a.split]
    files = env_files(root, prefix)
    assert Path(G.WORK).resolve() == Path(V3, "cp/work").resolve() and Path(G.FE.CP).resolve() == Path(V3, "cp/work").resolve()
    G.WORK = root
    G.FE.CP = root
    G.FE._items.cache_clear(); G.FE._outputs.cache_clear(); G.FE._jsonl.cache_clear()
    seed = G.DEFAULT_SEED[a.split]
    ctx = guard.sealed_access([str(p) for p in files] + [str(out)], "W7 seal step: cp ho_sealed write (gen.build, data root under sealed/; counts only)") \
        if sealed else contextlib.nullcontext()
    with ctx:
        def run():
            eps, ents, rep, items, outs = G.build(a.split, seed, False, True)
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w") as f:
                for e in eps:
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
            return eps, rep
        ok, exc, rv, _, n_err = S.quiet(run)
        res.update(ok=ok, exception=exc, stderr_lines=n_err, seed=seed, data_root_redirected=True)
        if ok:
            eps, rep = rv
            res.update({"episodes": len(eps), "pairs_built": rep["pairs_built"], "pairs_kept": rep["pairs_kept"],
                        "strict": rep["oracle_strict"] if isinstance(rep["oracle_strict"], (int, float)) else
                        [int(x) for x in str(rep["oracle_strict"]).split("/")],
                        "ledger_violations": len(rep["ledger_violations"]) if isinstance(rep["ledger_violations"], list) else rep["ledger_violations"],
                        "validator_invalid": len(rep["validator_invalid"]) if isinstance(rep["validator_invalid"], list) else rep["validator_invalid"],
                        "compound_partition_violations": len(rep["compound_partition_violations"]) if isinstance(rep["compound_partition_violations"], list)
                        else rep["compound_partition_violations"],
                        "verdict": dict(sorted(Counter(e["axes"]["verdict"] for e in eps).items())),
                        "pairs_kept_per_fm": dict(sorted(Counter(e["axes"]["fm"] for e in eps).items())),
                        "shortfall_entries": len(rep["shortfall"])})
        res["files"] = {p.name if not sealed else f"env_file_{i}": S.sha(p) for i, p in enumerate(files) if p.is_file()}
        if out.is_file():
            res["out_sha256"] = S.sha(out)
    print(json.dumps(res))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
