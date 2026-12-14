"""Run eval/gen_tooluse_v3t.py or eval/analyze_tooluse_v3t.py, both hashed in PREREG_V3T.sha256 and imported UNCHANGED, under another
V3T label (AMENDMENT_V3T_A1 §A1.3: seed 2 = V3T_s20261203). Those two scripts name the V3T arm by a module constant (V3T_LABEL /
V3T = "V3T_s20261202"); this wrapper loads the pinned file, sets that constant (and the model lists derived from it) to --v3t-label,
and calls the script's own main / analyze_set with the remaining arguments, parsed exactly as the script's __main__ parses them.
Nothing else changes: same pins, renders, batch plans, adapter checks (the last-checkpoint check reads <v3t-run-dir>_meta), statistics.
The original script's path is the third argument, so the eval spec names gen_tooluse_v3t.py literally (ship_rule_v3t.py's check (d)
looks for it).
Usage: python -u -I -B relabel_v3t.py --v3t-label V3T_s20261203 <...>/eval/gen_tooluse_v3t.py --out DIR --sets main,holdout
                                        --models base,V3T_s20261203 --v3t-run-dir /vol/runs/V3T_s20261203 --v3t-step 2622 [--deadline-s 1500]
       python -I -B relabel_v3t.py --v3t-label V3T_s20261203 <...>/eval/analyze_tooluse_v3t.py --raw DIR --run TAG [--set both]
                                        [--v3t-adapter PATH] [--out-dir DIR]"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
PINS = {"gen_tooluse_v3t.py": "26f20edc115149f829bf448ddd3fc9d363eb79244897947d571e475a15f418ec",
        "analyze_tooluse_v3t.py": "cade01b108991f1d0a48488244f25d4ee6e82f3e866174b482b351090020f8be"}
S1 = "V3T_s20261202"


def load_pinned(script):
    p = Path(script).resolve()
    assert p.parent == HERE and p.name in PINS, f"not a pinned eval script: {p}"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == PINS[p.name], f"{p.name} sha256 changed"
    sys.path.insert(0, str(HERE))
    spec = importlib.util.spec_from_file_location(p.stem, str(p))
    m = importlib.util.module_from_spec(spec)
    sys.modules[p.stem] = m
    spec.loader.exec_module(m)
    return m


def relabel_gen(G, label):
    assert G.V3T_LABEL == S1
    G.V3T_LABEL = label
    G.DEFAULT_MODELS = ["base", label, G.V3_LABEL]
    return G


def relabel_analyze(A, label):
    assert A.V3T == S1
    A.V3T = label
    A.MODELS = ["base", A.V3, label]
    A.COMPARISONS = [(n, label if a == S1 else a, label if b == S1 else b, k) for n, a, b, k in A.COMPARISONS]
    return A


def main():
    assert "final" not in " ".join(sys.argv) and "/sealed/" not in " ".join(sys.argv)
    assert len(sys.argv) >= 4 and sys.argv[1] == "--v3t-label", __doc__
    label, script, rest = sys.argv[2], sys.argv[3], sys.argv[4:]
    assert re.fullmatch(r"V3T_s\d{8}", label) and label != S1, label
    name = Path(script).name
    m = load_pinned(script)
    print("RELABEL", json.dumps({"script": name, "sha256": PINS[name], "v3t_label": label,
                                 "wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}), flush=True)
    if name == "gen_tooluse_v3t.py":
        G = relabel_gen(m, label)
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        ap.add_argument("--sets", default="main,holdout")
        ap.add_argument("--models", default=",".join(G.DEFAULT_MODELS))
        ap.add_argument("--v3t-run-dir", required=True)
        ap.add_argument("--v3t-step", type=int, required=True)
        ap.add_argument("--deadline-s", type=int, default=1500)
        a = ap.parse_args(rest)
        assert Path(a.v3t_run_dir).name == label, (a.v3t_run_dir, label)
        G.main(a)
    else:
        A = relabel_analyze(m, label)
        ap = argparse.ArgumentParser()
        ap.add_argument("--raw", required=True)
        ap.add_argument("--run", required=True)
        ap.add_argument("--set", default="both", choices=["main", "holdout", "both"])
        ap.add_argument("--v3t-adapter")
        ap.add_argument("--out-dir", default=str(HERE / "analysis"))
        a = ap.parse_args(rest)
        od = Path(a.out_dir)
        od.mkdir(parents=True, exist_ok=True)
        for s in (["main", "holdout"] if a.set == "both" else [a.set]):
            o = A.analyze_set(a.raw, s, a.run, a.v3t_adapter)
            o["relabel"] = {"v3t_label": label, "wrapper": str(Path(__file__).resolve())}
            (od / f"analysis_{a.run}_{s}.json").write_text(json.dumps(o, indent=1) + "\n")
            (od / f"analysis_{a.run}_{s}.md").write_text(A.markdown(o))
            print(A.markdown(o))


if __name__ == "__main__":
    main()
