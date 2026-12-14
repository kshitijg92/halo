"""Run tooluse_fix/eval/gen_tooluse_v3t.py or analyze_tooluse_v3t.py (hashed in PREREG_V3T.sha256, imported UNCHANGED) under the V3Tc
label, through tooluse_fix/eval/relabel_v3t.py (sha-pinned, imported UNCHANGED: its load_pinned / relabel_gen / relabel_analyze).
Why a new entry point: relabel_v3t.main() accepts only labels matching V3T_s\\d{8}, so "V3Tc_s20261202" would be refused in the container.
This main() is relabel_v3t.main() with that one assertion changed to V3Tc_s\\d{8}; the argument parsing and calls are the same.
The pinned script's path is still passed literally (gen_tooluse_v3t.py appears in the eval spec, which ship_rule_v3t.py's check (d) reads),
and load_pinned still requires it to sit in tooluse_fix/eval/ with its PREREG sha.
Usage: python -u -I -B relabel_v3tc.py --v3t-label V3Tc_s20261202 <...>/tooluse_fix/eval/gen_tooluse_v3t.py --out DIR --sets main,holdout
                                         --models base,V3Tc_s20261202 --v3t-run-dir /vol/runs/V3Tc_s20261202 --v3t-step N [--deadline-s 1500]
       python -I -B relabel_v3tc.py --v3t-label V3Tc_s20261202 <...>/tooluse_fix/eval/analyze_tooluse_v3t.py --raw DIR --run TAG
                                         [--set both] [--v3t-adapter PATH] [--out-dir DIR]"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

TF_EVAL = Path("/workspace/participant/halo-assay-investigator/assay_lab/v3/tooluse_fix/eval")
RELABEL, RELABEL_SHA = TF_EVAL / "relabel_v3t.py", "e90b49db89aeae4de86f84239171099fa2de7bc15f85aa46c3ce9c8aeb5b6979"


def load_relabel():
    assert hashlib.sha256(RELABEL.read_bytes()).hexdigest() == RELABEL_SHA, "relabel_v3t.py sha256 changed"
    spec = importlib.util.spec_from_file_location("relabel_v3t", str(RELABEL))
    m = importlib.util.module_from_spec(spec)
    sys.modules["relabel_v3t"] = m
    spec.loader.exec_module(m)
    return m


def main():
    assert "final" not in " ".join(sys.argv) and "/sealed/" not in " ".join(sys.argv)
    assert len(sys.argv) >= 4 and sys.argv[1] == "--v3t-label", __doc__
    label, script, rest = sys.argv[2], sys.argv[3], sys.argv[4:]
    assert re.fullmatch(r"V3Tc_s\d{8}", label), label
    RL = load_relabel()
    name = Path(script).name
    m = RL.load_pinned(script)
    print("RELABEL", json.dumps({"script": name, "sha256": RL.PINS[name], "v3t_label": label, "relabel_v3t_sha256": RELABEL_SHA,
                                 "wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}), flush=True)
    if name == "gen_tooluse_v3t.py":
        G = RL.relabel_gen(m, label)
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
        A = RL.relabel_analyze(m, label)
        ap = argparse.ArgumentParser()
        ap.add_argument("--raw", required=True)
        ap.add_argument("--run", required=True)
        ap.add_argument("--set", default="both", choices=["main", "holdout", "both"])
        ap.add_argument("--v3t-adapter")
        ap.add_argument("--out-dir", required=True)
        a = ap.parse_args(rest)
        od = Path(a.out_dir)
        od.mkdir(parents=True, exist_ok=True)
        for s in (["main", "holdout"] if a.set == "both" else [a.set]):
            o = A.analyze_set(a.raw, s, a.run, a.v3t_adapter)
            o["relabel"] = {"v3t_label": label, "wrapper": str(Path(__file__).resolve()), "relabel_v3t": str(RELABEL)}
            (od / f"analysis_{a.run}_{s}.json").write_text(json.dumps(o, indent=1) + "\n")
            (od / f"analysis_{a.run}_{s}.md").write_text(A.markdown(o))
            print(A.markdown(o))


if __name__ == "__main__":
    main()
