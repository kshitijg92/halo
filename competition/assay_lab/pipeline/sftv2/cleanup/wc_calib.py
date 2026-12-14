"""sftv2 lane: the White Circle calibration verdict (PREREG.md section 9). Copied unchanged from rl_methods/rows_rl.py
(wc_calib_score, _ckey, rd) so this lane runs from its own folder. C1 specificity >= 0.80 on 40 clean teacher answers, C2 sensitivity
>= 0.60 on the same 40 with one value edited against its quote, C3 <= 4 unscored.
Usage: python3 -I -B wc_calib.py --calib wc/wc_calib.jsonl --scored SCORED.jsonl --out CALIB.json"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402


def rd(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def _ckey(prompt, completion):
    return json.dumps([prompt, completion], sort_keys=True, ensure_ascii=False)


def wc_calib_score(calib_path, scored_path, out):
    calib = rd(calib_path)
    ext = {}
    for r in rd(scored_path):
        for c, x in zip(r["completions"], r["rewards"]):
            ext[_ckey(r["prompt"], c)] = float(x)
    tally = {"clean": [0, 0], "edited": [0, 0]}
    unscored = 0
    for r in calib:
        for c, kind in zip(r["completions"], r["kinds"]):
            x = ext.get(_ckey(r["prompt"], c))
            if x is None:
                unscored += 1
                continue
            k = "clean" if kind == "clean" else "edited"
            tally[k][0] += (x == 1.0) if k == "clean" else (x < 1.0)
            tally[k][1] += 1
    spec = tally["clean"][0] / max(1, tally["clean"][1])
    sens = tally["edited"][0] / max(1, tally["edited"][1])
    rep = {"specificity_clean_not_flagged": round(spec, 4), "n_clean": tally["clean"][1], "sensitivity_edited_flagged": round(sens, 4),
           "n_edited": tally["edited"][1], "unscored": unscored,
           "gates": {"C1_specificity_ge_0.80": spec >= 0.80, "C2_sensitivity_ge_0.60": sens >= 0.60, "C3_unscored_le_4": unscored <= 4}}
    rep["CALIBRATION_PASS"] = all(rep["gates"].values())
    Path(out).write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True)
    ap.add_argument("--scored", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    wc_calib_score(a.calib, a.scored, a.out)
