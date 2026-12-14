"""Derive all ten displayed score rows. Only published aggregate counts are needed."""
from fractions import Fraction
from pathlib import Path
import argparse
import json
import math

ROOT = Path(__file__).resolve().parent
COMPONENTS = (
    ("Growth, strict", "challenge", "strict", 67),
    ("Growth, verdict only", "challenge", "verdict_accuracy", 67),
    ("Regular layout, strict", "regular", "strict", 67),
    ("Regular layout, verdict only", "regular", "verdict_accuracy", 67),
    ("Cell Painting, strict pairs", "pairs", "strict", 192),
    ("Cell Painting, strict members", "pairs", "member_strict", 384),
    ("Cell Painting, verdict only", "pairs", "member_verdict_accuracy", 384),
)


def require(value, name):
    if not value:
        raise ValueError(name)


def conservative(x, y):
    unit = 10**6
    lo, hi = Fraction(math.floor(y*unit),unit), Fraction(math.ceil(x*unit),unit)
    return dict(baseline=float(hi), value=float(lo), baseline_fraction=str(x), value_fraction=str(y),
                difference_pp=round(100*float(y-x), 5))


def metrics(row):
    result = []
    for label, family, field, denom in COMPONENTS:
        q = row[family]
        k = q[field]
        require(type(k) is int and q["members" if denom == 384 else "n"] == denom and 0 <= k <= denom, label)
        result.append(k)
    a,b,c,d,e,f,g = result
    require(a <= b and c <= d and 2*e <= f <= min(192+e,g), "strict subset")
    for key in ("challenge", "regular", "pairs"):
        r = row[key]
        require(round(r["strict"]/r["n"], 4) == r["rate"], "reported component")
    require(round((row["challenge"]["rate"]+row["pairs"]["rate"])/2, 4)==row["primary"], "CLI score")
    return (Fraction(a,67)+Fraction(e,192))/2, result


def series(rows, name):
    require(name in ("V3C","V3D"), "adapter")
    require([(t["seed"],t["arm"]) for t in rows] == [(s,a) for s in (1,2,3) for a in ("base",name)], "paired order")
    arms = [list(map(metrics,rows[i::2])) for i in (0,1)]
    mean = conservative(*(sum(s for s,v in zs)/3 for zs in arms))
    points = [dict(label="Equal-weight primary, seed "+str(k+1), **conservative(x[0], y[0]))
              for k,(x,y) in enumerate(zip(*arms))]
    for i,(label, _, _, n) in enumerate(COMPONENTS):
        xs = [[values[i] for rate, values in r] for r in arms]
        p = conservative(*(Fraction(sum(a), n*3) for a in xs))
        points.append(dict(label=label, n=n, base_counts=xs[0], tuned_counts=xs[1], **p))
    require(len(points)==10,"number of components")
    for side in ("baseline","value"):
        a,b = (Fraction(points[i][side+"_fraction"]) for i in (3,7))
        require((a+b)/2 == Fraction(mean[side+"_fraction"]), "average of task means")
    return dict(model=name, mean=mean, points=points)


def observed(root):
    prior = json.loads((root.parent/"counts.json").read_bytes())
    previous = series(prior["runs"],"V3C")
    reference = json.loads((root.parent/"analysis.json").read_bytes())
    require(previous["mean"]==reference["mean"], "earlier mean")
    require(all(p["baseline_fraction"]==a["baseline_fraction"] and p["value_fraction"]==a["value_fraction"]
                for a,p in zip(reference["by_seed"], previous["points"][:3])), "earlier seeds")
    out = {"V3C":previous}
    final = root/"paired_final.json"
    if final.is_file():
        current = json.loads(final.read_bytes())
        require(current["split"]=="final" and current["data_files"]==prior["data_files"], "same seven data files")
        require(json.loads((root/"selection.json").read_bytes())["status"]=="propose V3D", "eligibility")
        out["V3D"] = series(current["runs"],"V3D")
    return out


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    records = observed(ROOT)
    if args.verify:
        require(records==json.loads((ROOT/"points.json").read_bytes()), "score mismatch")
        for key,item in records.items():
            print(key,"aggregate mean and ten rows verified",item["mean"])
    else:
        print(json.dumps(records,indent=2,sort_keys=True,allow_nan=False))
