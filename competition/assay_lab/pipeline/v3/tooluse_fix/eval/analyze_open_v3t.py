"""Open kill, open v2 and CP-open: V3T seed 1 against V3 and base (AMENDMENT_V3T_A1 §A1.4; descriptive; local, CPU, numpy: the
agentenv venv). Written before any V3T output on these sets existed; tested on synthetic files only (eval/tests/test_analyze_open_v3t.py).
Statistic: ship_rule_v3.py (sha 13f1a16d..., imported unchanged; it installs the V3 path guard) compare() / paired_cluster_bootstrap():
B = 10,000, a fresh numpy.random.default_rng(20261204) per comparison, criterion 'descriptive'. Records: the eval_wording render only.
Clusters: V3's, i.e. assay_lab/v3/envs/_common.py cluster_id(episode) (sha 25e355e4...) on the pinned episode file, the id run_v3_eval.py
writes into every record and uses for its own cluster bootstrap; each record's cluster, heldout_set, episode_id and family must agree
with the episode file. Expected eval_wording shape: kill 100 episodes / 21 clusters, v2 525 / 61, cp 300 / 3 (CP-open's interval
rests on 3 clusters and is coarse).
Comparators: the six files pinned in A1.4. Each file's sha256 is checked on the bytes read, before parsing; a mismatch makes that arm
unavailable (no number is computed against it) and the run exit non-zero. Every arm must hold the full expected eval_wording set (no
partial-set fallback). V3T's summary must name label V3T_s20261202, the family, the pinned episode file and the adapter
/vol/runs/V3T_s20261202/checkpoint-2622. A family that fails closed does not block the other two.
Reported per family: each arm's strict / n and rate (interval: the same function against an all-zero arm), V3T - V3 and V3T - base on
the whole set and per held-out cell (axes.heldout_set; a cell with one cluster gets a point estimate), train_wording counts.
Usage: python -I -B eval/analyze_open_v3t.py --v3t-dir DIR --out OPEN_V3T.json [--v3-dir D] [--base-dir D]  (defaults: A1.4's paths)"""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path("/workspace/participant/halo-assay-investigator")
V3 = ROOT / "assay_lab/v3"
SR_SHA = "13f1a16d42f2fff2bbbd52eb7e046eeb6bedf1bac32da7dbbc2346d7f3803789"
COMMON_SHA = "25e355e403d9a8c50807aa76e1bac126ac8937b171198a3ad06119538544935f"
assert hashlib.sha256((V3 / "eval/ship_rule_v3.py").read_bytes()).hexdigest() == SR_SHA, "ship_rule_v3.py sha256"
assert hashlib.sha256((V3 / "envs/_common.py").read_bytes()).hexdigest() == COMMON_SHA, "envs/_common.py sha256"
sys.path.insert(0, str(V3 / "eval"))
import ship_rule_v3 as SR  # noqa: E402  (statistic; installs the V3 path guard)
sys.path.insert(0, str(V3 / "envs"))
import _common as C  # noqa: E402  (cluster_id)
import guard  # noqa: E402  (already installed by ship_rule_v3)

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402

Closed = SR.Closed
FAMILIES = ("kill", "v2", "cp")
EPISODES = {"kill": (V3 / "eval/open/kill.jsonl", "825533e7ae0f6f2ec7ada3e4a70577ec386b24497bedff344e10f1cce8f4044c"),
            "v2": (V3 / "eval/open/v2.jsonl", "13a5a2f3f4b5a3cd63f36a26039d0fb145b8bc0f51f6ae72dedab3dc666fcbe3"),
            "cp": (V3 / "eval/open/cp.jsonl", "3aa00e7f47a532788ac9d70323c2f1fa577f596f469f9862e36de0f076e97b95")}
SHAPE = {"kill": (100, 21), "v2": (525, 61), "cp": (300, 3)}
RENDER = "eval_wording"
V3T_LABEL, V3T_CKPT = "V3T_s20261202", "/vol/runs/V3T_s20261202/checkpoint-2622"
V3_DIR, V3_LABEL = V3 / "results/open/V3_s20261202", "V3_s20261202_sel"
BASE_DIR, BASE_LABEL = V3 / "results/open/base", "base"
COMPARATOR_PINS = {  # AMENDMENT_V3T_A1 §A1.4, hashed Sun Dec 6 01:09:16 PST 2026
    ("V3", "kill"): "42279a29250c9cdce37b867d6f618bb31bfcf3ae8739872150d1feb3de542155",
    ("V3", "v2"): "009f8842770266b8893952f87eada42c0eb9cd8205cb5ed689799200e38b7143",
    ("V3", "cp"): "5e743f1e8bb54bf56725e55db8a9029fb5771753929924836cf85cc5bf8bb38d",
    ("base", "kill"): "61c90c0ee6f25e0b08bb4a1e3ae29811768630b1cad8ff26cfa4f066ef31c2c4",
    ("base", "v2"): "ddd54aec0c0231c0874cc7486d8e9ea8de06c073753c52c8c6c856935e1672c9",
    ("base", "cp"): "38c9a8c19755baa571289b3bc6a4ebe26246ff2b86e7848c83b02c7ba1ac9ee8"}


def why(e):
    return str(e) if isinstance(e, Closed) else f"unexpected error {e!r}"


def expect_of(fam, seen):
    """{case_id: (heldout_set, cluster_id, episode_id)} for the eval_wording render of the pinned episode file."""
    p, pin = EPISODES[fam]
    data = SR.read_file(p, seen)
    if hashlib.sha256(data).hexdigest() != pin:
        raise Closed(f"{p}: sha256 != pinned {pin}")
    exp = {}
    for x in data.decode().split("\n"):
        if not x.strip():
            continue
        e = json.loads(x)
        if e.get("render") != RENDER:
            continue
        if e.get("family") != fam:
            raise Closed(f"{p}: family {e.get('family')!r} != {fam!r}")
        c = e["public"]["case_id"]
        if c in exp:
            raise Closed(f"{p}: duplicate eval_wording case {c}")
        exp[c] = ((e.get("axes") or {}).get("heldout_set"), C.cluster_id(e), e["episode_id"])
    n, k = SHAPE[fam]
    if len(exp) != n or len({v[1] for v in exp.values()}) != k:
        raise Closed(f"{p}: eval_wording has {len(exp)} episodes / {len({v[1] for v in exp.values()})} clusters, expected {n} / {k}")
    return exp


def load_arm(f, fam, exp, seen, pin=None):
    """{case_id: 0/1 strict} over the full eval_wording set; pin (sha256 of the file) is checked on the bytes read, before parsing."""
    data = SR.read_file(f, seen)
    if pin is not None and hashlib.sha256(data).hexdigest() != pin:
        raise Closed(f"{f}: sha256 {hashlib.sha256(data).hexdigest()} != pinned {pin}")
    out, renders = {}, Counter()
    for i, x in enumerate(data.decode().split("\n")):
        if not x.strip():
            continue
        try:
            r = json.loads(x)
        except ValueError as e:
            raise Closed(f"{f}: line {i + 1} is not JSON ({e})")
        renders[str(r.get("render"))] += 1
        if r.get("render") != RENDER:
            continue
        c = r.get("case_id")
        if c not in exp:
            raise Closed(f"{f}: eval_wording case {c} is not in the {fam} episode file")
        hs, cl, eid = exp[c]
        if r.get("heldout_set") != hs or r.get("cluster") != cl or r.get("episode_id") != eid or r.get("family") != fam:
            raise Closed(f"{f}: case {c} heldout_set/cluster/episode_id/family disagree with the episode file")
        if c in out:
            raise Closed(f"{f}: duplicate eval_wording case {c}")
        out[c] = SR.strict01(r.get("strict"), f"{f}:{c}")
    if set(out) != set(exp):
        raise Closed(f"{f}: eval_wording has {len(out)} of {len(exp)} expected episodes")
    return out, dict(renders)


def check_v3t_summary(d, fam, label, seen):
    p = d / f"{label}__{fam}__{fam}.summary.json"
    s = json.loads(SR.read_file(p, seen).decode())
    want = {"label": label, "family": fam, "episodes_sha256": EPISODES[fam][1], "adapter": V3T_CKPT}
    bad = {k: s.get(k) for k, v in want.items() if s.get(k) != v}
    if bad:
        raise Closed(f"{p}: {bad} != {want}")


def renamed(r, a, b):
    r = dict(r)
    r[a], r[b] = r.pop("V3"), r.pop("ref")
    m = r.get("mean_rate_over_draws")
    if m:
        r["mean_rate_over_draws"] = {a: m["V3"], b: m["ref"]}
    return r


def rate(ids, cluster_of, arm):
    r = SR.paired_cluster_bootstrap(ids, cluster_of, arm, {c: 0 for c in ids})
    return {"strict": r["V3"]["strict"], "n": r["n_cases"], "rate": r["V3"]["rate"], "clusters": r["n_clusters"],
            "ci95_rate": r["ci95_rate"] if r["n_clusters"] > 1 else "point estimate (1 cluster)"}


def diff(name, ids, cluster_of, x, y, a, b):
    r = renamed(SR.compare(name, ids, cluster_of, x, y, "descriptive"), a, b)
    if r["n_clusters"] <= 1:
        r["ci95_rate"], r["ci95_cases_equiv_descriptive"] = "point estimate (1 cluster)", None
    return r


def family(fam, a, seen):
    res = {"episodes": str(EPISODES[fam][0]), "episodes_sha256": EPISODES[fam][1], "render": RENDER}
    exp = expect_of(fam, seen)
    cluster_of = {c: v[1] for c, v in exp.items()}
    ids = sorted(exp)
    res.update(n=len(ids), clusters=len(set(cluster_of.values())))
    d = SR.check_path(a.v3t_dir)
    check_v3t_summary(d, fam, a.v3t_label, seen)
    arms, renders, status = {}, {}, {}
    arms["V3T"], renders["V3T"] = load_arm(d / f"{a.v3t_label}__{fam}__{fam}.jsonl", fam, exp, seen)
    status["V3T"] = "ok"
    for arm, dd, lab in (("V3", a.v3_dir, a.v3_label), ("base", a.base_dir, a.base_label)):
        try:
            arms[arm], renders[arm] = load_arm(SR.check_path(dd) / f"{lab}__{fam}__{fam}.jsonl", fam, exp, seen, COMPARATOR_PINS[(arm, fam)])
            status[arm] = "ok"
        except Exception as e:  # noqa: BLE001  (fail closed: that arm is unavailable)
            status[arm] = f"unavailable: {why(e)}"
    res["arm_status"], res["records_per_render"] = status, renders
    res["rates"] = {m: rate(ids, cluster_of, v) for m, v in arms.items()}
    res["V3T_minus_V3"] = (diff(f"V3T - V3 ({fam}, {RENDER})", ids, cluster_of, arms["V3T"], arms["V3"], "V3T", "V3") if "V3" in arms
                           else status["V3"])
    res["V3T_minus_base"] = (diff(f"V3T - base ({fam}, {RENDER})", ids, cluster_of, arms["V3T"], arms["base"], "V3T", "base") if "base" in arms
                             else status["base"])
    cells = defaultdict(list)
    for c in ids:
        cells[exp[c][0]].append(c)
    res["per_heldout_cell"] = {}
    for cell, cids in sorted(cells.items(), key=lambda x: str(x[0])):
        cl = {c: cluster_of[c] for c in cids}
        blk = {"n": len(cids), "clusters": len(set(cl.values())), "rates": {m: rate(cids, cl, v) for m, v in arms.items()}}
        for ref in ("V3", "base"):
            if ref in arms:
                blk[f"V3T_minus_{ref}"] = diff(f"V3T - {ref} ({fam} {cell}, {RENDER})", cids, cl, arms["V3T"], arms[ref], "V3T", ref)
        res["per_heldout_cell"][str(cell)] = blk
    res["complete"] = all(v == "ok" for v in status.values())
    return res


def fmt(r):
    if not isinstance(r, dict):
        return str(r)
    ci = r["ci95_rate"]
    ci = f"[{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]" if isinstance(ci, list) else "(1 cluster: point only)"
    return f"{100 * r['point_diff_rate']:+.1f} pp {ci}"


def markdown(o):
    L = ["# V3T seed 1 on open kill, open v2 and CP-open (AMENDMENT_V3T_A1 §A1.4, descriptive)", "",
         f"eval_wording render; ship_rule_v3 paired cluster bootstrap, B = {SR.B}, fresh default_rng({SR.SEED}) per comparison; "
         "clusters = envs/_common.cluster_id.", "", "| Set (n, clusters) | V3T | V3 | base | V3T − V3 [95%] | V3T − base [95%] |",
         "|---|---:|---:|---:|---|---|"]
    for fam in FAMILIES:
        r = o["families"][fam]
        if "rates" not in r:
            L.append(f"| {fam} | unavailable: {r.get('reason')} | | | | |")
            continue
        rt = [f"{r['rates'][m]['strict']}/{r['rates'][m]['n']}" if m in r["rates"] else "—" for m in ("V3T", "V3", "base")]
        L.append(f"| {fam} ({r['n']}, {r['clusters']}) | {' | '.join(rt)} | {fmt(r['V3T_minus_V3'])} | {fmt(r['V3T_minus_base'])} |")
    L += ["", f"Comparator pins: {o['comparator_pins_summary']}. Complete: {o['complete']}."]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--v3t-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--v3t-label", default=V3T_LABEL)
    ap.add_argument("--v3-dir", default=str(V3_DIR))
    ap.add_argument("--v3-label", default=V3_LABEL)
    ap.add_argument("--base-dir", default=str(BASE_DIR))
    ap.add_argument("--base-label", default=BASE_LABEL)
    a = ap.parse_args()
    assert "final" not in " ".join(sys.argv) and "/sealed/" not in " ".join(sys.argv)
    seen = {}
    o = {"script": str(Path(__file__).resolve()), "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "argv": sys.argv,
         "date": subprocess.run(["date"], capture_output=True, text=True).stdout.strip(), "amendment": "AMENDMENT_V3T_A1.md §A1.4",
         "statistic": {"code": "assay_lab/v3/eval/ship_rule_v3.py compare / paired_cluster_bootstrap", "sha256": SR_SHA, "B": SR.B,
                       "rng": f"numpy.random.default_rng({SR.SEED}), fresh per comparison", "criterion": "descriptive"},
         "clusters": {"code": "assay_lab/v3/envs/_common.py cluster_id", "sha256": COMMON_SHA},
         "comparator_pins": {f"{k[0]}:{k[1]}": v for k, v in COMPARATOR_PINS.items()}, "families": {}}
    for fam in FAMILIES:
        try:
            o["families"][fam] = family(fam, a, seen)
        except Exception as e:  # noqa: BLE001  (fail closed for this family; the others go on)
            o["families"][fam] = {"complete": False, "reason": why(e)}
    st = {}
    for (arm, fam) in COMPARATOR_PINS:
        s = (o["families"][fam].get("arm_status") or {}).get(arm, "not reached")
        st[f"{arm}:{fam}"] = "match" if s == "ok" else ("MISMATCH" if "!= pinned" in s else s)
    o["comparator_pin_status"] = st
    o["comparator_pins_summary"] = f"{sum(v == 'match' for v in st.values())} of 6 match"
    o["complete"] = all(o["families"][f].get("complete") is True for f in FAMILIES)
    o["inputs_sha256"] = seen
    o["guard_refusals"] = guard.refusals()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(o, indent=1, default=str) + "\n")
    md = markdown(o)
    out.with_suffix(".md").write_text(md)
    print(md)
    return 0 if o["complete"] and not o["guard_refusals"] else 1


if __name__ == "__main__":
    sys.exit(main())
