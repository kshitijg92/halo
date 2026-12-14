"""W7: writes assay_lab/v3/eval/W7_MANIFEST.json for the open held-out sets (eval/open/<fam>.jsonl): inputs and outputs with sha256,
counts per family x set x render x verdict, clusters per set, quota check, the oracle replay summaries, W7 script hashes.
Reads open files only. Usage: python3 -I -B assay_lab/v3/eval/w7/manifest.py [--stamp-sha256 HEX]"""
import sys
sys.dont_write_bytecode = True
V3 = "/workspace/participant/halo-assay-investigator/assay_lab/v3"
sys.path.insert(0, V3)
import guard  # noqa: E402
guard.install()
sys.path.insert(0, V3 + "/eval/w7")
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import w7lib as L  # noqa: E402

FAMS = ("growth", "cp", "v2", "kill")
OPEN = Path(V3) / "eval/open"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    stamp_sha = sys.argv[sys.argv.index("--stamp-sha256") + 1] if "--stamp-sha256" in sys.argv else None
    q = json.loads((Path(V3) / "contract/quotas.json").read_text())["heldout"]
    build = json.loads((OPEN / "_build_open.json").read_text())
    man = {"written_by": "W7 (eval set builder)", "date": subprocess.run(["date"], capture_output=True, text=True).stdout.strip(),
           "interface": {
               "files": "eval/open/<family>.jsonl; every held-out case twice (render=train_wording, render=eval_wording), same case_id and "
                        "pair_key; all train_wording rows first, then all eval_wording rows (run_v3_eval.waves -> exactly 2 waves)",
               "axes.heldout_set": "growth GH-L|GH-X (W1's); cp CH-P; v2 VH:<trainops|heldoutops>:<brca|center1> (from W4's axes.cell); "
                                   "kill MH:<M1|M2|M3|M4> (from W5's axes.mechanic)",
               "hidden.cluster": "bootstrap cluster read by envs/_common.cluster_id (prefixed '<family>:'); only these two fields were added "
                                 "(growth: none added, W1's hidden.cluster kept); nothing else in an episode changed",
               "cluster_rules": L.__doc__.split("Cluster id -> hidden.cluster")[1].split("Renders:")[0].strip()},
           "inputs": {}, "outputs": {}, "counts": {}, "clusters": {}, "quota_check": {}, "oracle_replay": {}, "notes": []}
    for fam in FAMS:
        b = build[fam]
        man["inputs"][fam] = {"file": str(Path(b["input"]).relative_to(Path(V3).parent.parent)), "sha256": b["input_sha256"],
                              "sha256_now": sha(b["input"])}
        p = OPEN / f"{fam}.jsonl"
        eps = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        man["outputs"][fam] = {"file": f"assay_lab/v3/eval/open/{fam}.jsonl", "sha256": sha(p), "episodes": len(eps),
                               "cases": len({e["public"]["case_id"] for e in eps}), "json_style": b["json_style"],
                               "cluster_rule_counts": b["cluster_rule_counts"]}
        c = defaultdict(lambda: defaultdict(Counter))
        cl = defaultdict(Counter)
        for e in eps:
            s = e["axes"]["heldout_set"]
            c[s][e["render"]][e["axes"]["verdict"]] += 1
            cl[s][e["hidden"]["cluster"]] += 1
        man["counts"][fam] = {s: {r: dict(sorted(v.items())) | {"total": sum(v.values())} for r, v in sorted(rv.items())} for s, rv in sorted(c.items())}
        man["clusters"][fam] = {s: {"n_clusters": len(v), "episodes_per_cluster": dict(sorted(v.items()))} for s, v in sorted(cl.items())}
        per_render = {s: sum(c[s]["train_wording"].values()) for s in c}
        if fam == "growth":
            want = {"GH-L": q["growth_GH_L"]["ho_open"], "GH-X": q["growth_GH_X"]["ho_open"]}
            got = per_render
        elif fam == "cp":
            want = {"CH-P (pairs)": q["cp_CH_P_pairs"]["ho_open"]}
            got = {"CH-P (pairs)": len({e["pair_key"] for e in eps})}
        elif fam == "v2":
            want = {f"VH:{k.split('_')[0]}:{k.split('_')[1]}": v for k, v in q["v2_VH"].items() if isinstance(v, int) and "_" in k
                    and k.split("_")[0] in ("trainops", "heldoutops")}
            got = per_render
        else:
            want = {f"MH:{m}": q["kill_MH"]["per_mechanic_per_split"] for m in ("M1", "M2", "M3", "M4")}
            got = per_render
        man["quota_check"][fam] = {"cases_per_render": got, "quota": want, "met": all(got.get(k, 0) >= v for k, v in want.items()),
                                   "file_items_ge_20": len(eps) >= 20}
        sp = OPEN / f"oracle_replay/w7_oracle__{fam}__{fam}.summary.json"
        s = json.loads(sp.read_text())
        man["oracle_replay"][fam] = {k: s.get(k) for k in ("n", "strict", "strict_rate", "verdict_accuracy", "episodes_with_invalid_action",
                                                         "strict_per_heldout_set", "recall_per_class", "cluster_bootstrap_strict_rate_95",
                                                         "episodes_sha256", "runner_sha256", "generator", "date")}
        man["oracle_replay"][fam]["summary_file"] = str(sp.relative_to(Path(V3).parent.parent))
        man["oracle_replay"][fam]["episodes_sha256_matches_output"] = s.get("episodes_sha256") == man["outputs"][fam]["sha256"]
    man["oracle_replay_command"] = ("~/agentenv-posttraining-lab/.venv/bin/python -I -B assay_lab/v3/eval/run_v3_eval.py --episodes "
                                    "assay_lab/v3/eval/open/<fam>.jsonl --family <fam> --out assay_lab/v3/eval/open/oracle_replay --label w7_oracle "
                                    "--model day1_tests/assay_v2/hf/qwen3-8b --generator scripted (systemd-run --user --scope -p MemoryMax=12G)")
    man["notes"] = [
        "Only GH-L and GH-X enter the ship rule (DESIGN_V3 section 4); CP, v2 and kill clusters are descriptive.",
        "growth: GH-L 6 line clusters, GH-X 9 plate clusters (W1's hidden.cluster, as DESIGN_V3 section 4).",
        "cp: 3 clusters (pair plate sets BR00116993, BR00116994, both); a pair never splits across clusters; ~2 physical plates per side, so the CH-P interval is descriptive.",
        "v2 center-1 cells (VH:*:center1): one cell line (MCF10A), so one cluster and a zero-width bootstrap interval; report those cells as point estimates. "
        "Episodes there span 2-5 of the 9 scientist-A plates each, so a plate cluster is not a partition either.",
        "v2 BRCA cells: claims that name no line (cross-line operators: mostly CONSISTENCY / AT_LEAST_K) are clustered by the line set of their table, "
        "so clusters overlap in lines and the interval is somewhat too narrow; descriptive.",
        "kill: M1/M3/M4 claims name one line (5-6 clusters per mechanic); M2 composites name 1-5 lines (19 line-set clusters).",
        "Both renders of a case and both members of a cp pair always share the cluster (asserted in w7lib.label_and_order)."]
    man["sealed_pointer"] = {"stamp": "assay_lab/v3/sealed/SEALED.stamp", "stamp_sha256 (as reported by stamp.py)": stamp_sha,
                             "sha256sums": "assay_lab/v3/sealed/SHA256SUMS", "note": "sealed sets: counts and hashes only, in the stamp"}
    man["w7_scripts_sha256"] = {p.name: sha(p) for p in sorted((Path(V3) / "eval/w7").glob("*.py"))}
    (Path(V3) / "eval/W7_MANIFEST.json").write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({f: {"episodes": man["outputs"][f]["episodes"], "quota_met": man["quota_check"][f]["met"],
                          "oracle_strict": f"{man['oracle_replay'][f]['strict']}/{man['oracle_replay'][f]['n']}",
                          "sha_match": man["oracle_replay"][f]["episodes_sha256_matches_output"]} for f in FAMS}))


if __name__ == "__main__":
    main()
