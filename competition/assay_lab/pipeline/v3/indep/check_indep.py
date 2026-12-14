"""GH-I checks (independent of build_indep.py's own asserts). Writes work/check_report.json.

1. Frozen-env replay: every oracle trajectory through growth.Episode is strict; the condition locates exactly the target row;
   the cited facts make the frozen decide() return the gold verdict; column order is held-out class; ids unique.
2. Unit disjointness (our own check; the V3 ledger does not know ALMANAC units): GH-I cell lines vs every cell line in V3's
   rendered train files (all families), V3's OPEN held-out files of every family (growth, cp, v2, kill) and the GH-L sealed
   lines named in growth/gen.py's docstring (sealed files are never opened), after normalisation (upper-case alphanumerics, the
   NCI-60 '/ATCC' suffix stripped); compounds (no 'NSC' compound anywhere in V3 train); every plate in W4b's 1A OPEN half;
   each (plate, line, NSC) series used once.
3. Wording: every claim is a pool sentence; each sentence is used exactly once per verdict of its intent.
4. Counts: intent x verdict, synthetic-null share, cluster (cell line) and panel sizes, truth classes.
5. One-feature baselines (leakage probe): within each intent, 4-fold cross-validation by cluster (cell line) of a majority
   vote of the verdict given one public feature; chance = 1/3 (cells are balanced), 1/2 for supported vs refuted. The same
   probe runs on V3's open GH-L/GH-X episodes (eval_wording render; episode data only, never model outputs) for reference. Features: dose index, table size, target-is-highest-dose-shown, target-is-
   lowest-endpoint-shown, target endpoint / max endpoint shown (5 bins), cell line, compound, panel, density column shown,
   claim sentence, first column.
"""
import gzip
import hashlib
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

sys.dont_write_bytecode = True
V3 = Path("/workspace/participant/halo-assay-investigator/assay_lab/v3")
sys.path.insert(0, str(V3))
import guard  # noqa: E402

guard.install()
ROOT = Path("/workspace/participant/halo-assay-investigator")
HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = _load("frozen_growth_ghi_check", ROOT / "overnight_assay/growth_stage0/growth.py")
AX = _load("v3_axes_ghi_check", V3 / "contract/axes.py")


def norm_line(s):
    s = re.sub(r"/ATCC$", "", s.strip(), flags=re.I)
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def half_of(study, plate):
    h = int(hashlib.sha256("|".join(("w4b-almanac-v1", "plate", "1A", study, plate)).encode()).hexdigest(), 16)
    return "open" if h % 2 == 0 else "sealed"


def cv_majority(items, k=4):
    """items: [(feature_value, label, cluster)] -> k-fold accuracy (folds by cluster, sha256 order) of predicting the label by
    the training folds' majority label for the value (global training majority if the value is unseen). Chance ~ 1/#labels."""
    clusters = sorted({c for _, _, c in items}, key=lambda c: hashlib.sha256(c.encode()).hexdigest())
    fold = {c: i % k for i, c in enumerate(clusters)}
    ok = 0
    for f in range(k):
        tr = [(v, y) for v, y, c in items if fold[c] != f]
        by, glob = defaultdict(Counter), Counter(y for _, y in tr)
        for v, y in tr:
            by[v][y] += 1
        for v, y, c in items:
            if fold[c] != f:
                continue
            cnt = by.get(v) or glob
            ok += max(sorted(cnt), key=lambda z: cnt[z]) == y
    return round(ok / len(items), 3)


def table_feats(ep):
    pub, hid = ep["public"], ep["hidden"]
    recs = G.records(pub)
    tgt = next(r for r in recs if r["ref"] == hid["target"])
    mx = max(r["endpoint"] for r in recs)
    ratio = tgt["endpoint"] / mx if mx else 0
    return {"n_rows": len(recs), "target_is_highest_dose_shown": tgt["dose_uM"] == max(r["dose_uM"] for r in recs),
            "target_is_lowest_endpoint_shown": tgt["endpoint"] == min(r["endpoint"] for r in recs),
            "endpoint_over_max_shown_bin": min(4, int(ratio * 5)), "cell_line": tgt["cell_line"], "compound": tgt["compound"],
            "density_shown": "density" in pub["description"]["table"][0], "claim_sentence": pub["claim"],
            "first_column": pub["description"]["table"][0][0]}


def baselines(eps, extra=None):
    out = {}
    for intent in ("loss", "half", "both", "either"):
        sub = [ep for ep in eps if ep["axes"]["claim_type"] == intent]
        F = [dict(table_feats(ep), **(extra(ep) if extra else {})) for ep in sub]
        out[intent] = {k: cv_majority([(f[k], ep["axes"]["verdict"], ep["hidden"]["cluster"]) for f, ep in zip(F, sub)]) for k in F[0]}
        sr = [(f, ep) for f, ep in zip(F, sub) if ep["axes"]["verdict"] != "unresolved"]
        out[intent + "_supported_vs_refuted"] = {
            k: cv_majority([(f[k], ep["axes"]["verdict"], ep["hidden"]["cluster"]) for f, ep in sr])
            for k in ("target_is_lowest_endpoint_shown", "endpoint_over_max_shown_bin", "target_is_highest_dose_shown")}
    return out


def main():
    eps = [json.loads(x) for x in (HERE / "growth_indep.jsonl").read_text().splitlines() if x.strip()]
    pool = {json.loads(x)["string_id"]: json.loads(x) for x in (HERE / "wording_pool_indep.jsonl").read_text().splitlines() if x.strip()}
    rows = {f"almanac:1A:{r['src_seq']}": r for r in (json.loads(x) for x in gzip.open(HERE / "work/almanac_1a_open_single.jsonl.gz", "rt"))}
    st = Counter()
    ids, cases = set(), set()
    for ep in eps:
        pub, hid = ep["public"], ep["hidden"]
        E = G.Episode(pub, hid)
        cited = {}
        for a in ep["trajectory"]:
            E.step(a)
            if E.done:
                cited = {c["field"]: c["value"] for c in a["evidence"]}
                break
        sc = E.score()
        st["strict"] += bool(sc["strict"])
        st["invalid_actions"] += sc["invalid_actions"]
        recs = G.records(pub)
        hit = [r for r in recs if all(k in r and r[k] == v for k, v in pub["description"]["condition"].items())]
        st["condition_locates_target"] += len(hit) == 1 and hit[0]["ref"] == hid["target"]
        st["cited_decide_ok"] += G.decide(hid["rule"], cited.get("endpoint"), cited) == hid["verdict"]
        st["order_class_heldout"] += AX.growth_order_class(ep["axes"]["column_order"]) == "heldout"
        st["rule_text_frozen"] += pub["description"]["measurement_rule"] == G.RULE_TEXT
        st["menu_frozen"] += pub["menu"] == G.MENU and pub["budget"] == 2
        st["no_percent_growth_shown"] += not any("growth" in str(c).lower() for c in pub["description"]["table"][0])
        st["dup_episode_id"] += ep["episode_id"] in ids
        st["dup_case_id"] += pub["case_id"] in cases
        ids.add(ep["episode_id"])
        cases.add(pub["case_id"])
        # values in the table and controls are the source rows x 1000
        for ref, sid in hid["source_refs"].items():
            src = rows[sid]
            row = next(r for r in recs if r["ref"] == ref)
            ok = row["endpoint"] == src["endpoint"] and Decimal(src["T"]) * 1000 == Decimal(str(src["endpoint"]))
            ctl = hid["controls"][ref]
            ok &= ctl["time_zero"] in (None, src["time_zero"]) and ctl["vehicle"] in (None, src["vehicle"])
            st["source_values_match"] += ok
            st["source_values_checked"] += 1
    st["episodes"] = len(eps)

    # 2. unit disjointness
    v3_lines = set()
    for fam in ("growth", "cp", "v2", "kill"):
        for line in open(V3 / f"wording/rendered/{fam}_train.jsonl"):
            for u in json.loads(line).get("units") or []:
                if u.get("type") == "cell_line":
                    v3_lines.add(norm_line(u["value"]))
    v3_ho_lines = set()
    for fam in ("growth", "cp", "v2", "kill"):
        for line in open(V3 / f"wording/rendered/{fam}_ho_open.jsonl"):
            for u in json.loads(line).get("units") or []:
                if u.get("type") == "cell_line":
                    v3_ho_lines.add(norm_line(u["value"]))
    v3_ho_lines |= {norm_line(x) for x in ("BT549", "PDX1206", "EFM19", "HCC1419", "HCC1954")}  # GH-L sealed (GENERATION.md)
    ghi_lines = {u["value"] for ep in eps for u in ep["units"] if u["type"] == "cell_line"}
    v3_compounds = set()
    for fam in ("growth", "v2", "kill"):
        for line in open(V3 / f"wording/rendered/{fam}_train.jsonl"):
            for u in json.loads(line).get("units") or []:
                if u.get("type") == "compound":
                    v3_compounds.add(str(u["value"]))
    ghi_compounds = {u["value"] for ep in eps for u in ep["units"] if u["type"] == "compound"}
    series = Counter()
    plates_half = Counter()
    for ep in eps:
        for sid in ep["hidden"]["source_refs"].values():
            r = rows[sid]
            plates_half[half_of(r["study"], r["plate_raw"])] += 1
        t = rows[ep["hidden"]["source_refs"][ep["hidden"]["target"]]]
        series[(t["plate"], t["line"], t["nsc"])] += 1
    disjoint = {
        "ghi_lines": len(ghi_lines),
        "lines_shared_with_v3_train_any_family": sorted(x for x in ghi_lines if norm_line(x) in v3_lines),
        "lines_shared_with_v3_open_heldout_any_family_or_ghl_sealed": sorted(x for x in ghi_lines if norm_line(x) in v3_ho_lines),
        "v3_open_heldout_plus_ghl_sealed_line_count": len(v3_ho_lines),
        "v3_train_line_count": len(v3_lines),
        "compounds_shared_with_v3_train_by_label": sorted(ghi_compounds & v3_compounds),
        "v3_train_compounds_with_NSC_label": sum(1 for c in v3_compounds if c.upper().startswith("NSC")),
        "table_rows_by_1A_half": dict(plates_half),
        "series_used_more_than_once": sum(1 for v in series.values() if v > 1),
        "note": ("NSC numbers cannot be mapped to V3's compound names (no name file downloaded), so a molecule may recur; "
                 "no (cell line x compound) pair can, because no GH-I line is a V3 line."),
    }

    # 3. wording
    use = Counter()
    for ep in eps:
        sid = ep["claim_render"]["string_id"]
        assert pool[sid]["text"] == ep["public"]["claim"] and pool[sid]["intent"] == ep["axes"]["claim_type"]
        use[(sid, ep["axes"]["verdict"])] += 1
    wording = {"pool_sentences": len(pool), "sentences_used": len({s for s, _ in use}),
               "each_sentence_once_per_verdict": all(use[(s, v)] == 1 for s in pool for v in ("supported", "refuted", "unresolved")),
               "all_pool_semantic_pass": all(e["semantic_pass"] for e in pool.values()),
               "max_cos_v3_train": max(e["minilm"]["max_cos_v3_train"] for e in pool.values())}

    # 4. counts
    cells = Counter((ep["axes"]["claim_type"], ep["axes"]["verdict"]) for ep in eps)
    synth = Counter((ep["axes"]["claim_type"], ep["axes"]["verdict"]) for ep in eps if ep["axes"]["synthetic_null"])
    clusters = Counter(ep["hidden"]["cluster"] for ep in eps)
    panels = Counter(ep["axes"]["panel"] for ep in eps)
    counts = {"intent_x_verdict": {f"{i}/{v}": n for (i, v), n in sorted(cells.items())},
              "synthetic_null_by_cell": {f"{i}/{v}": n for (i, v), n in sorted(synth.items())},
              "synthetic_null_total": sum(synth.values()), "real_data_only_total": len(eps) - sum(synth.values()),
              "clusters_cell_line": len(clusters), "cluster_size_hist": dict(sorted(Counter(clusters.values()).items())),
              "cluster_size_min_max": [min(clusters.values()), max(clusters.values())],
              "panels": dict(sorted(panels.items())),
              "truth_class": dict(sorted(Counter(ep["axes"]["truth"] for ep in eps).items())),
              "n_rows": dict(sorted(Counter(ep["axes"]["n_rows"] for ep in eps).items())),
              "plan_shape": dict(sorted(Counter(ep["axes"]["plan_shape"] for ep in eps).items())),
              "compounds": len({u["value"] for ep in eps for u in ep["units"] if u["type"] == "compound"}),
              "plates": len({u["value"] for ep in eps for u in ep["units"] if u["type"] == "plate"})}

    # 5. one-feature baselines (GH-I, and V3's open GH-L/GH-X episodes for reference: data only, never model outputs)
    base = baselines(eps, lambda ep: {"dose_index": ep["axes"]["dose_index"], "panel": ep["axes"]["panel"]})
    v3_open = [json.loads(x) for x in open(V3 / "eval/open/growth.jsonl")]
    v3_open = [e for e in v3_open if e.get("render") == "eval_wording"]
    base_v3 = {s_: baselines([e for e in v3_open if e["axes"].get("heldout_set") == s_]) for s_ in ("GH-L", "GH-X")}
    rep = {"integrity": dict(st), "disjointness": disjoint, "wording": wording, "counts": counts,
           "one_feature_cv_baselines": {"note": "4-fold CV by cluster, majority vote per feature value; chance 1/3 for the "
                                        "3-way rows, 1/2 for supported_vs_refuted", "GH-I": base, "V3_open_eval_wording": base_v3},
           "episodes_sha256": hashlib.sha256((HERE / "growth_indep.jsonl").read_bytes()).hexdigest()}
    (HERE / "work/check_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
