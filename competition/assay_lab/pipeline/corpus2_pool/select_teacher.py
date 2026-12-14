"""Pre-registered, deterministic teacher-labelling sample (PREREG_CORPUS2.md section 3). CPU only, no labels, no model output.
Usage: python3 -I -B select_teacher.py --work WORKDIR [--n N]      (N <= N_MAX = 2700; default N_MAX)
  reads WORKDIR/pool_main.jsonl, pool_broad.jsonl -> WORKDIR/selection.jsonl, selection_stats.json

Rule (all orders are sha256 orders of stable ids, never file order; common2 constants):
 1. Main per-paper cap: each paper keeps its first CAP_PER_PAPER (4) pool_main claims in rank order (rank = sha256('c2rank|SEED|
    claim_id')). -> M_cap.
 2. Main quota Q_main = min(|M_cap|, round(MAIN_SHARE x N)).
 3. Val: val_target = min(VAL_TARGET (300), floor(Q_main x VAL_MAX_FRAC_OF_MAIN)). Papers with an M_cap claim are taken in
    sha256('c2val|SEED|paper') order; each adds all its M_cap claims to val, until val >= val_target (overshoot <= 3). Val papers
    contribute nothing else: their pool_broad claims are never selected (train and val are paper-disjoint).
 4. Train main: the M_cap claims on non-val papers, in rank order, first Q_main - |val|.
 5. Broad quota Q_broad = min(N - |main|, round(|main| x (1 - MAIN_SHARE) / MAIN_SHARE)): the 70/30 mix is kept; a short pool is
    never backfilled from the other pool.
 6. Broad eligible = easy-positive pool_broad claims (at least one scope check; 'mechanical_only' claims are not sampled) on
    non-val papers; each paper keeps its first (CAP_PER_PAPER - selected main claims on that paper) in rank order. -> B_cap.
 7. Strata = the claim's first scope check in coded order. allocate(): each stratum first gets min(size, STRATUM_FLOOR) if those
    floors fit in Q_broad (else no floors), the rest in one largest-remainder pass proportional to the remaining size
    (size - floor; ties: larger stratum, then name), never above a stratum's size. Inside a stratum: rank order.
Split: 'val' for claims on val papers (all pool_main), 'train' otherwise."""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/corpus2_pool")
import common2 as C2  # noqa: E402


def allocate(q, sizes, floor=C2.STRATUM_FLOOR):
    """Split q over strata {name: size}: floors min(size, floor) first (only if they all fit in q), then the rest in ONE
    largest-remainder (Hamilton) pass proportional to each stratum's remaining size (size - floor); ties: larger stratum, then
    name. Never exceeds a stratum's size; sums to min(q, total)."""
    sizes = {s: n for s, n in sizes.items() if n > 0}
    total = sum(sizes.values())
    if q <= 0 or not sizes:
        return {s: 0 for s in sizes}
    if q >= total:
        return dict(sizes)
    alloc = {s: min(n, floor) for s, n in sizes.items()}
    if sum(alloc.values()) > q:
        alloc = {s: 0 for s in sizes}
    rem = q - sum(alloc.values())
    cap = {s: sizes[s] - alloc[s] for s in sizes}
    tot = sum(cap.values())
    if rem > 0 and tot > 0:
        share = {s: rem * cap[s] / tot for s in sizes}
        add = {s: math.floor(share[s]) for s in sizes}
        left = rem - sum(add.values())
        for s in sorted((s for s in sizes if add[s] < cap[s]), key=lambda s: (-(share[s] - add[s]), -sizes[s], s))[:left]:
            add[s] += 1
        for s in sizes:
            alloc[s] += add[s]
    assert sum(alloc.values()) == min(q, total) and all(alloc[s] <= sizes[s] for s in sizes), (q, sizes, alloc)
    return alloc


def select(main_rows, broad_rows, n):
    assert 0 <= n <= C2.N_MAX, f"N must be in [0, {C2.N_MAX}] (the $50 / $0.009-per-record gate); got {n}"
    for x in main_rows + broad_rows:
        x["_rank"] = C2.rank(x["claim_id"])
    by_paper = defaultdict(list)
    for x in main_rows:
        by_paper[x["paper"]].append(x)
    m_cap = []
    for p, xs in by_paper.items():
        m_cap += sorted(xs, key=lambda x: x["_rank"])[:C2.CAP_PER_PAPER]
    q_main = min(len(m_cap), round(C2.MAIN_SHARE * n))
    val_target = min(C2.VAL_TARGET, math.floor(q_main * C2.VAL_MAX_FRAC_OF_MAIN))
    cap_by_paper = defaultdict(list)
    for x in m_cap:
        cap_by_paper[x["paper"]].append(x)
    val_papers, val = [], []
    for p in sorted(cap_by_paper, key=C2.val_order):
        if len(val) >= val_target:
            break
        val_papers.append(p)
        val += sorted(cap_by_paper[p], key=lambda x: x["_rank"])
    vset = set(val_papers)
    train_main = sorted((x for x in m_cap if x["paper"] not in vset), key=lambda x: x["_rank"])[:max(0, q_main - len(val))]
    main_sel = val + train_main
    q_broad = min(n - len(main_sel), round(len(main_sel) * (1 - C2.MAIN_SHARE) / C2.MAIN_SHARE))
    used = Counter(x["paper"] for x in main_sel)
    bb = defaultdict(list)
    for x in broad_rows:
        if x["easy_positive"] and x["paper"] not in vset:
            bb[x["paper"]].append(x)
    b_cap = []
    for p, xs in bb.items():
        b_cap += sorted(xs, key=lambda x: x["_rank"])[:max(0, C2.CAP_PER_PAPER - used[p])]
    strata = defaultdict(list)
    for x in b_cap:
        strata[x["stratum"]].append(x)
    sizes = {s: len(v) for s, v in strata.items()}
    alloc = allocate(q_broad, sizes)
    broad_sel = []
    for s in sorted(strata):
        broad_sel += sorted(strata[s], key=lambda x: x["_rank"])[:alloc.get(s, 0)]
    sel = []
    for pool, split, xs in (("main", "val", val), ("main", "train", train_main), ("broad", "train", broad_sel)):
        for x in xs:
            y = {k: v for k, v in x.items() if k != "_rank"}
            y.update(pool=pool, split=split, sel_rank=x["_rank"])
            sel.append(y)
    sel.sort(key=lambda y: y["sel_rank"])
    for x in main_rows + broad_rows:
        x.pop("_rank", None)
    info = {"n_requested": n, "main_available": len(main_rows), "main_after_paper_cap": len(m_cap), "q_main": q_main,
            "val_target": val_target, "val_papers": len(val_papers), "val_claims": len(val), "train_main_claims": len(train_main),
            "q_broad": q_broad, "broad_available": len(broad_rows),
            "broad_easy_positive_available": sum(bool(x["easy_positive"]) for x in broad_rows),
            "broad_eligible_after_val_and_cap": len(b_cap), "strata_sizes": dict(sorted(sizes.items())),
            "strata_alloc": dict(sorted(alloc.items())), "broad_claims": len(broad_sel)}
    return sel, info


def check_selection(sel, main_rows, broad_rows, n):
    """Invariants (asserted on every run and in the selftest)."""
    ids = [x["claim_id"] for x in sel]
    assert len(ids) == len(set(ids)) and len(sel) <= n
    per_paper = Counter(x["paper"] for x in sel)
    assert not per_paper or max(per_paper.values()) <= C2.CAP_PER_PAPER
    vp = {x["paper"] for x in sel if x["split"] == "val"}
    tp = {x["paper"] for x in sel if x["split"] == "train"}
    assert not (vp & tp), "val and train share a paper"
    assert all(x["pool"] == "main" for x in sel if x["split"] == "val")
    assert all(x["easy_positive"] for x in sel if x["pool"] == "broad")
    mids = {x["claim_id"] for x in main_rows}
    bids = {x["claim_id"] for x in broad_rows if x["easy_positive"]}
    assert all((x["claim_id"] in mids) if x["pool"] == "main" else (x["claim_id"] in bids) for x in sel)
    nm = sum(x["pool"] == "main" for x in sel)
    nb = len(sel) - nm
    assert nb <= round(nm * (1 - C2.MAIN_SHARE) / C2.MAIN_SHARE), "broad exceeds the 30/70 ratio"
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--n", type=int, default=C2.N_MAX)
    a = ap.parse_args()
    w = C2.guard_path(a.work)
    main_rows = C2.read(w / "pool_main.jsonl")
    broad_rows = C2.read(w / "pool_broad.jsonl")
    sel, info = select(main_rows, broad_rows, a.n)
    check_selection(sel, main_rows, broad_rows, a.n)
    sel2, _ = select(C2.read(w / "pool_main.jsonl"), C2.read(w / "pool_broad.jsonl"), a.n)
    assert [x["claim_id"] for x in sel2] == [x["claim_id"] for x in sel], "selection is not deterministic"
    C2.write(w / "selection.jsonl", sel)
    ps = json.loads((w / "pool_stats.json").read_text())
    nat = ps["natural_mix_from_coded_rules"]
    recs = 2 * len(sel)
    st = {"rule": "PREREG_CORPUS2.md section 3", "seed": C2.SEED,
          "constants": {"N_MAX": C2.N_MAX, "MAIN_SHARE": C2.MAIN_SHARE, "VAL_TARGET": C2.VAL_TARGET,
                        "VAL_MAX_FRAC_OF_MAIN": C2.VAL_MAX_FRAC_OF_MAIN, "CAP_PER_PAPER": C2.CAP_PER_PAPER,
                        "STRATUM_FLOOR": C2.STRATUM_FLOOR},
          **info,
          "selected": len(sel), "selected_papers": len({x["paper"] for x in sel}),
          "by_split_pool": dict(Counter(f"{x['split']}/{x['pool']}" for x in sel)),
          "papers_by_split": {s: len({x["paper"] for x in sel if x["split"] == s}) for s in ("val", "train")},
          "claims_per_paper": dict(sorted(Counter(Counter(x["paper"] for x in sel).values()).items())),
          "broad_by_stratum": dict(Counter(x["stratum"] for x in sel if x["pool"] == "broad").most_common()),
          "claim_types": dict(Counter(x["claim_type"] for x in sel).most_common()),
          "unit_kinds": dict(Counter(x["unit_kind"] for x in sel).most_common()),
          "licences": dict(Counter(x["licence"] for x in sel).most_common()),
          "expected_mix_from_coded_rules": {
              "pool_natural": nat,
              "selection_coded_in_scope_main": sum(x["pool"] == "main" for x in sel),
              "selection_coded_out_of_scope_broad": sum(x["pool"] == "broad" for x in sel),
              "note": ("coded rules predict pool_main = in_scope and easy-positive pool_broad = out_of_scope. The teacher reads the "
                       "Methods, so its out-of-scope rate on pool_main is what the run measures; on pool_broad agreement with the "
                       "coded check is expected to be high but is not assumed.")},
          "teacher_records": recs, "teacher_cost_expected_usd": round(recs * C2.COST_PER_CALL, 2),
          "teacher_gate_headroom_usd": round(recs * C2.GATE_PER_RECORD, 2)}
    C2.write_json(w / "selection_stats.json", st)
    print(json.dumps({k: st[k] for k in ("n_requested", "main_available", "main_after_paper_cap", "q_main", "val_target",
                                         "val_claims", "train_main_claims", "q_broad", "broad_claims", "strata_alloc", "selected",
                                         "by_split_pool", "teacher_records", "teacher_cost_expected_usd",
                                         "teacher_gate_headroom_usd")}, indent=1))


if __name__ == "__main__":
    main()
