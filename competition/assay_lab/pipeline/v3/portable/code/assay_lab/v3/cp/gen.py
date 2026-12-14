"""V3 Cell Painting (CP) episode generator (W3). Read assay_lab/v3/CONTRACT.md first.

Builds matched-pair CP episodes with a patched COPY of the Stage-0 builder (v3/cp/build_code/; write paths -> v3/cp/work/, the ledger-banned
compound BRD-K32730239 filtered out of every perturbation pool, dev/final template imports stubbed). Each episode is ONE pair member in the frozen
CP env's public/hidden case format; the oracle trajectory (routes.py) is replayed through the FROZEN env (sha-pinned
submission/halo/competition/assay_lab/envs/cellpainting/env.py) and must score strict.

  train     : builder seeds S..S+3 (default 6-9) on the train cache (15 train acquisitions, train-partition compounds), 192 pairs per seed;
              150 pairs per FM kept by the lowest sha256('v3-cp-select|' + pair_id) (outcome-blind). Ids v3tr_pNNN; item split stays
              'train' (the engine reads its cache by item split, the env reads items/outputs by case-id prefix).
  ho_open   : D6 held-out plates (CPJUMP1 A549 24 h d100 BR00116993/994 + Bleaching re-imagings), eval-partition compounds, in-memory cache
              with its own feature selection; FM1/FM3/FM4 (FM2 cannot be built on the one-well-per-compound JUMP-Target-1 layout).
              Ids v3ho_pNNN.
  ho_sealed : same on BR00116991/992; --dry-run builds everything in memory and prints COUNTS ONLY. Ids v3hs_pNNN.

Usage: python -I -B gen.py --split {train,ho_open,ho_sealed} --out PATH [--dry-run] [--seed N]
Writes (not with --dry-run): --out episodes JSONL; v3/cp/work/{data,cases}/<prefix>_* (the env's items, precomputed outputs and case files);
train only: strings/registry.d/cp.jsonl, cp/slot_spec.json, cp/action_roles.json; BUILD_REPORT section cp/build_report_<split>.json.
"""
import sys
V3 = str(__import__("pathlib").Path(__file__).resolve().parents[1])  # PORTABLE (path)
sys.path.insert(0, V3)
import guard  # noqa: E402
guard.install()
sys.dont_write_bytecode = True

import argparse  # noqa: E402
import contextlib  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

CPV3 = Path(V3) / "cp"
BC = CPV3 / "build_code"
WORK = CPV3 / "work"
sys.path.insert(0, str(BC))
sys.path.insert(0, str(CPV3))
import numpy as np  # noqa: E402
import engine as E  # noqa: E402
import menu as M  # noqa: E402
import build as B  # noqa: E402
import proofs as PR  # noqa: E402
import sources as S  # noqa: E402
import make_cache as MC  # noqa: E402
from templates_train import TRAIN as TPL  # noqa: E402
import routes as RT  # noqa: E402
from frames_train import NEW as NEW_FRAMES  # noqa: E402
sys.path.insert(0, V3 + "/contract")
import axes as AX  # noqa: E402
import validate as VAL  # noqa: E402
sys.path.insert(0, V3 + "/ledger")
import ledger as LG  # noqa: E402
sys.path.insert(0, V3 + "/strings")
import registry as REG  # noqa: E402

ROOT = Path(V3).parents[1]  # PORTABLE (path)
FROZEN_DIR = ROOT / "submission/halo/competition/assay_lab/envs/cellpainting"
PIN = {"env.py": "510dc8cee1a15976e62ba3ac0e176c7267c090880041f0edf36a31e2aa092c13",
       "menu.py": "15784624c2223376328f80dde8fdbea16967b65e5d1841f65c30dbbb35982a0d"}
PREFIX = {"train": "v3tr", "ho_open": "v3ho", "ho_sealed": "v3hs"}
DEFAULT_SEED = {"train": 6, "ho_open": 11, "ho_sealed": 13}
FMS = ("FM1", "FM2", "FM3", "FM4")
TRAIN_PER_FM = 150
HO_PER_FM = {"FM1": 50, "FM2": 0, "FM3": 50, "FM4": 50}
HO_BUILD_PER_FM = {"FM1": 64, "FM2": 0, "FM3": 64, "FM4": 64}
TRAP_FORCE_PCT = 40  # A1f replicate members: share (by item-id hash, verdict-blind) whose re-imaged pair is listed first
BANNED_CORES = {"BRD-K32730239"}
GEN_NAME = "v3/cp/gen.py"


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cj(o) -> str:
    return json.dumps(o, separators=(",", ":"), ensure_ascii=False)


def code_sha() -> str:
    # PORTABLE (sha): the pinned original's value, so generator.code_sha256 and the pinned episode files stay byte-identical; see portable/CODE_MAP.json
    return "6680b8932e37c2916016e52c75622ba86bf859e3a9cc831164d9e76f7656d12d"


# ---------------- frozen env (sha-pinned; identical bytes to assay_lab/cellpainting/code/env.py and menu.py) ----------------
def frozen_env():
    for f, want in PIN.items():
        assert sha_file(FROZEN_DIR / f) == want, f"frozen {f} changed"
    assert sha_file(Path(M.__file__)) == PIN["menu.py"], "build_code/menu.py must stay byte-identical to the frozen menu"
    spec = importlib.util.spec_from_file_location("cp_env_frozen", FROZEN_DIR / "env.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # its `import menu` resolves to the byte-identical build_code/menu.py (asserted above)
    assert sha_file(Path(mod.M.__file__)) == PIN["menu.py"]
    mod.CP = WORK  # as cp_runner sets cp_env.CP = data_root / "cellpainting"
    return mod


FE = frozen_env()
ENV_TAG = "cellpainting@" + PIN["env.py"][:12]


def mem_env(public: dict, hidden: dict, item: dict, outs: dict):
    """The frozen AssayLabEnv with reset() reproduced in memory (no file reads): the same 9 assignments reset() makes; step() and
    score() are the frozen code."""
    env = FE.AssayLabEnv.__new__(FE.AssayLabEnv)
    env.cases, env.hidden = {public["case_id"]: public}, {public["case_id"]: hidden}
    env.budget, env.max_actions, env.cap = M.BUDGET, M.MAX_ACTIONS, M.MAX_ACTIONS - 1
    env.case = public
    env.split = public["case_id"].split("_")[0]
    env.item = item
    env.ids = [a["Acquisition_ID"] for a in item["acquisitions"]]
    env.table = outs
    env.left, env.n_actions, env.n_invalid, env.done = env.budget, 0, 0, False
    env.trajectory, env.final = [], None
    return env, M.first_prompt(public["claim"], env.budget, env.max_actions, desc=public.get("description"))


def file_env(prefix: str):
    return FE.AssayLabEnv(cases_path=str(WORK / f"cases/{prefix}_public.jsonl"), hidden_path=str(WORK / f"cases/{prefix}_hidden.jsonl"))


# ---------------- held-out cache (in memory; own feature selection per side) ----------------
def ho_cache(split, quiet):
    R = S.registry()[split]
    part = json.loads(MC.PART.read_text())
    with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
        out, prov = MC.assemble(split, R, "eval", verbose=not quiet)
    # every analysable treatment compound is eval-partition (and never the banned core)
    ev = set(part["cmp_eval_core"])
    for k, pl in out["plates"].items():
        m = pl["meta"]
        trt = set(m.Metadata_broad_sample[m.Metadata_pert_type.eq("trt")].astype(str))
        assert all(c[:13] in ev and c[:13] not in BANNED_CORES for c in trt), k
    return out, prov


def ho_cfg():
    return {"moa": ["cmpho"], "cmp": ["cmpho"], "single": ["cmpho"], "fixed": ["cmpho"], "act": ["cmpho"], "same_cond": True,
            "n": dict(HO_BUILD_PER_FM)}


# ---------------- pair construction (= build.main's per-slot loop, in memory) ----------------
def build_pairs(split, seeds, quiet):
    src = B.Src(split)
    with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
        P = B.pools(src)
    pairs, shortfall = [], []
    gid = 0
    for seed in seeds:
        B.SEED[split] = seed
        jobs = B.plan(split)
        for pid, (fm, claim, pt, structs, gs) in enumerate(jobs):
            res = None
            alts = [gs] + [{k: B.src_list(split, structs[k])[(B.src_list(split, structs[k]).index(gs[k]) + j) % len(B.src_list(split, structs[k]))]
                            for k in gs} for j in range(1, max(len(B.src_list(split, structs[k])) for k in gs))]
            for a_i, g_try in enumerate(alts):
                try:
                    with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
                        res = B.build_pair(src, P, split, pid, claim, list(pt), structs, g_try)
                    if a_i:
                        shortfall.append({"seed": seed, "pid": pid, "fm": fm, "action": "source_advanced", "from": gs, "to": g_try}); gs = g_try
                    break
                except RuntimeError:
                    pass
            if res is None:
                shortfall.append({"seed": seed, "pid": pid, "fm": fm, "action": "dropped", "structs": structs, "groups": gs})
                continue
            T, mem, nT = res
            order = list(np.random.default_rng([7, seed, pid]).permutation(2))
            pairs.append({"gid": gid, "seed": seed, "pid": pid, "fm": fm, "claim_type": claim, "pair_type": pt.replace("C", "R"), "T": T,
                          "T_draws": nT, "members": [mem[o] for o in order]})
            gid += 1
        if not quiet:
            print(f"seed {seed}: {sum(p['seed'] == seed for p in pairs)} pairs", flush=True)
    return pairs, shortfall


def select(pairs, prefix, per_fm):
    by = defaultdict(list)
    for p in pairs:
        p["pair_id"] = f"{prefix}_p{p['gid']:03d}"
        by[p["fm"]].append(p)
    keep = []
    for fm in FMS:
        ranked = sorted(by[fm], key=lambda p: hashlib.sha256(("v3-cp-select|" + p["pair_id"]).encode()).hexdigest())
        keep += ranked[:per_fm[fm]]
    return sorted(keep, key=lambda p: p["gid"])


def trap_reorder(item, iid):
    """Re-imaged pair listed first (verdict-blind hash of the item id). Acquisition order changes no value: every engine statistic is
    symmetric in its pair and the proofs enumerate pairs as sets; outputs are computed after this."""
    acq = item["acquisitions"]
    bc = Counter(a["Assay_Plate_Barcode"] for a in acq)
    dup = [b for b, n in bc.items() if n >= 2]
    if not dup or int(hashlib.sha256(("v3-cp-trap|" + iid).encode()).hexdigest(), 16) % 100 >= TRAP_FORCE_PCT:
        return False
    first = [a for a in acq if a["Assay_Plate_Barcode"] == dup[0]][:2]
    item["acquisitions"] = first + [a for a in acq if a not in first]
    return True


# ---------------- wording ----------------
def frame_entries():
    """Registry entries: frozen train templates (pool frozen) + the new frames (pool train)."""
    ents = []
    for ct in ("replicate", "specificity", "activity"):
        for tid in sorted(TPL[ct]):
            for w, text in enumerate(TPL[ct][tid]):
                ents.append({"id": f"cp:frozen:{ct}:{tid}:{w}", "text": text, "author": "agent-code:claude", "kind": "claim_frame", "pool": "frozen",
                             "family": "cp", "claim_type": ct, "source_file": f"assay_lab/cellpainting/code/templates_train.py#TRAIN['{ct}']['{tid}'][{w}]",
                             "note": "frozen CP train template (v4 SEEN+HELDOUT wording, Stage-0 train split); copied unchanged"})
        for i, text in enumerate(NEW_FRAMES[ct]):
            ents.append({"id": f"cp:train:{ct}:n{i:02d}", "text": text, "author": "agent-code:claude", "kind": "claim_frame", "pool": "train",
                         "family": "cp", "claim_type": ct, "source_file": "assay_lab/v3/cp/frames_train.py#NEW",
                         "note": "W3 short frame (D2: agent-written frames count as code; <= 12 per claim type)"})
    return ents


def slots_for(T):
    return {"T": f"{T:.2f}", "Tp": f"{round(T * 100):d}"}


def assign_wording(pairs, ents):
    """Per claim type, pairs in id order cycle through a fixed seeded permutation of that type's frames (frozen + train)."""
    by_ct = defaultdict(list)
    for e in ents:
        by_ct[e["claim_type"]].append(e)
    cnt = Counter()
    for p in pairs:
        ct = p["claim_type"]
        frames = sorted(by_ct[ct], key=lambda e: hashlib.sha256(("v3-cp-frame|" + e["id"]).encode()).hexdigest())
        e = frames[cnt[ct] % len(frames)]; cnt[ct] += 1
        p["string_id"], p["slots"] = e["id"], slots_for(p["T"])
        p["claim"] = REG.render(e, p["slots"])
        p["wording_pool"] = e["pool"]


# ---------------- main build ----------------
def build(split, seed, dry, quiet):
    t0 = time.time()
    prefix = PREFIX[split]
    if split == "train":
        seeds = [seed, seed + 1, seed + 2, seed + 3]
        per_fm = {fm: TRAIN_PER_FM for fm in FMS}
    else:
        cache, prov = ho_cache(split, quiet)
        E.MEM[split] = cache
        B.CFG[split] = ho_cfg()
        seeds = [seed]
        per_fm = HO_PER_FM
    B.SEED[split] = seeds[0]
    pairs_all, shortfall = build_pairs(split, seeds, quiet)
    pairs = select(pairs_all, prefix, per_fm)
    ents = frame_entries()
    assign_wording(pairs, ents)
    items, outs, pub, hid = {}, {}, [], []
    trap_forced = 0
    for p in pairs:
        p["case_ids"] = []
        for r, (kind, m) in enumerate(p["members"]):
            iid = f"{p['pair_id']}_{'xy'[r]}"
            it = dict(m["item"]); it["item_id"] = iid
            assert it["split"] == split
            if m["info"]["structure"] == "A1f":
                trap_forced += trap_reorder(it, iid)
            perts = it["perturbations"]
            assert not any(str(c)[:13] in BANNED_CORES for c in perts), iid
            ctx = E.Ctx(it)
            ids = [a["Acquisition_ID"] for a in it["acquisitions"]]
            d = {}
            for a, prm in M.all_engine_calls(ids):
                d[M.ref_of(a, prm)] = E.run(it, a, prm, ctx)
            d = json.loads(json.dumps(d, sort_keys=True))  # exactly what the env reads back from outputs_<prefix>.json
            items[iid], outs[iid] = it, d
            verdict = {"S": "supported", "C": "refuted", "U": "unresolved"}[kind]
            ct = p["claim_type"]
            dec = PR.proofs({"case_id": iid, "claim_type": ct, "verdict": verdict, "decisive": m["decisive"]}, it, d)
            for g in dec:  # stored proof values equal the precomputed outputs
                for e in g:
                    assert d[e["ref"]][e["field"]] == e["value"], (iid, e)
            pub.append({"case_id": iid, "family": "cellpainting", "claim": p["claim"], "description": M.description(), "menu": M.menu_public(),
                        "budget": M.BUDGET, "max_actions": M.MAX_ACTIONS, "item_id": iid})
            hid.append({"case_id": iid, "item_id": iid, "split": split, "pair_id": p["pair_id"], "fm": p["fm"], "claim_type": ct,
                        "pair_type": p["pair_type"], "template_id": p["string_id"], "wording": 0, "T": p["T"], "rule": B.RULE[ct],
                        "verdict": verdict, "decisive": dec, "decisive_v01": m["decisive"], "scorer_contract": "SPEC v0.2",
                        "structure": m["info"]["structure"], "source_group": m["info"]["source_group"], "trap_value": m["info"]["trap_value"],
                        "design_tries": m["info"]["design_tries"], "T_draws": p["T_draws"], "builder_seed": p["seed"], "builder_pid": p["pid"],
                        "source_keys": sorted({a["source_key"] for a in it["acquisitions"]})})
            p["case_ids"].append(iid)
    pubd, hidd = {r["case_id"]: r for r in pub}, {r["case_id"]: r for r in hid}
    # ---------------- write the env's files (not in dry-run) ----------------
    if not dry:
        (WORK / "data").mkdir(parents=True, exist_ok=True); (WORK / "cases").mkdir(parents=True, exist_ok=True)
        with open(WORK / f"data/items_{prefix}.jsonl", "w") as f:
            for iid in sorted(items):
                f.write(json.dumps(items[iid], sort_keys=True) + "\n")
        (WORK / f"data/outputs_{prefix}.json").write_text(json.dumps(outs, sort_keys=True))
        for name, rows in (("public", pub), ("hidden", hid)):
            with open(WORK / f"cases/{prefix}_{name}.jsonl", "w") as f:
                for r in rows:
                    f.write(json.dumps(r, sort_keys=True) + "\n")
        FE._items.cache_clear(); FE._outputs.cache_clear(); FE._jsonl.cache_clear()
    # ---------------- routes ----------------
    openers = RT.assign_openers({ct: [p["claim"] for p in pairs if p["claim_type"] == ct] for ct in ("replicate", "specificity", "activity")})
    mem_list = [(cid, hidd[cid]["claim_type"], openers[pubd[cid]["claim"]], RT.visible_class(hidd[cid]["claim_type"], outs[cid]))
                for cid in sorted(pubd)]
    subs = RT.assign_subs(mem_list)
    fenv = None if dry else file_env(prefix)
    episodes, facts_by = [], {}
    pair_of = {cid: p for p in pairs for cid in p["case_ids"]}
    gsha = code_sha()
    for cid in sorted(pubd):
        pu, hi, p = pubd[cid], hidd[cid], pair_of[cid]
        ct = hi["claim_type"]
        env, first = mem_env(pu, hi, items[cid], outs[cid])
        actions = []

        def do(a, env=env, actions=actions):
            actions.append(a)
            obs, done, info = env.step(a)
            assert not info.get("invalid"), (cid, a, obs)
            s = env.trajectory[-1]
            return s.get("output"), s.get("ref")

        facts = RT.run_route(do, ct, p["T"], openers[pu["claim"]], subs[cid])
        sc = env.score()
        # decision-state identity: the prompt at decision k is fixed by the claim, the earlier actions and the earlier outputs
        ROWKEYS[cid] = [hashlib.sha256((pu["claim"] + "\x00" + cj(actions[:k]) + "\x00" + cj([s.get("output") for s in env.trajectory[:k]])
                                        + "\x00" + cj(actions[k])).encode()).hexdigest() for k in range(len(actions))]
        assert sc["strict"] == 1 and sc["verdict_accuracy"] == 1, (cid, sc, actions)
        if fenv is not None:  # second replay: the file-based frozen env exactly as the eval loads it
            assert fenv.reset(cid) == first
            for a in actions:
                fenv.step(a)
            sc2 = fenv.score()
            assert sc2 == sc, (cid, sc, sc2)
        n_act = len(actions) - 1
        ev_refs = {e["ref"] for e in actions[-1]["evidence"]}
        orient_cited = [r for r in ev_refs if any(o in r for o in RT.ORIENTATION)]
        assert not orient_cited and len(facts["orientation"]) <= 1, (cid, facts)
        facts_by[cid] = facts
        names = [a.get("target") if a["action"] == "inspect" else a.get("name") for a in actions[:-1]]
        plan_shape = facts["opener"] + ("/" + facts["sub"] if facts["sub"] != "none" else "") + ":" + ">".join(names)
        acq = items[cid]["acquisitions"]
        lab = "jump_moa_stain3" if hi["source_group"].startswith("moa") else "cpjump1"
        units = [{"type": "lab", "value": lab}]
        for cell in sorted({a["Cell_type"] for a in acq}):
            units.append({"type": "cell_line", "value": cell, "lab": lab})
        for b in sorted({a["Assay_Plate_Barcode"] for a in acq}):
            units.append({"type": "cp_barcode", "value": b})
        for c in sorted(items[cid]["perturbations"]):
            units.append({"type": "compound", "value": c, "lab": lab, "cp": True})
        ep = {"episode_id": AX.episode_id("cp", GEN_NAME, p["seed"], cid), "family": "cp", "env": ENV_TAG, "split": split, "units": units,
              "public": pu, "hidden": hi,
              "claim_spec": {"claim_type": ct, "semantics": {"statistic": ct, "rule": B.RULE[ct], "comparison": "value > T", "T": p["T"]},
                             "slots": p["slots"]},
              "claim_render": {"string_id": p["string_id"], "slots": p["slots"]},
              "axes": {"claim_type": ct, "operator": None, "verdict": hi["verdict"], "schema_id": "cp_spec_v0.2_acquisitions", "column_order": [],
                       "column_order_class": "train" if split == "train" else "heldout", "n_rows": len(acq), "plan_shape": plan_shape,
                       "n_actions": n_act, "nulls": 0, "wording_pool": p["wording_pool"], "fm": hi["fm"], "pair_type": hi["pair_type"],
                       "structure": hi["structure"], "source_group": hi["source_group"], "n_physical_plates": len({a["Assay_Plate_Barcode"] for a in acq}),
                       "opener": facts["opener"], "sub": facts["sub"], "orientation": facts["orientation"],
                       "trap_first": facts["trap_first"], "builder_seed": p["seed"]},
              "trajectory": actions,
              "oracle": {"strict": True, "verdict_accuracy": True, "proof_cited": bool(sc["proof_cited"]), "citations_valid": bool(sc["citations_valid"]),
                         "cost": sc["cost"], "n_actions": sc["n_actions"], "scorer": "frozen env.score_trajectory (" + ENV_TAG + ")",
                         "replay": "memory" if fenv is None else "memory+file"},
              "generator": {"name": GEN_NAME, "seed": p["seed"], "code_sha256": gsha},
              "render": "placeholder", "pair_key": p["pair_id"]}
        episodes.append(ep)
    # ---------------- checks ----------------
    inval = [(e["episode_id"], VAL.validate_episode(e)) for e in episodes]
    inval = [x for x in inval if x[1]]
    led = [(e["public"]["case_id"], LG.check_episode(e)) for e in episodes]
    led = [x for x in led if x[1]]
    reg = {x["id"]: x for x in ents}
    render_bad = [e["public"]["case_id"] for e in episodes if REG.render(reg[e["claim_render"]["string_id"]], e["claim_render"]["slots"]) != e["public"]["claim"]]
    if split != "train":  # held-out: compounds must all be eval-partition (the ledger does not enforce this for ho_*)
        comp_bad = [e["public"]["case_id"] for e in episodes for u in e["units"] if u["type"] == "compound" and LG.cp_compound_label(u["value"]) != "eval_shared"]
    else:
        comp_bad = [e["public"]["case_id"] for e in episodes for u in e["units"] if u["type"] == "compound" and LG.cp_compound_label(u["value"]) != "train"]
    ids = [e["episode_id"] for e in episodes]
    assert len(ids) == len(set(ids))
    ITEMS_REF.clear(); ITEMS_REF.update(items)
    rep = report(split, episodes, pairs, pairs_all, shortfall, trap_forced, inval, led, render_bad, comp_bad, time.time() - t0, seeds)
    return episodes, ents, rep, items, outs


def report(split, eps, pairs, pairs_all, shortfall, trap_forced, inval, led, render_bad, comp_bad, secs, seeds):
    ax = lambda k: dict(sorted(Counter(str(e["axes"][k]) for e in eps).items()))  # noqa: E731
    acts = Counter()
    for e in eps:
        for a in e["trajectory"]:
            acts[a.get("target") if a["action"] == "inspect" else (a.get("name") or a["action"])] += 1
    vct = defaultdict(Counter)
    for e in eps:
        vct[e["axes"]["claim_type"]][e["axes"]["verdict"]] += 1
    rep_retr = [e for e in eps if e["axes"]["claim_type"] == "replicate" and any(a.get("name") == "retrieval" for a in e["trajectory"])]
    trap = sum(bool(e["axes"]["trap_first"]) for e in rep_retr)
    ok_avoid = 0
    for e in rep_retr:
        if not e["axes"]["trap_first"]:
            continue
        cid = e["public"]["case_id"]
        r = next(a for a in e["trajectory"] if a.get("name") == "retrieval")
        acq_bc = {x["Acquisition_ID"]: x["Assay_Plate_Barcode"] for x in ITEMS_REF[cid]["acquisitions"]}
        ok_avoid += acq_bc[r["args"]["acquisition_a"]] != acq_bc[r["args"]["acquisition_b"]]
    n_dec = Counter(len(e["trajectory"]) for e in eps)
    return {
        "split": split, "builder_seeds": seeds, "pairs_built": len(pairs_all), "pairs_kept": len(pairs), "episodes": len(eps),
        "shortfall": shortfall,
        "pairs_built_per_fm": dict(sorted(Counter(p["fm"] for p in pairs_all).items())),
        "pairs_kept_per_fm": dict(sorted(Counter(p["fm"] for p in pairs).items())),
        "verdict": ax("verdict"), "verdict_share": {k: round(v / len(eps), 4) for k, v in Counter(e["axes"]["verdict"] for e in eps).items()},
        "verdict_per_claim_type": {k: dict(sorted(v.items())) for k, v in sorted(vct.items())},
        "fm_verdict": dict(sorted(Counter(e["axes"]["fm"] + "/" + e["axes"]["verdict"] for e in eps).items())),
        "claim_type": ax("claim_type"), "fm": ax("fm"), "pair_type_members": ax("pair_type"), "structure": ax("structure"),
        "source_group": ax("source_group"), "wording_pool": ax("wording_pool"),
        "distinct_claim_strings": len({e["public"]["claim"] for e in eps}), "distinct_string_ids": len({e["claim_render"]["string_id"] for e in eps}),
        "n_rows(acquisitions)": ax("n_rows"), "n_physical_plates": ax("n_physical_plates"), "n_actions": ax("n_actions"),
        "decisions_per_episode": dict(sorted(n_dec.items())), "plan_shape": ax("plan_shape"), "opener": ax("opener"),
        "orientation_steps": dict(Counter(o for e in eps for o in e["axes"]["orientation"])),
        "action_targets(episode-level)": dict(acts.most_common()),
        "trap": {"denominator": "replicate-claim episodes whose oracle runs a `retrieval`", "n": len(rep_retr), "trap_first": trap,
                 "share": round(trap / max(1, len(rep_retr)), 4), "trap_first_and_oracle_avoids_pair": ok_avoid, "A1f_items_forced": trap_forced},
        "action_coverage_G3": coverage(eps),
        "oracle_strict": f"{len(eps)}/{len(eps)}", "validator_invalid": len(inval), "validator_examples": inval[:5],
        "ledger_violations": len(led), "ledger_examples": led[:5], "claim_render_mismatch": len(render_bad),
        "compound_partition_violations": len(comp_bad), "runtime_s": round(secs, 1)}


ITEMS_REF = {}
ROWKEYS = {}


def coverage(eps):
    """G3 on training targets: every menu action in >= max(40, 2% of rows) target rows; raw rows and rows deduplicated on identical
    (prompt, target)."""
    names = list(M.MENU)
    raw, ded, seen = Counter(), Counter(), set()
    n_raw = 0
    for e in eps:
        for a, key in zip(e["trajectory"], ROWKEYS[e["public"]["case_id"]]):
            nm = a.get("target") if a["action"] == "inspect" else (a.get("name") or a["action"])
            n_raw += 1; raw[nm] += 1
            if key not in seen:
                seen.add(key); ded[nm] += 1
    n_ded = len(seen)
    thr_raw, thr_ded = max(40, 0.02 * n_raw), max(40, 0.02 * n_ded)
    return {"rows_raw": n_raw, "rows_dedup": n_ded, "threshold_raw": round(thr_raw, 1), "threshold_dedup": round(thr_ded, 1),
            "per_action": {nm: {"raw": raw[nm], "dedup": ded[nm], "ok_raw": raw[nm] >= thr_raw, "ok_dedup": ded[nm] >= thr_ded} for nm in names},
            "verdict_rows": {"raw": raw["verdict"], "dedup": ded["verdict"]},
            "all_13_ok_raw": all(raw[nm] >= thr_raw for nm in names), "all_13_ok_dedup": all(ded[nm] >= thr_ded for nm in names)}


def action_roles(eps, items_by, outs_by):
    """Which of the 8 actions unused by the old SFT can be decisive: enumerated from every hidden `decisive` proof set over these items."""
    names = ["retrieval_all_pairs", "position_all_pairs", "same_position_match_rate", "replicate_similarity", "activity_fraction",
             "activity_summary", "dmso_consistency", "edge_effect"]
    in_proofs = defaultdict(Counter)
    for e in eps:
        h = e["hidden"]
        seen = set()
        for g in h["decisive"]:
            for d in g:
                nm = d["ref"].split(":")[1]
                seen.add((nm, d["field"]))
        for nm, f in seen:
            in_proofs[nm][f"{h['claim_type']}/{h['verdict']}/{h['structure']}:{f}"] += 1
    roles = {}
    for nm in names:
        ev = dict(sorted(in_proofs[nm].items()))
        n = sum(1 for e in eps if any(d["ref"].split(":")[1] == nm for g in e["hidden"]["decisive"] for d in g))
        roles[nm] = {"role": "decisive" if n else "orientation-only", "members_with_this_action_in_a_proof": n, "proof_slots": ev}
    roles["dmso_consistency"]["proofs_py"] = ("proofs.py lists analysis:dmso_consistency value=null / n_acquisition_pairs=0 only for an unresolved "
                                             "replicate member with a SINGLE acquisition; the builder's A3 structure always supplies 2-3 "
                                             "re-imagings, so no train item has one -> orientation-only in this build")
    roles["activity_fraction"]["proofs_py"] = ("analysis:activity_fraction:<all|X> max/min_dmso_wells_per_acquisition or n_dmso_wells is a "
                                              "missingness proof for unresolved ACTIVITY members (C3); for supported/refuted members the "
                                              "DMSO-median reference is never a proof (the rule uses the 95th percentile = control dmso)")
    roles["retrieval_all_pairs"]["proofs_py"] = ("value: replicate members with no same-plate pair (A2), specificity members where no "
                                                "perturbation shares a position across acquisitions (xc); n_eligible_queries=0 in "
                                                "specificity missingness proofs")
    roles["position_all_pairs"]["proofs_py"] = ("value: specificity members whose every acquisition pair has eligible position-controlled "
                                               "queries (xc, x2); n_eligible_queries=0 in specificity missingness proofs")
    for nm in ("same_position_match_rate", "replicate_similarity", "activity_summary", "edge_effect"):
        roles[nm]["proofs_py"] = "never named by proofs.py or build.decisive_sets: no rule judges a claim by this statistic"
    return roles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "ho_open", "ho_sealed"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    seed = DEFAULT_SEED[a.split] if a.seed is None else a.seed
    if a.split == "ho_sealed" and not a.dry_run:
        raise SystemExit("ho_sealed is written only by W7's seal step; builders run --split ho_sealed --dry-run (counts only)")
    quiet = a.split == "ho_sealed"
    eps, ents, rep, items, outs = build(a.split, seed, a.dry_run, quiet)
    if a.split == "ho_sealed":
        print(json.dumps({"split": "ho_sealed", "dry_run": True, "pairs_built": rep["pairs_built"], "pairs_kept": rep["pairs_kept"],
                          "episodes": rep["episodes"], "strict": rep["oracle_strict"], "ledger_violations": rep["ledger_violations"],
                          "validator_invalid": rep["validator_invalid"], "compound_partition_violations": rep["compound_partition_violations"],
                          "verdict": rep["verdict"], "pairs_kept_per_fm": rep["pairs_kept_per_fm"]}))
        return
    if not a.dry_run:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            for e in eps:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")  # construction order: trajectory actions keep the reply-format key order
        if a.split == "train":
            REG.write_entries("cp", ents)
            spec = {}
            for ct in ("replicate", "specificity", "activity"):
                ex = next(e for e in eps if e["axes"]["claim_type"] == ct)
                spec[ct] = {"slots": ["T", "Tp"], "slot_format": {"T": "threshold as a fraction, 2 decimals (0.35-0.65)", "Tp": "round(100*T), integer percent"},
                            "semantics": f"claim(T) := statistic > T, judged by the published measurement rule: {B.RULE[ct]}",
                            "example": ex["public"]["claim"], "example_slots": ex["claim_render"]["slots"]}
            (CPV3 / "slot_spec.json").write_text(json.dumps(spec, indent=1))
            (CPV3 / "action_roles.json").write_text(json.dumps(action_roles(eps, items, outs), indent=1))
        (CPV3 / f"build_report_{a.split}.json").write_text(json.dumps(rep, indent=1))
    printable = {k: v for k, v in rep.items() if k not in ("plan_shape", "shortfall", "validator_examples", "ledger_examples")}
    print(json.dumps(printable, indent=1))



if __name__ == "__main__":
    main()
