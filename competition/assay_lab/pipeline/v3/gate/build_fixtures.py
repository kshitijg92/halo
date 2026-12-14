"""Small schema-conformant fixture episodes for the W6 gate runner, built from existing TRAIN-split data only.

  growth : growth_proto.py's approach (BRCA replicate-aware panels, frozen regular sentences); train lines -> train,
           GH-L open lines (ledger ho_open) -> ho_open
  cp     : cellpainting/cases/train_public.jsonl + train_hidden.jsonl (+ items/outputs_train), oracle routes from the hidden proofs
  v2     : v2 pilot TRAIN items whose tables hold only V3-train cell lines (tables copied to fixtures/v2/tables)
  kill   : kill TRAIN items (M1, M2, M4, M3 BRCA) whose tables hold only V3-train lines (tables copied to fixtures/kill/tables)

Writes only gate/fixtures/. Claim strings that are not in the W0 registry go to fixtures/registry_fixture.jsonl
(pool frozen, real author and source file). Fixtures are gate test inputs, never training data.
Usage: python3 -I -B gate/build_fixtures.py"""
import csv
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import permutations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

common.setup()
import axes as AX  # noqa: E402
import ledger  # noqa: E402
import registry as REG  # noqa: E402

FX = common.FIXTURES
SEED = 20261204
CODE_SHA = common.file_sha(__file__)
REG_FX = []


def write(fam, split, eps):
    d = FX / fam
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{split}.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in eps))


def base(fam, split, key, public, hidden, units, spec, render, axes_, traj, env):
    eid = AX.episode_id(fam, "w6_fixture", SEED, f"{split}/{key}")
    return {"episode_id": eid, "family": fam, "env": env, "split": split, "units": units, "public": public, "hidden": hidden,
            "claim_spec": spec, "claim_render": render, "axes": axes_, "trajectory": traj,
            "oracle": {"strict": True, "verdict_accuracy": True, "note": "fixture; G0 re-checks"},
            "generator": {"name": "w6_fixture", "seed": SEED, "code_sha256": CODE_SHA}, "render": "placeholder", "pair_key": eid}


# ------------------------------------------------------------------ growth
def growth():
    g0 = common.ROOT / "overnight_assay/growth_stage0"
    sys.path.insert(0, str(g0))
    import growth as G
    env = "growth_stage0@" + common.file_sha(g0 / "growth.py")[:12]
    reg = REG.load()
    by_cond = defaultdict(list)
    lab_of = lambda line: ledger.label({"type": "cell_line", "value": line, "lab": "brca_lsp"}, "growth")  # noqa: E731
    keep = {"train", "ho_open"}
    for n, r in enumerate(csv.DictReader((common.ROOT / "overnight_assay/grvalues.csv").open()), 2):
        if lab_of(r["cell_line"]) not in keep:
            continue
        try:
            e, b, v = (float(Decimal(r[k]).quantize(Decimal("0.01"))) for k in ("cell_count", "cell_count__time0", "cell_count__ctrl"))
        except Exception:
            continue
        if not (all(map(math.isfinite, (e, b, v))) and float(r["concentration"]) > 0 and 0 <= e < v and b > 0):
            continue
        by_cond[(r["cell_line"], r["agent"], float(r["concentration"]))].append({"id": f"brca/{n}", "endpoint": e, "time_zero": b, "vehicle": v})
    rows = []
    for (line, comp, dose), rs in by_cond.items():
        for i, x in enumerate(rs, 1):
            rows.append(dict(x, cell_line=line, compound=comp, dose_uM=dose, density=None, replicate=i))
    by_lc = defaultdict(list)
    for x in rows:
        by_lc[(x["cell_line"], x["compound"])].append(x)
    orders = {c: [p for p in permutations(AX.GROWTH_COLS) if AX.growth_order_class(p) == c] for c in ("train", "heldout")}
    rng = random.Random(SEED)
    for split, n_per_cell in (("train", 15), ("ho_open", 4)):
        pool = [x for x in rows if lab_of(x["cell_line"]) == split]
        rng.shuffle(pool)
        cells, out = Counter(), []
        for t in pool:
            if len(out) >= 12 * n_per_cell:
                break
            intent = rng.choice(["loss", "half", "both", "either"])
            mask = rng.choice([None, None, "time_zero", "vehicle"])
            facts = {"time_zero": t["time_zero"], "vehicle": t["vehicle"]}
            if mask:
                facts[mask] = None
            label = G.decide(intent, t["endpoint"], facts)
            if cells[(intent, label)] >= n_per_cell:
                continue
            others = [x for x in by_lc[(t["cell_line"], t["compound"])] if x["id"] != t["id"]]
            k = min(len(others), rng.choice([1, 1, 2, 3, 4]))
            if k == 0:
                continue
            panel = [t] + rng.sample(others, k)
            rng.shuffle(panel)
            full = list(rng.choice(orders["train" if split == "train" else "heldout"]))
            cols = [c for c in full if c != "density" and (c != "replicate" or any(x["replicate"] > 1 for x in panel))]
            tab = [dict(x, ref="ABCDEF"[i]) for i, x in enumerate(panel)]
            tref = next(x["ref"] for x in tab if x["id"] == t["id"])
            cond = {k2: t[k2] for k2 in ("cell_line", "compound", "dose_uM", "replicate") if "replicate" in cols or k2 != "replicate"}
            sid = f"w0:growth:regular:{intent}"
            claim = REG.render(reg[sid], {})
            cid = hashlib.sha256(f"v3fx/growth/{split}/{t['id']}".encode()).hexdigest()[:20]
            public = {"case_id": cid, "family": "growth", "claim": claim,
                      "description": {"condition": cond, "measurement_rule": G.RULE_TEXT, "table": [cols] + [[x[c] for c in cols] for x in tab]},
                      "menu": G.MENU, "budget": 2}
            controls = {}
            for x in tab:
                m = rng.choice([None, None, "time_zero", "vehicle"]) if x["id"] != t["id"] else mask
                controls[x["ref"]] = {"time_zero": None if m == "time_zero" else x["time_zero"], "vehicle": None if m == "vehicle" else x["vehicle"]}
            hidden = {"case_id": cid, "rule": intent, "verdict": label, "target": tref, "controls": controls,
                      "source_refs": {x["ref"]: x["id"] for x in tab}}
            shape = rng.choice(["minimal", "complete", "reversed"])
            keys = list(G.KEYS[intent])[::-1] if shape == "reversed" else list(G.KEYS[intent])
            opened, plan = {}, []
            for key in keys:
                if shape != "complete" and G.decide(intent, t["endpoint"], opened) is not None:
                    break
                plan.append({"action": "control", "name": key, "args": {"ref": tref}})
                opened[key] = controls[tref][key]
            verdict = G.decide(intent, t["endpoint"], opened)
            ev = [{"ref": tref, "field": "endpoint", "value": t["endpoint"]}] + [{"ref": tref, "field": k2, "value": v2} for k2, v2 in opened.items()]
            plan.append({"action": "verdict", "verdict": verdict, "evidence": ev})
            E = G.Episode(public, hidden)
            for a in plan:
                E.step(a)
            if not E.score()["strict"]:
                continue
            units = [{"type": "lab", "value": "brca_lsp"}, {"type": "cell_line", "value": t["cell_line"], "lab": "brca_lsp"},
                     {"type": "compound", "value": t["compound"]}] + [{"type": "dose", "value": d} for d in sorted({x["dose_uM"] for x in tab})]
            ax = {"claim_type": intent, "operator": None, "verdict": label, "schema_id": "growth_brca", "column_order": list(full), "columns_shown": cols,
                  "column_order_class": AX.growth_order_class(full), "n_rows": len(tab), "plan_shape": shape, "n_actions": len(plan),
                  "nulls": sum(v is None for v in controls[tref].values()), "wording_pool": "frozen"}
            spec = {"claim_type": intent, "semantics": {"keys": list(G.KEYS[intent])}, "slots": {}}
            out.append(base("growth", split, t["id"], public, hidden, units, spec, {"string_id": sid, "slots": {}}, ax, plan, env))
            cells[(intent, label)] += 1
        write("growth", split, out)
        print("growth", split, len(out), dict(Counter(e["axes"]["verdict"] for e in out)))


# ------------------------------------------------------------------ cp
def cp_action(ref):
    p = ref.split(":")
    if p[0] == "inspect":
        return {"action": "inspect", "target": p[1]}
    kind, name = p[0], p[1]
    if name in ("retrieval", "position", "same_position_match_rate", "replicate_similarity"):
        return {"action": kind, "name": name, "args": {"acquisition_a": p[2], "acquisition_b": p[3]}}
    if name in ("activity_fraction", "dmso"):
        return {"action": kind, "name": name, "args": {"acquisition": p[2]}}
    return {"action": kind, "name": name, "args": {}}


def cp():
    CP = common.LAB / "cellpainting"
    sys.path.insert(0, str(CP / "code"))
    import menu as M
    import templates_train as TT
    env = "cellpainting@" + common.file_sha(CP / "code/env.py")[:12]
    pubs = [json.loads(l) for l in (CP / "cases/train_public.jsonl").read_text().splitlines()]
    hids = {h["case_id"]: h for h in (json.loads(l) for l in (CP / "cases/train_hidden.jsonl").read_text().splitlines())}
    items = {r["item_id"]: r for r in (json.loads(l) for l in (CP / "data/items_train.jsonl").read_text().splitlines())}
    outs = json.loads((CP / "data/outputs_train.json").read_text())
    pairs = sorted({hids[p["case_id"]]["pair_id"] for p in pubs})
    rng = random.Random(SEED)
    keep_pairs = set(rng.sample(pairs, 110))
    out, regs, used = [], {}, set()
    for pub in pubs:
        h = hids[pub["case_id"]]
        # one member per pair: pair mates share the claim, so both members' first prompts are identical (see GATES G1d notes)
        if h["pair_id"] not in keep_pairs or h["pair_id"] in used:
            continue
        it, o = items[pub["item_id"]], outs[pub["item_id"]]
        best = None
        for alt in h["decisive"]:
            acts = []
            for d in alt:
                a = cp_action(d["ref"])
                if a not in acts:
                    acts.append(a)
            if any("acquisition_a" in (a.get("args") or {}) or (a.get("args") or {}).get("acquisition", "all") != "all" for a in acts) \
                    and {"action": "inspect", "target": "acquisitions"} not in acts:
                acts = [{"action": "inspect", "target": "acquisitions"}] + acts
            cost = sum(M.MENU[a.get("target") or a.get("name")][4] for a in acts)
            if cost <= M.BUDGET and len(acts) <= M.MAX_ACTIONS - 1 and (best is None or cost < best[0]):
                best = (cost, acts, alt)
        if best is None:
            continue
        _, acts, alt = best
        ev = [{"ref": d["ref"], "field": d["field"], "value": o[d["ref"]][d["field"]]} for d in alt]
        traj = acts + [{"action": "verdict", "verdict": h["verdict"], "evidence": ev, "note": "fixture oracle"}]
        probe = {"family": "cp", "split": "train", "units": [{"type": "lab", "value": "cpjump1"}] +
                 [{"type": "compound", "value": c} for c in it["perturbations"]]}
        if ledger.check_episode(probe):  # e.g. BRD-K32730239 (cross-layout leak) sits in some old train items
            continue
        used.add(h["pair_id"])
        ct, tid, w = h["claim_type"], h["template_id"], h["wording"]
        sid = f"fx:cp:{tid}:{w}"
        regs[sid] = {"id": sid, "text": TT.TRAIN[ct][tid][w], "author": "agent-code:claude", "kind": "claim_frame", "pool": "frozen",
                     "family": "cp", "claim_type": ct, "source_file": "assay_lab/cellpainting/code/templates_train.py", "note": "W6 fixture copy"}
        slots = {"T": f"{h['T']:.2f}", "Tp": f"{round(h['T'] * 100):d}"}
        labs = sorted({"jump_moa_stain3" if a["source_key"].startswith("moa3") else "cpjump1" for a in it["acquisitions"]})
        units = [{"type": "lab", "value": x} for x in labs] + \
                [{"type": "cp_barcode", "value": b} for b in sorted({a["Assay_Plate_Barcode"] for a in it["acquisitions"]})] + \
                [{"type": "compound", "value": c} for c in it["perturbations"]]
        ax = {"claim_type": ct, "operator": None, "verdict": h["verdict"], "schema_id": "cp_" + h["structure"], "column_order": [],
              "column_order_class": "train", "n_rows": len(it["acquisitions"]), "plan_shape": "fixture_oracle", "n_actions": len(traj),
              "nulls": 0, "wording_pool": "frozen"}
        spec = {"claim_type": ct, "semantics": {"fm": h["fm"], "T": h["T"], "rule": h["rule"]}, "slots": slots}
        out.append(base("cp", "train", pub["case_id"], pub, h, units, spec, {"string_id": sid, "slots": slots}, ax, traj, env))
    REG_FX.extend(regs.values())
    write("cp", "train", out)
    print("cp train", len(out), dict(Counter(e["axes"]["verdict"] for e in out)))


# ------------------------------------------------------------------ v2 / kill
def table_lines(t):
    kc = {c["dim"]: c["name"] for c in t["schema"]["columns"] if c["kind"] == "key"}
    lines = {r.get(kc["line"]) for r in t["rows"]} if "line" in kc else set()
    drugs = {r.get(kc["agent"]) for r in t["rows"]} if "agent" in kc else set()
    plates = {r.get(kc["plate"]) for r in t["rows"]} if "plate" in kc else set()
    return lines, drugs, plates


def all_train(lines, fam):
    return bool(lines) and all(ledger.label({"type": "cell_line", "value": x, "lab": "brca_lsp"}, fam) == "train" for x in lines)


def v2():
    V2 = common.LAB / "v2"
    sys.path.insert(0, str(V2 / "code"))
    import engine as E
    env = "v2_engine@" + common.file_sha(V2 / "code/engine.py")[:12]
    pubs = {json.loads(l)["case_id"]: json.loads(l) for l in (V2 / "pilot/train_public.jsonl").read_text().splitlines()}
    hids = {json.loads(l)["case_id"]: json.loads(l) for l in (V2 / "pilot/train_hidden.jsonl").read_text().splitlines()}
    (FX / "v2/tables").mkdir(parents=True, exist_ok=True)
    out = []
    for cid in sorted(pubs):
        pub, h = pubs[cid], hids[cid]
        if h["source"] != "brca":
            continue
        t = json.loads((V2 / "pilot/tables" / f"{cid}.json").read_text())
        lines, drugs, _ = table_lines(t)
        if not all_train(lines, "v2"):
            continue
        env_ = E.Env(pub, E.Table(t["schema"], t["rows"], {(i, c): v for i, c, v in t["cells"]}))
        for a in h["oracle_actions"]:
            env_.step(a)
        facts = {}
        for s in env_.trajectory:
            if s["kind"] == "action":
                for f, fk in s["facts"].items():
                    for x in (fk if isinstance(fk, list) else [fk]):
                        facts.setdefault(x, (s["ref"], f, s["fields"][f]))
        alt = next((a for a in h["decisive"] if all(x in facts for x in a)), None)
        if alt is None:
            continue
        ev = [{"ref": facts[x][0], "field": facts[x][1], "value": facts[x][2]} for x in alt]
        traj = list(h["oracle_actions"]) + [{"action": "verdict", "verdict": h["verdict"], "evidence": ev, "note": "oracle"}]
        (FX / "v2/tables" / f"{cid}.json").write_text(json.dumps(t))
        sid = f"fx:v2:{cid}"
        REG_FX.append({"id": sid, "text": pub["claim"], "author": "agent-code:claude", "kind": "claim_frame", "pool": "frozen", "family": "v2",
                       "claim_type": h["spec"]["op"], "source_file": "assay_lab/v2/pilot/train_public.jsonl", "note": "W6 fixture: whole claim"})
        units = [{"type": "lab", "value": "brca_lsp"}] + [{"type": "cell_line", "value": x, "lab": "brca_lsp"} for x in sorted(lines)] + \
                [{"type": "compound", "value": d} for d in sorted(drugs)] + [{"type": "operator", "value": op} for op in sorted(set(h["ops"]))]
        order = [c["name"] for c in t["schema"]["columns"]]
        if AX.generic_order_class(h["schema"], order) != "train":
            continue  # held-out layouts never in train (contract/axes.py)
        ax = {"claim_type": h["spec"]["op"], "operator": h["spec"]["op"], "verdict": h["verdict"], "schema_id": h["schema"],
              "column_order": order, "column_order_class": "train", "n_rows": len(t["rows"]),
              "plan_shape": "fixture_oracle", "n_actions": len(traj), "nulls": 0, "wording_pool": "frozen"}
        spec = {"claim_type": h["spec"]["op"], "semantics": h["spec"], "slots": {}}
        out.append(base("v2", "train", cid, pub, h, units, spec, {"string_id": sid, "slots": {}}, ax, traj, env))
    write("v2", "train", out)
    print("v2 train", len(out), dict(Counter(e["axes"]["verdict"] for e in out)))


def kill():
    KC = common.LAB / "v2/kill/code"
    sys.path.insert(0, str(KC))
    import koracle as KO
    env = "kill_kengine@" + common.file_sha(KC / "kengine.py")[:12]
    (FX / "kill/tables").mkdir(parents=True, exist_ok=True)
    out = []
    for m in ("M1", "M2", "M3", "M4"):
        pub_all, hid_all = KO.load_public(m, "train"), KO.load_hidden(m, "train")
        for cid in sorted(pub_all):
            pub, h = pub_all[cid], hid_all[cid]
            t = json.loads((KO.ITEMS / m / "tables" / f"{cid}.json").read_text())
            lines, drugs, plates = table_lines(t)
            if plates or not all_train(lines, "kill"):
                continue
            env_, verdict, why = KO.oracle_episode(m, pub, h)
            if why:
                continue
            traj = list(h["oracle_actions"]) + [verdict]
            (FX / "kill/tables" / f"{cid}.json").write_text(json.dumps(t))
            sid = f"fx:kill:{cid}"
            REG_FX.append({"id": sid, "text": pub["claim"], "author": "agent-code:claude", "kind": "claim_frame", "pool": "frozen",
                           "family": "kill", "claim_type": m, "source_file": f"assay_lab/v2/kill/items/{m}/train_public.jsonl",
                           "note": "W6 fixture: whole claim"})
            units = [{"type": "lab", "value": "brca_lsp"}] + [{"type": "cell_line", "value": x, "lab": "brca_lsp"} for x in sorted(lines)] + \
                    [{"type": "compound", "value": d} for d in sorted(drugs)]
            order = [c["name"] for c in t["schema"]["columns"]]
            if AX.generic_order_class(h["schema"], order) != "train":
                continue  # held-out layouts never in train (contract/axes.py)
            ax = {"claim_type": m, "operator": None, "verdict": h["verdict"], "schema_id": h["schema"],
                  "column_order": order, "column_order_class": "train", "n_rows": len(t["rows"]),
                  "plan_shape": "fixture_oracle", "n_actions": len(traj), "nulls": 0, "wording_pool": "frozen", "mechanic": m}
            spec = {"claim_type": m, "semantics": {"subtype": h.get("subtype")}, "slots": {}}
            out.append(base("kill", "train", cid, pub, h, units, spec, {"string_id": sid, "slots": {}}, ax, traj, env))
    write("kill", "train", out)
    print("kill train", len(out), dict(Counter(e["axes"]["verdict"] for e in out)), dict(Counter(e["axes"]["claim_type"] for e in out)))


if __name__ == "__main__":
    FX.mkdir(parents=True, exist_ok=True)
    growth()
    cp()
    v2()
    kill()
    (FX / "registry_fixture.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n" for e in REG_FX))
    print("fixture registry entries", len(REG_FX))
