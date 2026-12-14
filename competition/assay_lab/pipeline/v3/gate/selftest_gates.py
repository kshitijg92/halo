"""W6 gate selftest: plant one violation per gate in a copy of the fixtures and show that the gate catches it
(status fail AND the planted episode / field / file named in that gate's output). Also tests sealed_hash_compare.py on a
dummy target (counts only, no text leaks) and that run_gates never runs the real CP-final compare.

Writes only under gate/: selftest_work/ (deleted at the end, including the planted ho_sealed file), work/st_*, and
gate/SELFTEST_GATES.json. Usage: python3 -I -B gate/selftest_gates.py"""
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

guard = C.setup()
ST = C.GATE / "selftest_work"
FXREG = C.FIXTURES / "registry_fixture.jsonl"


def rd(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def wr(p, recs):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs))


def fresh(name):
    d = ST / name
    if d.exists():
        shutil.rmtree(d)
    shutil.copytree(C.FIXTURES, d, ignore=shutil.ignore_patterns("sealed_dummy", "registry_fixture.jsonl"))
    (d / "refusals.jsonl").write_text("")
    return d


def plant_registry(d, entries):
    p = d / "registry_plant.jsonl"
    p.write_text("".join(json.dumps(e) + "\n" for e in entries))
    return [str(FXREG), str(p)]


def reg_entry(i, text, author="agent-code:claude", pool="train", ct="x"):
    return {"id": f"fxplant:{i}", "text": text, "author": author, "kind": "claim_frame", "pool": pool, "family": "fixture",
            "claim_type": ct, "source_file": "gate/selftest_gates.py", "note": "selftest plant"}


# ------------------------------------------------------------------------------------------------ plants
def p_G0(d):
    recs = rd(d / "growth/train.jsonl")
    ep = recs[3]
    ev = ep["trajectory"][-1]["evidence"]
    ev[0]["value"] = ev[0]["value"] + 1.0  # wrong endpoint citation -> frozen scorer: not strict
    wr(d / "growth/train.jsonl", recs)
    return {"gate": "G0", "marker": ep["episode_id"], "what": "growth episode cites a wrong endpoint value"}


def p_G1a(d):
    recs = rd(d / "growth/train.jsonl")
    ep = recs[5]
    for u in ep["units"]:
        if u["type"] == "cell_line":
            u["value"] = "ZR751"  # a GH-L ho_open line in a train episode
    wr(d / "growth/train.jsonl", recs)
    return {"gate": "G1a", "marker": ep["episode_id"], "what": "train episode lists the ho_open line ZR751"}


def p_G1a_order(d):
    recs = rd(d / "growth/train.jsonl")
    ep = recs[7]
    ep["axes"]["column_order"] = ["endpoint", "replicate", "compound", "ref", "density", "dose_uM", "cell_line"]  # CHALLENGE_ORDER
    ep["axes"]["column_order_class"] = "train"
    wr(d / "growth/train.jsonl", recs)
    return {"gate": "G1a", "marker": ep["episode_id"], "what": "growth train episode uses the challenge column order"}


def p_G1b(d):
    design = json.loads((C.ROOT / "overnight_assay/growth_stage0/design.json").read_text())
    cw = design["challenge_wording"]
    text = list(cw.values())[0] if isinstance(cw, dict) else cw[0]
    return {"gate": "G1b", "marker": "registry:fxplant:g1b", "what": "a train-pool frame copies a protected challenge sentence",
            "registry": plant_registry(d, [reg_entry("g1b", text)])}


def _ho_copy_of_train(d, k_train, k_ho, tag):
    tr = rd(d / "growth/train.jsonl")
    ho = rd(d / "growth/ho_open.jsonl")
    src = copy.deepcopy(tr[k_train])
    new = copy.deepcopy(src)
    new["split"] = "ho_open"
    new["episode_id"] = f"plant{tag}" + src["episode_id"][9:]
    new["pair_key"] = new["episode_id"]
    new["public"]["case_id"] = new["hidden"]["case_id"] = f"plant{tag}" + src["public"]["case_id"][9:]
    ho[k_ho] = new
    wr(d / "growth/ho_open.jsonl", ho)
    return new["episode_id"]


def p_G1c(d):
    m = _ho_copy_of_train(d, 7, 2, "g1c")
    return {"gate": "G1c", "marker": m, "what": "a held-out episode repeats a training case"}


def p_G1c_rows(d):
    """A held-out growth item keeps its own claim, ids, hidden record and trajectory, but its case rows (condition + table rows in
    the prompt) are copied from a train item: the content-aware G1c gate must fail it."""
    tr = rd(d / "growth/train.jsonl")
    ho = rd(d / "growth/ho_open.jsonl")
    src = max(tr[:40], key=lambda e: len(e["public"]["description"]["table"]))
    tgt = ho[5]
    tgt["public"]["description"]["table"] = copy.deepcopy(src["public"]["description"]["table"])
    tgt["public"]["description"]["condition"] = copy.deepcopy(src["public"]["description"]["condition"])
    wr(d / "growth/ho_open.jsonl", ho)
    return {"gate": "G1c", "marker": tgt["episode_id"], "what": "a held-out item whose table rows are copied from a train item"}


def p_G1d(d):
    recs = rd(d / "growth/train.jsonl")
    src = next(e for e in recs if e["trajectory"][0]["action"] == "control")
    dup = copy.deepcopy(src)
    dup["episode_id"] = "plantg1d" + src["episode_id"][8:]
    dup["pair_key"] = dup["episode_id"]
    dup["public"]["case_id"] = dup["hidden"]["case_id"] = "plantg1d" + src["public"]["case_id"][8:]
    first = dup["trajectory"][0]
    first["name"] = "vehicle" if first["name"] == "time_zero" else "time_zero"  # same prompt, other first target
    recs.append(dup)
    wr(d / "growth/train.jsonl", recs)
    return {"gate": "G1d", "marker": src["episode_id"], "marker2": dup["episode_id"], "what": "two rows share a prompt with different targets"}


def p_G1e(d):
    m = _ho_copy_of_train(d, 11, 4, "g1e")
    return {"gate": "G1e", "marker": m, "what": "a held-out item text equals a training item text"}


def p_G2_sealed(d):
    recs = rd(d / "growth/ho_open.jsonl")
    ep = copy.deepcopy(recs[0])
    ep["split"] = "ho_sealed"
    wr(d / "growth/stray_copy.jsonl", [ep])  # outside sealed/: must be found
    return {"gate": "G2", "marker_file": str((d / "growth/stray_copy.jsonl").relative_to(C.ROOT)), "what": "a ho_sealed episode outside sealed/"}


def p_G2_final(d):
    recs = rd(d / "cp/train.jsonl")
    ep = recs[2]
    ep["units"].append({"type": "cp_barcode", "value": "BR00116620"})  # Stain4 final plate
    wr(d / "cp/train.jsonl", recs)
    return {"gate": "G2", "marker": ep["episode_id"], "what": "CP train episode names a final barcode"}


def p_G2_refusal(d):
    (d / "refusals.jsonl").write_text(json.dumps({"t": time.time(), "path": "planted", "pattern": "planted"}) + "\n")
    return {"gate": "G2", "marker_metric": "guard_refusals_logged", "what": "one guard refusal in the log"}


def p_G2_purpose(d):
    log = d / "sealed_access.log"
    log.write_text(json.dumps({"t": "planted", "purpose": "curiosity", "paths": ["x"]}) + "\n")
    return {"gate": "G2", "marker_metric": "sealed_access_disallowed", "what": "sealed access with purpose 'curiosity'", "sealed_log": str(log)}


def p_G3(d):
    recs = rd(d / "growth/train.jsonl")
    keep = [e for e in recs if not any(a.get("name") == "vehicle" for a in e["trajectory"])]
    keep += [e for e in recs if any(a.get("name") == "vehicle" for a in e["trajectory"])][:10]
    wr(d / "growth/train.jsonl", keep)
    return {"gate": "G3", "marker": "growth:control:vehicle", "what": "growth control:vehicle in < 40 training targets"}


def p_G5(d):
    recs = rd(d / "growth/train.jsonl")
    ep = recs[9]
    ep["public"]["claim"] = ep["public"]["claim"] + " Indeed."  # claim text no longer re-renders from its string id
    wr(d / "growth/train.jsonl", recs)
    return {"gate": "G5", "marker": ep["episode_id"], "what": "public claim differs from its registry render"}


def p_G5_cap(d):
    ents = [reg_entry(f"cap{i}", f"Frame number {i} about the fixture claim {{T}}.") for i in range(13)]
    return {"gate": "G5", "marker_metric": "agent_code_cap_exceeded", "what": "13 agent-code frames for one (family, claim_type, pool)",
            "registry": plant_registry(d, ents)}


def p_G6(d):
    recs = rd(d / "v2/train.jsonl")
    ep = recs[1]
    ep["public"]["prompt"] = ep["public"]["prompt"] + "\n" + ("padding " * 1500)  # ~12k chars -> > 2,800 est. tokens
    wr(d / "v2/train.jsonl", recs)
    return {"gate": "G6", "marker": f"{ep['episode_id']}#0", "what": "a v2 row estimated above 2,800 tokens"}


def p_G7(d):
    recs = rd(d / "growth/train.jsonl")
    for e in recs:
        e["public"]["description"]["note"] = {"supported": "the lab notebook marks this as a clear hit",
                                              "refuted": "the lab notebook marks this as a miss",
                                              "unresolved": "the lab notebook marks this as pending"}[e["axes"]["verdict"]]
    wr(d / "growth/train.jsonl", recs)
    return {"gate": "G7", "marker": "growth/train:field:description.note", "what": "a public field spells out the verdict"}


PLANTS = [("G0", p_G0), ("G1a", p_G1a), ("G1a_challenge_order", p_G1a_order), ("G1b", p_G1b), ("G1c", p_G1c), ("G1c_table_rows", p_G1c_rows), ("G1d", p_G1d), ("G1e", p_G1e), ("G2_sealed_copy", p_G2_sealed),
          ("G2_final_unit", p_G2_final), ("G2_refusal", p_G2_refusal), ("G2_purpose", p_G2_purpose), ("G3", p_G3), ("G5_render", p_G5),
          ("G5_cap", p_G5_cap), ("G6", p_G6), ("G7", p_G7)]


def launch(name, d, plant):
    reg = plant.get("registry", [str(FXREG)])
    out = ST / f"{name}.json"
    cmd = [sys.executable, "-I", "-B", str(C.GATE / "run_gates.py"), "--root", str(d), "--extra-registry", *reg, "--out", str(out),
           "--tag", f"st_{name}", "--skip-cp-recompute", "--scan-root", str(d), "--refusal-log", str(d / "refusals.jsonl"),
           "--sealed-log", plant.get("sealed_log", str(d / "sealed_access.log")), "--sealed-counts", str(d / "no_counts.json")]
    env = dict(os.environ, V3_GATE_REFUSAL_LOG=str(d / "refusals.jsonl"))
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env), out


def caught(res, plant):
    g = res["gates"][plant["gate"]]
    if g["status"] != "fail":
        return False, f"status {g['status']}"
    blob = json.dumps(g)
    for k in ("marker", "marker2"):
        if k in plant and plant[k] in blob:
            return True, f"{plant[k]} named"
    if "marker_file" in plant and plant["marker_file"] in json.dumps(g["metrics"].get("files_holding_ho_sealed_episodes")):
        return True, "file named"
    if "marker_metric" in plant:
        v = g["metrics"].get(plant["marker_metric"])
        if v:
            return True, f"{plant['marker_metric']} = {v}"
    return False, "marker not in gate output"


def sealed_compare_test():
    """Dummy target: exit 0, numbers only, the planted exact copy counted, no 3-word run of any literal in stdout."""
    target = C.FIXTURES / "sealed_dummy/dummy_templates_target.py"
    pools = C.WORK / "st_baseline_g1b_pool_hashes.json"
    p = subprocess.run([sys.executable, "-I", "-B", "-W", "ignore", str(C.GATE / "sealed_hash_compare.py"), "--target", str(target),
                        "--pools", str(pools), "--purpose", "g1b_sealed_hash_compare: W6 selftest dummy target"],
                       capture_output=True, text=True)
    out = p.stdout + p.stderr
    src = target.read_text()
    lits = re.findall(r'"([^"]{12,})"', src)
    leaks = [l for l in lits for w in [l.split()] for i in range(max(1, len(w) - 2)) if " ".join(w[i:i + 3]) in out]
    try:
        r = json.loads(p.stdout)
    except ValueError:
        r = {}
    numeric_only = all(isinstance(v, (int, float)) for pool in r.get("pools", {}).values() for v in pool.values())
    ok = p.returncode == 0 and not leaks and numeric_only and r.get("pools", {}).get("train", {}).get("exact_matches", 0) >= 1 \
        and "print must not" not in out
    return {"ok": ok, "exit": p.returncode, "leaked_literals": len(leaks), "numeric_only": numeric_only,
            "train_exact_matches": r.get("pools", {}).get("train", {}).get("exact_matches"), "stdout_keys": sorted(r)}


def g5_nested_test():
    """In-process: G5 on the composite claim_render forms (v2 nested 'parts', kill list + 'fills'), which the fixtures lack. Uses the
    builders' TRAIN files if present; four mutations must each be flagged on the mutated episode, and the unmutated set must pass."""
    import copy
    import run_gates as RG
    eps = {}
    for fam in ("v2", "kill"):
        p = C.V3 / fam / "train.jsonl"
        if p.is_file():
            eps[fam] = [dict(json.loads(l), _family_dir=fam, _file_split="train") for l in p.read_text().splitlines() if l.strip()]
    if not all(eps.get(f) for f in ("v2", "kill")):
        return {"ok": None, "why": "v2/kill train files not present yet"}
    reg = RG.load_registry([])
    v2 = [e for e in eps["v2"] if isinstance(e["claim_render"], dict) and e["claim_render"].get("parts")][:40]
    kl = [e for e in eps["kill"] if isinstance(e["claim_render"], list) and any("fills" in x for x in e["claim_render"])][:40]
    out = {"baseline": RG.g5(v2 + kl, reg)["status"]}

    def run(name, fam_list, other, mutate):
        a = copy.deepcopy(fam_list)
        eid = mutate(a[0])
        r = RG.g5(a + other, reg)
        out[name] = r["status"] == "fail" and eid in r["examples"]

    def m_part(ep):
        node = ep["claim_render"]["parts"][0]
        while node.get("parts"):
            node = node["parts"][0]
        node["slots"][next(iter(node["slots"]))] = "MUTATED"
        return ep["episode_id"]

    def m_fill(ep):
        f = next(x for x in ep["claim_render"] if "fills" in x)
        f["slots"][next(iter(f["slots"]))] = "MUTATED"
        return ep["episode_id"]

    def m_drop_parts(ep):
        ep["claim_render"].pop("parts")
        return ep["episode_id"]

    def m_drop_fills(ep):
        ep["claim_render"] = [x for x in ep["claim_render"] if "fills" not in x]
        return ep["episode_id"]
    run("v2_part_slot_mutated", v2, kl, m_part)
    run("kill_fill_slot_mutated", kl, v2, m_fill)
    run("v2_parts_dropped_free_text", v2, kl, m_drop_parts)
    run("kill_fills_dropped_free_text", kl, v2, m_drop_fills)
    out["ok"] = out["baseline"] == "pass" and all(v for k, v in out.items() if k not in ("baseline", "ok"))
    return out


def main():
    t0 = time.time()
    if ST.exists():
        shutil.rmtree(ST)
    ST.mkdir(parents=True)
    base = fresh("baseline")
    procs = {"baseline": (launch("baseline", base, {}), {})}
    procs["baseline"][0][0].communicate()
    results = {}
    baseline = json.loads((ST / "baseline.json").read_text())
    results["baseline_statuses"] = baseline["statuses"]
    # the real CP-final compare is never run by run_gates: pending_driver unless the driver's counts file exists
    results["g1b_cp_final_status_in_baseline"] = baseline["gates"]["G1b"]["metrics"]["cp_final_sealed_compare"]["status"]
    planted = {}
    running = []
    for name, fn in PLANTS:
        d = fresh(name)
        plant = fn(d)
        planted[name] = plant
        running.append((name, plant, launch(name, d, plant)))
        if len(running) >= 5:
            for nm, pl, ((p, out)) in running:
                p.communicate()
            running_done = running
            running = []
            for nm, pl, (p, out) in running_done:
                results[nm] = (pl, out)
    for nm, pl, (p, out) in running:
        p.communicate()
        results[nm] = (pl, out)
    table, all_ok = {}, True
    for name, _ in PLANTS:
        plant, out = results.pop(name)
        if not Path(out).is_file():
            table[name] = {"gate": plant["gate"], "caught": False, "why": "run_gates produced no output"}
            all_ok = False
            continue
        res = json.loads(Path(out).read_text())
        ok, why = caught(res, plant)
        base_status = baseline["statuses"][plant["gate"]]
        base_has = any(plant.get(k) and plant[k] in json.dumps(baseline["gates"][plant["gate"]]) for k in ("marker", "marker2"))
        ok = ok and not base_has
        table[name] = {"gate": plant["gate"], "planted": plant["what"], "baseline_status": base_status,
                       "planted_status": res["gates"][plant["gate"]]["status"], "caught": ok, "evidence": why}
        all_ok &= ok
    sc = sealed_compare_test()
    all_ok &= sc["ok"] and results["g1b_cp_final_status_in_baseline"] == "pending_driver"
    g5n = g5_nested_test()
    all_ok &= g5n["ok"] is not False
    rep = {"ok": all_ok, "date": subprocess.run(["date"], capture_output=True, text=True).stdout.strip(),
           "runtime_s": round(time.time() - t0, 1), "baseline_statuses": results["baseline_statuses"],
           "baseline_note": "fixtures are small: G3 (CP/v2/kill menus not covered by old oracle routes) and G7 (cell minimums, verdict "
                            "shares) fail at baseline by size; G1b reads the live registry.d, so builders' real G1b hits show at "
                            "baseline too. Each plant is judged by its own marker appearing in a failing gate, and the marker must "
                            "be absent from the baseline output.",
           "plants": table, "sealed_hash_compare_dummy": sc, "g5_composite_render_mutations": g5n,
           "g1b_cp_final_status_without_driver_run": results["g1b_cp_final_status_in_baseline"],
           "g4": "G4 is deferred_needs_checkpoint in the build phase (sha256 pins + post-training command); no plant."}
    (C.GATE / "SELFTEST_GATES.json").write_text(json.dumps(rep, indent=1))
    shutil.rmtree(ST)  # removes the planted ho_sealed copy and planted logs
    for p in C.WORK.glob("st_*"):
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    for name, r in table.items():
        print(f"{name:16s} {r['gate']:4s} baseline={r.get('baseline_status', '?'):14s} planted={r.get('planted_status', '?'):10s} "
              f"caught={r['caught']}  {r.get('evidence', r.get('why'))}")
    print("sealed_hash_compare dummy:", sc)
    print("G5 composite-render mutations:", g5n)
    print(json.dumps({"selftest_ok": all_ok, "runtime_s": rep["runtime_s"]}))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
