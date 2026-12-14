"""G0 replay adapter, Cell Painting family. Steps each episode's trajectory through the frozen CP env's own step()
(cellpainting/code/env.py, or W3's copy if it exists) over the precomputed output table, then scores with that module's
score_trajectory. Second verdict, on every episode: rule re-derivation from the output table and the item metadata
(written here, shares no code with build.py/proofs.py). The raw-profile recompute (verify_cp_recompute.py, pandas) runs
separately on a stratified sample.

Usage: python3 -I -B gate/replay_cp.py --out gate/work/cp.json FILE=train FILE=ho_open"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

common.setup()
FROZEN = common.LAB / "cellpainting"
# Always the FROZEN env/menu (items and outputs are resolved by replay_cp_resolve, so the env's own data path is unused).
# W3's copy (v3/cp/build_code) is only compared byte-for-byte and its sha accepted in the episode env tag.
CODE = FROZEN / "code"
COPY = next((d for d in (common.V3 / "cp/build_code", common.V3 / "cp_build/code", common.V3 / "cp/code") if (d / "env.py").is_file()), None)
sys.path.insert(0, str(CODE))
import menu as M  # noqa: E402
import env as CE  # noqa: E402

FROZEN_ENV_SHA = common.file_sha(FROZEN / "code/env.py")
ENV_SHA = common.file_sha(COPY / "env.py") if COPY else FROZEN_ENV_SHA
MIN_DMSO = 16
from replay_cp_resolve import resolve  # noqa: E402


def _close(x, v):
    return CE.close(x, v)


def rederive(ep, item, outs, observed_refs):
    """Independent verdict re-derivation from the precomputed outputs and the item (no proofs.py / build.py code)."""
    hid = ep["hidden"]
    why = []
    v, T, ct = hid["verdict"], hid.get("T"), hid.get("claim_type")
    if v in ("supported", "refuted"):
        for alt in hid["decisive"]:
            for d in alt:
                o = outs.get(d["ref"])
                if o is None or not _close(o.get(d["field"]), d["value"]):
                    why.append(f"decisive {d['ref']}.{d['field']} does not match the output table")
                    continue
                if d["field"] == "value" and T is not None and (o["value"] > T) != (v == "supported"):
                    why.append(f"{d['ref']} value {o['value']} vs T {T} gives the other verdict")
    else:
        acqs = item["acquisitions"]
        plates = {a["Assay_Plate_Barcode"] for a in acqs}
        lay = outs.get("inspect:layout", {})
        if ct == "replicate" and len(plates) != 1:
            why.append(f"unresolved replicate claim but {len(plates)} physical plates")
        if ct == "specificity" and lay.get("max_distinct_positions_per_perturbation") != 1:
            why.append("unresolved specificity claim but a perturbation occupies > 1 position")
        if ct == "activity" and not (lay.get("max_dmso_wells_per_acquisition", MIN_DMSO) < MIN_DMSO):
            why.append("unresolved activity claim but an acquisition has >= 16 DMSO wells")
        for alt in hid["decisive"]:
            for d in alt:
                o = outs.get(d["ref"], {})
                if not _close(o.get(d["field"]), d["value"]):
                    why.append(f"proof {d['ref']}.{d['field']} does not match the output table")
    final = ep["trajectory"][-1]
    if final.get("verdict") != v:
        why.append("trajectory verdict != hidden verdict")
    if ep.get("axes", {}).get("verdict") != v:
        why.append("axes.verdict != hidden verdict")
    cited = {(str(e.get("ref", "")).strip().lower(), str(e.get("field", "")).strip()) for e in final.get("evidence", []) if isinstance(e, dict)}
    if not any(all((d["ref"].lower(), d["field"]) in cited and d["ref"].lower() in observed_refs for d in alt) for alt in hid["decisive"]):
        why.append("no decisive proof is both opened and cited")
    return {"available": True, "agree": not why, "why": why[:3]}


def replay(ep):
    pub, hid = ep["public"], ep["hidden"]
    item, outs, ddir = resolve(ep)
    env = CE.AssayLabEnv.__new__(CE.AssayLabEnv)
    env.budget = int(pub.get("budget", M.BUDGET))
    env.max_actions = int(pub.get("max_actions", M.MAX_ACTIONS))
    env.cap = env.max_actions - 1
    env.case, env.split, env.item = pub, pub["case_id"].split("_")[0], item
    env.ids = [a["Acquisition_ID"] for a in item["acquisitions"]]
    env.table = outs
    env.left, env.n_actions, env.n_invalid, env.done = env.budget, 0, 0, False
    env.trajectory, env.final = [], None
    msgs = [{"role": "user", "content": M.first_prompt(pub["claim"], env.budget, env.max_actions, desc=pub.get("description"))}]
    hist, states = [], []
    for a in ep["trajectory"]:
        simple = [{"role": "user", "content": common.compact({"case": common.strip_ids(pub), "history": hist})}]
        st = {"faithful": list(msgs), "simple": simple, "target": a, "valid": True}
        obs, done, info = env.step(a)
        st["valid"] = not info.get("invalid")
        states.append(st)
        if done:
            break
        msgs = msgs + [{"role": "assistant", "content": json.dumps(a, ensure_ascii=False)}, {"role": "user", "content": obs}]
        hist.append({"action": a, "observation": obs})
    sc = CE.score_trajectory(env.trajectory, hid)
    observed = {CE._norm_ref(s["ref"]) for s in env.trajectory if s["kind"] == "action"}
    acq = outs.get("inspect:acquisitions", {})
    extra = M.render("inspect:acquisitions", "acquisitions", acq, 1, 0, 0) if acq else ""
    env_tag = str(ep.get("env", "")).split("@")[-1]
    env_ok = bool(env_tag) and (ENV_SHA.startswith(env_tag) or FROZEN_ENV_SHA.startswith(env_tag))
    return {"strict": bool(sc["strict"]) and env.done, "verdict_ok": bool(sc["verdict_accuracy"]) and ep["axes"]["verdict"] == hid["verdict"],
            "replay_verdict": sc["verdict"], "score": dict(sc, env_sha_match=env_ok, data_dir=ddir),
            "second": rederive(ep, item, outs, observed), "states": states, "item_extra": extra}


def menu():
    return [f"{k}:{n}" for n, (k, *_r) in M.MENU.items()] + ["verdict"]


def roles():
    for p in (common.V3 / "cp/action_roles.json", common.V3 / "cp/build_code/action_roles.json", common.V3 / "cp_build/action_roles.json"):
        if p.is_file():
            return {"action_roles_file": str(p), "action_roles": json.loads(p.read_text())}
    return {"action_roles_file": None, "action_roles": None}


if __name__ == "__main__":
    common.replay_cli("cp", lambda files: (replay, dict(roles(), env_file=str(CODE / "env.py"), env_sha256=FROZEN_ENV_SHA,
                                                         builder_copy=str(COPY) if COPY else None,
                                                         builder_copy_sha256=ENV_SHA, menu_copy_identical=bool(COPY) and
                                                         common.file_sha(COPY / "menu.py") == common.file_sha(CODE / "menu.py"))), menu)
