"""sftv2-cleanup: White Circle (WC) tasks, Modal CPU, Halo 1.3.0 image. The WC key exists only in the container
(secret whitecircle-assay). Ids (environment, condition, policy) never leave the container in clear: sha256-12 only.

Stages (local entrypoint `main --stage S`):
  snapshot  READ-ONLY: conditions (default list, per state, per our environment), policies, our condition/policy, WC usage. tag=--tag
  selftest  $0, no WC call: builds the reward function from the score YAML, checks the "Rate limit exceeded" detector on a synthetic
            failure, checks every pin. Sends nothing.
  rerun     task 3: the paced rerun of PREREG section 9's 80 checks (DEVIATION_WC_RERUN_2026-12-10.md). Refuses unless the
            deviation note and this script hash to the values in DEVIATION_WC_RERUN_2026-12-10.sha256, every input pin holds, the
            score YAML rebuilt from the template hashes to the original's 30855b78..., and `halo-grpo` holds exactly our policy
            (sha256-12 27939b91aff5) and our environment. Resumable: every attempt is booked on the volume BEFORE it is sent.
  remove    task 1: detach `halo-grpo` (empty environments and policies), delete it (WC makes it Inactive), delete our policy.
            Before/after snapshots on the volume; each step conditional on the current state (re-entrant).
Run: env -u MODAL_PROFILE python -I -B -m modal run --detach wc_rerun.py --stage S"""
import hashlib
import json
import os
import re
import time
from pathlib import Path

import modal

ROOT = Path("/workspace/participant/halo-assay-investigator")
AL = ROOT / "assay_lab"
SFT = AL / "sftv2"
OUT = SFT / "cleanup"
# Published copy: two lines that checked the local Modal CLI profile were removed here.

DEV = OUT / "DEVIATION_WC_RERUN_2026-12-10.md"
DEV_SHA = OUT / "DEVIATION_WC_RERUN_2026-12-10.sha256"      # sha256sum format: the note and this script
CALIB = SFT / "wc/wc_calib.jsonl"
POLICIES = SFT / "wc/wc_policies.json"
TEMPLATE = SFT / "wc/wc_score.template.yaml"
GATE = OUT / "wc_calib.py"                                  # byte-identical copy of sftv2/wc_calib.py
PINS = {str(CALIB): "cea0d28499feafb04088c72d27ba8055c6117bc638bc8ca52788a11cb69e35ad",
        str(POLICIES): "712e9f99a648a6c921cb4e2c5306a0b756454cbe85d7a45ffbedca13be86cdf6",
        str(TEMPLATE): "a0e845a11307108cd9052b1c9338ae1d739a17bb568ce3a268f5cb48c347839d",
        str(GATE): "4042370572a2569f469378d61bf1e1561858f7fb9a77e8260ebb23a2b90a764c"}
YAML_SHA = "30855b788bb3520ee04f096cfbbfedd4f022986f2f2452b8d3a4ac23fffc3bb4"   # sftv2 state/wc/setup.json wc_score_yaml_sha256
POLICY_SHA12 = "27939b91aff5"                                                    # sftv2 state/wc/setup.json policy_id_sha256_12
COND_SHA12 = "aef29c9a946c"            # halo-grpo's condition id (sha256-12), read-only snapshot 2026-12-10 11:39 PST
CONDITION = "halo-grpo"
POLICY_NAME = "Methods extraction: a stated field value contradicts its own quote"
RATE = "Rate limit exceeded"

# Pacing (DEVIATION note section 3): sequential, one completion per check.
PACE0_S, PACE_MAX_S = 2.0, 16.0        # gap between the starts of consecutive check requests; doubles after every rate-limit hit
BACKOFF_S = (5, 10, 20, 40, 80)        # per-check retries after a rate-limited attempt (at most 6 attempts per check)
CAP_ATTEMPTS = 160                     # all WC check requests in this rerun, probe attempts included
PROBE_MAX = 6

app = modal.App("assay-sftv2-cleanup-wc")
vol = modal.Volume.from_name("assay-sftv2-cleanup-state", create_if_missing=True)
img = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
       .env({"TZ": "America/Los_Angeles"})
       .add_local_file(str(DEV), str(DEV)).add_local_file(str(DEV_SHA), str(DEV_SHA))
       .add_local_file(str(CALIB), str(CALIB)).add_local_file(str(POLICIES), str(POLICIES))
       .add_local_file(str(TEMPLATE), str(TEMPLATE)).add_local_file(str(GATE), str(GATE))
       .add_local_file(str(OUT / "wc_rerun.py"), str(OUT / "wc_rerun.py")))
WC = modal.Secret.from_name("whitecircle-assay")


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def h12(s):
    return sha(str(s).encode())[:12]


class Red:
    def __init__(self, words):
        self.words = sorted({w for w in words if w and len(w) >= 6}, key=len, reverse=True)

    def __call__(self, s):
        s = str(s)
        for w in self.words:
            s = s.replace(w, f"<id:{h12(w)}>")
        s = re.sub(r"wc(eu)?[-_][A-Za-z0-9_\-]{12,}", "<wc-key>", s)
        s = re.sub(r"https?://[A-Za-z0-9.-]*modal\.(com|host|run|site|dev)[^\s\"'<>]*", "<modal-url>", s)
        return re.sub(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", lambda m: f"<id:{h12(m.group(0))}>", s)


def S(p):
    return Path("/state") / p


def jsave(p, obj):
    S(p).parent.mkdir(parents=True, exist_ok=True)
    tmp = S(str(p) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n")
    os.replace(tmp, S(p))
    vol.commit()


def jload(p, default=None):
    return json.loads(S(p).read_text()) if S(p).exists() else default


def rd(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def pins_ok():
    bad = {Path(k).name: sha(Path(k).read_bytes())[:12] for k, v in PINS.items() if sha(Path(k).read_bytes()) != v}
    want = {}
    for ln in DEV_SHA.read_text().splitlines():
        if ln.strip():
            v, n = ln.split(None, 1)
            want[n.strip().lstrip("*")] = v
    got = {"DEVIATION_WC_RERUN_2026-12-10.md": sha(DEV.read_bytes()), "wc_rerun.py": sha((OUT / "wc_rerun.py").read_bytes())}
    me = Path(__file__).read_bytes() if Path(__file__).exists() else b""
    dev_ok = all(want.get(k) == v for k, v in got.items()) and sha(me) == got["wc_rerun.py"]
    return {"inputs_ok": not bad, "inputs_bad": bad, "deviation_and_script_ok": dev_ok,
            "deviation_sha12": got["DEVIATION_WC_RERUN_2026-12-10.md"][:12], "script_sha12": got["wc_rerun.py"][:12],
            "running_module_matches": sha(me) == got["wc_rerun.py"]}


def _client(key):
    from halo.rewards.scorers.whitecircle import require_whitecircle
    from halo.rewards.terms import WhiteCircleRegion
    wc = require_whitecircle()
    return wc, wc.WhiteCircle(api_key=key, region=WhiteCircleRegion.US.value)


def _cwp():
    import glob
    import importlib.util
    src = sorted(glob.glob("/workspace/**/create_whitecircle_policies.py", recursive=True))
    sp = importlib.util.spec_from_file_location("cwp_ro", src[0])
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def usage(client):
    """WC usage for the current UTC day and the previous one (all environments on the key). Read-only."""
    import datetime as dt
    out = {"t": now()}
    today = dt.datetime.now(dt.timezone.utc).date()
    for lab, d in (("utc_today", today), ("utc_yesterday", today - dt.timedelta(days=1))):
        try:
            u = client.billing.usage(from_date=d, to_date=d)
            out[lab] = {"date": str(d), "total_micros": u.total_micros, "message_count": u.message.count,
                        "message_cost_micros": u.message.cost_micros}
        except Exception as e:  # noqa: BLE001
            out[lab] = {"date": str(d), "error": f"{type(e).__name__}: {str(e)[:160]}"}
    return out


def snapshot(client, env_id, red, cond_id12=COND_SHA12):
    """Counts and sha256-12 of ids only; names of conditions other than halo-grpo are never kept. Our condition is selected by
    its id (sha256-12 `cond_id12`, observed in the 11:39 PT read-only snapshot), never by name alone."""
    m = _cwp()
    sets = json.loads(POLICIES.read_text())
    specs = [s for e in sets.values() for s in m.policy_specs(e)]
    r = {"t": now()}

    def cdesc(c):
        return {"id12": h12(c.id), "name": c.name if c.name == CONDITION else "<other>", "state": str(c.state),
                "n_envs": len(c.environment_ids), "has_our_env": env_id in c.environment_ids, "n_policies": len(c.policy_ids),
                "policy_id12s": sorted(h12(p) for p in c.policy_ids)}
    conds = client.conditions.list()
    allc = {c.id: c for c in conds}
    r["conditions_default_list"] = {"n": len(conds), "items": sorted((cdesc(c) for c in conds), key=lambda x: x["id12"])}
    for st in ("Active", "Inactive", "Draft"):
        try:
            lst = client.conditions.list(state=st)
            allc.update({c.id: c for c in lst})
            r[f"conditions_state_{st}"] = sorted((cdesc(c) for c in lst), key=lambda x: x["id12"])
        except Exception as e:  # noqa: BLE001
            r[f"conditions_state_{st}"] = f"{type(e).__name__}: {red(str(e))[:120]}"
    try:
        r["conditions_on_our_env"] = sorted((cdesc(c) for c in client.conditions.list(environment_id=env_id)), key=lambda x: x["id12"])
    except Exception as e:  # noqa: BLE001
        r["conditions_on_our_env"] = f"{type(e).__name__}: {red(str(e))[:120]}"
    pols = client.policies.list()
    ours = [p for p in pols if p.name == POLICY_NAME]
    r["policies"] = {"n": len(pols), "ids12": sorted(h12(p.id) for p in pols), "n_named_ours": len(ours),
                     "ours_id12": [h12(p.id) for p in ours]}
    cands = [c for c in allc.values() if h12(c.id) == cond_id12]
    cond = cands[0] if len(cands) == 1 else None
    r["n_conditions_named_halo_grpo_any_state"] = sum(c.name == CONDITION for c in allc.values())
    r["halo_grpo"] = None if cond is None else {**cdesc(cond), "env_is_only_ours": set(cond.environment_ids) == {env_id},
                                                 "selected_by": "id12"}
    if cond is not None and cond.name != CONDITION:
        r["halo_grpo"]["name_mismatch"] = True
    pid = ours[0].id if len(ours) == 1 else None
    if pid:
        borrowed = [h12(c.id) for c in allc.values() if c.id != (cond.id if cond else None) and pid in c.policy_ids]
        rules_match = m._rule_texts(client.policies.get(pid).rules) == m._rule_texts(m._rules(specs[0]))
        r["our_policy"] = {"id12": h12(pid), "matches_sftv2_id12": h12(pid) == POLICY_SHA12, "rules_match_file": rules_match,
                           "used_by_other_conditions_any_state": borrowed}
    else:
        r["our_policy"] = None
    return r, cond, pid, allc


@app.function(image=img, secrets=[WC], volumes={"/state": vol}, cpu=2, memory=8192, timeout=7200)
def wc(stage: str, tag: str = ""):
    vol.reload()
    key = os.environ.get("WHITECIRCLE_API_KEY", "")
    env_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()
    red = Red([key, env_id])
    if stage == "snapshot":
        wcm, client = _client(key)
        with client:
            snap, cond, pid, _ = snapshot(client, env_id, red)
            snap["usage"] = usage(client)
        snap = json.loads(red(json.dumps(snap, default=str)))
        jsave(f"wc/snapshot_{tag or int(time.time())}.json", snap)
        return snap
    if stage == "selftest":
        return _selftest(key, env_id, red, send=False)
    if stage == "rerun":
        return _rerun(key, env_id, red)
    if stage == "remove":
        return _remove(key, env_id, red, allow_without_rerun=(tag == "allow_without_rerun"))
    raise SystemExit(f"unknown stage {stage}")


def _build_yaml(pid, env_id):
    y = TEMPLATE.read_text().replace("ENV_ID", env_id).replace("POLICY_ID", pid)
    p = Path("/tmp/wc_score.yaml")                     # holds ids: kept in /tmp only, never on the volume
    p.write_text(y)
    return p, sha(y.encode())


class Catcher:
    """Collects the scorer's failure strings: wraps Scorer._failed (returns the same string; scoring is unchanged) and also
    listens on the root logger (getMessage(), so the %-args are merged)."""
    def __init__(self, scorers):
        import logging
        self.msgs = []
        for sc in scorers:
            orig = sc._failed

            def _f(stage, exc, _orig=orig):
                s = _orig(stage, exc)
                self.msgs.append(s)
                return s
            sc._failed = _f
        cat = self

        class H(logging.Handler):
            def emit(self, rec):
                if rec.levelno >= logging.WARNING:
                    cat.msgs.append(rec.getMessage())
        logging.getLogger().addHandler(H())

    def clear(self):
        self.msgs.clear()

    def text(self):
        return " | ".join(self.msgs)


def _functions(yaml_path):
    from halo.entrypoints.offline_reward_scoring import build_reward_functions
    from halo.rewards.trl_reward_functions import ScorerRewardFunction
    functions, weights = build_reward_functions(yaml_path, with_reference=False)
    scorers = [f.scorer for f in functions if isinstance(f, ScorerRewardFunction)]
    return functions, weights, scorers


def _selftest(key, env_id, red, send=False):
    """No WC call: pins, YAML hash, reward-function build, and the rate-limit detector on a synthetic failure."""
    out = {"t": now(), "pins": pins_ok()}
    p, ysha = _build_yaml("POLICY_ID", "ENV_ID")      # template only (the real ids come from the WC read in `rerun`)
    out["template_yaml_builds"] = True
    functions, weights, scorers = _functions(str(p))
    cat = Catcher(scorers)
    cat.clear()
    scorers[0]._failed("check", ValueError(f"no verdict (status 'failed'): {RATE}. Please reduce request frequency."))
    out["detector_catches_rate_limit"] = RATE in cat.text()
    out["n_functions"], out["weights"], out["n_scorers"] = len(functions), weights, len(scorers)
    out["term"] = {k: str(getattr(scorers[0].term, k, None)) for k in ("name", "view", "max_retries", "max_concurrency", "on_error",
                                                                       "request_timeout")}
    rows = rd(CALIB)
    out["n_rows"], out["n_checks"] = len(rows), sum(len(r["completions"]) for r in rows)
    out["ok"] = (out["pins"]["inputs_ok"] and out["pins"]["deviation_and_script_ok"] and out["detector_catches_rate_limit"]
                 and out["n_checks"] == 80 and len(scorers) == 1 and weights == [1.0])
    return json.loads(red(json.dumps(out, default=str)))


def _rerun(key, env_id, red):
    import asyncio
    import subprocess
    import sys
    st = jload("rerun/state.json")
    if st and st.get("done"):
        return {"already_done": True, "calib": st.get("calib")}
    pins = pins_ok()
    if not (pins["inputs_ok"] and pins["deviation_and_script_ok"]):
        out = {"t": now(), "refused": "pins", "pins": pins}
        jsave("rerun/refused.json", out)
        return out
    wcm, client = _client(key)
    with client:
        snap, cond, pid, _ = snapshot(client, env_id, red)
        hg, op = snap["halo_grpo"], snap["our_policy"]
        gate = {"condition_active": bool(hg) and hg["state"] == "Active", "condition_only_our_env": bool(hg) and hg["env_is_only_ours"]
                and hg["n_envs"] == 1, "condition_only_our_policy": bool(hg) and bool(op) and hg["policy_id12s"] == [op["id12"]],
                "policy_is_sftv2s": bool(op) and op["matches_sftv2_id12"], "policy_rules_match_file": bool(op) and op["rules_match_file"],
                "condition_is_halo_grpo_by_id": bool(hg) and hg["name"] == CONDITION and hg["id12"] == COND_SHA12,
                "policy_not_used_elsewhere": bool(op) and not op["used_by_other_conditions_any_state"]}
        yaml_path, ysha = (_build_yaml(pid, env_id) if pid else (None, None))
        gate["yaml_sha_equals_original"] = ysha == YAML_SHA
        u0 = usage(client)
    if not all(gate.values()):
        out = {"t": now(), "refused": "white circle state or yaml", "gate": gate, "snapshot": json.loads(red(json.dumps(snap, default=str)))}
        jsave("rerun/refused.json", out)
        return out
    rows = rd(CALIB)
    checks = [(i, j) for i, r in enumerate(rows) for j in range(len(r["completions"]))]
    if st is None:
        st = {"started": now(), "pins": pins, "gate": gate, "usage_before": u0, "snapshot_before": json.loads(red(json.dumps(snap, default=str))),
              "attempts_total": 0, "pace_s": PACE0_S, "probe": {"attempts": 0, "ok": False, "log": []},
              "checks": {f"{i}.{j}": {"row": i, "c": j, "kind": rows[i]["kinds"][j], "attempts": 0, "status": "pending", "log": []}
                         for i, j in checks},
              "params": {"pace0_s": PACE0_S, "pace_max_s": PACE_MAX_S, "backoff_s": list(BACKOFF_S), "cap_attempts": CAP_ATTEMPTS,
                         "probe_max": PROBE_MAX}}
    else:
        st.setdefault("resumes", []).append(now())
    jsave("rerun/state.json", st)

    def book(rec):                         # booked on the volume BEFORE the request is sent (a restart cannot double-spend)
        st["attempts_total"] += 1
        rec["attempts"] += 1
        jsave("rerun/state.json", st)

    async def main():
        from halo.entrypoints.offline_reward_scoring import score_rows
        functions, weights, scorers = _functions(str(yaml_path))
        cat = Catcher(scorers)
        sc = scorers[0]
        pr = st["probe"]
        while not pr["ok"] and pr["attempts"] < PROBE_MAX and st["attempts_total"] < CAP_ATTEMPTS:
            book(pr)
            cat.clear()
            t0 = now()
            try:
                await sc.verify()
                pr["ok"] = True
                pr["log"].append({"t": t0, "ok": True})
            except Exception as e:  # noqa: BLE001
                txt = f"{type(e).__name__}: {e} | {cat.text()}"
                pr["log"].append({"t": t0, "ok": False, "rate": RATE in txt, "err": red(txt)[:300]})
                jsave("rerun/state.json", st)
                if RATE not in txt:
                    break
                st["pace_s"] = min(PACE_MAX_S, st["pace_s"] * 2)
                await asyncio.sleep(BACKOFF_S[min(pr["attempts"] - 1, len(BACKOFF_S) - 1)])
            jsave("rerun/state.json", st)
        if not pr["ok"]:
            st["note"] = "the probe never got a verdict: no check was sent"
            return
        last = 0.0
        for i, j in checks:
            rec = st["checks"][f"{i}.{j}"]
            while rec["status"] in ("pending", "rate") and rec["attempts"] < 1 + len(BACKOFF_S):
                if st["attempts_total"] >= CAP_ATTEMPTS:
                    st["cap_reached"] = True
                    return
                if rec["status"] == "rate":
                    await asyncio.sleep(BACKOFF_S[min(rec["attempts"] - 1, len(BACKOFF_S) - 1)])
                wait = st["pace_s"] - (time.monotonic() - last)
                if wait > 0:
                    await asyncio.sleep(wait)
                sub = {**rows[i], "completions": [rows[i]["completions"][j]], "kinds": [rows[i]["kinds"][j]]}
                book(rec)
                cat.clear()
                last = time.monotonic()
                t0 = now()
                try:
                    scored, dropped = await score_rows([sub], functions, weights, answer_field=None)
                except Exception as e:  # noqa: BLE001
                    scored, dropped = [], 1
                    cat.msgs.append(f"score_rows raised {type(e).__name__}: {e}")
                if scored:
                    rec["status"], rec["reward"] = "ok", float(scored[0]["rewards"][0])
                    rec["log"].append({"t": t0, "ok": True, "dt_s": round(time.monotonic() - last, 2)})
                else:
                    txt = cat.text()
                    is_rate = RATE in txt
                    rec["status"] = "rate" if is_rate else "error"
                    rec["log"].append({"t": t0, "ok": False, "rate": is_rate, "err": red(txt)[:300]})
                    if is_rate:
                        st["pace_s"] = min(PACE_MAX_S, st["pace_s"] * 2)
                        st.setdefault("rate_hits", 0)
                        st["rate_hits"] += 1
                jsave("rerun/state.json", st)
        try:
            await sc.aclose()
        except Exception:  # noqa: BLE001
            pass

    try:
        asyncio.run(main())
    finally:
        jsave("rerun/state.json", st)
    if not st["probe"]["ok"]:              # no check was sent: the scorer did not run, so the rerun is not consumed (note section 5)
        return {"probe_failed": True, "probe": st["probe"], "attempts_total": st["attempts_total"]}
    # merged scored file, the original's format ({**row, completions: kept, rewards}), rows in input order
    merged = []
    for i, r in enumerate(rows):
        kept, rew = [], []
        for j, c in enumerate(r["completions"]):
            rec = st["checks"][f"{i}.{j}"]
            if rec["status"] == "ok":
                kept.append(c)
                rew.append(rec["reward"])
        if kept:
            merged.append({**r, "completions": kept, "rewards": rew})
    S("rerun").mkdir(parents=True, exist_ok=True)
    S("rerun/calib_scored_rerun.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in merged))
    vol.commit()
    p = subprocess.run([sys.executable, "-I", "-B", str(GATE), "--calib", str(CALIB), "--scored", str(S("rerun/calib_scored_rerun.jsonl")),
                        "--out", str(S("rerun/CALIB_RERUN.json"))], capture_output=True, text=True)
    st["gate_rc"] = p.returncode
    st["calib"] = jload("rerun/CALIB_RERUN.json")
    with _client(key)[1] as client:
        st["usage_after"] = usage(client)
    st["n_ok"] = sum(r["status"] == "ok" for r in st["checks"].values())
    st["n_unscored"] = len(st["checks"]) - st["n_ok"]
    st["done"] = now()
    jsave("rerun/state.json", st)
    return {"done": st["done"], "calib": st["calib"], "attempts_total": st["attempts_total"], "rate_hits": st.get("rate_hits", 0),
            "pace_s_final": st["pace_s"], "n_ok": st["n_ok"], "usage_before": st["usage_before"], "usage_after": st["usage_after"]}


def _remove(key, env_id, red, allow_without_rerun=False):
    rr = jload("rerun/state.json")
    if not allow_without_rerun and not (rr and rr.get("done")):
        return {"refused": "task 3's rerun is not done (the condition is needed for it)"}
    rec = jload("remove/state.json") or {"steps": []}
    wcm, client = _client(key)

    def step(name, fn):
        try:
            x = fn()
            rec["steps"].append({"t": now(), "step": name, "ok": True, "state_returned": str(getattr(x, "state", ""))})
            ok = True
        except Exception as e:  # noqa: BLE001
            rec["steps"].append({"t": now(), "step": name, "ok": False, "err": red(f"{type(e).__name__}: {e}")[:300]})
            ok = False
        jsave("remove/state.json", rec)
        return ok

    with client:
        snap, cond, pid, allc = snapshot(client, env_id, red)
        if "before" not in rec:            # written once, before the first write
            rec["before"] = json.loads(red(json.dumps(snap, default=str)))
            rec["before"]["usage"] = usage(client)
            jsave("remove/state.json", rec)
        # safety: the condition (selected by id) is halo-grpo and holds nothing but our environment and our policy;
        # our policy is sftv2's and no other condition, in any state, selects it
        why = []
        if cond is not None:
            if cond.name != CONDITION:
                why.append("condition selected by id is not named halo-grpo")
            if not set(cond.environment_ids) <= {env_id}:
                why.append("condition has another environment")
            if pid is None and cond.policy_ids:
                why.append("condition holds a policy but ours is not found by name")
            if pid is not None and not set(cond.policy_ids) <= {pid}:
                why.append("condition holds another policy")
        if pid is not None:
            op = snap["our_policy"]
            if not op["matches_sftv2_id12"]:
                why.append("policy id is not sftv2's")
            if not op["rules_match_file"]:
                why.append("policy rules differ from the file")
            if op["used_by_other_conditions_any_state"]:
                why.append("policy used by another condition")
        if why:
            rec["refused"] = why
            jsave("remove/state.json", rec)
            return json.loads(red(json.dumps(rec, default=str)))
        active = cond is not None and str(cond.state) == "Active"
        if active and (cond.environment_ids or cond.policy_ids):
            if not step("detach: conditions.update(environment_ids=[], policy_ids=[])",
                        lambda: client.conditions.update(cond.id, environment_ids=[], policy_ids=[])):
                if cond.policy_ids:
                    step("detach fallback: conditions.update(policy_ids=[])", lambda: client.conditions.update(cond.id, policy_ids=[]))
                if cond.environment_ids:
                    step("detach fallback: conditions.update(environment_ids=[])",
                         lambda: client.conditions.update(cond.id, environment_ids=[]))
        if active:
            step("conditions.delete (the API makes it Inactive)", lambda: client.conditions.delete(cond.id))
        if pid is not None:
            _, _, _, allc2 = snapshot(client, env_id, red)
            still = [h12(c.id) for c in allc2.values() if pid in c.policy_ids]
            if still:
                rec["steps"].append({"t": now(), "step": "policies.delete", "ok": False,
                                     "err": f"policy still selected by condition(s) {still} (any state): not deleted"})
                jsave("remove/state.json", rec)
            else:
                step("policies.delete", lambda: client.policies.delete(pid))
        snap2, cond2, pid2, _ = snapshot(client, env_id, red)
        rec["after"] = json.loads(red(json.dumps(snap2, default=str)))
        rec["after"]["usage"] = usage(client)
    b, a = rec["before"], rec["after"]

    def others(sn, key_):
        v = sn.get(key_)
        return [x for x in v if x["id12"] != COND_SHA12] if isinstance(v, list) else v
    hg = a["halo_grpo"]
    rec["verdict"] = {
        "halo_grpo_inert": hg is not None and hg["state"] != "Active" and hg["n_envs"] == 0 and hg["n_policies"] == 0,
        "halo_grpo_absent_from_default_list": all(x["id12"] != COND_SHA12 for x in a["conditions_default_list"]["items"]),
        "halo_grpo_absent_from_our_env": isinstance(a["conditions_on_our_env"], list)
        and all(x["id12"] != COND_SHA12 for x in a["conditions_on_our_env"]),
        "halo_grpo_after": hg, "our_policy_absent": a["policies"]["n_named_ours"] == 0
        and POLICY_SHA12 not in a["policies"]["ids12"],
        "other_conditions_unchanged_default_list": [x for x in b["conditions_default_list"]["items"] if x["id12"] != COND_SHA12]
        == [x for x in a["conditions_default_list"]["items"] if x["id12"] != COND_SHA12],
        "other_inactive_conditions_unchanged": others(b, "conditions_state_Inactive") == others(a, "conditions_state_Inactive"),
        "other_conditions_on_our_env_unchanged": others(b, "conditions_on_our_env") == others(a, "conditions_on_our_env"),
        "other_policies_unchanged": sorted(set(b["policies"]["ids12"]) - {POLICY_SHA12}) == sorted(a["policies"]["ids12"]),
        "pre_sftv2_baseline": {"n_conditions_default_list": 2, "condition_exists": False, "our_policy_existing": 0,
                               "source": "sftv2 state/wc/setup.json precheck, 2026-12-09 14:20:59 PST"},
        "default_list_n_after": a["conditions_default_list"]["n"],
        "conditions_on_our_env_after": a["conditions_on_our_env"]}
    rec["done"] = now()
    jsave("remove/state.json", rec)
    return json.loads(red(json.dumps(rec, default=str)))


@app.local_entrypoint()
def main(stage: str = "snapshot", tag: str = ""):
    if stage == "rerun":
        import subprocess
        subprocess.run(["sha256sum", "-c", "--quiet", DEV_SHA.name], cwd=str(OUT), check=True)
    r = wc.remote(stage, tag)
    print("WC_RESULT", json.dumps(r, default=str))
