"""W4b ALMANAC: run inspect schema / inspect rows / summarize / compare through the frozen v2 Env on large almanac_long tables
(train FF with combination rows; held-out 1A open) and estimate per-decision-row prompt size (chars / 3.5) against the 2,800-token cap,
for the full schema and a trimmed variant. Frozen v2 code imported read-only, patched in memory only. Sealed half never used.
Run: python3 -I -B prompt_check.py   (merges results into ADAPTER.json under "prompt_size_check")"""
import sys
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3"); import guard; guard.install()
sys.dont_write_bytecode = True
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v2/code")
import copy, gzip, hashlib, json
from collections import Counter
from pathlib import Path
import grammar as G
import gen as V2GEN                       # constants only (GENERAL, UNITS, COMPOSE, ATLEAST); no side effects on import
from engine import Env, Table, BUDGET, MAX_ACTIONS
from prompt import first_prompt

HERE = Path(__file__).resolve().parent
A = json.loads((HERE / "ADAPTER.json").read_text())
_m = G.match
G.match = lambda v, x, d: (v is None and x is None) if (v is None or x is None) else _m(v, x, d)
G.NUMERIC_DIMS = set(G.NUMERIC_DIMS) | {"dose2"}
FULL = A["almanac_long_schema"]
R = A["rule_lines"]


def trimmed_schema():
    s = copy.deepcopy(FULL); s["name"] = "almanac_long_trim"
    s["columns"] = [c for c in s["columns"] if c["name"] not in ("lab", "panel")]
    for c in s["columns"]:
        if c["name"] == "plate":
            c["desc"] = "plate label (short id)"
        if c["name"] in ("TestValue", "ControlValue", "TZValue"):
            c["desc"] = {"TestValue": "mean endpoint reading of the treated wells", "ControlValue": "mean endpoint reading of the paired vehicle-control wells",
                         "TZValue": "mean reading at drug addition (time zero)"}[c["name"]]
    return s


def short_plate(r):
    return "P" + hashlib.sha256(r["plate"].encode()).hexdigest()[:6].upper()


def to_v2(r, short=False):
    x = dict(r); x["dose"] = x.pop("dose_uM"); x["dose2"] = x.pop("dose2_uM")
    if short:
        x["plate"] = short_plate(r)
    return x


def description(S, rule_keys, heldout):
    lines = [S["description"], "", "Columns:"]
    for c in S["columns"]:
        u = f"; unit {c['unit']}" if c.get("unit") else ""
        lines.append(f"- `{c['name']}` ({c['kind']}{u}): {c['desc']}")
    lines += ["", f"Inspection budget: {BUDGET} cost units and at most {MAX_ACTIONS - 1} actions; after the last action (or when the budget is spent) you get one free verdict turn.",
              "", "## Measurement rules (how this claim is judged)"]
    rl = list(V2GEN.GENERAL) + [V2GEN.UNITS, V2GEN.COMPOSE] + ([R["ATLEAST general line (replace v2's 'named sites or plates')"]] if heldout else [])
    rl += [R["READOUT (always, every ALMANAC item)"], R["COMBINATION rows (only when the table holds them)"]]
    rl += [R[k] for k in rule_keys]
    return "\n".join(lines + [f"- {x}" for x in rl])


CLAIM = ("At 1 µM, NSC 000000 holds percent growth of HCT-116 below 40 on average across the lab's repeat plates, and the readings fall "
         "below their time-zero level, so the drug is net cytotoxic there.")      # ~200 chars, a long claim for the estimate


def episode(S, recs, plan, rule_keys, heldout):
    rows, cells = G.render(S["name"], recs)
    env = Env({"case_id": "w4b_prompt"}, Table(S, rows, cells))
    p0 = first_prompt(CLAIM, description(S, rule_keys, heldout))
    sizes, hist, obs_all = [len(p0)], len(p0), []
    for a in plan:
        obs, done, info = env.step(a)
        assert not info["invalid"], (a, obs)
        hist += len(json.dumps(a)) + len(obs) + 40            # assistant JSON + observation + role overhead
        sizes.append(hist); obs_all.append(obs)
    return {"n_rows": len(rows), "first_prompt_chars": len(p0), "row_chars": sizes, "max_row_tokens_est": round(max(sizes) / 3.5),
            "schema_obs_chars": len(obs_all[0]), "rows_obs_chars": len(obs_all[1])}, obs_all


recs = [json.loads(l) for l in gzip.open(HERE / "canon_almanac.jsonl.gz", "rt")]
tr = [r for r in recs if r["split"] == "train" and r["site"] == "FF" and r["pg_recomputes"]]
line_n = Counter(r["line"] for r in tr)
Ls = [l for l, _ in line_n.most_common(3)]
drug_n = Counter(r["drug1"] for r in tr if r["line"] in Ls and r["kind"] == "single")
Ds = [d for d, _ in drug_n.most_common(4)]
big = [r for r in tr if r["line"] in Ls and (r["drug1"] in Ds or r["drug2"] in Ds)]
ho = [r for r in recs if r["split"] == "ho_open"]
plates = sorted({r["plate"] for r in ho if r["kind"] == "single"})[:6]
ho_big = [r for r in ho if r["plate"] in plates]
out = {}
for variant, S, short in (("recommended", FULL, False),):
    G.SCHEMAS[S["name"]] = S
    T = [to_v2(r, short) for r in big]
    c = next(r for r in T if r["kind"] == "single")
    cn = {G.colname(S["name"], d)["name"]: (G.where_of(S["name"], {d: c[d]})[G.colname(S["name"], d)["name"]]) for d in ("line", "agent", "dose")}
    plan = [{"action": "inspect", "target": "schema"},
            {"action": "inspect", "target": "rows", "args": {"where": {k: cn[k] for k in ("cell_line", "treatment")}}},
            {"action": "analysis", "name": "summarize", "args": {"where": cn, "column": "PercentGrowth"}},
            {"action": "control", "name": "compare", "args": {"a": {"where": cn, "column": "TestValue"}, "b": {"where": cn, "column": "TZValue"}}}]
    res, obs = episode(S, T, plan, ["LEVEL", "CTRL_RATIO netloss"], heldout=False)
    res["combo_rows_in_table"] = sum(r["kind"] == "combo" for r in T)
    res["conc2_shown_for_single_rows"] = "conc2_uM: null" if "| null |" in obs[1] or obs[1].rstrip().endswith("null") else "check"
    out[f"train_FF_{variant}"] = res
    if variant == "recommended":
        out["example_rows_observation_train"] = obs[1][:1200]
    T2 = [to_v2(r, short) for r in ho_big]
    c2 = next(r for r in T2 if r["kind"] == "single")
    w = {"plate": c2["plate"], "treatment": c2["agent"]}
    plan2 = [{"action": "inspect", "target": "schema"}, {"action": "inspect", "target": "rows", "args": {"where": w}},
             {"action": "analysis", "name": "groupby", "args": {"where": {**w, "conc1_uM": G.where_of(S["name"], {"dose": c2["dose"]})["conc1_uM"]}, "by": "cell_line", "column": "PercentGrowth"}},
             {"action": "analysis", "name": "groupby", "args": {"where": {**w, "cell_line": c2["line"]}, "by": "conc1_uM", "column": "PercentGrowth"}}]
    res2, _ = episode(S, T2, plan2, ["CONSISTENCY by cell line (held-out, main route)", "TREND (held-out)"], heldout=True)
    out[f"ho_open_1A_{variant}"] = res2
out["cap_tokens"] = 2800
out["note"] = ("Estimate only (chars/3.5, as CONTRACT); W8 measures with the Qwen tokenizer. Worst-case shape: long claim (~200 chars), "
               "4-action plan with inspect schema + inspect rows, two operator rule lines plus READOUT and COMBINATION, 345-row FF table with "
               "combination rows; held-out: 6 1A plates. An earlier 12-column draft (lab, panel, study:plate ids, per-column readout "
               "notes) measured 3,651 / 3,245 tokens on comparable tables. The worst case here sits ~60-70 tokens over 2,800: W4's length "
               "gate must trim it (shorter claim, no inspect schema on big tables, 3 actions, or fewer rows).")
A["prompt_size_check"] = out
(HERE / "ADAPTER.json").write_text(json.dumps(A, indent=1, default=str))
print(json.dumps({k: v for k, v in out.items() if k != "example_rows_observation_train"}, indent=1))
print(out["example_rows_observation_train"])
