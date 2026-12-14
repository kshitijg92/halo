"""Builds the tables of STAGE1_RESULTS.md from results/analysis.json and results/verify.json. Prints markdown to stdout."""
import json
from pathlib import Path
RES = Path(__file__).resolve().parent / "results"
A = json.loads((RES / "analysis.json").read_text())
V = json.loads((RES / "verify.json").read_text()) if (RES / "verify.json").exists() else {"growth": {}, "cp": {}}
GA, CA = A["growth"], A["cp"]
SEEDS = (20261202, 20261203, 20261204)
L = []
w = L.append


def gs(tag):
    return GA.get(tag)


def cps(name):
    return CA.get(name)


def cp_strict(d):
    x, n = d["strict_units"].split("/")
    return int(x), int(n)


def cp_va(d):
    o = d["summary"]["overall"]
    return round(o["verdict_accuracy"] * o["n_pairs"] / 100)


def wl(p):
    if not p:
        return "—"
    return f"+{p.get('win', 0)} / −{p.get('loss', 0)}"


arms = [("base", None)] + [(f"G s{s}", f"G_s{s}") for s in SEEDS] + [("C s20261202", "C_s20261202")] + [(f"J s{s}", f"J_s{s}") for s in SEEDS]
w("### Growth, budget A (56 cases per set; reference S = rules 56/56)\n")
w("| Arm | Challenge strict | verdict | Regular strict | verdict | Paraphrase strict | verdict | W/L vs base (ch / reg / para) | tokens per case (ch / reg / para) | invalid-action rate (ch / reg / para) |")
w("|---|---:|---:|---:|---:|---:|---:|---|---|---|")
for name, pre in arms:
    if pre and pre.startswith("C"):
        continue
    ds = [gs(f"base_A_{l}" if pre is None else f"{pre}_A_{l}") for l in ("challenge", "regular", "paraphrase")]
    if not any(ds):
        continue
    cells = []
    for d in ds:
        cells += [f"{d['strict']}" if d else "—", f"{d['verdict_accuracy']}" if d else "—"]
    w(f"| {name} | " + " | ".join(cells) + " | " + " · ".join(wl(d.get("paired_vs_base_strict")) if d else "—" for d in ds)
      + " | " + " / ".join(f"{d['mean_new_tokens_per_case']:.0f}" if d else "—" for d in ds)
      + " | " + " / ".join(f"{d['invalid_action_rate']:.3f}" if d else "—" for d in ds) + " |")
w("\n### Growth strict per intent (challenge | regular | paraphrase)\n")
w("| Arm | loss (17) | half (16) | both (7) | either (16) |")
w("|---|---|---|---|---|")
for name, pre in arms:
    if pre and pre.startswith("C"):
        continue
    ds = [gs(f"base_A_{l}" if pre is None else f"{pre}_A_{l}") for l in ("challenge", "regular", "paraphrase")]
    if not any(ds):
        continue
    row = []
    for k in ("loss", "half", "both", "either"):
        row.append(" · ".join(d["per_intent_strict"].get(k, "—").split("/")[0] if d else "—" for d in ds))
    w(f"| {name} | " + " | ".join(row) + " |")
w("\n### Cell Painting, budget A (dev: 160 matched pairs; dev paraphrase: 453 units; reference S = router_exec 160/160)\n")
w("| Arm | Dev strict pairs | Dev verdict pairs | W/L vs base (dev) | Para strict units | Para verdict units | W/L vs base (para) | tokens per case (dev / para) | member invalid rate (dev / para) |")
w("|---|---:|---:|---|---:|---:|---|---|---|")
for name, pre in arms:
    if pre and pre.startswith("G"):
        continue
    dd = cps("base_A_dev" if pre is None else f"{pre}_A_dev")
    dp = cps("base_A_para" if pre is None else f"{pre}_A_para")
    if not dd and not dp:
        continue
    def c(d, f):
        return f(d) if d and "overall" in d.get("summary", {}) else "—"
    w(f"| {name} | {c(dd, lambda d: cp_strict(d)[0])} | {c(dd, cp_va)} | {wl(dd.get('paired_vs_base_strict')) if dd else '—'} | "
      f"{c(dp, lambda d: cp_strict(d)[0])} | {c(dp, cp_va)} | {wl(dp.get('paired_vs_base_strict')) if dp else '—'} | "
      f"{c(dd, lambda d: round(d['mean_new_tokens_per_case']))} / {c(dp, lambda d: round(d['mean_new_tokens_per_case']))} | "
      f"{c(dd, lambda d: d['summary']['members']['invalid_rate'])} / {c(dp, lambda d: d['summary']['members']['invalid_rate'])} |")
w("\n### Cell Painting strict per failure mode (pairs or units; dev | para)\n")
w("| Arm | FM1 | FM2 | FM3 | FM4 |")
w("|---|---|---|---|---|")
for name, pre in arms:
    if pre and pre.startswith("G"):
        continue
    dd = cps("base_A_dev" if pre is None else f"{pre}_A_dev")
    dp = cps("base_A_para" if pre is None else f"{pre}_A_para")
    if not dd:
        continue
    row = []
    for fm in ("FM1", "FM2", "FM3", "FM4"):
        def cnt(d):
            if not d or "overall" not in d.get("summary", {}):
                return "—"
            s = d["summary"][fm]
            return f"{round(s['strict'] * s['n_pairs'] / 100)}/{s['n_pairs']}"
        row.append(f"{cnt(dd)} · {cnt(dp)}")
    w(f"| {name} | " + " | ".join(row) + " |")
print("\n".join(L))

# ---------- B16k, fidelity, determinism, seeds, gate, readings ----------
L2 = []
w = L2.append
w("\n### Base B16k (thinking on, 16,384 new tokens per turn, sampled; vLLM engine, AMENDMENT2 §2)\n")
w("| Set | B16k strict | verdict | Base A strict (same cases) | Paired W/L (B16k vs A) | Generations or turns at the 16k cap | thinking unclosed | Mean new tokens per case (B16k / A) |")
w("|---|---:|---:|---:|---|---|---|---|")
for lay in ("challenge", "regular"):
    d, a = gs(f"base_B16k_{lay}"), gs(f"base_A_{lay}")
    if d:
        p = d.get("paired_vs_base_strict", {})
        w(f"| growth {lay} (56) | {d['strict']} | {d['verdict_accuracy']} | {a['strict']} | +{p.get('win', 0)} / −{p.get('loss', 0)} | "
          f"{d['generations_at_cap']} of {d['generations']} | {d['think_unclosed']} | {d['mean_new_tokens_per_case']:.0f} / {a['mean_new_tokens_per_case']:.0f} |")
d = cps("base_B16k_B48")
b48 = A.get("base_A_on_B48", {})
if d and "overall" in d["summary"]:
    w(f"| Cell Painting B subset (48 pairs) | {cp_strict(d)[0]} | {cp_va(d)} | {b48.get('strict_pairs')} | +{b48.get('paired', {}).get('win')} / −{b48.get('paired', {}).get('loss')} | "
      f"{d['turns_stopped_at_cap']} of {d['turns']} turns | {d['turns_think_unclosed']} | {d['mean_new_tokens_per_case']:.0f} / {cps('base_A_dev')['mean_new_tokens_per_case']:.0f} (A, all 160 pairs) |")
w("\n### bf16 (Modal) versus FP8 (local) base, budget A, identical cases\n")
w("| Set | Cases | Identical trajectories | Strict agreement | FP8 strict | bf16 strict |")
w("|---|---:|---:|---:|---:|---:|")
for k, v in A["fp8_vs_bf16"].items():
    if "members" in v:
        w(f"| CP dev (pairs; members) | {v['pairs']} pairs; {v['members']} members | {v['identical_member_trajectories']} of {v['members']} members | {v['pair_strict_agree']}/{v['pairs']} pairs; {v['member_strict_agree']}/{v['members']} members | {v['pair_strict_a']} | {v['pair_strict_b']} |")
    else:
        w(f"| growth {k.split('_', 1)[1]} | {v['cases']} | {v['identical_trajectories']} | {v['strict_agree']}/{v['cases']} | {v['strict_a']} | {v['strict_b']} |")
w("\n### Determinism: two bf16 base A runs in different containers (coordinator AMENDMENT1 §2)\n")
w("| Set | Units | Identical trajectories | Strict agreement | Run 1 | Run 2 |")
w("|---|---:|---:|---:|---:|---:|")
for k, v in A["determinism"].items():
    if "members" in v:
        w(f"| CP dev | {v['pairs']} pairs / {v['members']} members | {v['identical_member_trajectories']}/{v['members']} | {v['pair_strict_agree']}/{v['pairs']} | {v['pair_strict_a']} | {v['pair_strict_b']} |")
    else:
        w(f"| growth challenge | {v['cases']} | {v['identical_trajectories']}/{v['cases']} | {v['strict_agree']}/{v['cases']} | {v['strict_a']} | {v['strict_b']} |")

# seeds
def seedvals(pre, kind, which):
    out = []
    for s in SEEDS:
        if kind == "g":
            d = gs(f"{pre}_s{s}_A_{which}")
            out.append(d["strict"] if d else None)
        else:
            d = cps(f"{pre}_s{s}_A_{which}")
            out.append(cp_strict(d)[0] if d and "overall" in d.get("summary", {}) else None)
    return out


w("\n### Seed spread (strict; seeds 20261202 / 20261203 / 20261204)\n")
w("| Arm | Metric | s20261202 | s20261203 | s20261204 | mean | min–max |")
w("|---|---|---:|---:|---:|---:|---|")
for pre in ("G", "J"):
    for kind, which, lab in (("g", "challenge", "growth challenge /56"), ("g", "regular", "growth regular /56"), ("g", "paraphrase", "growth paraphrase /56"),
                             ("c", "dev", "CP dev pairs /160"), ("c", "para", "CP para units /453")):
        if pre == "G" and kind == "c":
            continue
        v = seedvals(pre, kind, which)
        got = [x for x in v if x is not None]
        if not got:
            continue
        w(f"| {pre} | {lab} | " + " | ".join("—" if x is None else str(x) for x in v) +
          f" | {sum(got) / len(got):.1f} | {min(got)}–{max(got)} |")
print("\n".join(L2))

# gate (exact prereg integers), seed 20261202 primary
gate = {}
def g1(tag):
    d = gs(tag); return d["strict"] if d else None
def c1(name):
    d = cps(name); return cp_strict(d)[0] if d and "overall" in d.get("summary", {}) else None
s = 20261202
gate["growth_new"] = (g1(f"J_s{s}_A_challenge"), g1(f"G_s{s}_A_challenge"))
gate["cp_new"] = (c1(f"J_s{s}_A_para"), c1(f"C_s{s}_A_para"))
gate["growth_ord"] = (g1(f"J_s{s}_A_regular"), g1(f"G_s{s}_A_regular"))
gate["cp_ord"] = (c1(f"J_s{s}_A_dev"), c1(f"C_s{s}_A_dev"))
(RES / "gate_inputs.json").write_text(json.dumps(gate, indent=1))

# ---------- gate and readings ----------
L3 = []
w = L3.append


def gate_eval(jg_new, g_new, jc_new, c_new, jg_ord, g_ord, jc_ord, c_ord):
    beat_g = None if None in (jg_new, g_new) else jg_new - g_new >= 3
    beat_c = None if None in (jc_new, c_new) else jc_new - c_new >= 23
    reg_g = None if None in (jg_ord, g_ord) else g_ord - jg_ord <= 1
    reg_c = None if None in (jc_ord, c_ord) else c_ord - jc_ord <= 4
    beat = (beat_g is True) or (beat_c is True)
    if None in (reg_g, reg_c) or (beat_g is None and beat_c is None):
        return beat_g, beat_c, reg_g, reg_c, None
    return beat_g, beat_c, reg_g, reg_c, bool(beat and reg_g and reg_c)


w("\n### Joint versus routed specialists (plan v2 gate; prereg integers; per family, never pooled)\n")
w("J is promoted only if (J − G ≥ +3 cases on growth challenge **or** J − C ≥ +23 units on CP dev paraphrase) **and** (G − J ≤ 1 case on growth regular **and** C − J ≤ 4 pairs on CP dev).\n")
w("| Comparison | J | Routed | J − routed | Criterion | Met |")
w("|---|---:|---:|---:|---|---|")
rows = {}
for s in SEEDS:
    jg_new, g_new = g1(f"J_s{s}_A_challenge"), g1(f"G_s{s}_A_challenge")
    jg_ord, g_ord = g1(f"J_s{s}_A_regular"), g1(f"G_s{s}_A_regular")
    jc_new, c_new = c1(f"J_s{s}_A_para"), c1("C_s20261202_A_para")
    jc_ord, c_ord = c1(f"J_s{s}_A_dev"), c1("C_s20261202_A_dev")
    rows[s] = (jg_new, g_new, jc_new, c_new, jg_ord, g_ord, jc_ord, c_ord)
s = 20261202
jg_new, g_new, jc_new, c_new, jg_ord, g_ord, jc_ord, c_ord = rows[s]
bg, bc, rg, rc, prom = gate_eval(*rows[s])
f = lambda a, b: "—" if None in (a, b) else f"{a - b:+d}"
yn = lambda x: "—" if x is None else ("yes" if x else "**no**")
w(f"| Growth challenge (new layout), seed {s} | {jg_new} | G {g_new} | {f(jg_new, g_new)} | ≥ +3 | {yn(bg)} |")
w(f"| CP dev paraphrase units (new layout), seed {s} | {jc_new} | C {c_new} | {f(jc_new, c_new)} | ≥ +23 | {yn(bc)} |")
w(f"| Growth regular (ordinary), seed {s} | {jg_ord} | G {g_ord} | {f(jg_ord, g_ord)} | ≥ −1 | {yn(rg)} |")
w(f"| CP dev pairs (ordinary), seed {s} | {jc_ord} | C {c_ord} | {f(jc_ord, c_ord)} | ≥ −4 | {yn(rc)} |")
w(f"\n**Gate outcome (seed 20261202, the seed every arm has): {'J PROMOTED' if prom else 'J NOT promoted' if prom is False else 'incomplete'}.**\n")
w("Per-seed check (J and G at their own seed; C has seed 20261202 only):\n")
w("| Seed | growth ch J−G | CP para J−C | growth reg J−G | CP dev J−C | Gate |")
w("|---|---:|---:|---:|---:|---|")
for s in SEEDS:
    r = rows[s]
    o = gate_eval(*r)[-1]
    w(f"| {s} | {f(r[0], r[1])} | {f(r[2], r[3])} | {f(r[4], r[5])} | {f(r[6], r[7])} | {'promote' if o else 'no' if o is False else '—'} |")


def reading(x, S):
    if x is None:
        return "—"
    r = x / S
    return f"r = {r:.2f}: " + ("near ceiling" if r >= 0.8 else "partial" if r > 0.5 else "insufficient")


w("\n### Prereg readings (r = strict / S; S = growth rules 56/56, CP router_exec 160/160)\n")
w("| Arm | Growth challenge | Growth regular | CP dev |")
w("|---|---|---|---|")
for name, pre in arms:
    if pre is None:
        gc, gr, cd = g1("base_A_challenge"), g1("base_A_regular"), c1("base_A_dev")
    else:
        gc, gr, cd = g1(f"{pre}_A_challenge"), g1(f"{pre}_A_regular"), c1(f"{pre}_A_dev")
    w(f"| {name} (budget A) | {reading(gc, 56)} | {reading(gr, 56)} | {reading(cd, 160)} |")
w(f"| base B16k | {reading(g1('base_B16k_challenge'), 56)} | {reading(g1('base_B16k_regular'), 56)} | B subset: {reading(c1('base_B16k_B48'), 48)} (S = 48/48) |")
print("\n".join(L3))
