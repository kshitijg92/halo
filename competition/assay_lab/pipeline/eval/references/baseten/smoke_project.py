"""Smoke statistics and full-panel projection (Claude, 2026-12-05). Reads smoke/<run_id>/ (training items only) and the Baseten ledger;
writes smoke/<run_id>/PROJECTION.json and prints markdown tables. No network.

Per model and family (growth from the V3-path growth smoke, v2, kill, CP members): turns per episode, prompt / completion tokens per
turn, reasoning and visible characters per turn, $ per episode (ledger price: every prompt token at the full input price), parse
failures, turns at the cap, latency. Projection per panel set = episodes x $/episode of its family, shown raw and x MARGIN (smoke
items are training items; held-out items may need more reasoning). Wall time per model = sum over sets of
requests / effective RPM + per-turn tails, effective RPM = min(0.9 x RPM limit, 0.9 x TPM limit / tokens per request,
max_inflight x 60 / mean latency); tail = chunks x turns per episode x p90 latency (each turn waits for its slowest request).
Usage: python -I -B smoke_project.py --run-id smoke1 [--margin 1.3] [--max-inflight 48]
"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sqlite3  # noqa: E402
import statistics  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
SETS = {"growth_dev": ("growth", 56, 1), "cp_dev": ("cp", 320, 1), "ghi": ("growth", 288, 3), "open_kill": ("kill", 100, 2),
        "open_v2": ("v2", 525, 6)}  # family, episodes (CP: members), chunks
ORDER = ("growth_dev", "cp_dev", "ghi", "open_kill", "open_v2")


def turns_of(path, fam):
    """Per-turn API rows of one smoke output (records' turns)."""
    rows = []
    for x in Path(path).read_text().splitlines():
        if not x.strip():
            continue
        r = json.loads(x)
        for t in r["turns"]:
            if fam == "cp":
                rows.append({"completion_tokens": t.get("new_tokens"), "prompt_tokens": t.get("prompt_tokens"), "cost_nd": t.get("cost_nd"),
                             "reasoning_chars": t.get("reasoning_chars"), "visible_chars": len(t.get("visible") or ""),
                             "finish_reason": t.get("finish_reason"), "parse_failed": not t.get("parsed")})
            else:
                a = t.get("api") or {}
                rows.append({"completion_tokens": a.get("completion_tokens"), "prompt_tokens": a.get("prompt_tokens"), "cost_nd": a.get("cost_nd"),
                             "reasoning_chars": a.get("reasoning_chars"), "visible_chars": a.get("content_chars"),
                             "finish_reason": a.get("finish_reason"), "parse_failed": t.get("parse_failed")})
    return rows


def stats(rows, episodes):
    c = [r["completion_tokens"] or 0 for r in rows]
    p = [r["prompt_tokens"] or 0 for r in rows]
    n = len(rows)
    return {"episodes": episodes, "turns": n, "turns_per_episode": round(n / episodes, 2),
            "prompt_tokens_per_turn": round(sum(p) / n), "completion_tokens_per_turn": round(sum(c) / n),
            "completion_tokens_max": max(c), "completion_tokens_p90": sorted(c)[int(0.9 * (n - 1))],
            "completion_tokens_per_episode": round(sum(c) / episodes), "reasoning_chars_per_turn": round(sum(r["reasoning_chars"] or 0 for r in rows) / n),
            "visible_chars_per_turn": round(sum(r["visible_chars"] or 0 for r in rows) / n),
            "usd_per_episode": sum(r["cost_nd"] or 0 for r in rows) / 1e9 / episodes,
            "parse_failed_turns": sum(bool(r["parse_failed"]) for r in rows),
            "finish_length_turns": sum(r["finish_reason"] == "length" for r in rows),
            "tokens_per_request": round((sum(c) + sum(p)) / n)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--margin", type=float, default=1.3)
    ap.add_argument("--max-inflight", type=int, default=48)
    a = ap.parse_args()
    d = HERE / "smoke" / a.run_id
    summ = json.loads((d / "SMOKE_SUMMARY.json").read_text())
    db = sqlite3.connect(HERE / "ledger_baseten.sqlite")
    out = {"run_id": a.run_id, "margin": a.margin, "models": {}}
    for m, res in summ["results"].items():
        fams = {}
        md = d / m
        fams["growth"] = stats(turns_of(next(md.glob(f"{m}__growth__probe400.jsonl")), "growth"), summ["selection"]["growth"])
        fams["v2"] = stats(turns_of(next(md.glob(f"{m}__v2__probe400.jsonl")), "v2"), summ["selection"]["v2"])
        fams["kill"] = stats(turns_of(next(md.glob(f"{m}__kill__probe400.jsonl")), "kill"), summ["selection"]["kill"])
        fams["cp"] = stats(turns_of(next(md.glob(f"{m}__smoke_cp__v3tr_public.jsonl")), "cp"), summ["selection"]["cp"])
        lat = [r[1] - r[0] for r in db.execute("SELECT t_start, t_end FROM calls WHERE run=? AND model=? AND status='ok' AND tag NOT LIKE 'probe|%'",
                                                 (a.run_id, m)).fetchall()]
        lat.sort()
        lim = (res.get("pacer") or {}).get("limits_seen") or {}
        rpm_lim, tpm_lim = lim.get("rpm", 15), lim.get("tpm", 100_000)
        mean_lat, p90 = statistics.mean(lat), lat[int(0.9 * (len(lat) - 1))]
        proj, tot, tot_m, minutes = {}, 0.0, 0.0, 0.0
        for s in ORDER:
            fam, n, chunks = SETS[s]
            f = fams[fam]
            usd = n * f["usd_per_episode"]
            req = n * f["turns_per_episode"]
            eff = min(0.9 * rpm_lim, 0.9 * tpm_lim / f["tokens_per_request"], a.max_inflight * 60 / mean_lat)
            mins = req / eff + chunks * math.ceil(f["turns_per_episode"] + 1) * p90 / 60
            proj[s] = {"usd": round(usd, 2), "usd_x_margin": round(usd * a.margin, 2), "requests": round(req), "effective_rpm": round(eff, 1),
                       "minutes": round(mins, 1)}
            tot += usd
            tot_m += usd * a.margin
            minutes += mins
        out["models"][m] = {"families": fams, "latency_s": {"mean": round(mean_lat, 1), "p90": round(p90, 1), "max": round(lat[-1], 1)},
                            "rate_limits_seen": lim, "projection": proj, "total_usd": round(tot, 2), "total_usd_x_margin": round(tot_m, 2),
                            "hours": round(minutes / 60, 2)}
    out["panel_total_usd"] = round(sum(v["total_usd"] for v in out["models"].values()), 2)
    out["panel_total_usd_x_margin"] = round(sum(v["total_usd_x_margin"] for v in out["models"].values()), 2)
    out["smoke_spend"] = summ["ledger"]
    (d / "PROJECTION.json").write_text(json.dumps(out, indent=1))
    print("| model | family | turns/ep | prompt tok/turn | completion tok/turn (p90 / max) | reasoning chars/turn | visible chars/turn |"
          " $/episode | parse-failed turns | cap hits |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m, v in out["models"].items():
        for fam, f in v["families"].items():
            print(f"| {m} | {fam} ({f['episodes']} ep) | {f['turns_per_episode']} | {f['prompt_tokens_per_turn']} | {f['completion_tokens_per_turn']}"
                  f" ({f['completion_tokens_p90']} / {f['completion_tokens_max']}) | {f['reasoning_chars_per_turn']} | {f['visible_chars_per_turn']} |"
                  f" {f['usd_per_episode']:.5f} | {f['parse_failed_turns']}/{f['turns']} | {f['finish_length_turns']} |")
    print()
    print("| model | " + " | ".join(ORDER) + " | total | x margin | hours |")
    print("|---|" + "---:|" * (len(ORDER) + 3))
    for m, v in out["models"].items():
        print(f"| {m} | " + " | ".join(f"${v['projection'][s]['usd']:.2f}" for s in ORDER) +
              f" | ${v['total_usd']:.2f} | ${v['total_usd_x_margin']:.2f} | {v['hours']} |")
    print(f"\npanel total ${out['panel_total_usd']:.2f}; x{a.margin} = ${out['panel_total_usd_x_margin']:.2f}; smoke spend {out['smoke_spend']}")
    print(json.dumps({m: {"latency_s": v["latency_s"], "limits": v["rate_limits_seen"],
                          "minutes": {s: v["projection"][s]["minutes"] for s in ORDER}} for m, v in out["models"].items()}, indent=1))


if __name__ == "__main__":
    main()
