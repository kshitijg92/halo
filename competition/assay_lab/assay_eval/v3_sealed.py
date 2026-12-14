"""Opt-in V3 held-out sets (``run_eval.py --v3-sealed DIR``): growth (GH-L new cell lines, GH-X new lab) and Cell Painting
(CH-P new plates) episodes from the V3 data builder, each case rendered twice (``train_wording`` and ``eval_wording``).

They run after the default sets, through the same engine, frozen environments, episode loops and budget A, and they never
enter ``primary``: the result gets one extra key, ``v3_sealed``. Without the flag nothing here is imported.

Layout of DIR (a local directory or a public Hub dataset of the same shape):

  rendered/growth_ho_sealed.jsonl     one V3 episode per line: ``public`` and ``hidden`` in the frozen growth case format,
                                      plus ``render``, ``pair_key``, ``axes.heldout_set``, ``axes.claim_type``, ``hidden.cluster``
  rendered/cp_ho_sealed.jsonl         the same for Cell Painting (``public``/``hidden`` in the frozen env's case format)
  cp_work/data/items_<p>.jsonl        Cell Painting items and precomputed action outputs for case ids ``<p>_*``
  cp_work/data/outputs_<p>.json       (``--cp-data-root`` points elsewhere; default DIR/cp_work)
  SHA256SUMS                          when present, every file read under DIR must match it

The two renders of a case share its case id, so each family runs as two waves of unique case ids, renders in file order.
A Cell Painting pair is strict when both of its members are, within one render.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from . import cp_runner, growth_runner, resolve
from .paths import GROWTH_DIR

FILES = {"growth": "rendered/growth_ho_sealed.jsonl", "cellpainting": "rendered/cp_ho_sealed.jsonl"}
PATTERNS = [FILES["growth"], FILES["cellpainting"], "cp_work/data/*", "SHA256SUMS"]
BOOT_B, BOOT_SEED = 2000, 20261204  # the cluster bootstrap of the V3 open-set reports


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _load(path: Path, family: str) -> list:
    eps = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    bad = [i for i, e in enumerate(eps) if not {"public", "hidden", "render", "pair_key"} <= set(e)]
    if bad:
        raise SystemExit(f"{path.name}: line {bad[0] + 1} is not a V3 episode (needs public, hidden, render, pair_key)")
    if family == "cellpainting" and any(e["public"]["case_id"].startswith("final") for e in eps):
        raise SystemExit(f"{path.name}: holds a final_* case id; --v3-sealed reads V3 held-out episodes only")
    return eps


def waves(eps: list) -> list:
    """Groups of unique case ids, file order kept: episode -> wave k, k = earlier episodes with the same case id."""
    out, seen = [], {}
    for e in eps:
        cid = e["public"]["case_id"]
        k = seen.get(cid, 0)
        seen[cid] = k + 1
        if k == len(out):
            out.append([])
        out[k].append(e)
    return out


def _boot(recs: list) -> dict | None:
    """Cluster bootstrap 95% interval of the strict rate over hidden.cluster (B = 2000, rng 20261204)."""
    by = defaultdict(lambda: [0, 0])
    for r in recs:
        by[r["cluster"]][0] += r["strict"]
        by[r["cluster"]][1] += 1
    if not by:
        return None
    keys, rng, vals = sorted(by), random.Random(BOOT_SEED), []
    for _ in range(BOOT_B):
        s = n = 0
        for _k in keys:
            c = by[keys[rng.randrange(len(keys))]]
            s, n = s + c[0], n + c[1]
        vals.append(s / n)
    vals.sort()
    return {"clusters": len(keys), "lo": round(vals[int(0.025 * BOOT_B)], 4), "hi": round(vals[int(0.975 * BOOT_B) - 1], 4)}


def _summary(recs: list, unit: str) -> dict:
    """Per render, then per (render, held-out set): strict units / units; CP units are pairs (both members strict)."""
    groups = defaultdict(list)
    for r in recs:
        groups[r["render"]].append(r)
        groups[f"{r['render']}/{r['heldout_set']}"].append(r)
    out = {}
    for g, rs in sorted(groups.items()):
        if unit == "pair":
            pairs = defaultdict(list)
            for r in rs:
                pairs[r["pair_key"]].append(r["strict"])
            odd = [k for k, v in pairs.items() if len(v) != 2]
            if odd:
                raise SystemExit(f"V3 Cell Painting pairs without exactly two members: {odd[:3]}")
            strict = sum(int(all(v)) for v in pairs.values())
            out[g] = {"strict": strict, "n": len(pairs), "rate": round(strict / len(pairs), 4),
                      "member_strict": sum(int(r["strict"]) for r in rs), "members": len(rs)}
        else:
            strict = sum(int(r["strict"]) for r in rs)
            out[g] = {"strict": strict, "n": len(rs), "rate": round(strict / len(rs), 4),
                      "verdict_accuracy": sum(int(r["verdict_accuracy"]) for r in rs), "cluster_bootstrap_95": _boot(rs)}
    return out


def _record(e: dict, strict, verdict_accuracy, turns) -> dict:
    return {"episode_id": e.get("episode_id"), "case_id": e["public"]["case_id"], "pair_key": e["pair_key"], "render": e["render"],
            "heldout_set": (e.get("axes") or {}).get("heldout_set"), "claim_type": (e.get("axes") or {}).get("claim_type"),
            "cluster": e["hidden"].get("cluster"), "gold_verdict": e["hidden"].get("verdict"), "strict": bool(strict),
            "verdict_accuracy": bool(verdict_accuracy), "turns": turns}


def run_growth(engine, tok, eps: list, limit: int | None) -> tuple:
    """Each wave through model_dev.run_batch with growth_runner.run_layout's generate (chat.jinja, 128 new tokens)."""
    template = (GROWTH_DIR / "chat.jinja").read_text()
    recs, gens, states = [], [], []
    for wave in waves(eps):
        wave = wave[:limit] if limit else wave
        state = engine.new_state()

        def generate(batch, state=state):
            users = [json.loads(m[1]["content"]) for m in batch]
            texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, chat_template=template) for m in batch]
            out = engine.generate(texts, growth_runner.MAX_NEW, state, keys=[(u["case"]["case_id"], len(u["observations"])) for u in users])
            for u, g in zip(users, out, strict=True):
                gens.append({"case_id": u["case"]["case_id"], "n_observations": len(u["observations"]), **g})
            return [g["raw"] for g in out]

        rows = growth_runner.model_dev.run_batch([(e["public"], e["hidden"]) for e in wave], generate)
        for e, r in zip(wave, rows, strict=True):
            assert r["case_id"] == e["public"]["case_id"]
            recs.append(_record(e, r["strict"], r["verdict_accuracy"], r["turns"]))
        states.append(state)
    return recs, gens, states


def run_cp(engine, tok, eps: list, cp_root: Path, work: Path, limit: int | None) -> tuple:
    """Each wave through cp_runner's episode loop (Qwen3 template, enable_thinking=False, 400 new tokens), with the frozen env
    reading items and outputs from cp_root/data. The wave's public and hidden records are written to work/ as the env's case files."""
    cp_runner.cp_env.CP = Path(cp_root)
    recs, states = [], []
    for w, wave in enumerate(waves(eps)):
        if limit:
            keep = sorted({e["pair_key"] for e in wave})[:limit]
            wave = [e for e in wave if e["pair_key"] in keep]
        wave = sorted(wave, key=lambda e: (e["pair_key"], e["public"]["case_id"]))
        public, hidden = work / f"cp_wave{w}_public.jsonl", work / f"cp_wave{w}_hidden.jsonl"
        public.write_text("".join(json.dumps(e["public"], sort_keys=True) + "\n" for e in wave))
        hidden.write_text("".join(json.dumps(e["hidden"], sort_keys=True) + "\n" for e in wave))
        epis = [cp_runner.Episode(public, hidden, e["public"]["case_id"]) for e in wave]
        for ep, e in zip(epis, wave, strict=True):
            if (ep.env.budget, ep.env.max_actions) != (e["public"]["budget"], e["public"]["max_actions"]):
                raise SystemExit(f"{e['public']['case_id']}: budget or max_actions differ from the frozen menu's")
        state = engine.new_state()
        turn = 0
        while live := [p for p in epis if not p.done]:
            turn += 1
            texts = [tok.apply_chat_template(p.msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False) for p in live]
            out = engine.generate(texts, cp_runner.MAX_NEW, state, keys=[(p.cid, turn) for p in live])
            for p, g in zip(live, out, strict=True):
                visible = g["raw"].strip()
                act = cp_runner.parse_action(visible)
                rec = dict(g, visible=visible, action=act, parsed=act is not None, turn=turn)
                obs, done, info = p.env.step(act)
                rec.update(observation=obs, invalid=bool(info.get("invalid")) if isinstance(info, dict) else None)
                p.turns.append(rec)
                if done:
                    p.done, p.score = True, p.env.score()
                else:
                    p.msgs += [{"role": "assistant", "content": visible}, {"role": "user", "content": obs}]
        for p, e in zip(epis, wave, strict=True):
            r = _record(e, p.score["strict"], p.score["verdict_accuracy"], p.turns)
            r.update(trajectory=p.env.trajectory, score=p.score)
            recs.append(r)
        states.append(state)
    return recs, states


def run(a, engine, tok, families: list, out: Path, log) -> dict:
    """Score the V3 held-out sets of ``families``; write per-episode records under out/; return the result's ``v3_sealed`` block.
    Every input file is checked (present, and against SHA256SUMS when DIR has one) before the first generation."""
    root = resolve._fetch(a.v3_sealed, a.v3_sealed_revision, repo_type="dataset", patterns=PATTERNS)
    cp_root = Path(a.cp_data_root).resolve() if a.cp_data_root else root / "cp_work"
    read, sets = {}, {}
    for fam in families:
        path = root / FILES[fam]
        if not path.is_file():
            raise SystemExit(f"--v3-sealed: {FILES[fam]} is missing under {root}")
        sets[fam] = _load(path, fam)
        read[path] = None
        if fam == "cellpainting":
            for p in sorted({e["public"]["case_id"].split("_")[0] for e in sets[fam]}):
                read.update({cp_root / f"data/items_{p}.jsonl": None, cp_root / f"data/outputs_{p}.json": None})
    missing = [str(p) for p in read if not p.is_file()]
    if missing:
        raise SystemExit(f"--v3-sealed: data missing: {missing}")
    shas = {str(p): _sha(p) for p in read}
    res = {"dir": a.v3_sealed, "cp_data_root": str(cp_root), "families": {}}
    sums = root / "SHA256SUMS"
    if sums.is_file():
        want = {}
        for line in sums.read_text().splitlines():
            if line.strip():
                digest, name = line.split(None, 1)
                want[name.strip().lstrip("*")] = digest
        bad = [str(p.relative_to(root)) for p in read if p.is_relative_to(root) and want.get(str(p.relative_to(root))) != shas[str(p)]]
        if bad:
            raise SystemExit(f"V3 held-out data differs from SHA256SUMS: {bad}")
        res["sha256sums_checked"] = sum(p.is_relative_to(root) for p in read)
    work = out / "v3_sealed_work"
    work.mkdir(parents=True, exist_ok=True)
    for fam, eps in sets.items():
        if fam == "growth":
            recs, gens, states = run_growth(engine, tok, eps, a.limit)
            with open(out / "v3_sealed_growth_generations.jsonl", "w") as f:
                for g in gens:
                    f.write(json.dumps(g, ensure_ascii=False, default=str) + "\n")
            summ = _summary(recs, "case")
        else:
            recs, states = run_cp(engine, tok, eps, cp_root, work, a.limit)
            summ = _summary(recs, "pair")
        with open(out / f"v3_sealed_{fam}.jsonl", "w") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        res["families"][fam] = {"file": FILES[fam], "episodes": len(recs), "by_render": summ, "batching": states}
        for k, v in summ.items():
            if "/" not in k:
                log(f"v3 sealed {fam} {k}: strict {v['strict']}/{v['n']}")
    res["data_sha256"] = {(str(p.relative_to(root)) if p.is_relative_to(root) else str(p)): shas[str(p)] for p in read}
    res["partial"] = a.limit is not None
    return res
