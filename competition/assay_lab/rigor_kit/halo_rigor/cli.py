"""Command line: ``python -m halo_rigor <check> ...``.

Every check prints a markdown section to stdout (or JSON with ``--json``) and can write
both with ``--json-out`` / ``--md-out``. Exit status: 0 pass or warn, 1 flag, 2 error.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import BRAND, __version__
from .core import EXIT_ERROR, EXIT_FLAG, EXIT_OK, dumps
from .halo import read_run_budget
from .io import SealedPathError, read_jsonl
from .runs import RunOptions, load_cluster_map, load_spec, parse_named


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--json", action="store_true", help="print JSON instead of markdown")
    p.add_argument("--json-out", help="also write the JSON result here")
    p.add_argument("--md-out", help="also write the markdown section here")


def _run_opts(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("run layout (how to read per-case results)")
    g.add_argument("--id-field", default="case_id", help="dotted path of the case id (default case_id)")
    g.add_argument("--score-field", default="strict", help="dotted path of the per-case score, bool or number (default strict)")
    g.add_argument("--traj-field", help="dotted path of the trajectory (for example turns)")
    g.add_argument("--traj-subfield", help="field taken from each trajectory step (for example raw)")
    g.add_argument("--unit-regex", help="regex deleted from case ids to form scoring units (for example '_[xy](?=$|__)' for pairs)")
    g.add_argument("--unit-agg", default="all", choices=["all", "mean", "sum"], help="how member scores form a unit score (default all)")


def _opts(a: argparse.Namespace) -> RunOptions:
    return RunOptions(a.id_field, a.score_field, a.traj_field, a.traj_subfield, a.unit_regex, a.unit_agg)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog=f"python -m {__package__}", description=f"{BRAND} {__version__}: rigor checks for Halo post-training projects.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # prereg
    pr = sub.add_parser("prereg", help="lock or verify a pre-registration")
    prs = pr.add_subparsers(dest="action", required=True)
    pl = prs.add_parser("lock", help="hash a pre-registration and record the real clock time")
    pl.add_argument("prereg")
    pl.add_argument("--lock-file")
    pl.add_argument("--pin", action="append", default=[], help="another file to pin (scorer, data); repeatable")
    pl.add_argument("--force", action="store_true")
    pl.add_argument("--note", default="")
    _common(pl)
    pv = prs.add_parser("verify", help="check the hash and that results are newer than the lock")
    pv.add_argument("prereg")
    pv.add_argument("--lock", action="append", default=[], help=f"a {BRAND} lock file; repeat for amendments")
    pv.add_argument("--sidecar", action="append", default=[], help="a sha256sum-style sidecar (<hash>  <path> lines); repeat for amendments")
    pv.add_argument("--results", nargs="*", default=[], help="results files or directories")
    pv.add_argument("--locked-at", help="override the lock time (ISO 8601 with offset), for example from a progress log")
    pv.add_argument("--tolerance-min", type=float, default=5.0)
    pv.add_argument("--base-dir", action="append", default=[], help="extra directories to resolve sidecar paths against")
    _common(pv)

    # leakage
    lk = sub.add_parser("leakage", help="train/eval overlap, hidden-field leakage, target inferability")
    lks = lk.add_subparsers(dest="action", required=True)
    lo = lks.add_parser("overlap")
    lo.add_argument("--train", required=True, nargs="+")
    lo.add_argument("--eval", required=True)
    lo.add_argument("--train-field")
    lo.add_argument("--eval-field")
    lo.add_argument("--eval-id-field", default="case_id")
    lo.add_argument("--conversation-field", default="messages")
    lo.add_argument("--ngram", type=int, default=5)
    lo.add_argument("--threshold", type=float, default=0.8)
    lo.add_argument("--max-df", type=float, default=0.5)
    _common(lo)
    lh = lks.add_parser("hidden-field")
    lh.add_argument("--public", required=True)
    lh.add_argument("--hidden", required=True)
    lh.add_argument("--key", default="case_id")
    lh.add_argument("--label", required=True, help="hidden field to predict (dotted path)")
    lh.add_argument("--allow", default="", help="comma-separated public fields that are task input (scored, never flagged)")
    lh.add_argument("--ignore", default="", help="comma-separated public fields to skip")
    lh.add_argument("--group-regex", help="regex deleted from ids to form groups held out together (for example '_[xy]$')")
    lh.add_argument("--permutations", type=int, default=199)
    lh.add_argument("--min-lift", type=float, default=0.15)
    lh.add_argument("--alpha", type=float, default=0.01)
    lh.add_argument("--seed", type=int, default=0)
    _common(lh)
    li = lks.add_parser("inferability")
    li.add_argument("--data", required=True)
    li.add_argument("--conversation-field", default="messages")
    li.add_argument("--group-meta", help="JSONL line-aligned with --data holding a group key (for example rows_meta.jsonl)")
    li.add_argument("--group-key", default="pair_id")
    _common(li)

    # baseline-ceiling
    bc = sub.add_parser("baseline-ceiling", help="flag a script that matches the tuned model or reaches the ceiling")
    bc.add_argument("--tuned", action="append", required=True, help="NAME=RUN[,RUN...] (one run per seed); repeatable")
    bc.add_argument("--baseline", action="append", required=True, help="NAME=RUN or NAME=K/N; repeatable")
    bc.add_argument("--ceiling", type=float)
    _run_opts(bc)
    _common(bc)

    # determinism
    de = sub.add_parser("determinism", help="compare reruns: identical trajectories and score agreement")
    de.add_argument("runs", nargs="+")
    de.add_argument("--min-identical", type=float, default=1.0)
    _run_opts(de)
    _common(de)

    # compare
    co = sub.add_parser("compare", help="multi-seed arm comparison with bootstrap and confound checks")
    co.add_argument("--arm", action="append", default=[], help="NAME=RUN[,RUN...] (one run per seed); repeatable")
    co.add_argument("--pair", action="append", required=True, help="A:B[:T] where the decision rule is A - B >= T; repeatable")
    co.add_argument("--meta", action="append", default=[], help="NAME=SRC[,SRC...] for ONE seed of an arm (Halo log, trainer_state.json, "
                                                                   "recipe YAML or a run directory); repeat per seed")
    co.add_argument("--cluster-file", help="JSONL mapping case ids to clusters")
    co.add_argument("--cluster-key", default="case_id")
    co.add_argument("--cluster-field")
    co.add_argument("--boot", type=int, default=2000)
    co.add_argument("--seed", type=int, default=0)
    co.add_argument("--budget-tol", type=float, default=0.10)
    _run_opts(co)
    _common(co)

    # recipe
    rc = sub.add_parser("recipe", help="audit a Halo SFT recipe's datasets and its run log")
    rc.add_argument("recipe")
    rc.add_argument("--eval", nargs="*", default=[])
    rc.add_argument("--eval-field")
    rc.add_argument("--run-log")
    rc.add_argument("--path-map", action="append", default=[], help="OLD=NEW prefix rewrite for dataset paths (for example /vol/=/data/)")
    rc.add_argument("--world-size", type=int, default=1)
    _common(rc)
    return ap


def _emit(results: list, a: argparse.Namespace) -> int:
    js = [r.to_json() for r in results]
    md = "\n".join(r.to_markdown() for r in results)
    payload = js[0] if len(js) == 1 else js
    if a.json_out:
        Path(a.json_out).write_text(dumps(payload) + "\n", encoding="utf-8")
    if a.md_out:
        Path(a.md_out).write_text(md, encoding="utf-8")
    sys.stdout.write((dumps(payload) + "\n") if a.json else md)
    return EXIT_FLAG if any(r.status == "FLAG" for r in results) else EXIT_OK


def dispatch(a: argparse.Namespace) -> list:
    from . import checks as C

    if a.cmd == "prereg":
        if a.action == "lock":
            return [C.lock(a.prereg, a.lock_file, a.pin, a.force, a.note)]
        return [C.verify(a.prereg, a.lock, a.sidecar, a.results, a.locked_at, a.tolerance_min, a.base_dir)]
    if a.cmd == "leakage":
        if a.action == "overlap":
            train = [r for f in a.train for r in read_jsonl(f)]
            res = C.overlap(train, read_jsonl(a.eval), a.train_field, a.eval_field, a.conversation_field, a.ngram, a.threshold, a.max_df, a.eval_id_field)
            res.inputs = {"train": ", ".join(a.train), "eval": a.eval}
            return [res]
        if a.action == "hidden-field":
            res = C.hidden_field(read_jsonl(a.public), read_jsonl(a.hidden), a.key, a.label,
                                 [x for x in a.allow.split(",") if x], [x for x in a.ignore.split(",") if x], a.group_regex,
                                 a.permutations, a.seed, a.min_lift, a.alpha)
            res.inputs = {"public": a.public, "hidden": a.hidden}
            return [res]
        groups = None
        if a.group_meta:
            groups = [str(m.get(a.group_key)) for m in read_jsonl(a.group_meta)]
        res = C.inferability(read_jsonl(a.data), a.conversation_field, groups, label=Path(a.data).name)
        res.inputs = {"data": a.data, **({"group_meta": a.group_meta} if a.group_meta else {})}
        return [res]
    if a.cmd == "baseline-ceiling":
        o = _opts(a)
        tuned = {}
        for s in a.tuned:
            name, paths = parse_named(s)
            tuned[name] = [load_spec(p, o, f"{name}[{i}]") for i, p in enumerate(paths)]
        base = {}
        for s in a.baseline:
            name, paths = parse_named(s)
            base[name] = load_spec(paths[0], o, name)
        return [C.baseline_ceiling(tuned, base, a.ceiling)]
    if a.cmd == "determinism":
        o = _opts(a)
        runs = [load_spec(p, o, Path(p).name) for p in a.runs]
        return [C.determinism(runs, a.min_identical)]
    if a.cmd == "compare":
        o = _opts(a)
        arms = {}
        for s in a.arm:
            name, paths = parse_named(s)
            arms[name] = [load_spec(p, o, Path(p).name) for p in paths]
        budgets: dict = {}
        for s in a.meta:
            name, srcs = parse_named(s)
            budgets.setdefault(name, []).append(read_run_budget(srcs))
        pairs = []
        for s in a.pair:
            parts = s.split(":")
            pairs.append((parts[0], parts[1], float(parts[2]) if len(parts) > 2 and parts[2] != "" else None))
        clusters = load_cluster_map(a.cluster_file, a.cluster_key, a.cluster_field, a.unit_regex) if a.cluster_file else None
        return [C.compare(arms, pairs, budgets, clusters, a.boot, a.seed, a.budget_tol)]
    if a.cmd == "recipe":
        pm = [tuple(x.split("=", 1)) for x in a.path_map]
        return C.recipe_audit(a.recipe, a.eval, a.eval_field, a.run_log, pm, a.world_size)
    raise ValueError(a.cmd)


def main(argv: list | None = None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    try:
        results = dispatch(a)
    except (SealedPathError, FileNotFoundError, ValueError, KeyError) as e:
        sys.stderr.write(f"{BRAND}: error: {e}\n")
        return EXIT_ERROR
    return _emit(results, a)
