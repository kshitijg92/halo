"""Replay Assay Lab from the retained public source tables, cached wording and selected training choices."""

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
PORTABLE = HERE / "portable"
sys.path.insert(0, str(HERE))
import rebuild_clean as clean  # noqa: E402

RECIPE = "1a507877714a05dab42700da7a45843fa3cb486dd5ad9c9a5334fdec5ffb8d0c"
RENDERED = {
    "growth": "30fbcbfd669e815c9d7fa607e701ab6b12f4a92e1aebb060448a09a8d63cccda",
    "cp": "9a1569cf9f8abff60b82b531bdd4635d11f2fb16add39b8d783ccd651d969985",
    "v2": "c5ed402016103cedf630d83b5702888d2a302205701a6fc2a76742cc77830a34",
    "kill": "f47560c967f13b62c5c3b533645720f0878dbbb181ec789271b5b58aa38df489",
}


def _verified(path, digest):
    data = clean._read(path)
    clean._check(hashlib.sha256(data).hexdigest() == digest, f"Unexpected source bytes for {path.name}")
    return data


def _put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)


def _prepare(work, dataset, raw):
    for key in ("positions", "tool_calls"):
        clean._unpack(dataset / "ingredients", key)
    packed = _verified(dataset / "source/recipe.pack", RECIPE)
    recipe = json.loads(gzip.decompress(packed))
    _verified(PORTABLE / "tools/make_cache_train.py", recipe["builder_sha256"])
    _verified(PORTABLE / "tools/upstream_cp_raw.tsv", recipe["profile_sha256"])
    # The public copy removes a machine path and updates the one dependent checksum.
    # Require the exact original recipe and the exact public bytes for both entries.
    # All other entries keep their original SHA-256. See PUBLIC_COPY.md.
    relocation = {
        "assay_lab/modal/eval_v2sft.py": (
            "inputs_bundle/files/assay_lab/modal/eval_v2sft.py",
            "b7759bc3eba2c030e22679e5f9c4e08b0c09c123681e98b53c678e278022a581",
            "68d3bba0dc6b946e45c5f7dddfa5e27ad2dbcfcfd1d675a5e4d015a2ed447788"),
        "assay_lab/v3/envs/_common.py": (
            "code/assay_lab/v3/envs/_common.py",
            "d99689e88fe96eb17604eeaab5ed5d43fda849156239df5609b3cbfe49ab4e62",
            "96e6c7d0f4342767c0d163b467ffaedc448756b991563caea9196a516cdac723"),
    }
    clean._check(set(relocation) <= set(recipe["checkout"]), "Expected portable entries")
    for destination, (source, digest) in recipe["checkout"].items():
        if destination in relocation:
            filename, original, public = relocation[destination]
            clean._check((source, digest) == (filename, original), "Historical entry changed")
            digest = public
        _put(work / destination, _verified(PORTABLE / source, digest))
    for rel, data in recipe["config"].items():
        _put(work / rel, data.encode())
    sources = _verified(HERE / "sources_clean.tsv", recipe["sources_sha256"])
    for line in sources.decode().splitlines():
        name, digest, _ = line.split("\t")
        data = _verified(raw / name, digest)
        if name.startswith(("day1_tests/assay_v2/", "overnight_assay/")):
            _put(work / name, data)
        else:
            _put(work / "raw" / name, data)
    _put(work / "choices.json", json.dumps([recipe["growth"], recipe["queries"]]).encode())


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _canon(v3):
    src = _module("tables", v3 / "v2/code/sources.py")
    raw = src.BRCA
    brca = [r for r in src.load_brca()[0] if r["split"] == "train"]
    # The earlier auxiliary renderer numbers BRCA rows before filtering by the training split.
    numbers = []
    train = {r["line"] for r in brca}
    index = 0
    with raw.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["cell_line"] == "MCF10A" or row["agent"] == "DMSO":
                continue
            dose = src.fnum(row["concentration"])
            if dose is None or dose <= 0:
                continue
            if row["cell_line"] in train:
                numbers.append(index)
            index += 1
    aux = []
    for row, n in zip(brca, numbers, strict=True):
        r = {k: v for k, v in row.items() if k != "split"}
        r["rid"] = f"brca:{n}"
        aux.append(r)
    cp = src.load_cp_train()
    for name, data in (("v2/data/canon_brca.json", brca), ("../v2/data/canon_brca.json", aux),
                       ("v2/data/canon_cp_train.json", cp)):
        path = v3 / name
        path.parent.mkdir(exist_ok=True, parents=True)
        blob = json.dumps({"records": data, "origin": {"split": "train"}}, ensure_ascii=False, allow_nan=False)
        path.write_text(blob, encoding="utf-8")


def _growth_setup(v3):
    g = _module("growth_builder", v3 / "growth/gen.py")
    seed = g.SEED_DEFAULT
    g.REG.write_entries("growth", g.registry_entries())
    registry = g.REG.load()
    frozen = {i: registry[g.FROZEN_IDS[i]]["text"] for i in g.INTENTS}
    text = {k: v["text"] for k, v in registry.items()}
    ids = {i: sorted(k for k, v in registry.items() if k.startswith(g.JMR_PREFIX) and v["family"] == "growth"
                     and v["claim_type"] == i and v["pool"] == "train" and v["kind"] == "claim_frame")
           for i in g.INTENTS}
    by_id = {}
    groups = defaultdict(list)
    for row in g.load_brca()[0]["train"]:
        groups[row["group"]].append(row)
        by_id[row["id"]] = row
    slots = g.make_slots(seed, "train", "train", g.per_cell(2400), g.MC_PER_CELL,
                         train_v2={"jmr_share": 0.5, "jmr_ids": ids})
    return g, seed, slots, groups, by_id, text, frozen


def _growth(v3, choices):
    g, seed, slots, groups, by_id, text, frozen = _growth_setup(v3)
    episodes = []
    for i, row in choices:
        slot = slots[i]
        if slot["pool"] is not None:
            raise ValueError("Unexpected slot source")
        slot["row"] = by_id["brca/" + str(row)]
        episode = g.build_episode(slot, groups, seed, "train", frozen, text)
        episodes.append(episode)
    episodes.sort(key=lambda e: e["public"]["case_id"])
    if len(episodes) != 2136 or len(set(i for i, _ in choices)) != 2136:
        raise ValueError("Growth selection changed")
    with (v3 / "growth/train.jsonl").open("w", encoding="utf-8") as stream:
        for e in episodes:
            stream.write(json.dumps(e, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


class _RecordedOrder:
    """Prioritize the retained training route by ordinal within this item's candidate stream."""

    def __init__(self, selected):
        self.selected = selected
        self.index = 0
        self.complete = False

    def score(self, features, rng):
        chosen = self.index == self.selected
        self.index += 1
        return int(chosen)

    def add(self, features):
        self.complete = True


def _query_setup(v3):
    mod = _module("query_builder", v3 / "v2/gen.py")
    if mod.ENGINE_SHA != mod.FROZEN_ENGINE_SHA:
        raise ValueError("Table engine changed")
    records, _ = mod.L._load("brca")
    profiles, _ = mod.L._load("cp_train")
    srcs = {
        "brca": mod.L.Growth("brca", records, "line", lambda r: "brca_lsp"),
        "cp": mod.L.CPSrc(profiles),
    }
    seed = mod.SEEDS["train"]
    mod.GATE = mod.ExactTokens()
    mod.W.RULE_MODE = "train"
    items = mod.expand(mod.plan_for("train"), seed, "train")
    return mod, seed, srcs, [(i, it) for i, it in enumerate(items) if it["src"] in srcs]


def _queries(v3, choices):
    mod, seed, sources, items = _query_setup(v3)
    if len(items) != 1280:
        raise ValueError("Table-query count changed")
    with (v3 / "v2/train.jsonl").open("w", encoding="utf-8") as stream:
        for (i, item), selected in zip(items, choices, strict=True):
            order = _RecordedOrder(selected)
            ep = mod.episode(item, i, sources, "train", seed, order, mod.code_sha())
            if not order.complete or not 0 <= selected < order.index or ep is None:
                raise ValueError("Unable to reproduce selected training route")
            stream.write(json.dumps(ep, ensure_ascii=False, sort_keys=True) + "\n")


def _run(cwd, env, label, args):
    print(label, flush=True)
    subprocess.run([sys.executable, "-I", "-B", *args], cwd=cwd, env=env, check=True, stdout=subprocess.DEVNULL)


def _build(work, raw):
    temp = work / "scratch"
    temp.mkdir()
    env = {
        "HOME": str(temp), "TMPDIR": str(temp), "LC_ALL": "C.UTF-8", "PATH": "/usr/local/bin:/usr/bin:/bin",
        "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    program = Path(__file__).resolve()
    v3 = work / clean.V3
    _run(work, env, "Profile cache", [program, "--worker", "profile", "--raw", raw])
    for name in ("tables", "growth", "queries"):
        _run(v3, env, name, [program, "--worker", name])
    for name in ("cp", "kill"):
        _run(v3, env, name, [f"{name}/gen.py", "--split", "train", "--out", f"{name}/train.jsonl"])
    for name, digest in RENDERED.items():
        extra = {"v2": "public.prompt", "kill": "public.prompt,strings_render[].slots.claim"}.get(name)
        path = f"wording/rendered/{name}_train.jsonl"
        args = ["wording/rerender.py", "--mode", "train", "--in", f"{name}/train.jsonl", "--out", path,
                "--eval-retry", "wording/eval_retry.json"]
        if extra:
            args.extend(["--also", extra])
        _run(v3, env, f"Render {name}", args)
        _put(work / (name + ".jsonl"), _verified(v3 / path, digest))


def _worker(name, raw):
    folder = Path.cwd()
    if name == "profile":
        import pandas as pd
        module = _module("cache", PORTABLE / "tools/make_cache_train.py")
        prefix = folder / "assay_lab/cellpainting/data"
        # The original cache serializes the five metadata columns with pandas object dtype.
        with pd.option_context("future.infer_string", False):
            cache = module.build(raw, prefix / "compound_partition.json")
            module.CIO.save(cache, str(prefix / "cache_train"))
        return
    growth, queries = json.loads((folder.parents[1] / "choices.json").read_bytes())
    if name == "tables":
        _canon(folder)
    elif name == "growth":
        _growth(folder, growth)
    elif name == "queries":
        _queries(folder, queries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, help="Local training repository with source/ and ingredients/")
    parser.add_argument("--raw", type=Path, help="Root of 20 files listed in sources_clean.tsv")
    parser.add_argument("--output", type=Path, help="New JSONL path in an existing scratch directory")
    parser.add_argument("--worker", choices=("profile", "tables", "growth", "queries"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    clean._check(__debug__, "Run without -O")
    if args.worker:
        _worker(args.worker, args.raw)
        return
    if not all((args.dataset, args.raw, args.output)):
        parser.error("Supply --dataset, --raw and --output")
    clean._check(not args.output.exists() and not args.output.is_symlink(), "Choose an unused output path")
    ingredients = args.dataset / "ingredients"
    with tempfile.TemporaryDirectory(dir=args.output.parent) as folder:
        work = Path(folder).resolve()
        _prepare(work, args.dataset, args.raw)
        _build(work, work / "raw")
        rows = clean._replay(work)
        tools = clean._rehearse(work, ingredients)
        removed = json.loads(clean._unpack(ingredients, "positions"))
        lines = list(clean._mix(rows, removed, tools))
    clean._check(len(lines) == len(set(lines)) == 13023, "Unexpected rows")
    result = ("\n".join(lines) + "\n").encode()
    clean._check(hashlib.sha256(result).hexdigest() == clean.OUTPUT_HASH, "Training digest mismatch")
    _put(args.output, result)
    print(json.dumps({"rows": len(lines), "episodes": sum(clean.EPISODES.values()), "sha256": clean.OUTPUT_HASH}))


if __name__ == "__main__":
    main()
