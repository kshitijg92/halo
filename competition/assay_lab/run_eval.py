"""Assay Lab eval: score one model on both task families, offline, and print one JSON result line.

  python competition/assay_lab/run_eval.py --model <base model or LoRA adapter: Hub id or dir> --data <eval dataset: Hub id
      or dir> --split dev|final --seed N (--out DIR | --out-parent DIR)

Budget A (thinking off, greedy). Growth: strict on the challenge, regular and (dev only) paraphrase layouts. Cell Painting:
strict matched pairs and (dev only) paraphrase units. Families are reported separately; the primary score is the mean of the
growth-challenge and Cell Painting matched-pair strict rates (README, "Primary score"). Logs go to stderr.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transformers import AutoTokenizer, set_seed  # noqa: E402

from assay_eval import VERSION, cp_runner, growth_runner, resolve  # noqa: E402
from assay_eval.paths import BASE_MODEL, QWEN3_TEMPLATE_SHA, cp_sets, growth_layouts  # noqa: E402

FAMILIES = ("growth", "cellpainting")
PRIMARY = "mean of per-family strict rates: growth challenge layout (cases) and Cell Painting matched pairs"


def log(msg: str) -> None:
    print(f"[assay_lab {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="base model or a LoRA adapter on it (Hub id or local dir)")
    ap.add_argument("--model-revision")
    ap.add_argument("--adapter", help="LoRA adapter on --model (alternative to passing the adapter as --model)")
    ap.add_argument("--adapter-revision")
    ap.add_argument("--base-model", default=BASE_MODEL, help="base for an adapter, and the tokenizer for every model")
    ap.add_argument("--base-revision")
    ap.add_argument("--data", required=True, help="eval dataset (Hub dataset id or local dir; README, 'Eval data')")
    ap.add_argument("--data-revision")
    ap.add_argument("--split", required=True, choices=["dev", "final"])
    ap.add_argument("--seed", type=int, default=1, help="seeds every RNG; greedy decoding makes the result seed-invariant")
    output = ap.add_mutually_exclusive_group(required=True)
    output.add_argument("--out", help="create this exact directory (must not exist)")
    output.add_argument("--out-parent", help="create a new run directory under this existing directory")
    ap.add_argument("--engine", default="hf", choices=["hf", "vllm", "vllm-server"])
    ap.add_argument("--vllm-server-url", default=os.environ.get("VLLM_SERVER_URL"),
                    help="with --engine vllm-server: the server's root URL (default $VLLM_SERVER_URL; a trailing /v1 is accepted)")
    ap.add_argument("--vllm-server-model", help="with --engine vllm-server: the served model name (default --adapter, else --model)")
    ap.add_argument("--vllm-server-concurrency", type=int, default=64, help="requests in flight; 1 sends one at a time, in order")
    ap.add_argument("--vllm-server-wait", type=float, default=1800.0, help="seconds to wait for the server's /health")
    ap.add_argument("--families", default=",".join(FAMILIES), help="development option; the eval command scores both")
    ap.add_argument("--limit", type=int, help="development smoke: first N cases (growth) or units (Cell Painting) per set")
    ap.add_argument("--hf-mem-budget-gib", type=float, default=40.0, help="HF engine batch budget (changing it changes batches)")
    ap.add_argument("--hf-reserved-cap-gib", type=float, default=70.0)
    ap.add_argument("--vllm-max-model-len", type=int, default=16384)
    ap.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--v3-sealed", help="opt-in: also score the V3 held-out sets in this dir or Hub dataset (assay_eval/v3_sealed.py); "
                    "reported under 'v3_sealed', never part of primary")
    ap.add_argument("--v3-sealed-revision")
    ap.add_argument("--cp-data-root", help="with --v3-sealed: dir holding data/items_<prefix>.jsonl and data/outputs_<prefix>.json "
                    "for its Cell Painting episodes (default <v3-sealed>/cp_work)")
    return ap.parse_args()


def load_tokenizer(path: Path):
    tok = AutoTokenizer.from_pretrained(str(path))
    tok.padding_side = "left"
    tok.pad_token = tok.pad_token or tok.eos_token
    got = hashlib.sha256((tok.chat_template or "").encode()).hexdigest()
    if got != QWEN3_TEMPLATE_SHA:
        raise SystemExit(f"tokenizer chat template sha256 {got[:12]} is not Qwen3-8B's {QWEN3_TEMPLATE_SHA[:12]}: pass the pinned base")
    return tok


def build_engine(a, tok, m):
    if a.engine == "hf":
        return importlib.import_module("assay_eval.engine_hf").HFEngine(tok, m["weights"], m["adapter"], a.hf_mem_budget_gib, a.hf_reserved_cap_gib)
    if a.engine == "vllm-server":
        return importlib.import_module("assay_eval.engine_vllm_server").VLLMServerEngine(
            tok, a.vllm_server_url, a.vllm_server_model or a.adapter or a.model, m["adapter"] is not None,
            a.vllm_server_concurrency, a.vllm_server_wait, os.environ.get("VLLM_API_KEY"))
    return importlib.import_module("assay_eval.engine_vllm").VLLMEngine(tok, m["weights"], m["adapter"], m["tokenizer"], a.seed,
                                                                         a.vllm_max_model_len, a.vllm_gpu_memory_utilization)


def write_jsonl(path: Path, rows: list) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


def run_growth(engine, tok, root, split, limit, out) -> dict:
    res = {}
    for layout, path in growth_layouts(root, split).items():
        if layout == "paraphrase" and not path.is_file():
            res[layout] = None
            continue
        t = time.time()
        rows, gens, state = growth_runner.run_layout(engine, tok, path, limit)
        write_jsonl(out / f"growth_{layout}.jsonl", rows)
        write_jsonl(out / f"growth_{layout}_generations.jsonl", gens)
        res[layout] = dict(growth_runner.score_layout(rows), seconds=round(time.time() - t, 1), batching=state)
        log(f"growth {layout}: strict {res[layout]['strict']}/{res[layout]['n']} in {res[layout]['seconds']} s")
    return res


def run_cp(engine, tok, root, split, limit, out) -> dict:
    res = {}
    for name, (public, hidden) in cp_sets(root, split).items():
        if name == "paraphrase_units" and not public.is_file():
            res[name] = None
            continue
        t = time.time()
        records, state = cp_runner.run_set(engine, tok, root, public, hidden, split, limit)
        write_jsonl(out / f"cellpainting_{name}.jsonl", records)
        res[name] = dict(cp_runner.score_set(records), seconds=round(time.time() - t, 1), batching=state)
        log(f"cellpainting {name}: strict {res[name]['strict']}/{res[name]['n']} in {res[name]['seconds']} s")
    return res


def main():
    a = parse_args()
    t0 = time.time()
    families = [f for f in a.families.split(",") if f]
    if not families or set(families) - set(FAMILIES):
        raise SystemExit(f"--families takes a subset of {FAMILIES}")
    if (a.cp_data_root or a.v3_sealed_revision) and not a.v3_sealed:
        raise SystemExit("--cp-data-root and --v3-sealed-revision apply only with --v3-sealed")
    if a.engine == "vllm-server" and not a.vllm_server_url:
        raise SystemExit("--engine vllm-server needs the server URL: set VLLM_SERVER_URL or pass --vllm-server-url")
    if a.engine != "vllm-server" and a.vllm_server_model:
        raise SystemExit("--vllm-server-model applies only with --engine vllm-server")
    if a.out_parent is not None:
        a.out = tempfile.mkdtemp(prefix=f"assay_lab_s{a.seed}_", dir=a.out_parent)
    else:
        try:
            Path(a.out).mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            raise SystemExit("--out already exists. Choose a fresh path or use --out-parent.") from None
    out = Path(a.out).resolve()
    log(f"output directory: {out}")
    if Path(__file__).resolve().parents[2] in out.parents:
        log(f"warning: --out {out} is inside the checkout")
    set_seed(a.seed)

    if a.engine != "vllm-server" and a.vllm_server_url:
        log(f"VLLM_SERVER_URL is set, but --engine is {a.engine}: this run generates in-process and does not use the server")
    root = resolve.resolve_data(a.data, a.data_revision, a.split)
    data_sha = resolve.verify_data(root, a.split, families)
    m = resolve.resolve_model(a.model, a.model_revision, a.adapter, a.adapter_revision, a.base_model, a.base_revision,
                              fetch_weights=a.engine != "vllm-server")
    tok = load_tokenizer(m["tokenizer"])
    log(f"model {m['info']}; data {root} ({len(data_sha)} files); split {a.split}; engine {a.engine}; seed {a.seed}")
    t_load = time.time()
    engine = build_engine(a, tok, m)
    load_s = round(time.time() - t_load, 1)
    log(f"engine loaded in {load_s} s: {engine.info}")

    fam = {}
    if "growth" in families:
        fam["growth"] = run_growth(engine, tok, root, a.split, a.limit, out)
    if "cellpainting" in families:
        fam["cellpainting"] = run_cp(engine, tok, root, a.split, a.limit, out)
    partial = a.limit is not None or len(families) < len(FAMILIES)
    primary = None if partial else round((fam["growth"]["challenge"]["rate"] + fam["cellpainting"]["pairs"]["rate"]) / 2, 4)
    result = {"assay_lab_eval": VERSION, "primary": primary, "primary_metric": PRIMARY, "partial": partial, "split": a.split,
              "seed": a.seed, "budget": "A: thinking off, greedy; growth 128 and Cell Painting 400 new tokens per turn",
              "engine": engine.info, "model": m["info"], "families": fam, "data_sha256": data_sha, "load_seconds": load_s,
              "wall_seconds": round(time.time() - t0, 1), "finished": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
    if a.v3_sealed:  # opt-in, after primary is fixed; without the flag the result is unchanged
        (out / "result.json").write_text(json.dumps(result, indent=1))  # kept if the V3 sets stop the run
        result["v3_sealed"] = importlib.import_module("assay_eval.v3_sealed").run(a, engine, tok, families, out, log)
        result.update(wall_seconds=round(time.time() - t0, 1), finished=datetime.datetime.now().astimezone().isoformat(timespec="seconds"))
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
