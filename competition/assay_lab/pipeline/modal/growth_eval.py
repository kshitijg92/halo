"""Growth dev rollouts on Modal through the UNCHANGED base harness (assay_lab/eval/growth_base/run_growth_base.py, sha 90491169..., which
asserts growth.py sha 1ab33e1e... and imports model_dev / growth read-only). Only the loader changes: fp8_patch is replaced in sys.modules by
a stub whose load_fp8 is bf16_loader.load_bf16 (bf16, optional merged LoRA). make_generate (rendering, batching, decoding, logging),
model_dev.run_batch and its strict json.loads parser, and growth.Episode scoring are untouched.
Budgets: A = R.BUDGETS["A"] (chat.jinja, greedy, 128 new tokens). B16k = chat_think.jinja, 16,384 new tokens, temperature 0.6, top_p 0.95,
top_k 20, torch seed 20261203 set at the start of the layout (exactly R.main's B path with max_new 16,384).
Memory budget raised for the 80 GB H100 (batch grouping only).
Usage: python -I -B growth_eval.py <base|adapter_dir> <label> <A|B16k> <challenge|regular|paraphrase|smoke> <outdir> [limit]"""
import sys
sys.dont_write_bytecode = True
import datetime, hashlib, json, time, types
from pathlib import Path

MOD = Path("/workspace/participant/halo-assay-investigator/assay_lab/modal")
sys.path.insert(0, str(MOD))
import bf16_loader  # noqa: E402
stub = types.ModuleType("fp8_patch")
stub.load_fp8 = bf16_loader.load_bf16
sys.modules["fp8_patch"] = stub
GB = Path("/workspace/participant/halo-assay-investigator/assay_lab/eval/growth_base")
assert hashlib.sha256((GB / "run_growth_base.py").read_bytes()).hexdigest() == "90491169aacbc87f58fb13dc39c9568f1b4447ffb23392f59db6eaa381a365b1"
sys.path.insert(0, str(GB))
import run_growth_base as R  # noqa: E402
import torch  # noqa: E402

R.BUDGET_BYTES = 40 * 2**30
R.RESERVED_CAP = 74 * 2**30
R.BUDGETS["B16k"] = dict(template=GB / "chat_think.jinja", think=True, max_new=16384)
G = R.G
LAYOUTS = {"challenge": G / "dev/challenge.jsonl", "regular": G / "dev/regular.jsonl",
           "paraphrase": Path("/workspace/participant/halo-assay-investigator/assay_lab/growth_paraphrase_dev/data/dev/paraphrase.jsonl"),
           "smoke": G / "train/regular.jsonl"}


def main():
    mdir, label, budget, layout, outdir = sys.argv[1:6]
    limit = int(sys.argv[6]) if len(sys.argv) > 6 else None
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    bf16_loader.ADAPTER = None if mdir == "base" else mdir
    cfg = R.BUDGETS[budget]
    path = LAYOUTS[layout]
    assert "final" not in str(path) and "final" not in mdir
    env = R.AssayLabEnv("growth", path)
    cases = list(env.cases.values())
    if limit:
        cases = cases[:limit]
    tag = f"{label}_{budget}_{layout}"
    t0 = time.time()
    tok, model = R.load_fp8()
    if cfg["think"]:
        torch.manual_seed(R.SEED_B)
    glog, state = [], {"budget": R.BUDGET_BYTES, "peak_reserved": 0, "peak_alloc": 0, "calls": 0}
    rows = R.model_dev.run_batch(cases, R.make_generate(tok, model, cfg, glog, state))
    with open(out / f"{tag}.jsonl", "w") as f:
        for r in rows:
            f.write(R.compact(r) + "\n")
    with open(out / f"gens_{tag}.jsonl", "w") as f:
        for g in glog:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    meta = {"tag": tag, "model": mdir, "loader": "bf16 (bf16_loader.py)", "loader_info": bf16_loader.INFO, "layout": str(path),
            "budget": {k: str(v) for k, v in cfg.items()}, "cases": len(rows), "strict": sum(r["strict"] for r in rows),
            "verdict_accuracy": sum(bool(r["verdict_accuracy"]) for r in rows), "minutes": round((time.time() - t0) / 60, 2),
            "generate_calls": state["calls"], "peak_allocated_GiB": round(state["peak_alloc"] / 2**30, 2),
            "peak_reserved_GiB": round(state["peak_reserved"] / 2**30, 2), "generations": len(glog),
            "finish_length": sum(g["finish"] == "length" for g in glog), "think_unclosed": sum(g["think_closed"] is False for g in glog),
            "new_tokens": sum(g["new_tokens"] for g in glog), "torch": torch.__version__,
            "time": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
    (out / f"meta_{tag}.json").write_text(json.dumps(meta, indent=1))
    print("META", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
