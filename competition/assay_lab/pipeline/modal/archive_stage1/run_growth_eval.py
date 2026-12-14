"""Growth evaluation runner (see ../RUNNER_INTERFACE.md). Uses the UNCHANGED base harness eval/growth_base/run_growth_base.py (sha256 checked;
it in turn checks growth.py and imports overnight_assay/growth_stage0/model_dev.run_batch read-only): make_generate (rendering, memory-budgeted
batching, decoding, '</think>' split, per-generation log) and model_dev's strict json.loads parser and scorer. Only the loader
(loaders.load: --precision bf16|fp8, --model, --adapter) and the memory budget (--mem-budget-gib, --reserved-cap-gib) are set here.
Budgets: A = overnight_assay/chat.jinja (empty think block), greedy, 128 new tokens; B = growth_base/chat_think.jinja, thinking on, 2,048;
B16k = as B with 16,384 (B/B16k: temperature 0.6, top_p 0.95, top_k 20, torch seed 20261203 set after loading, as run_growth_base does).
Layouts: challenge, regular (growth_stage0/dev), paraphrase (assay_lab/growth_paraphrase_dev/data/dev/paraphrase.jsonl), smoke (4 train cases).
--example: ONE complete scripted train-case episode as prior chat turns (PREREG_LOCAL_SFT_DIAGNOSTIC "Base check with one worked example"): the
first case in growth_stage0/train/sft.jsonl order with three decisions (two inspections + verdict); its sft.jsonl user/assistant messages are
inserted between the system message and the dev case's user message, via a tokenizer proxy around apply_chat_template (make_generate unchanged).
--shard K/N keeps cases K, K+N, ... of the file order.
Writes --out/<label>_<layout>[_sK-N].jsonl (episodes), gens_*.jsonl (every generation), meta_*.json.
Usage: python -I -B run_growth_eval.py --budget A --layout challenge --precision bf16 --model DIR [--adapter DIR] --out DIR --label L"""
import sys
sys.dont_write_bytecode = True
import argparse, datetime, hashlib, json, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
GB = HERE.parent / "growth_base"
assert hashlib.sha256((GB / "run_growth_base.py").read_bytes()).hexdigest().startswith("90491169"), "run_growth_base.py changed"
sys.path.insert(0, str(GB)); sys.path.insert(0, str(HERE))
import run_growth_base as R  # noqa: E402
import torch  # noqa: E402
import loaders  # noqa: E402

G = R.G
LAYOUTS = {"challenge": G / "dev/challenge.jsonl", "regular": G / "dev/regular.jsonl",
           "paraphrase": HERE.parents[1] / "growth_paraphrase_dev/data/dev/paraphrase.jsonl", "smoke": G / "train/regular.jsonl"}


def example_turns():
    rows = [json.loads(l)["messages"] for l in open(G / "train/sft.jsonl")]
    by = {}
    for m in rows:
        by.setdefault(json.loads(m[1]["content"])["case"]["case_id"], []).append(m)
    for cid, ms in by.items():  # first-appearance order
        ms = sorted(ms, key=lambda m: len(json.loads(m[1]["content"])["observations"]))
        if len(ms) == 3 and json.loads(ms[-1][2]["content"]).get("action") == "verdict":
            turns = []
            for m in ms:
                assert m[0]["content"] == ms[0][0]["content"]
                turns += [m[1], m[2]]
            return cid, ms[0][0]["content"], turns
    raise RuntimeError("no three-decision episode in sft.jsonl")


class TokProxy:
    """Forwards everything to the tokenizer; apply_chat_template inserts the example turns after the system message."""
    def __init__(self, tok, turns):
        object.__setattr__(self, "_tok", tok); object.__setattr__(self, "_turns", turns)

    def __getattr__(self, k):
        return getattr(self._tok, k)

    def __setattr__(self, k, v):
        setattr(self._tok, k, v)

    def __call__(self, *a, **k):
        return self._tok(*a, **k)

    def apply_chat_template(self, m, **k):
        assert m[0]["role"] == "system" and m[1]["role"] == "user" and len(m) == 2
        return self._tok.apply_chat_template([m[0]] + self._turns + [m[1]], **k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", choices=["A", "B", "B16k"], required=True)
    ap.add_argument("--layout", choices=list(LAYOUTS), required=True)
    ap.add_argument("--precision", choices=["bf16", "fp8"], required=True)
    ap.add_argument("--model", required=True); ap.add_argument("--adapter"); ap.add_argument("--tokenizer")
    ap.add_argument("--out", required=True); ap.add_argument("--label", required=True)
    ap.add_argument("--example", action="store_true")
    ap.add_argument("--mem-budget-gib", type=float, default=3.0); ap.add_argument("--reserved-cap-gib", type=float, default=12.3)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    k, n = (int(x) for x in a.shard.split("/"))
    cfg = dict(R.BUDGETS["B" if a.budget == "B16k" else a.budget])
    if a.budget == "B16k":
        cfg["max_new"] = 16384
    path = LAYOUTS[a.layout]
    assert "final" not in str(path)
    env = R.AssayLabEnv("growth", path)
    cases = list(env.cases.values())
    cases = cases[:4] if a.layout == "smoke" else cases
    cases = cases[k::n]
    tag = f"{a.label}_{a.layout}" + (f"_s{k}-{n}" if n > 1 else "")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R.RESERVED_CAP = a.reserved_cap_gib * 2**30
    R.log(f"eval_growth_{tag}", "start", f"{len(cases)} cases; budget {a.budget}; {loaders.describe(a.precision, a.model, a.adapter)}; example={a.example}")
    t0 = time.time()
    tok, model = loaders.load(a.precision, a.model, a.adapter, a.tokenizer)
    if cfg["think"]:
        torch.manual_seed(R.SEED_B)
    ex = None
    if a.example:
        import growth
        cid, sysmsg, turns = example_turns()
        assert sysmsg == growth.SYSTEM, "example system message differs from growth.SYSTEM"
        tok = TokProxy(tok, turns)
        ex = {"example_case_id": cid, "example_messages": len(turns)}
    glog, state = [], {"budget": a.mem_budget_gib * 2**30, "peak_reserved": 0, "peak_alloc": 0, "calls": 0}
    rows = R.model_dev.run_batch(cases, R.make_generate(tok, model, cfg, glog, state))
    with open(out / f"{tag}.jsonl", "w") as f:
        for r in rows:
            f.write(R.compact(r) + "\n")
    with open(out / f"gens_{tag}.jsonl", "w") as f:
        for g in glog:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    meta = {"tag": tag, "argv": sys.argv, "model": loaders.describe(a.precision, a.model, a.adapter), "budget": a.budget, "max_new": cfg["max_new"],
            "layout": str(path), "example": ex, "cases": len(rows), "minutes": round((time.time() - t0) / 60, 1), "generate_calls": state["calls"],
            "peak_allocated_GiB": round(state["peak_alloc"] / 2**30, 2), "peak_reserved_GiB": round(state["peak_reserved"] / 2**30, 2),
            "generations": len(glog), "finish_length": sum(g["finish"] == "length" for g in glog),
            "think_unclosed": sum(g["think_closed"] is False for g in glog), "time": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
    (out / f"meta_{tag}.json").write_text(json.dumps(meta, indent=1))
    R.log(f"eval_growth_{tag}", "end", json.dumps({x: meta[x] for x in ("cases", "minutes", "peak_reserved_GiB", "finish_length")}))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
