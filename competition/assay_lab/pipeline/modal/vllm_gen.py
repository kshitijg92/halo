"""Base B16k on vLLM (Stage 1 AMENDMENT1, "B16k engine"). The UNCHANGED harnesses drive the episodes; only the generate step is served by
vLLM instead of HF generate, because HF's static batches run every call to its longest member (16,384 steps), which does not fit the budget.
Unchanged: prompts (growth: chat_think.jinja via the tokenizer; Cell Painting: the Qwen3 HF template with enable_thinking=True, exactly
run_base.gen_batch's apply_chat_template call), token ids (tokenizer(text, add_special_tokens=False)), sampler (temperature 0.6, top_p 0.95,
top_k 20; 16,384 new tokens per turn; stop on <|im_end|> / <|endoftext|>), the '</think>' split and visible-text rules, parsers
(model_dev strict json.loads; run_base.parse_action), env stepping and scoring, record formats. Differences: vLLM kernels (bf16) and its
sampler RNG (LLM seed 20261203, continuous batching, so draws depend on scheduling, as batched HF draws depended on batch order).
Usage: python -B vllm_gen.py growth <label> <challenge|regular|smoke> <outdir> [shard K/N]
       python -B vllm_gen.py cp <label> <B48|train_smoke> <outdir> [shard K/N]"""
import sys
sys.dont_write_bytecode = True
import datetime, hashlib, json, os, time, types
from pathlib import Path

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
R = "/workspace/participant/halo-assay-investigator"
RD, CPC, GB = f"{R}/assay_lab/eval/runner", f"{R}/assay_lab/cellpainting/code", f"{R}/assay_lab/eval/growth_base"
sys.path[:0] = [RD, CPC, GB, f"{R}/assay_lab/modal"]
try:
    import fp8_patch  # noqa: F401
except Exception as e:  # noqa: BLE001
    print("fp8_patch stubbed:", repr(e), flush=True)
    stub = types.ModuleType("fp8_patch"); stub.load_fp8 = stub.patch = lambda *a, **k: (_ for _ in ()).throw(SystemExit("no fp8"))
    sys.modules["fp8_patch"] = stub
from compat import _compat  # noqa: E402

BASE = "/vol/qwen3-8b"
SEED = 20261203
MAX_NEW = int(os.environ.get("SMOKE_MAX_NEW", "16384"))  # SMOKE_MAX_NEW is set only by the mechanics smoke on train cases


def make_llm():
    from vllm import LLM
    return LLM(model=BASE, tokenizer=BASE, dtype="bfloat16", seed=SEED, max_model_len=32768, gpu_memory_utilization=0.90,
               enable_prefix_caching=True)


def vgen(llm, tok, texts, max_new):
    """-> list of (ids_with_eos_truncated, n_new, stop) mirroring the HF loops: n_new counts the EOS token, stop 'eos'|'length'."""
    from vllm import SamplingParams
    try:
        from vllm.inputs import TokensPrompt
    except ImportError:
        TokensPrompt = dict
    eos = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    sp = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=max_new, stop_token_ids=eos, seed=None)
    prompts = [TokensPrompt(prompt_token_ids=tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
    outs = llm.generate(prompts, sp, use_tqdm=False)
    res = []
    for o in outs:
        c = o.outputs[0]
        g = list(c.token_ids)
        n, stop = len(g), "length"
        for q, t in enumerate(g):
            if t in eos:
                n, stop = q + 1, "eos"
                break
        g = g[:n]
        if stop == "length" and c.finish_reason == "stop":  # stop token not echoed in token_ids: count it, as HF does
            stop, n = "eos", n + 1
        res.append((g, n, stop, len(o.prompt_token_ids), c.finish_reason))
    return res


def growth_main(label, layout, outdir, shard):
    assert hashlib.sha256(Path(f"{GB}/run_growth_base.py").read_bytes()).hexdigest().startswith("90491169")
    import run_growth_base as Rg
    from transformers import AutoTokenizer
    LAYOUTS = {"challenge": Rg.G / "dev/challenge.jsonl", "regular": Rg.G / "dev/regular.jsonl", "smoke": Rg.G / "train/regular.jsonl"}
    cfg = dict(Rg.BUDGETS["B"]); cfg["max_new"] = MAX_NEW
    assert MAX_NEW == 16384 or layout == "smoke"
    path = LAYOUTS[layout]
    assert "final" not in str(path)
    cases = list(Rg.AssayLabEnv("growth", path).cases.values())
    cases = cases[:4] if layout == "smoke" else cases
    k, n = shard
    cases = cases[k::n]
    tag = f"{label}_{layout}" + (f"_s{k}-{n}" if n > 1 else "")
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(BASE); tok.padding_side = "left"
    tok.chat_template = cfg["template"].read_text()
    think_end = tok.convert_tokens_to_ids("</think>")
    llm = make_llm()
    glog, calls = [], [0]

    def generate(batch):
        texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch]
        outs = []
        for j, (ids, n_new, finish, plen, fr) in enumerate(vgen(llm, tok, texts, cfg["max_new"])):
            raw = tok.decode(ids, skip_special_tokens=True)
            if think_end in ids:
                q = ids.index(think_end) + 1
                visible, think_tokens, closed = tok.decode(ids[q:], skip_special_tokens=True).strip(), q, True
            else:
                visible, think_tokens, closed = "", n_new, False
            user = json.loads(batch[j][1]["content"])
            glog.append({"case_id": user["case"]["case_id"], "n_observations": len(user["observations"]), "visible": visible, "raw": raw,
                         "finish": finish, "new_tokens": n_new, "think_tokens": think_tokens, "think_closed": closed,
                         "fence_parse_diagnostic": Rg.fence_parses(visible), "batch_size": len(batch), "engine": "vllm",
                         "vllm_finish_reason": fr, "prompt_tokens": plen})
            outs.append(visible)
        calls[0] += 1
        return outs
    rows = Rg.model_dev.run_batch(cases, generate)
    with open(out / f"{tag}.jsonl", "w") as f:
        for r in rows:
            f.write(Rg.compact(r) + "\n")
    with open(out / f"gens_{tag}.jsonl", "w") as f:
        for g in glog:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    import vllm
    meta = {"tag": tag, "argv": sys.argv, "engine": f"vllm {vllm.__version__}", "budget": "B16k", "max_new": cfg["max_new"], "layout": str(path),
            "cases": len(rows), "minutes": round((time.time() - t0) / 60, 1), "generate_calls": calls[0], "generations": len(glog),
            "finish_length": sum(g["finish"] == "length" for g in glog), "think_unclosed": sum(g["think_closed"] is False for g in glog),
            "time": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
    (out / f"meta_{tag}.json").write_text(json.dumps(meta, indent=1))
    print("META", json.dumps({k2: meta[k2] for k2 in ("tag", "cases", "minutes", "finish_length", "think_unclosed")}), flush=True)


def cp_main(label, set_, outdir, shard):
    assert MAX_NEW == 16384 or set_ == "train_smoke"
    import run_cp_eval as RCE
    RCE.BUDGETS["B16k"] = (True, MAX_NEW)
    RB = RCE.RB
    from transformers import AutoTokenizer
    tok = _compat(AutoTokenizer.from_pretrained(BASE)); tok.padding_side = "left"
    llm = make_llm()

    def gen_batch(tok_, model, eps, think, max_new, think_end_id):
        texts = [tok_.apply_chat_template(e.msgs, tokenize=False, add_generation_prompt=True, enable_thinking=think) for e in eps]
        res = []
        for ids, n_new, stop, plen, fr in vgen(llm, tok_, texts, max_new):
            raw = tok_.decode(ids, skip_special_tokens=True)
            rec = {"prompt_tokens": plen, "new_tokens": n_new, "stop": stop, "raw": raw, "engine": "vllm", "vllm_finish_reason": fr}
            if think:
                if think_end_id in ids:
                    q = ids.index(think_end_id) + 1
                    rec.update(think_tokens=q, think_closed=True, visible=tok_.decode(ids[q:], skip_special_tokens=True).strip())
                elif "<think>" in raw:
                    rec.update(think_tokens=n_new, think_closed=False, visible="")
                else:
                    rec.update(think_tokens=0, think_closed=None, visible=raw.strip())
            else:
                rec.update(think_tokens=0, think_closed=None, visible=raw.strip())
            res.append(rec)
        return res
    RB.gen_batch = gen_batch
    RCE.loaders.load = lambda *a, **k: (tok, llm)
    RCE.loaders.describe = lambda p, m, a: f"{m}; bf16 on vLLM (B16k engine, AMENDMENT1)"
    sys.argv = ["run_cp_eval.py", "--budget", "B16k", "--set", set_, "--precision", "bf16", "--model", BASE, "--out", outdir,
                "--label", label, "--mem-budget-gib", "1000000", "--reserved-cap-gib", "1000000", "--shard", f"{shard[0]}/{shard[1]}"]
    RCE.main()


if __name__ == "__main__":
    fam, label, which, outdir = sys.argv[1:5]
    sh = tuple(int(x) for x in (sys.argv[5] if len(sys.argv) > 5 else "0/1").split("/"))
    (growth_main if fam == "growth" else cp_main)(label, which, outdir, sh)
