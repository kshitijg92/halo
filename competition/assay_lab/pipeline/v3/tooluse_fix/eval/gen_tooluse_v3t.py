"""V3T tool-use generation (GPU). A copy of assay_lab/regress/tooluse/gen_tooluse.py (sha 4ad21cb6...) that takes the item sets and the
model list as arguments. One container, base loaded once; each model runs on every requested set before the next model starts:
  sets   main    regress/tooluse/items/bfcl_tooluse.jsonl            600 items (A5: 4 x 125 AST + 100 irrelevance), sha 2f2abf27...
         holdout regress/tooluse/holdout/bfcl_tooluse_holdout.jsonl  380 items (4 x 70 AST + 100 irrelevance),      sha a8c2f11e...
  models base
         V3T_s20261202  <v3t-run-dir>/checkpoint-<v3t-step>  expected (n_tensors, lora_B_norm_sum) from <v3t-run-dir>_meta/train_summary.json
                        checkpoints[<step>]; the step must equal that summary's max_steps and global_step and be the highest checkpoint
                        on disk (the last checkpoint, 3.0 passes; no selection)
         V3_s20261202   /vol/runs/V3_s20261202/checkpoint-2250, expected from /vol/runs/V3_s20261202_meta/train_summary.json
                        checkpoints["2250"] (as gen_tooluse.py and eval/g4_regress_v3.py)
  Default order base, V3T, V3: the cost rule can only skip a later model, and V3T is the one the ship rule needs.
Everything else is gen_tooluse.py's, unchanged: loading through the sha-pinned modal/gen_regress.py (file_norm / lora_stats), bf16 sdpa,
left padding; adapters attached UNMERGED, validated (file and model norms vs the training record, probe logits differ from base), run,
unloaded (probe logits bit-identical to base after unload, no LoRA parameter left); prompt = Qwen3's native template with tools,
enable_thinking=False; greedy, MAX_NEW = 512, eos = <|im_end|>, <|endoftext|>; output decoded with skip_special_tokens=False up to the
first eos; FIXED batches per set (prompt tokens desc, then id; BATCH = 100), identical for every model; cost rule: a model after the
first starts only if elapsed + 1.15 x (longest per-model time so far) <= deadline_s.
Expected prompt sha256 per set: eval/RENDER_LOCAL_EVAL.json (main reproduces the A5 expectation 04775542...; recorded, not fatal).
Writes <out>/<set>/<model>/bfcl.jsonl and <out>/validity.json; refuses to overwrite existing generations.
Usage: python -u -I -B gen_tooluse_v3t.py --out /vol/out/v3/tooluse_fix/eval/tooluse --v3t-run-dir /vol/runs/V3T_s20261202 --v3t-step N
                                          [--sets main,holdout] [--models base,V3T_s20261202,V3_s20261202] [--deadline-s 1500]"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path("/workspace/participant/halo-assay-investigator")
TU = ROOT / "assay_lab/regress/tooluse"
MP = "/vol/qwen3-8b"
GEN_REGRESS = ROOT / "assay_lab/modal/gen_regress.py"
GEN_REGRESS_SHA = "30e3f485bf553a6ecb23a107031f22214285183c1478b761c3fac9986642fcb3"
ITEMS = {"main": (TU / "items/bfcl_tooluse.jsonl", "2f2abf27abd52b9465375c7f52c03ed1647d8785ad22176d71300277d1389f68", 600),
         "holdout": (TU / "holdout/bfcl_tooluse_holdout.jsonl", "a8c2f11eb7e42e5a9807511c8d75bc3d3e9e8087927a6f505a7b40013e9f1ae5", 380)}
EXPECTED_PROMPTS_SHA = {"main": "047755420ab48f1d6558566c953b364c76bb0437f383790d4c8a3748058b5821",
                        "holdout": "ee3f71fcd21c892ea8863ab2aa1fd8ea7e35278fa7bc4b65e21d202ec91e97b1"}
V3_LABEL, V3T_LABEL = "V3_s20261202", "V3T_s20261202"
V3_ADAPTER, V3_META, V3_STEP = "/vol/runs/V3_s20261202/checkpoint-2250", "/vol/runs/V3_s20261202_meta/train_summary.json", "2250"
DEFAULT_MODELS = ["base", V3T_LABEL, V3_LABEL]
MAX_NEW = 512
BATCH = 100
THINK_OFF = "<think>\n\n</think>\n\n"
PROBE = "Name three primary colors."


def log(*a):
    print(datetime.datetime.now().strftime("%H:%M:%S"), *a, flush=True)


def bfcl_render(messages, functions):
    """BFCL QwenFCHandler._format_prompt (single user turn) + the enable_thinking=False suffix; for the mismatch count only."""
    s = "<|im_start|>system\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function " \
        "signatures within <tools></tools> XML tags:\n<tools>"
    for tool in functions:
        s += f"\n{json.dumps(tool)}"
    s += '\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML ' \
         'tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call><|im_end|>\n'
    for m in messages:
        s += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
    return s + "<|im_start|>assistant\n" + THINK_OFF


def v3t_adapter(run_dir, step):
    """The V3T adapter and its expected norms; checks that <step> is the last checkpoint of the run (fail closed: invalid, not run)."""
    run_dir = Path(run_dir)
    path = str(run_dir / f"checkpoint-{step}")
    chk = {"run_dir": str(run_dir), "step": step}
    try:
        summ = json.loads((Path(str(run_dir) + "_meta") / "train_summary.json").read_text())
        on_disk = sorted(int(p.name.split("-")[-1]) for p in run_dir.glob("checkpoint-*") if (p / "adapter_model.safetensors").is_file())
        c = summ["checkpoints"][str(step)]
        chk.update(summary_max_steps=summ.get("max_steps"), summary_global_step=summ.get("global_step"), passes=c.get("passes"),
                   highest_on_disk=on_disk[-1] if on_disk else None, total_passes=(summ.get("v3_schedule") or {}).get("total_passes"))
        chk["is_last"] = bool(step == summ["max_steps"] == summ["global_step"] == (on_disk[-1] if on_disk else None)
                              and c.get("passes") == 3.0)
        exp = (c["n_tensors"], c["lora_B_norm_sum"]) if chk["is_last"] else None
        src = f"{run_dir}_meta/train_summary.json checkpoints[{step}]" + ("" if chk["is_last"] else " (NOT the last checkpoint: refused)")
    except Exception as e:  # noqa: BLE001
        exp, src = None, f"unreadable: {e!r}"
        chk["is_last"] = False
    return path, exp, src, chk


def v3_expected():
    try:
        c = json.loads(Path(V3_META).read_text())["checkpoints"][V3_STEP]
        return (c["n_tensors"], c["lora_B_norm_sum"]), f"{V3_META} checkpoints[{V3_STEP}]"
    except Exception as e:  # noqa: BLE001
        return None, f"unreadable: {e!r}"


def main(a):
    import torch
    t_start = time.time()
    assert hashlib.sha256(GEN_REGRESS.read_bytes()).hexdigest() == GEN_REGRESS_SHA, "gen_regress.py sha256"
    sys.path.insert(0, str(GEN_REGRESS.parent))
    import gen_regress as GR
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    import transformers
    import peft
    out = Path(a.out)
    assert "final" not in str(out) and "/sealed/" not in str(out), out
    if out.exists() and any(out.rglob("bfcl.jsonl")):
        raise SystemExit(f"refusing to overwrite existing generations in {out}")
    out.mkdir(parents=True, exist_ok=True)
    models, sets = a.models.split(","), a.sets.split(",")
    assert models[0] == "base" and len(set(models)) == len(models) and all(m in (V3_LABEL, V3T_LABEL) for m in models[1:]), models
    assert sets and len(set(sets)) == len(sets) and all(s in ITEMS for s in sets), sets
    adapters = {}
    if V3T_LABEL in models:
        adapters[V3T_LABEL] = v3t_adapter(a.v3t_run_dir, a.v3t_step)
    if V3_LABEL in models:
        adapters[V3_LABEL] = (V3_ADAPTER, *v3_expected(), None)
    val = {"script": "gen_tooluse_v3t.py", "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "argv": sys.argv,
           "models_requested": models, "sets_requested": sets, "deadline_s": a.deadline_s, "max_new_tokens": MAX_NEW, "batch": BATCH,
           "decoding": "greedy (do_sample=False), bf16, native Qwen3 template with tools, enable_thinking=False",
           "versions": {"torch": str(torch.__version__), "transformers": str(transformers.__version__), "peft": str(peft.__version__)},
           "v3t_last_checkpoint_check": adapters.get(V3T_LABEL, (None,) * 4)[3],
           "start": datetime.datetime.now().astimezone().isoformat(), "sets": {}}

    def save_val():
        (out / "validity.json").write_text(json.dumps(val, indent=1))

    tok = AutoTokenizer.from_pretrained(MP)
    tok.padding_side = "left"
    tok.pad_token = tok.pad_token or tok.eos_token
    eos_ids = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    val["eos_ids"], val["pad_token_id"] = eos_ids, tok.pad_token_id
    val["tokenizer_sha256"] = {f: hashlib.sha256((Path(MP) / f).read_bytes()).hexdigest() for f in ("tokenizer.json", "tokenizer_config.json")}
    probe_call = '<tool_call>\n{"name": "f", "arguments": {"x": 1}}\n</tool_call>'
    ids = tok(probe_call, add_special_tokens=False)["input_ids"]
    rt = {k: tok.decode(ids, skip_special_tokens=k) for k in (False, True)}
    val["tool_call_roundtrip"] = {str(k): v == probe_call for k, v in rt.items()}
    assert rt[False] == probe_call, "tool_call tags do not survive tokenize/decode"

    data, plans = {}, {}
    for s in sets:
        path, sha, n_expect = ITEMS[s]
        b = path.read_bytes()
        assert hashlib.sha256(b).hexdigest() == sha, f"{s} items sha256"
        items = [json.loads(x) for x in b.decode().splitlines() if x.strip()]
        assert len(items) == n_expect == len({it["id"] for it in items}), s
        d, bad_suffix, bfcl_mismatch = {}, 0, 0
        for it in items:
            text = tok.apply_chat_template(it["messages"], tools=it["functions"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            bad_suffix += not (text.endswith("<|im_start|>assistant\n" + THINK_OFF) and "<tools>" in text
                               and all(f["name"] in text for f in it["functions"]))
            bfcl_mismatch += text != bfcl_render(it["messages"], it["functions"])
            it["text"] = text
            it["n_prompt"] = len(tok(text, add_special_tokens=False)["input_ids"])
            d[it["id"]] = it
        order = sorted(items, key=lambda it: (-it["n_prompt"], it["id"]))
        plan = [[it["id"] for it in order[i:i + BATCH]] for i in range(0, len(order), BATCH)]
        psha = hashlib.sha256("".join(d[i]["text"] for i in sorted(d)).encode()).hexdigest()
        val["sets"][s] = {"items": str(path), "items_sha256": sha, "n_items": len(items), "render_bad": bad_suffix,
                          "native_vs_bfcl_qwenfc_render_mismatches": bfcl_mismatch, "prompts_sha256": psha,
                          "prompts_sha256_expected": EXPECTED_PROMPTS_SHA[s], "prompts_sha256_match": psha == EXPECTED_PROMPTS_SHA[s],
                          "batch_plan_sha256": hashlib.sha256(json.dumps(plan).encode()).hexdigest(), "n_batches": len(plan),
                          "max_prompt_tokens": max(it["n_prompt"] for it in items)}
        assert bad_suffix == 0, f"{s}: template render check failed"
        data[s], plans[s] = d, plan
        log("prompts rendered", s, len(items), "max_prompt", val["sets"][s]["max_prompt_tokens"], "sha match",
            val["sets"][s]["prompts_sha256_match"], "bfcl render mismatches", bfcl_mismatch)
    save_val()

    model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16, device_map={"": 0}, low_cpu_mem_usage=True).eval()
    val["attn_implementation"] = getattr(model.config, "_attn_implementation", None)
    val["load_s"] = round(time.time() - t_start, 1)
    penc = tok([tok.apply_chat_template([{"role": "user", "content": PROBE}], tokenize=False, add_generation_prompt=True, enable_thinking=False)],
               return_tensors="pt", add_special_tokens=False).to("cuda")

    @torch.inference_mode()
    def probe(m):
        return m(**penc).logits[0, -1].float().cpu()
    base_probe = probe(model)
    val["base_probe_repeatable"] = bool(torch.equal(base_probe, probe(model)))
    save_val()

    @torch.inference_mode()
    def run(m, label, s):
        gc = GenerationConfig(max_new_tokens=MAX_NEW, do_sample=False, eos_token_id=eos_ids, pad_token_id=tok.pad_token_id)
        rows, t0, peak = [], time.time(), 0
        d, plan = data[s], plans[s]
        for bi, bids in enumerate(plan):
            enc = tok([d[i]["text"] for i in bids], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            torch.cuda.reset_peak_memory_stats()
            tb = time.time()
            g = m.generate(**enc, generation_config=gc)
            peak = max(peak, torch.cuda.max_memory_reserved())
            for k, i in enumerate(bids):
                new = g[k, enc["input_ids"].shape[1]:].tolist()
                cut, n_new, finish = len(new), len(new), "length"
                for q, t in enumerate(new):
                    if t in eos_ids:
                        cut, n_new, finish = q, q + 1, "eos"
                        break
                rows.append({"id": i, "category": d[i]["category"], "model": label, "set": s,
                             "raw": tok.decode(new[:cut], skip_special_tokens=False), "new_tokens": n_new, "finish": finish,
                             "n_prompt": d[i]["n_prompt"], "batch": bi, "batch_size": len(bids)})
            log(label, s, f"batch {bi + 1}/{len(plan)} size {len(bids)} steps {g.shape[1] - enc['input_ids'].shape[1]} {time.time() - tb:.1f}s "
                f"peak_reserved {torch.cuda.max_memory_reserved() / 2**30:.1f}GiB")
            del g, enc
            torch.cuda.empty_cache()
        dd = out / s / label
        dd.mkdir(parents=True, exist_ok=True)
        with open(dd / "bfcl.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return {"seconds": round(time.time() - t0, 1), "n": len(rows), "finish_length": sum(r["finish"] == "length" for r in rows),
                "new_tokens": sum(r["new_tokens"] for r in rows), "peak_reserved_GiB": round(peak / 2**30, 2),
                "with_tool_call_tag": sum("<tool_call>" in r["raw"] for r in rows),
                "think_tag_in_output": sum("<think>" in r["raw"] or "</think>" in r["raw"] for r in rows)}

    val["runs"], val["skipped"], val["adapters"], secs = {}, {}, {}, {}
    for label in models:
        if label != "base" and secs:
            need = time.time() - t_start + 1.15 * max(secs.values())
            if need > a.deadline_s:
                val["skipped"][label] = f"cost rule: projected {need:.0f}s > deadline {a.deadline_s}s"
                log("SKIP", label, val["skipped"][label])
                save_val()
                continue
        tm = time.time()
        m = model
        if label != "base":
            path, exp, src, _ = adapters[label]
            fn, fb = GR.file_norm(path)
            from peft import PeftModel
            m = PeftModel.from_pretrained(model, path, is_trainable=False).eval()
            ln, lb = GR.lora_stats(m)
            p = probe(m)
            ad = {"path": path, "expected": exp, "expected_source": src, "file_n_tensors": fn, "file_lora_B_norm_sum": fb,
                  "file_match": bool(exp) and fn == exp[0] and abs(fb - exp[1]) <= 1e-9 * exp[1],
                  "model_lora_params": ln, "model_lora_B_norm_sum": lb, "model_match": bool(exp) and ln == exp[0] and abs(lb - fb) <= 1e-3 * fb,
                  "probe_max_abs_diff_vs_base": float((p - base_probe).abs().max()),
                  "adapter_sha256": hashlib.sha256((Path(path) / "adapter_model.safetensors").read_bytes()).hexdigest()}
            cfg = json.loads((Path(path) / "adapter_config.json").read_text())
            ad["adapter_config"] = {k: cfg.get(k) for k in ("r", "lora_alpha", "target_modules", "base_model_name_or_path", "peft_type")}
            ad["valid"] = bool(ad["file_match"] and ad["model_match"] and ad["probe_max_abs_diff_vs_base"] > 0)
            val["adapters"][label] = ad
            log("ADAPTER", label, {k: ad[k] for k in ("file_match", "model_match", "probe_max_abs_diff_vs_base", "valid")})
            save_val()
        if label == "base" or val["adapters"][label]["valid"]:
            val["runs"][label] = {}
            for s in sets:
                val["runs"][label][s] = run(m, label, s)
                save_val()
        if label != "base":
            model = m.unload()
            if hasattr(model, "peft_config"):
                del model.peft_config
            del m
            torch.cuda.empty_cache()
            ln, _ = GR.lora_stats(model)
            p = probe(model)
            val["adapters"][label]["after_unload_lora_params"] = ln
            val["adapters"][label]["after_unload_probe_equal_base"] = bool(torch.equal(p, base_probe))
            log("UNLOAD", label, ln, val["adapters"][label]["after_unload_probe_equal_base"])
            save_val()
            assert ln == 0 and val["adapters"][label]["after_unload_probe_equal_base"], label
        secs[label] = time.time() - tm
        val.setdefault("model_seconds", {})[label] = round(secs[label], 1)
        save_val()
    val["total_s"] = round(time.time() - t_start, 1)
    val["end"] = datetime.datetime.now().astimezone().isoformat()
    save_val()
    log("DONE", json.dumps({k: val.get(k) for k in ("skipped", "model_seconds", "total_s")}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", default="main,holdout")
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--v3t-run-dir", default="/vol/runs/V3T_s20261202")
    ap.add_argument("--v3t-step", type=int)
    ap.add_argument("--deadline-s", type=int, default=1500)
    args = ap.parse_args()
    assert "final" not in " ".join(sys.argv) and "/sealed/" not in " ".join(sys.argv)
    assert V3T_LABEL not in args.models.split(",") or args.v3t_step, "--v3t-step is required when V3T is requested"
    main(args)
