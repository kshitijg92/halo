"""REGRESS generation, run inside the Halo image (public.ecr.aws/whitecircle/halo:hopper-1.3.0) on one H100 by lab_regress.py.
Loading is the same as our assay eval (bf16_loader.py / unmerged.py): base Qwen3-8B (pinned revision b968826d..., /vol/qwen3-8b) in bf16 with
AutoModelForCausalLM, tokenizer from the base dir, left padding; a JM LoRA adapter is attached UNMERGED with
peft.PeftModel.from_pretrained(model, adapter, is_trainable=False). The base is loaded once; after a JM seed is evaluated the adapter is
removed with unload() (no merge) and the next one is attached. Decoding = budget A: overnight_assay/chat.jinja (empty think block),
greedy (do_sample=False), eos = <|im_end|>, <|endoftext|>, as run_growth_base.make_generate. Batches are FIXED and identical for every model
(items sorted by prompt token length desc, then id; chunked at BATCH[bench]); there is no adaptive batch shrinking.
Validity (recorded in validity.json): chat.jinja vs native enable_thinking=False render; base probe logits repeatable; per JM seed: adapter
file n_tensors and lora_B_norm_sum (train_halo.py formula) vs the seed's train_summary.json, LoRA parameter count and norm in the loaded
model, probe logits differ from base; after each unload, probe logits bit-identical to base and no LoRA parameters left.
Cost rule (main): a JM seed is started only if elapsed + 1.15 x (longest per-model time so far) <= deadline_s."""
import sys
sys.dont_write_bytecode = True
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

ROOT = Path("/workspace/participant/halo-assay-investigator")
MP = "/vol/qwen3-8b"
CHAT = ROOT / "overnight_assay/chat.jinja"
SEEDS = ["JM_s20261202", "JM_s20261203", "JM_s20261204"]
ADAPTER = {s: f"/vol/runs/{s}/checkpoint-334" for s in SEEDS}
EXPECT = {"JM_s20261202": (504, 67.77805458009243), "JM_s20261203": (504, 68.89821947365999), "JM_s20261204": (504, 70.68695296347141)}
BENCHES = ["mmlu", "arc", "gsm8k", "ifeval"]
MAX_NEW = {"mmlu": 48, "arc": 48, "gsm8k": 768, "ifeval": 1280}
BATCH = {"mmlu": 100, "arc": 100, "gsm8k": 200, "ifeval": 150}
PROBE = "Name three primary colors."


def log(*a):
    print(datetime.datetime.now().strftime("%H:%M:%S"), *a, flush=True)


def file_norm(path):
    from safetensors import safe_open
    with safe_open(str(Path(path) / "adapter_model.safetensors"), framework="pt") as f:
        keys = list(f.keys())
        bn = 0.0
        for k in keys:
            t = f.get_tensor(k)
            assert torch.isfinite(t).all(), k
            if "lora_B" in k:
                bn += t.float().norm().item()
    return len(keys), bn


def lora_stats(model):
    n, bn = 0, 0.0
    for name, p in model.named_parameters():
        if "lora_" in name:
            n += 1
            if "lora_B" in name:
                bn += p.detach().float().norm().item()
    return n, bn


def main(mode, items_dir, out_dir, deadline_s, models, commit=lambda: None):
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    import transformers
    import peft
    t_start = time.time()
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    val = {"mode": mode, "models_requested": models, "deadline_s": deadline_s, "versions": {"torch": str(torch.__version__),
           "transformers": str(transformers.__version__), "peft": str(peft.__version__)}, "start": datetime.datetime.now().astimezone().isoformat()}

    def save_val():
        (out / "validity.json").write_text(json.dumps(val, indent=1))
        commit()

    tok = AutoTokenizer.from_pretrained(MP)
    tok.padding_side = "left"
    native = tok.chat_template
    tok.chat_template = CHAT.read_text()
    tok.pad_token = tok.pad_token or tok.eos_token
    eos_ids = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    val["eos_ids"], val["pad_token_id"] = eos_ids, tok.pad_token_id

    data, plans, mismatch = {}, {}, {}
    for b in BENCHES:
        items = [json.loads(x) for x in (Path(items_dir) / f"{b}.jsonl").read_text().splitlines() if x.strip()]
        for it in items:
            msgs = [{"role": "user", "content": it["prompt"]}]
            it["text"] = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            nat = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, chat_template=native, enable_thinking=False)
            mismatch[b] = mismatch.get(b, 0) + (nat != it["text"])
            it["n_prompt"] = len(tok(it["text"], add_special_tokens=False)["input_ids"])
        order = sorted(items, key=lambda it: (-it["n_prompt"], it["id"]))
        plans[b] = [[it["id"] for it in order[i:i + BATCH[b]]] for i in range(0, len(order), BATCH[b])]
        data[b] = {it["id"]: it for it in items}
    val["template_mismatch_vs_native_enable_thinking_false"] = mismatch
    val["example_render"] = data["arc"][plans["arc"][0][0]]["text"][-120:]
    val["items"] = {b: len(data[b]) for b in BENCHES}
    val["batch_plan_sha256"] = {b: hashlib.sha256(json.dumps(plans[b]).encode()).hexdigest() for b in BENCHES}
    val["prompts_sha256"] = {b: hashlib.sha256("".join(data[b][i]["text"] for i in sorted(data[b])).encode()).hexdigest() for b in BENCHES}
    val["max_prompt_tokens"] = {b: max(it["n_prompt"] for it in data[b].values()) for b in BENCHES}
    log("prompts rendered", val["items"], "template mismatches", mismatch)

    model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16, device_map={"": 0}, low_cpu_mem_usage=True).eval()
    val["attn_implementation"] = getattr(model.config, "_attn_implementation", None)
    val["load_s"] = round(time.time() - t_start, 1)
    log("base loaded", val["load_s"], "s")
    penc = tok([tok.apply_chat_template([{"role": "user", "content": PROBE}], tokenize=False, add_generation_prompt=True)],
               return_tensors="pt", add_special_tokens=False).to("cuda")

    @torch.inference_mode()
    def probe(m):
        return m(**penc).logits[0, -1].float().cpu()
    base_probe = probe(model)
    val["base_probe_repeatable"] = bool(torch.equal(base_probe, probe(model)))
    val["base_probe_top5"] = base_probe.topk(5).indices.tolist()
    save_val()

    @torch.inference_mode()
    def run_bench(m, b, label):
        gc = GenerationConfig(max_new_tokens=MAX_NEW[b], do_sample=False, eos_token_id=eos_ids, pad_token_id=tok.pad_token_id)
        rows, t0, peak, peak_alloc = [], time.time(), 0, 0
        for bi, ids in enumerate(plans[b]):
            enc = tok([data[b][i]["text"] for i in ids], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            torch.cuda.reset_peak_memory_stats()
            tb = time.time()
            g = m.generate(**enc, generation_config=gc)
            peak = max(peak, torch.cuda.max_memory_reserved())
            peak_alloc = max(peak_alloc, torch.cuda.max_memory_allocated())
            for k, i in enumerate(ids):
                new = g[k, enc["input_ids"].shape[1]:].tolist()
                n_new, finish = len(new), "length"
                for q, t in enumerate(new):
                    if t in eos_ids:
                        n_new, finish = q + 1, "eos"
                        break
                rows.append({"id": i, "bench": b, "model": label, "raw": tok.decode(new[:n_new], skip_special_tokens=True),
                             "new_tokens": n_new, "finish": finish, "batch": bi, "batch_size": len(ids)})
            log(label, b, f"batch {bi + 1}/{len(plans[b])} size {len(ids)} steps {g.shape[1] - enc['input_ids'].shape[1]} "
                f"{time.time() - tb:.1f}s peak_reserved {torch.cuda.max_memory_reserved() / 2**30:.1f}GiB "
                f"peak_alloc {torch.cuda.max_memory_allocated() / 2**30:.1f}GiB")
            del g, enc
            torch.cuda.empty_cache()
        d = out / label
        d.mkdir(exist_ok=True)
        with open(d / f"{b}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return {"seconds": round(time.time() - t0, 1), "n": len(rows), "finish_length": sum(r["finish"] == "length" for r in rows),
                "new_tokens": sum(r["new_tokens"] for r in rows), "peak_reserved_GiB": round(peak / 2**30, 2), "peak_allocated_GiB": round(peak_alloc / 2**30, 2),
                "think_tag_in_output": sum("<think>" in r["raw"] or "</think>" in r["raw"] for r in rows)}

    val["runs"], val["skipped"], val["adapters"], model_secs = {}, {}, {}, {}
    for label in models:
        if label != "base" and mode == "main" and model_secs:
            need = time.time() - t_start + 1.15 * max(model_secs.values())
            if need > deadline_s:
                val["skipped"][label] = f"cost rule: projected {need:.0f}s > deadline {deadline_s}s"
                log("SKIP", label, val["skipped"][label])
                save_val()
                continue
        tm = time.time()
        m = model
        if label != "base":
            path = ADAPTER[label]
            fn, fb = file_norm(path)
            from peft import PeftModel
            m = PeftModel.from_pretrained(model, path, is_trainable=False).eval()
            ln, lb = lora_stats(m)
            p = probe(m)
            a = {"path": path, "file_n_tensors": fn, "file_lora_B_norm_sum": fb, "expected": EXPECT[label],
                 "file_match": fn == EXPECT[label][0] and abs(fb - EXPECT[label][1]) <= 1e-9 * EXPECT[label][1],
                 "model_lora_params": ln, "model_lora_B_norm_sum": lb, "model_match": ln == EXPECT[label][0] and abs(lb - fb) <= 1e-3 * fb,
                 "probe_max_abs_diff_vs_base": float((p - base_probe).abs().max()), "probe_top5": p.topk(5).indices.tolist(),
                 "adapter_config": json.loads((Path(path) / "adapter_config.json").read_text())}
            a["adapter_config"] = {k: a["adapter_config"].get(k) for k in ("r", "lora_alpha", "target_modules", "base_model_name_or_path", "peft_type")}
            val["adapters"][label] = a
            log("ADAPTER", label, {k: a[k] for k in ("file_match", "model_match", "probe_max_abs_diff_vs_base")})
            a["valid"] = bool(a["file_match"] and a["model_match"] and a["probe_max_abs_diff_vs_base"] > 0)
            save_val()
        if (mode == "main" or label == "base") and (label == "base" or val["adapters"][label]["valid"]):
            res = {}
            for b in BENCHES:
                res[b] = run_bench(m, b, label)
                val["runs"][label] = res
                save_val()
        if label != "base":
            model = m.unload()
            if hasattr(model, "peft_config"):
                del model.peft_config
            del m
            torch.cuda.empty_cache()
            ln, _ = lora_stats(model)
            p = probe(model)
            val["adapters"][label]["after_unload_lora_params"] = ln
            val["adapters"][label]["after_unload_probe_equal_base"] = bool(torch.equal(p, base_probe))
            log("UNLOAD", label, ln, val["adapters"][label]["after_unload_probe_equal_base"])
            assert ln == 0 and val["adapters"][label]["after_unload_probe_equal_base"], label
        model_secs[label] = time.time() - tm
        val.setdefault("model_seconds", {})[label] = round(model_secs[label], 1)
        save_val()
    val["total_s"] = round(time.time() - t_start, 1)
    val["end"] = datetime.datetime.now().astimezone().isoformat()
    save_val()
    log("DONE", val["total_s"], "s")
    return val
