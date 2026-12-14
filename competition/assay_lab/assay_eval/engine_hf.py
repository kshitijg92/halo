"""Hugging Face transformers engine (the default): bf16 weights on one GPU, a LoRA adapter attached unmerged as a PeftModel,
greedy decoding in memory-budgeted static batches. These are the loader, batching and decoding of the runs the README
reports, so on an H100 the same model gives the same trajectories.
"""
from __future__ import annotations

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, GenerationConfig

from .generation import group_size, length_order, truncate_at_eos

GIB = 2**30


class HFEngine:
    name = "hf-bf16"

    def __init__(self, tok, weights, adapter, mem_budget_gib: float, reserved_cap_gib: float):
        model = AutoModelForCausalLM.from_pretrained(str(weights), dtype=torch.bfloat16, device_map={"": 0}, low_cpu_mem_usage=True).eval()
        if adapter is not None:
            # Unmerged: merging into bf16 weights rounds the LoRA delta, so a merged model is not exactly the trained one.
            model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False).eval()
        self.tok, self.model = tok, model
        self.eos_ids = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
        self.budget, self.reserved_cap = mem_budget_gib * GIB, reserved_cap_gib * GIB
        self.info = {"engine": self.name, "attn_implementation": getattr(getattr(model, "config", None), "_attn_implementation", None),
                     "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "mem_budget_gib": mem_budget_gib,
                     "reserved_cap_gib": reserved_cap_gib}

    def new_state(self) -> dict:
        """Per-set batching state: the byte budget shrinks by 0.85 whenever a call reserves more than the cap."""
        return {"budget": self.budget, "calls": 0, "peak_reserved_gib": 0.0, "budget_shrinks": 0}

    @torch.inference_mode()
    def generate(self, texts: list, max_new: int, state: dict, keys: list | None = None) -> list:
        """Greedy continuations of rendered prompts, in input order: {raw, new_tokens, stop, prompt_tokens, batch_size}."""
        tok = self.tok
        gc = GenerationConfig(max_new_tokens=max_new, do_sample=False, eos_token_id=self.eos_ids, pad_token_id=tok.pad_token_id)
        lens = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
        order = length_order(lens)
        out = [None] * len(texts)
        i = 0
        while i < len(order):
            idx = order[i:i + group_size(order, lens, i, max_new, state["budget"])]
            i += len(idx)
            enc = tok([texts[j] for j in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            torch.cuda.reset_peak_memory_stats()
            gen = self.model.generate(**enc, generation_config=gc)
            reserved = torch.cuda.max_memory_reserved()
            state["peak_reserved_gib"] = max(state["peak_reserved_gib"], round(reserved / GIB, 2))
            if reserved > self.reserved_cap:
                state["budget"] *= 0.85
                state["budget_shrinks"] += 1
            torch.cuda.empty_cache()
            state["calls"] += 1
            width = enc["input_ids"].shape[1]
            for k, j in enumerate(idx):
                ids, n_new, stop = truncate_at_eos(gen[k, width:].tolist(), self.eos_ids)
                out[j] = {"raw": tok.decode(ids, skip_special_tokens=True), "new_tokens": n_new, "stop": stop,
                          "prompt_tokens": int(enc["attention_mask"][k].sum()), "batch_size": len(idx)}
        return out
