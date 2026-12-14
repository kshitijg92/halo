"""vLLM engine (optional, ``--engine vllm``): the same token ids and greedy decoding served by vLLM in bf16, a LoRA adapter
through a LoRARequest. vLLM ships in Halo's separate vLLM image, not in the training image. Its kernels and continuous
batching differ from the HF engine's, so its scores are not guaranteed to equal the HF engine's (README, "Engines").
"""
from __future__ import annotations

import json

from vllm import LLM, SamplingParams
from vllm import __version__ as VLLM_VERSION
from vllm.inputs import TokensPrompt
from vllm.lora.request import LoRARequest

from .generation import truncate_at_eos


class VLLMEngine:
    name = "vllm-bf16"

    def __init__(self, tok, weights, adapter, tokenizer_dir, seed: int, max_model_len: int, gpu_memory_utilization: float):
        kw = {}
        if adapter is not None:
            rank = json.loads((adapter / "adapter_config.json").read_text())["r"]
            kw = {"enable_lora": True, "max_lora_rank": rank, "max_loras": 1}
        self.llm = LLM(model=str(weights), tokenizer=str(tokenizer_dir), dtype="bfloat16", seed=seed, max_model_len=max_model_len,
                       gpu_memory_utilization=gpu_memory_utilization, enable_prefix_caching=True, generation_config="vllm", **kw)
        self.lora = LoRARequest("adapter", 1, str(adapter)) if adapter is not None else None
        self.tok = tok
        self.eos_ids = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
        self.info = {"engine": self.name, "vllm": VLLM_VERSION, "max_model_len": max_model_len}

    def new_state(self) -> dict:
        return {"calls": 0}

    def generate(self, texts: list, max_new: int, state: dict, keys: list | None = None) -> list:
        """Greedy continuations of rendered prompts, in input order, in one continuous-batching call."""
        sp = SamplingParams(temperature=0.0, max_tokens=max_new, stop_token_ids=self.eos_ids)
        prompts = [TokensPrompt(prompt_token_ids=self.tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
        res = self.llm.generate(prompts, sp, use_tqdm=False, lora_request=self.lora)
        state["calls"] += 1
        out = []
        for r in res:
            c = r.outputs[0]
            ids, n_new, stop = truncate_at_eos(list(c.token_ids), self.eos_ids)
            if stop == "length" and c.finish_reason == "stop":  # stop token not echoed in token_ids: count it as HF does
                stop, n_new = "eos", n_new + 1
            out.append({"raw": self.tok.decode(ids, skip_special_tokens=True), "new_tokens": n_new, "stop": stop,
                        "prompt_tokens": len(r.prompt_token_ids), "batch_size": len(texts)})
        return out
