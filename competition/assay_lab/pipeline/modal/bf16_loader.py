"""bf16 loader for Stage 1 on Modal (H100): the ONLY change versus the local base measurement's loader (fp8_patch.load_fp8).
Same tokenizer source (the base weights' own tokenizer and chat template), left padding, eval mode. No quantisation.
ADAPTER (set by the caller): a Halo LoRA adapter directory, attached UNMERGED as a PeftModel (as model_dev.py does), so the evaluated
model is exactly the trained one (no bf16 rounding of a merged delta)."""
import torch

MP = "/vol/qwen3-8b"
ADAPTER = None
INFO = {}


def load_bf16():
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(MP)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16, device_map={"": 0}, low_cpu_mem_usage=True)
    if ADAPTER:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, ADAPTER, is_trainable=False)
        INFO["adapter"] = str(ADAPTER)
    INFO["attn_implementation"] = getattr(model.config, "_attn_implementation", None)
    return tok, model.eval()
