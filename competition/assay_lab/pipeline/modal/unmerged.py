"""Run an evaluation runner from assay_lab/eval/runner/ UNCHANGED on Modal (Halo image, transformers 5.x), with two loader-level changes
(Stage 1 AMENDMENT1):
 1. a LoRA adapter is attached UNMERGED (peft.PeftModel on the bf16 base, as overnight_assay/growth_stage0/model_dev.py does) instead of
    loaders.load's merge_and_unload, because merged bf16 weights round the small LoRA delta, so a merged model is not exactly the trained one;
 2. compatibility: in transformers 5.x, apply_chat_template(tokenize=True) returns a BatchEncoding by default (4.57.3, used locally,
    returned a token list). run_base.py uses len() of that result only to sort and group episodes into memory-budgeted batches, so the
    tokenizer is given return_dict=False whenever it tokenizes there, restoring the 4.57 return type. Rendered prompts are unaffected.
Without --adapter, loaders.load's bf16 path is used as is. Usage: python -I -B unmerged.py <run_growth_eval.py|run_cp_eval.py> <args...>"""
import runpy
import sys
import types
sys.dont_write_bytecode = True
RD = "/workspace/participant/halo-assay-investigator/assay_lab/eval/runner"
CPC = "/workspace/participant/halo-assay-investigator/assay_lab/cellpainting/code"
sys.path.insert(0, CPC)
sys.path.insert(0, RD)
try:
    import fp8_patch  # noqa: F401  (run_base / run_growth_base import it at module level; only the fp8 path uses it)
except Exception as e:  # noqa: BLE001
    print("fp8_patch import failed in this image (bf16 path does not use it); stubbing:", repr(e), flush=True)
    stub = types.ModuleType("fp8_patch")

    def _no_fp8(*a, **k):
        raise SystemExit("fp8 path unavailable in this image")
    stub.load_fp8 = stub.patch = _no_fp8
    sys.modules["fp8_patch"] = stub
import loaders  # noqa: E402

_orig = loaders.load


sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/modal")
from compat import _compat  # noqa: E402


def load(precision, model_dir, adapter=None, tokenizer_dir=None):
    assert precision == "bf16", precision
    tok, model = _orig(precision, model_dir, None, tokenizer_dir)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False).eval()
        print("UNMERGED_ADAPTER", adapter, flush=True)
    import transformers
    print("LOADED", model_dir, "adapter", adapter, "transformers", transformers.__version__,
          "attn", getattr(getattr(model, "config", None), "_attn_implementation", None), flush=True)
    return _compat(tok), model


loaders.load = load
loaders.describe = lambda p, m, a: f"{m}" + (f" + adapter {a} (unmerged PeftModel, bf16)" if a else "") + f"; precision {p}"
def _latest(arg):
    """'LATEST:<dir>' -> the highest checkpoint-* under <dir> that holds an adapter (the last step; no selection)."""
    if not arg.startswith("LATEST:"):
        return arg
    from pathlib import Path
    root = Path(arg[7:])
    cks = sorted((p for p in root.glob("checkpoint-*") if (p / "adapter_model.safetensors").is_file()), key=lambda p: int(p.name.split("-")[-1]))
    assert cks, f"no adapter checkpoint under {root}"
    print("RESOLVED_ADAPTER", cks[-1], flush=True)
    return str(cks[-1])


sys.argv = [_latest(x) for x in sys.argv]
script = sys.argv[1]
assert script in ("run_growth_eval.py", "run_cp_eval.py"), script
sys.argv = [f"{RD}/{script}"] + sys.argv[2:]
runpy.run_path(f"{RD}/{script}", run_name="__main__")
