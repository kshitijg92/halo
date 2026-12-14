"""Batched development rollouts for a matched Qwen base and Halo LoRA comparison."""
import argparse
import json
import os
import tempfile
from pathlib import Path

from growth import AssayLabEnv, Episode, compact, prompt

HERE = Path(__file__).resolve().parent


def run_batch(cases, generate):
    episodes = [Episode(p, h) for p, h in cases]
    histories = [[] for _ in episodes]
    turns = [[] for _ in episodes]
    while live := [i for i, e in enumerate(episodes) if not e.done]:
        prompts = [prompt(episodes[i].public, histories[i]) for i in live]
        for i, raw in zip(live, generate(prompts), strict=True):
            try:
                action = json.loads(raw)
            except ValueError:
                action = None
            obs = episodes[i].step(action)
            turns[i].append({"raw": raw, "observation": obs})
            if not episodes[i].done:
                histories[i].append({"action": action, "observation": obs})
    return [{"case_id": e.public["case_id"], "turns": t, **e.score()} for e, t in zip(episodes, turns)]


def model_generator(model_path, adapter, template):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left", local_files_only=True)
    tokenizer.chat_template = template.read_text()
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, device_map={"": "cuda"},
                                                 attn_implementation="sdpa", local_files_only=True)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()

    @torch.inference_mode()
    def generate(batch):
        texts = [tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) for msg in batch]
        inputs = tokenizer(texts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
        output = model.generate(**inputs, do_sample=False, max_new_tokens=128, pad_token_id=tokenizer.pad_token_id)
        return tokenizer.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return generate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--template", type=Path, default=HERE.parent / "chat.jinja")
    parser.add_argument("--layout", choices=["regular", "challenge"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    env = AssayLabEnv("growth", HERE / "dev" / (args.layout + ".jsonl"))
    cases = list(env.cases.values())[:args.limit]
    generator = model_generator(args.model, args.adapter, args.template)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=args.out.parent, suffix=".partial", delete=False) as out:
        try:
            for offset in range(0, len(cases), 8):
                for row in run_batch(cases[offset:offset + 8], generator):
                    out.write(compact(row) + "\n")
                out.flush()
                print(f"{args.layout}: {min(offset + 8, len(cases))}/{len(cases)}", flush=True)
            os.fsync(out.fileno())
        except BaseException:
            Path(out.name).unlink(missing_ok=True)
            raise
    os.replace(out.name, args.out)


if __name__ == "__main__":
    main()
