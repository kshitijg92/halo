"""Single H200, offline paired Qwen3 check. Only group-level measurements leave memory."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import panel
import policies as P
from policies import need

SEED, BATCH = 20261213, 32
PAD, EOS = 151643, [151645, 151643]
CAPS = {"arc_off": 48, "mock_json": 128, "mock_native": 128, "bfcl": 512,
        "mmlu": 48, "gsm8k": 768, "arc_on": 8192}
PREFIX = (128, 512, 2048)
REQUIRE = "Use exactly one available function to fulfill the following request. Do not answer it directly.\n"
EXPECTED = {"arc": 96, "bfcl": 144, "gsm8k": 96, "mmlu": 128, "mock": 160}
MAX_SECONDS = 3300


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def blob(obj):
    return (json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()


def checks():
    path = ROOT / "manifest.json"
    m = json.loads(path.read_bytes())
    need(set(m["files"]) == {"run_probe.py", "policies.py", "panel.py", "parsers.py", "bfcl_ast.py",
                             "LICENSE-bfcl", "recover.py", "sources.json", "questions.json",
                             "DESIGN.md", "tests.py", "verify.py"}, "bundle inventory")
    for name, pin in m["files"].items():
        p = ROOT / name
        need(p.is_file() and not p.is_symlink() and digest(p) == pin, "file integrity " + name)
    data = json.loads((ROOT / "questions.json").read_bytes())
    need({k: len(v) for k, v in data.items()} == EXPECTED, "input counts")
    need(data["mock"] == panel.panel()[1], "mock suite")
    need(Counter(r["category"] for r in data["bfcl"]) ==
         {"simple": 24, "multiple": 24, "parallel": 24, "parallel_multiple": 24, "irrelevance": 48},
         "BFCL composition")
    for task, rows in data.items():
        if task in {"arc", "mmlu", "gsm8k"}:
            need(all(P.academic(task, row, row["gold"], True, 2)["correct"] for row in rows),
                 "answer sanity check")
        need(len({r["messages"][0]["content"] if task == "bfcl" else r["prompt"]
                  for r in rows}) == len(rows), "duplicate prompts")
    return m, data


def model_files(args, m):
    need(args.model.is_dir() and args.adapter.is_dir(), "local model paths")
    for k, v in m["base"]["files"].items():
        p = args.model / k
        need(p.is_file() and p.stat().st_size == v["size"] and digest(p) == v["digest"], "base " + k)
    need({p.name for p in args.model.glob("*.safetensors")} ==
         {x for x in m["base"]["files"] if x.endswith(".safetensors")} and
         not (args.model / "adapter_config.json").exists(), "base weights")
    for name, value in (("adapter_model.safetensors", args.adapter_sha),
                        ("adapter_config.json", args.config_sha)):
        need(re.fullmatch("[0-9a-f]{64}", value) and digest(args.adapter / name) == value, "adapter pin")
    need({p.name for p in args.adapter.glob("*.safetensors")} == {"adapter_model.safetensors"},
         "adapter weights")
    conf = json.loads((args.adapter / "adapter_config.json").read_bytes())
    need(conf["r"] == 16 and conf["lora_alpha"] == 32 and conf["peft_type"] == "LORA", "LoRA settings")


def prompt(tok, task, item):
    tools = None
    if task == "bfcl":
        msgs, tools = item["messages"], item["functions"]
    else:
        content = item["prompt"]
        if task == "mock_native":
            tools = item["tools"]
            content = (REQUIRE if item["group"] != "direct" else "") + item["native"]
        msgs = [{"role": "user", "content": content}]
    thinking = task == "arc_on"
    text = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False,
                                   enable_thinking=thinking)
    end = "<|im_start|>assistant\n" + ("" if thinking else "<think>\n\n</think>\n\n")
    need(text.endswith(end) and msgs[0]["content"] in text and ("<tools>" in text) == bool(tools),
         "template")
    if tools:
        need(all(t.get("function", t)["name"] in text for t in tools), "missing tool")
    else:
        need(text == "<|im_start|>user\n" + msgs[0]["content"] + "<|im_end|>\n" + end, "plain chat")
    return text


def fixtures(tok, data):
    batches, stats = {}, {}
    for task, cap in CAPS.items():
        template = task.split("_")[0]
        items = data[template]
        texts = [prompt(tok, task, item) for item in items]
        ids = tok(texts, add_special_tokens=False, padding=False)["input_ids"]
        need(len(ids) == len(items) and max(map(len, ids)) + cap < 32768, "context")
        batches[task] = list(zip(items, ids, strict=True))
        stats[task] = dict(n=len(ids), max_prompt=max(map(len, ids)),
                           token_ids_sha256=hashlib.sha256(blob(ids)).hexdigest(),
                           prompts_sha256=hashlib.sha256(blob(texts)).hexdigest())
    return batches, stats


def prefix(seq, cap):
    ids = seq[:cap]
    i = next((i for i, t in enumerate(ids) if t in EOS), len(ids))
    ended = i < len(ids)
    need(ended or i == cap, "generation truncated unexpectedly")
    return ids[:i], ended, i + int(ended)


def evaluate_batch(tok, task, chunk, sequences, buckets):
    for (item, _), seq in zip(chunk, sequences, strict=True):
        for cap in ([*PREFIX, CAPS[task]] if task == "arc_on" else [CAPS[task]]):
            ids, ended, length = prefix(seq, cap)
            raw = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            if task.startswith("mock_"):
                record = P.mock(task, item, raw, ended, length)
            elif task == "bfcl":
                record = P.bfcl(item, raw, ended, length)
            else:
                text = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                need(P.state(text) == P.state(raw), "lost thinking tags")
                record = P.academic(task.split("_")[0], item, text, ended, length)
            keys = [f"prefix_{cap}"] if cap != CAPS[task] else P.groups(task, item)
            for k in keys:
                buckets[k].append(record)


class LimitHit(Exception):
    pass


def score_stage(model, tok, torch, tf, task, examples, deadline):
    class Stop(tf.StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return time.monotonic() >= deadline

    sample = task == "arc_on"
    config = tf.GenerationConfig(max_new_tokens=CAPS[task], do_sample=sample, use_cache=True,
                                 eos_token_id=EOS, pad_token_id=PAD,
                                 **(dict(temperature=0.6, top_p=0.95, top_k=20) if sample else {}))
    buckets = defaultdict(list)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    for start in range(0, len(examples), BATCH):
        if time.monotonic() >= deadline - 5:
            raise LimitHit()
        chunk = examples[start:start + BATCH]
        n = max(len(ids) for _, ids in chunk)
        inp = torch.tensor([[PAD] * (n - len(ids)) + ids for _, ids in chunk], dtype=torch.long, device=model.device)
        mask = torch.tensor([[0] * (n - len(ids)) + [1] * len(ids) for _, ids in chunk],
                            dtype=torch.long, device=model.device)
        with torch.inference_mode():
            raw = model.generate(input_ids=inp, attention_mask=mask, generation_config=config,
                                 stopping_criteria=tf.StoppingCriteriaList([Stop()]))
        sequences = raw[:, n:].cpu().tolist()
        if time.monotonic() >= deadline:
            raise LimitHit()
        evaluate_batch(tok, task, chunk, sequences, buckets)
    return dict(buckets)


def save(path, obj):
    raw = blob(obj)
    need(len(raw) <= 640000, "report size")
    tmp = path.with_name(path.name + ".part")
    with tmp.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def run(args, manifest, data):
    t0 = time.monotonic()
    deadline = t0 + args.budget_seconds - 20
    model_files(args, manifest)
    import torch
    import transformers as tf
    import peft
    need(torch.cuda.is_available() and torch.cuda.device_count() == 1, "one GPU")
    torch.manual_seed(SEED)
    tok = tf.AutoTokenizer.from_pretrained(str(args.model), padding_side="left", trust_remote_code=False,
                                           local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = PAD
    need(tok.pad_token_id == PAD and tok.convert_tokens_to_ids("<|im_end|>") == EOS[0], "tokenizer")
    stages, input_checks = fixtures(tok, data)
    report = dict(protocol="qwen-general-v3d-1", complete=False, manifest_sha256=digest(ROOT / "manifest.json"),
                  model_revision=manifest["base"]["revision"], adapter_sha256=args.adapter_sha,
                  config_sha256=args.config_sha, input_checks=input_checks, batch=BATCH, seed=SEED,
                  budget_seconds=args.budget_seconds, caps=CAPS, prefixes=list(PREFIX), arms={}, paired={},
                  versions=dict(torch=str(torch.__version__), transformers=tf.__version__, peft=peft.__version__,
                                device=torch.cuda.get_device_name(0)))
    save(args.out, report)
    model = tf.AutoModelForCausalLM.from_pretrained(
        str(args.model), trust_remote_code=False, local_files_only=True, torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"}, attn_implementation="sdpa", use_safetensors=True).eval()
    report["load_seconds"] = round(time.monotonic() - t0, 2)
    reference = {}
    for name in ("base", "V3D"):
        if name == "V3D":
            model = peft.PeftModel.from_pretrained(model, str(args.adapter), is_trainable=False,
                                                   local_files_only=True).eval()
            need(any("lora_B" in n for n, _ in model.named_parameters()) and
                 not any(bool(getattr(m, "merged", False)) for m in model.modules()
                         if hasattr(m, "lora_B")), "adapter attach")
        arm = report["arms"][name] = {}
        for task, examples in stages.items():
            start = time.monotonic()
            try:
                buckets = score_stage(model, tok, torch, tf, task, examples, deadline)
            except LimitHit:
                report.update(timed_out_arm=name, timed_out_stage=task, seconds=round(time.monotonic() - t0, 2))
                save(args.out, report)
                return
            arm[task] = {"groups": {k: P.total(rows) for k, rows in buckets.items()},
                         "seconds": round(time.monotonic() - start, 2)}
            if name == "base":
                reference[task] = buckets
            else:
                need(buckets.keys() == reference[task].keys(), "matched groups")
                report["paired"][task] = {k: P.paired(reference[task][k], rows) for k, rows in buckets.items()}
            save(args.out, report)
            print(name, task, "complete", arm[task]["seconds"], flush=True)
    report.update(complete=True, seconds=round(time.monotonic() - t0, 2))
    from verify import verify
    verify(report, digest(ROOT / "manifest.json"), args.adapter_sha, args.config_sha)
    save(args.out, report)


def main():
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    parser = argparse.ArgumentParser()
    for name in ("model", "adapter", "out"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--adapter-sha")
    parser.add_argument("--config-sha")
    parser.add_argument("--budget-seconds", type=int, default=2880)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    m, data = checks()
    if args.self_test:
        print("Payload and source integrity OK", EXPECTED)
        return
    if not (args.model and args.adapter and args.out and args.adapter_sha and args.config_sha):
        parser.error("--model --adapter --out --adapter-sha --config-sha are required")
    if args.out.exists() or args.out.is_symlink() or not args.out.parent.is_dir():
        parser.error("a fresh output path in an existing folder is required")
    if not 60 <= args.budget_seconds <= MAX_SECONDS:
        parser.error("expected a 60 to 3300 second wall budget")
    run(args, m, data)


if __name__ == "__main__":
    main()

