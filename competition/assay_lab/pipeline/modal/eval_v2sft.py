"""V2-SFT evaluation runner (inside the Modal container; Halo 1.3.0 image). Plays Assay Lab v2 pilot episodes with Qwen3-8B bf16 and an
optional LoRA adapter attached UNMERGED (peft.PeftModel, as unmerged.py / model_dev.py do), budget A: thinking off (chat.jinja renders an
empty think block, exactly the template used in training), greedy, 400 new tokens per turn, eos = <|im_end|> or <|endoftext|>.
The episode loop and scoring are the frozen v2 runner (assay_lab/v2/code/engine.py: Env, parse_action, score_trajectory); prompts are the
frozen public prompts; the hidden files are used only to score. All live episodes of a turn are generated in one left-padded batch.
Times: load_s (tokenizer + model + adapter) and eval_s (episodes only) are recorded; eval_s is the per-model eval wall time.
Several splits run in one process (one model load), each timed separately; one JSON per split is written to --out-dir.
Usage: python eval_v2sft.py --adapter none|<dir>|LATEST:<dir> --splits test,ext,trainfit --out-dir <dir>"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = "/workspace/participant/halo-assay-investigator"
V2 = Path(ROOT) / "assay_lab/v2"
sys.path.insert(0, str(V2 / "code"))
sys.dont_write_bytecode = True
CHAT = Path(ROOT) / "overnight_assay/chat.jinja"
MODEL = "/vol/qwen3-8b"
REV = "b968826d9c46dd6066d109eabc6255188de91218"
TRAINFIT = [f"v2tr_{i:03d}" for i in range(0, 200, 5)]   # 40 train items, fixed before any result


def latest(arg):
    if not arg.startswith("LATEST:"):
        return arg
    root = Path(arg[7:])
    cks = sorted((p for p in root.glob("checkpoint-*") if (p / "adapter_model.safetensors").is_file()), key=lambda p: int(p.name.split("-")[-1]))
    assert cks, f"no adapter checkpoint under {root}"
    return str(cks[-1])


def load_items(split_name):
    from cases import load_split, load_hidden, load_table
    from engine import Env, Table, parse_action, score_trajectory
    if split_name == "ext":   # held-out-operator extension items (assay_lab/v2/sft/ext; PREREG_V2SFT)
        X = V2 / "sft/ext"
        pub = {json.loads(l)["case_id"]: json.loads(l) for l in open(X / "test_public.jsonl")}
        hid = {json.loads(l)["case_id"]: json.loads(l) for l in open(X / "test_hidden.jsonl")}

        def load_table(cid):
            t = json.loads((X / "tables" / f"{cid}.json").read_text())
            return Table(t["schema"], t["rows"], {(i, c): v for i, c, v in t["cells"]})
        ids = sorted(pub)
    else:
        split = "test" if split_name == "test" else "train"
        pub, hid = load_split(split), load_hidden(split)
        ids = sorted(pub) if split_name == "test" else TRAINFIT
    return pub, hid, ids, load_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="none")
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-new", type=int, default=400)
    ap.add_argument("--batch", type=int, default=40)
    a = ap.parse_args()
    import hashlib
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    assert (Path(MODEL) / "DONE").read_text().strip() == REV
    chat = CHAT.read_text()
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": 0}).eval()
    adapter = None if a.adapter in ("none", "") else latest(a.adapter)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False).eval()
    load_s = time.time() - t0
    print("LOADED", MODEL, "adapter", adapter, "transformers", transformers.__version__, f"load_s {load_s:.1f}", flush=True)
    eos = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    from engine import Env, parse_action, score_trajectory
    for split_name in a.splits.split(","):
        pub, hid, ids, load_table = load_items(split_name)
        run_split(a, tok, model, chat, eos, adapter, load_s, split_name, pub, hid, ids, load_table, Env, parse_action, score_trajectory)


def run_split(a, tok, model, chat, eos, adapter, load_s, split_name, pub, hid, ids, load_table, Env, parse_action, score_trajectory):
    import hashlib
    import torch
    import transformers
    st = [{"cid": c, "env": Env(pub[c], load_table(c)), "msgs": [{"role": "user", "content": pub[c]["prompt"]}], "turns": [], "done": False}
          for c in ids]
    t1 = time.time()
    gens = 0
    while not all(s["done"] for s in st):
        live = [s for s in st if not s["done"]]
        for j in range(0, len(live), a.batch):
            chunk = live[j:j + a.batch]
            texts = [tok.apply_chat_template(s["msgs"], chat_template=chat, tokenize=False, add_generation_prompt=True) for s in chunk]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(0)
            with torch.no_grad():
                out = model.generate(**enc, do_sample=False, max_new_tokens=a.max_new, eos_token_id=eos, pad_token_id=tok.pad_token_id,
                                     temperature=None, top_p=None, top_k=None)
            gens += 1
            plen = enc["input_ids"].shape[1]
            for i, s in enumerate(chunk):
                new = out[i][plen:].tolist()
                n_new = len(new)
                for q, x in enumerate(new):
                    if x in eos:
                        n_new = q + 1
                        break
                stop = "eos" if any(x in eos for x in new[:n_new]) else "length"
                visible = tok.decode(new[:n_new], skip_special_tokens=True).strip()
                act = parse_action(visible)
                obs, done, info = s["env"].step(act)
                s["turns"].append({"visible": visible, "action": act, "observation": obs, "invalid": bool(info.get("invalid")),
                                   "new_tokens": n_new, "stop": stop, "prompt_tokens": int(enc["attention_mask"][i].sum())})
                if done:
                    s["done"] = True
                else:
                    s["msgs"] += [{"role": "assistant", "content": visible}, {"role": "user", "content": obs}]
        print(f"turn done: {sum(s['done'] for s in st)}/{len(st)} finished, {time.time() - t1:.0f}s", flush=True)
    eval_s = time.time() - t1
    recs = []
    for s in st:
        sc = score_trajectory(s["env"].trajectory, hid[s["cid"]], s["env"].t)
        recs.append({"case_id": s["cid"], "turns": s["turns"], "score": sc})
    meta = {"adapter": adapter, "split": split_name, "n": len(recs), "load_s": round(load_s, 1), "eval_s": round(eval_s, 1),
            "generate_calls": gens, "batch": a.batch, "max_new": a.max_new, "transformers": str(transformers.__version__),
            "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(0), "revision": REV,
            "chat_template_sha256": hashlib.sha256(chat.encode()).hexdigest(),
            "engine_sha256": hashlib.sha256((V2 / "code/engine.py").read_bytes()).hexdigest(),
            "strict": sum(r["score"]["strict"] for r in recs), "verdict": sum(r["score"]["verdict_accuracy"] for r in recs)}
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    Path(a.out_dir, f"eval_{split_name}.json").write_text(json.dumps({"meta": meta, "records": recs}, default=str))
    print("EVAL_SUMMARY", json.dumps(meta), flush=True)




if __name__ == "__main__":
    main()
