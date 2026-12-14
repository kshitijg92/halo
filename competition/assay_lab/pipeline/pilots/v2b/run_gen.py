"""Generation-only runner for the v2 follow-up pilots (PREREG_V2B.md). Reads a prompts JSONL built on CPU by v2b.py (records:
{id, task, episode_id, attempt, messages}), renders each with chat_think.jinja (thinking on), samples once per record (temperature 0.6,
top_p 0.95, top_k 20, max new tokens 8,192 for codefix and 16,384 for fulltable (Amendment 2); Qwen3 thinking defaults as in the thinking run), and writes <out>/<label>__gen.jsonl with the
raw reply and the visible part: the text after '</think>'; an unclosed think block gives an empty visible reply; a reply with no '<think>'
is used whole (rule A1 of the thinking run). No code is executed here. Usage: python -u -I -B run_gen.py --label L --out DIR --prompts F --seed S"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

R = "/workspace/participant/halo-assay-investigator"
sys.path.insert(0, R + "/assay_lab/think")
import run_think_v2 as RT  # noqa: E402  (read-only: TEMPLATE, BASE, MAX_MODEL_LEN; installs the guard)

MAX_NEW = {"codefix": 8192, "fulltable": 16384}  # Amendment 2: fulltable matches the multi-turn agent's 16k per turn
CHUNK = 300  # generate in chunks: a progress line per chunk keeps the job's stall guard fed, and partial output is kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    recs = [json.loads(x) for x in Path(a.prompts).read_text().splitlines() if x.strip()]
    recs = recs[:a.limit] if a.limit else recs
    Path(a.out).mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer
    from compat import _compat
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    tok = _compat(AutoTokenizer.from_pretrained(RT.BASE))
    eos = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    think_end, think_start = tok.convert_tokens_to_ids("</think>"), tok.convert_tokens_to_ids("<think>")
    t0 = time.time()
    llm = LLM(model=RT.BASE, tokenizer=RT.BASE, dtype="bfloat16", seed=a.seed, max_model_len=RT.MAX_MODEL_LEN, gpu_memory_utilization=0.90,
              enable_prefix_caching=True)
    import vllm
    meta = {"label": a.label, "seed": a.seed, "n": len(recs), "engine": f"vllm {vllm.__version__}", "load_s": round(time.time() - t0, 1),
            "prompts_sha256": hashlib.sha256(Path(a.prompts).read_bytes()).hexdigest(),
            "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "argv": sys.argv}
    (Path(a.out) / f"{a.label}__meta.json").write_text(json.dumps(meta, indent=1))
    print("META", json.dumps(meta), flush=True)
    chat = RT.TEMPLATE["on"].read_text()
    ids_p = [tok(tok.apply_chat_template(r["messages"], chat_template=chat, tokenize=False, add_generation_prompt=True),
                 add_special_tokens=False)["input_ids"] for r in recs]
    sp = [SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=min(MAX_NEW[r["task"]], RT.MAX_MODEL_LEN - len(p)),
                         stop_token_ids=eos) for r, p in zip(recs, ids_p)]
    t1 = time.time()
    path = Path(a.out) / f"{a.label}__gen.jsonl"
    n_len = 0
    with open(path, "w") as f:
        for c0 in range(0, len(recs), CHUNK):
            outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in ids_p[c0:c0 + CHUNK]], sp[c0:c0 + CHUNK], use_tqdm=False)
            for r, o in zip(recs[c0:c0 + CHUNK], outs):
                c = o.outputs[0]
                n_len += c.finish_reason == "length"
                ids = [t for t in c.token_ids if t not in eos]
                empty = None
                if think_end in ids:
                    q = ids.index(think_end) + 1
                    visible, closed, tt = tok.decode(ids[q:], skip_special_tokens=True).strip(), True, q
                    empty = tok.decode(ids[:q - 1], skip_special_tokens=False).replace("<think>", "").strip() == ""
                elif think_start in ids:
                    visible, closed, tt = "", False, len(ids)
                else:
                    visible, closed, tt = tok.decode(ids, skip_special_tokens=True).strip(), None, 0
                f.write(json.dumps({"id": r["id"], "task": r["task"], "episode_id": r["episode_id"], "attempt": r["attempt"], "visible": visible,
                                    "raw": tok.decode(ids, skip_special_tokens=False), "think_closed": closed, "think_tokens": tt,
                                    "think_empty": empty, "new_tokens": len(c.token_ids), "finish": c.finish_reason,
                                    "prompt_tokens": len(o.prompt_token_ids)}, ensure_ascii=False) + "\n")
            f.flush()
            print("PROGRESS", json.dumps({"done": min(c0 + CHUNK, len(recs)), "of": len(recs), "finish_length": n_len,
                                          "seconds": round(time.time() - t1, 1)}), flush=True)
    summ = {"label": a.label, "n": len(recs), "seconds": round(time.time() - t1, 1),
            "finish_length": n_len,
            "time": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
    (Path(a.out) / f"{a.label}__gen.summary.json").write_text(json.dumps(summ, indent=1))
    (Path(a.out) / f"{a.label}__gen.done").write_text("ok\n")
    print("SUMMARY", json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
