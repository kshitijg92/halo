"""Local render of the two V3T tool-use item sets (agentenv venv, transformers 4.57.3; tokenizer = day1_tests/assay_v2/hf/qwen3-8b, read only).
Same method as regress/tooluse/render_check.py: native Qwen3 template, apply_chat_template(messages, tools=functions, tokenize=False,
add_generation_prompt=True, enable_thinking=False); expected prompts sha256 = sha256 of the texts concatenated in sorted-id order.
Reproducing the A5 expectation (047755420a...) for the 600 checks the method; the 380-item holdout gets its own expectation.
Writes eval/RENDER_LOCAL_EVAL.json (expected prompts sha, max prompt tokens, batch plan at BATCH = 100). Reads items only, never outputs.
Usage: /workspace/participant/agentenv-posttraining-lab/.venv/bin/python -I -B render_local_eval.py"""
import sys
sys.dont_write_bytecode = True
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path("/workspace/participant/halo-assay-investigator")
HERE = Path(__file__).resolve().parent
TOKDIR = ROOT / "day1_tests/assay_v2/hf/qwen3-8b"
SETS = {"main": (ROOT / "assay_lab/regress/tooluse/items/bfcl_tooluse.jsonl", "2f2abf27abd52b9465375c7f52c03ed1647d8785ad22176d71300277d1389f68", 600),
        "holdout": (ROOT / "assay_lab/regress/tooluse/holdout/bfcl_tooluse_holdout.jsonl",
                    "a8c2f11eb7e42e5a9807511c8d75bc3d3e9e8087927a6f505a7b40013e9f1ae5", 380)}
A5_EXPECTED = "047755420ab48f1d6558566c953b364c76bb0437f383790d4c8a3748058b5821"
BATCH, MAX_NEW = 100, 512
THINK_OFF = "<think>\n\n</think>\n\n"


def main():
    import transformers
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(TOKDIR))
    out = {"tokenizer_dir": str(TOKDIR), "transformers_local": transformers.__version__,
           "tokenizer_json_sha256": hashlib.sha256((TOKDIR / "tokenizer.json").read_bytes()).hexdigest(), "sets": {}}
    for name, (path, sha, n) in SETS.items():
        b = path.read_bytes()
        assert hashlib.sha256(b).hexdigest() == sha, name
        items = [json.loads(x) for x in b.decode().splitlines() if x.strip()]
        assert len(items) == n == len({it["id"] for it in items}), name
        rows = []
        for it in items:
            text = tok.apply_chat_template(it["messages"], tools=it["functions"], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
            assert text.endswith("<|im_start|>assistant\n" + THINK_OFF) and "<tools>" in text
            rows.append({"id": it["id"], "category": it["category"], "text": text, "n_prompt": len(tok(text, add_special_tokens=False)["input_ids"])})
        order = sorted(rows, key=lambda r: (-r["n_prompt"], r["id"]))
        plan = [[r["id"] for r in order[i:i + BATCH]] for i in range(0, len(order), BATCH)]
        cats = {}
        for r in rows:
            cats[r["category"]] = cats.get(r["category"], 0) + 1
        out["sets"][name] = {"items": str(path), "items_sha256": sha, "n_items": n, "categories": cats,
                             "expected_prompts_sha256": hashlib.sha256("".join(r["text"] for r in sorted(rows, key=lambda r: r["id"])).encode()).hexdigest(),
                             "max_prompt_tokens": max(r["n_prompt"] for r in rows), "total_prompt_tokens": sum(r["n_prompt"] for r in rows),
                             "n_batches": len(plan), "batch_plan_sha256": hashlib.sha256(json.dumps(plan).encode()).hexdigest()}
    m = out["sets"]["main"]
    m["matches_A5_RENDER_LOCAL"] = m["expected_prompts_sha256"] == A5_EXPECTED
    assert m["matches_A5_RENDER_LOCAL"], "method does not reproduce the A5 expectation"
    (HERE / "RENDER_LOCAL_EVAL.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
