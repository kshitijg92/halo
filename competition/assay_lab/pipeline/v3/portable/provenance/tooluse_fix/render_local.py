"""V3T step 3a (local CPU, before any GPU): render every surviving candidate with Qwen3's native template exactly as gen_targets.py will
in the container (apply_chat_template(messages, tools=functions, add_generation_prompt=True, enable_thinking=False)), and prove for every
item that the training-row form (system = sliced tools block, user = query) renders to the same string under overnight_assay/chat.jinja
(v3t_common.check_item). Writes the pins gen_targets.py checks: candidates sha256 and the prompts sha256 (sha256 of the prompt texts
concatenated in id order, as regress/tooluse/gen_tooluse.py computes it), the token lengths and the batch plan (same function as
gen_targets.plan_batches), and a cost estimate.
Run: /workspace/participant/agentenv-posttraining-lab/.venv/bin/python -I -B render_local.py --items candidates/v3t_candidates.jsonl"""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3")
import guard  # noqa: E402
guard.install()
import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v3t_common as V  # noqa: E402
from gen_targets import plan_batches, MAX_NEW, TOKEN_BUDGET, MAX_BATCH  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=str(HERE / "candidates/v3t_candidates.jsonl"))
    ap.add_argument("--out", default=str(HERE / "candidates/RENDER_LOCAL_TARGETS.json"))
    a = ap.parse_args()
    import transformers
    tok = V.load_tok()
    chat = V.CHAT_JINJA.read_text()
    items = [json.loads(x) for x in Path(a.items).read_text().splitlines() if x.strip()]
    assert len({it["id"] for it in items}) == len(items)
    texts, n_prompt, bad = {}, {}, []
    for it in items:
        try:
            native, _ = V.check_item(tok, chat, it)
        except AssertionError as e:
            bad.append({"id": it["id"], "error": str(e)[:200]})
            continue
        texts[it["id"]] = native
        n_prompt[it["id"]] = len(tok(native, add_special_tokens=False)["input_ids"])
    assert not bad, bad[:5]
    psha = V.sha_text("".join(texts[i] for i in sorted(texts)))
    cat = {it["id"]: it["category"] for it in items}
    plan = plan_batches([{"id": i, "category": cat[i], "n_prompt": n_prompt[i]} for i in texts])
    # cost: assume every batch decodes the full MAX_NEW steps (irrelevance items write prose); ~55 ms per step at these batch sizes
    # (A5: ~50 ms/step at batch 100, prompts <= 996 tokens); prefill ~1.2 s per batch; load + render + checks ~150 s; $4.395/h + 90 s.
    est_s = 150 + sum(1.2 + MAX_NEW * 0.055 for _ in plan)
    lens = sorted(n_prompt.values())
    rep = {"tool": "assay_lab/v3/tooluse_fix/render_local.py", "tool_sha256": V.sha_file(__file__), "date": subprocess.run(["date"], capture_output=True, text=True).stdout.strip(),
           "transformers_local": transformers.__version__, "tokenizer_sha256": V.TOK_SHA, "chat_jinja_sha256": V.sha_file(V.CHAT_JINJA),
           "items": str(Path(a.items).resolve().relative_to(V.ROOT)), "items_sha256": V.sha_file(a.items), "n_items": len(items),
           "by_category": dict(Counter(it["category"] for it in items)),
           "prompts_sha256": psha, "chat_jinja_row_form_equals_native_prompt": len(texts), "render_failures": len(bad),
           "prompt_tokens": {"max": lens[-1], "p95": lens[int(0.95 * (len(lens) - 1))], "p50": lens[len(lens) // 2], "min": lens[0],
                             "mean": round(sum(lens) / len(lens), 1)},
           "batch_plan": {"token_budget": TOKEN_BUDGET, "max_batch": MAX_BATCH, "max_new": MAX_NEW, "n_batches": len(plan),
                          "sizes": [len(b) for b in plan]},
           "estimate": {"container_s_worst": round(est_s), "usd_worst_at_4.395_per_h_plus_90s": round((est_s + 90) / 3600 * 4.395, 2)},
           "example_render_tail": texts[sorted(texts)[0]][-300:]}
    Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    idx = Path(a.out).parent / "v3t_prompt_index.jsonl"
    idx.write_text("".join(json.dumps({"id": i, "n_prompt": n_prompt[i], "prompt_sha256": V.sha_text(texts[i])}) + "\n" for i in sorted(texts)))
    print(json.dumps({k: rep[k] for k in ("n_items", "items_sha256", "prompts_sha256", "prompt_tokens", "batch_plan", "estimate")}, indent=1))


if __name__ == "__main__":
    main()
