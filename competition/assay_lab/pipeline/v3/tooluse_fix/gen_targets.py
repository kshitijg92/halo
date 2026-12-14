"""V3T step 3b (GPU, PREPARED; the coordinator launches it): base Qwen3-8B's own greedy outputs on the V3T rehearsal candidates.

Adapted from assay_lab/regress/tooluse/gen_tooluse.py (hashed under A5; not modified). Differences, all because this job makes training
targets rather than an evaluation:
  - base model only (/vol/qwen3-8b, Qwen/Qwen3-8B @ b968826d...): no adapters, so no gen_regress import, no adapter checks, no unload;
  - items = tooluse_fix/candidates/v3t_candidates.jsonl, pinned by --items-sha (fatal) and --prompts-sha (recorded, not fatal, as in A5;
    the container's transformers is authoritative); per item the container prompt's sha256 is compared with the local render
    (candidates/v3t_prompt_index.jsonl) and stored as prompt_matches_local (a cross-check; not a drop rule);
  - the container's prompt text is saved per row (prompt_text), so Phase 2 builds each training row from the prompt the target was
    generated under (the local 4.57.3 render is kept as a cross-check only);
  - every generated token id is saved (gen_ids, up to and excluding the first eos; eos_id separately), so Phase 2 can prove that the
    training tokens equal prompt ids + generated ids + <|im_end|>;
  - batches are planned by a token budget (plan_batches: call items first, then irrelevance items, each group sorted by prompt length
    descending, then id; batch size = min(MAX_BATCH, TOKEN_BUDGET // (longest prompt in the batch + MAX_NEW))), because these prompts are
    longer than BFCL's; A5 ran 100 x (996 + 512) = 150.8k tokens per batch on the same H100;
  - output is appended and flushed after EVERY batch (lab_v3's committer thread commits the volume every 90 s); --resume skips ids
    already written; a batch is started only if elapsed + 1.15 x (longest batch so far) <= --deadline-s, else the rest is recorded as
    skipped.
Same as A5: bf16, AutoModelForCausalLM (sdpa), left padding, tokenizer from the base dir, native Qwen3 template with tools,
enable_thinking=False, greedy (do_sample=False), eos = <|im_end|>, <|endoftext|>, MAX_NEW = 512, decode with skip_special_tokens=False up
to (not including) the first eos, <tool_call> tag round trip asserted before the model loads.
Usage: python -u -I -B gen_targets.py --items <jsonl> --items-sha <sha> --prompts-sha <sha> --index <jsonl> --out /vol/out/v3/tooluse_fix/targets
                                      [--deadline-s 2400] [--resume]"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

MP = "/vol/qwen3-8b"
MAX_NEW = 512
TOKEN_BUDGET = 150_000
MAX_BATCH = 128
THINK_OFF = "<think>\n\n</think>\n\n"


def plan_batches(items):
    """items: dicts with id, category, n_prompt. Deterministic; shared with render_local.py for the local plan and cost estimate."""
    plan = []
    for group in (False, True):
        g = sorted((it for it in items if (it["category"] == "irrelevance") == group), key=lambda it: (-it["n_prompt"], it["id"]))
        i = 0
        while i < len(g):
            size = max(1, min(MAX_BATCH, TOKEN_BUDGET // (g[i]["n_prompt"] + MAX_NEW)))
            plan.append([it["id"] for it in g[i:i + size]])
            i += size
    return plan


def log(*a):
    print(datetime.datetime.now().strftime("%H:%M:%S"), *a, flush=True)


def main(a):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    t_start = time.time()
    out = Path(a.out)
    assert "final" not in str(out) and "/sealed/" not in str(out), out
    tdir = out / "base"
    tfile = tdir / "targets.jsonl"
    done = set()
    if tfile.exists():
        for x in tfile.read_text().splitlines():
            try:
                done.add(json.loads(x)["id"])
            except ValueError:  # a torn last line from an interrupted run is ignored (that item is generated again)
                pass
        if done and not a.resume:
            raise SystemExit(f"refusing to overwrite existing targets in {tfile} ({len(done)} rows); pass --resume to continue")
    tdir.mkdir(parents=True, exist_ok=True)
    val = {"items": a.items, "deadline_s": a.deadline_s, "max_new_tokens": MAX_NEW, "token_budget": TOKEN_BUDGET, "max_batch": MAX_BATCH,
           "decoding": "greedy (do_sample=False), bf16, native Qwen3 template with tools, enable_thinking=False, base model only",
           "versions": {"torch": str(torch.__version__), "transformers": str(transformers.__version__)},
           "start": datetime.datetime.now().astimezone().isoformat(), "resumed_with_done": len(done)}
    vpath = out / ("validity.json" if not done else f"validity_resume_{int(t_start)}.json")

    def save_val():
        vpath.write_text(json.dumps(val, indent=1))

    b = Path(a.items).read_bytes()
    assert hashlib.sha256(b).hexdigest() == a.items_sha, "items sha256"
    items = [json.loads(x) for x in b.decode().splitlines() if x.strip()]
    assert len(items) == len({it["id"] for it in items})
    index = {r["id"]: r for r in (json.loads(x) for x in Path(a.index).read_text().splitlines() if x.strip())}
    assert set(index) == {it["id"] for it in items}, "prompt index does not cover the items"
    val.update(items_sha256=a.items_sha, n_items=len(items))

    tok = AutoTokenizer.from_pretrained(MP)
    tok.padding_side = "left"
    tok.pad_token = tok.pad_token or tok.eos_token
    eos_ids = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    val["eos_ids"], val["pad_token_id"] = eos_ids, tok.pad_token_id
    val["tokenizer_sha256"] = {f: hashlib.sha256((Path(MP) / f).read_bytes()).hexdigest() for f in ("tokenizer.json", "tokenizer_config.json")}
    probe_call = '<tool_call>\n{"name": "f", "arguments": {"x": 1}}\n</tool_call>'
    ids = tok(probe_call, add_special_tokens=False)["input_ids"]
    rt = {k: tok.decode(ids, skip_special_tokens=k) for k in (False, True)}
    val["tool_call_roundtrip"] = {str(k): v == probe_call for k, v in rt.items()}
    assert rt[False] == probe_call, "tool_call tags do not survive tokenize/decode"

    data, bad_suffix, mism = {}, 0, []
    for it in items:
        text = tok.apply_chat_template(it["messages"], tools=it["functions"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        bad_suffix += not (text.endswith("<|im_start|>assistant\n" + THINK_OFF) and "<tools>" in text
                           and all(f["name"] in text for f in it["functions"]))
        psha = hashlib.sha256(text.encode()).hexdigest()
        it["text"], it["prompt_sha256"] = text, psha
        it["prompt_matches_local"] = psha == index[it["id"]]["prompt_sha256"]
        if not it["prompt_matches_local"]:
            mism.append(it["id"])
        it["n_prompt"] = len(tok(text, add_special_tokens=False)["input_ids"])
        data[it["id"]] = it
    plan = plan_batches(items)
    psha_all = hashlib.sha256("".join(data[i]["text"] for i in sorted(data)).encode()).hexdigest()
    val.update(render_bad=bad_suffix, prompts_sha256=psha_all, prompts_sha256_expected=a.prompts_sha,
               prompts_sha256_match=(psha_all == a.prompts_sha), prompt_mismatch_vs_local=len(mism), prompt_mismatch_ids=mism[:50],
               batch_plan_sha256=hashlib.sha256(json.dumps(plan).encode()).hexdigest(), n_batches=len(plan),
               batch_sizes=[len(p) for p in plan], max_prompt_tokens=max(it["n_prompt"] for it in items))
    assert bad_suffix == 0, "template render check failed"
    save_val()
    log("prompts rendered", len(items), "max_prompt", val["max_prompt_tokens"], "batches", len(plan), "sha match", val["prompts_sha256_match"],
        "local mismatches", len(mism))

    model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16, device_map={"": 0}, low_cpu_mem_usage=True).eval()
    val["attn_implementation"] = getattr(model.config, "_attn_implementation", None)
    val["load_s"] = round(time.time() - t_start, 1)
    save_val()
    gc = GenerationConfig(max_new_tokens=MAX_NEW, do_sample=False, eos_token_id=eos_ids, pad_token_id=tok.pad_token_id)
    longest, n_rows, skipped, peak = 0.0, 0, [], 0
    with open(tfile, "a") as f:
        for bi, bids in enumerate(plan):
            todo = [i for i in bids if i not in done]
            if not todo:
                continue
            if time.time() - t_start + 1.15 * longest > a.deadline_s:
                skipped += todo
                continue
            enc = tok([data[i]["text"] for i in todo], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            torch.cuda.reset_peak_memory_stats()
            tb = time.time()
            with torch.inference_mode():
                g = model.generate(**enc, generation_config=gc)
            peak = max(peak, torch.cuda.max_memory_reserved())
            for k, i in enumerate(todo):
                new = g[k, enc["input_ids"].shape[1]:].tolist()
                cut, n_new, finish, eos = len(new), len(new), "length", None
                for q, t in enumerate(new):
                    if t in eos_ids:
                        cut, n_new, finish, eos = q, q + 1, "eos", t
                        break
                f.write(json.dumps({"id": i, "category": data[i]["category"], "raw": tok.decode(new[:cut], skip_special_tokens=False),
                                    "gen_ids": new[:cut], "eos_id": eos, "finish": finish, "new_tokens": n_new, "n_prompt": data[i]["n_prompt"],
                                    "prompt_sha256": data[i]["prompt_sha256"], "prompt_matches_local": data[i]["prompt_matches_local"],
                                    "prompt_text": data[i]["text"],
                                    "batch": bi, "batch_size": len(todo)}, ensure_ascii=False) + "\n")
                n_rows += 1
            f.flush()
            os.fsync(f.fileno())
            dt = time.time() - tb
            longest = max(longest, dt)
            log(f"batch {bi + 1}/{len(plan)} size {len(todo)} steps {g.shape[1] - enc['input_ids'].shape[1]} {dt:.1f}s "
                f"peak_reserved {torch.cuda.max_memory_reserved() / 2**30:.1f}GiB rows {n_rows}")
            del g, enc
            torch.cuda.empty_cache()
    val.update(rows_written=n_rows, skipped_by_deadline=len(skipped), skipped_ids=skipped[:100], peak_reserved_GiB=round(peak / 2**30, 2),
               total_s=round(time.time() - t_start, 1), end=datetime.datetime.now().astimezone().isoformat())
    save_val()
    log("DONE", json.dumps({k: val[k] for k in ("rows_written", "skipped_by_deadline", "peak_reserved_GiB", "total_s")}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--items-sha", required=True)
    ap.add_argument("--prompts-sha", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--deadline-s", type=int, default=2400)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    assert "final" not in " ".join(sys.argv) and "/sealed/" not in " ".join(sys.argv)
    main(args)
