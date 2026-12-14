"""Base Qwen3-8B (no adapter) rollouts in the SPEC v0.2 Cell Painting environment, per assay_lab/eval/PREREG_BASE_MEASUREMENT_2026-12-03.md.
DEV and TRAIN only: the runner refuses any case file or case id of the final split.

Model: local Qwen3-8B weights, FP8 on load (fp8_patch.py; bf16 does not fit the 16 GiB GPU under the ~13 GB cap; see BASE_RUN_NOTE.md).
Prompts: exactly AssayLabEnv.reset() (= menu.first_prompt with the case's public description) as the single user message, then each
observation as the next user message; the assistant history holds the VISIBLE reply only.
Budgets:  A = thinking off (enable_thinking=False), greedy, 400 new tokens per turn.
          B = thinking on, 2,048 new tokens per turn incl. thinking, temperature 0.6, top_p 0.95, top_k 20, torch seed 20261203 (set once per
              phase; batched sampling, so draws depend on the deterministic batch order). Only the text after </think> is parsed; a turn whose
              thinking never closes is a truncated turn (no action). Thinking text is stored (open-weight model) but never scored or analysed;
              only its tokens are counted.
Parser (identical for A and B; parse_action): strip <think>...</think> blocks; scan the text for complete JSON objects (raw_decode at each
'{'); take the FIRST object with an "action" key; an object with a "verdict" key and no "action" key is read as a verdict. Otherwise no
action (the env records an invalid action, or no answer in the free verdict turn). For every turn the record also stores whether the frozen
menu.parse_reply would have returned the same object.
Batching: step-synchronous per turn over all live episodes, grouped by prompt length under a GPU-memory budget (KV ~147 KB/token + prefill
activations ~80 KB/token on top of ~8.8 GiB of FP8 weights); the budget shrinks if reserved memory exceeds the cap. Peak memory is logged.
Output: runs/base_dev/<phase>/<case_id>.json per episode (resumable: finished episodes are skipped).
Usage: python -I run_base.py <smoke_A|smoke_B|A|B> [--pairs N]"""
import argparse, datetime, hashlib, json, re, sys, time
from collections import defaultdict
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import menu as M
from env import AssayLabEnv
from plog import log
from fp8_patch import load_fp8

CP = Path(__file__).resolve().parents[1]
OUT = CP / "runs/base_dev"
KV_PER_TOK = 2 * 36 * 8 * 128 * 2          # bytes (bf16 K and V, 36 layers, 8 KV heads, head_dim 128)
ACT_PER_TOK = 80_000                        # bytes, prefill activations (measured ~76 KB/token)
BUDGET_BYTES = 3.0 * 2**30                  # on top of the weights: target <= ~11.8 GiB allocated, <= ~12.3 GiB reserved
RESERVED_CAP = 12.3 * 2**30
SEED_B = 20261203
SUBSET_SALT = "cp-base-B-2026-12-03|"
PHASES = {
    "smoke_A": dict(split="train", think=False, max_new=400),
    "smoke_B": dict(split="train", think=True, max_new=2048),
    "A": dict(split="dev", think=False, max_new=400),
    "B": dict(split="dev", think=True, max_new=2048),
}
_DEC = json.JSONDecoder()


def parse_action(text):
    s = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    i = s.find("{")
    while i != -1:
        try:
            o, end = _DEC.raw_decode(s, i)
        except ValueError:
            i = s.find("{", i + 1)
            continue
        if isinstance(o, dict):
            if "action" in o:
                return o
            if "verdict" in o:
                return dict(o, action="verdict")
        i = s.find("{", end)
    return None


def subset_B():
    """48-pair stratified subset: per failure mode the 12 lowest sha256(SUBSET_SALT + pair_id); ordered so the first 24 (6 lowest per FM)
    come first. Written to runs/base_dev/subset_B.json before any B episode."""
    hid = [json.loads(l) for l in open(CP / "cases/dev_hidden.jsonl")]
    fm = {h["pair_id"]: h["fm"] for h in hid}
    by = defaultdict(list)
    for p, f in fm.items():
        by[f].append((hashlib.sha256((SUBSET_SALT + p).encode()).hexdigest(), p))
    ranked = {f: [p for _, p in sorted(v)][:12] for f, v in sorted(by.items())}
    first24 = [p for f in sorted(ranked) for p in ranked[f][:6]]
    rest24 = [p for f in sorted(ranked) for p in ranked[f][6:12]]
    return {"rule": f"per FM the 12 lowest sha256('{SUBSET_SALT}' + pair_id); first 24 = the 6 lowest per FM", "per_fm": ranked,
            "order": first24 + rest24, "first24": first24}


class Episode:
    def __init__(self, split, cid):
        assert split in ("train", "dev") and not cid.startswith("final"), cid
        self.cid = cid
        self.env = AssayLabEnv(cases_path=str(CP / f"cases/{split}_public.jsonl"), hidden_path=str(CP / f"cases/{split}_hidden.jsonl"))
        self.msgs = [{"role": "user", "content": self.env.reset(cid)}]
        self.turns, self.done = [], False


def gen_batch(tok, model, eps, think, max_new, think_end_id):
    texts = [tok.apply_chat_template(e.msgs, tokenize=False, add_generation_prompt=True, enable_thinking=think) for e in eps]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    from transformers import GenerationConfig
    eos_ids = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    if think:
        gc = GenerationConfig(max_new_tokens=max_new, do_sample=True, temperature=0.6, top_p=0.95, top_k=20, eos_token_id=eos_ids, pad_token_id=tok.pad_token_id)
    else:
        gc = GenerationConfig(max_new_tokens=max_new, do_sample=False, eos_token_id=eos_ids, pad_token_id=tok.pad_token_id)
    with torch.no_grad():
        out = model.generate(**enc, generation_config=gc)
    plen = enc["input_ids"].shape[1]
    res = []
    eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    for i in range(len(eps)):
        g = out[i, plen:].tolist()
        n = 0
        stop = "length"
        for t in g:
            n += 1
            if t in eos:
                stop = "eos"
                break
        g = g[:n]
        raw = tok.decode(g, skip_special_tokens=True)
        rec = {"prompt_tokens": int(enc["attention_mask"][i].sum()), "new_tokens": n, "stop": stop, "raw": raw}
        if think:
            if think_end_id in g:
                k = g.index(think_end_id) + 1
                rec.update(think_tokens=k, think_closed=True, visible=tok.decode(g[k:], skip_special_tokens=True).strip())
            elif "<think>" in raw:
                rec.update(think_tokens=n, think_closed=False, visible="")
            else:
                rec.update(think_tokens=0, think_closed=None, visible=raw.strip())
        else:
            rec.update(think_tokens=0, think_closed=None, visible=raw.strip())
        res.append(rec)
    return res


def est_bytes(n, maxlen, max_new):
    return n * ((maxlen + max_new) * KV_PER_TOK + maxlen * ACT_PER_TOK)


def run(phase, case_ids, split, think, max_new):
    outdir = OUT / phase
    outdir.mkdir(parents=True, exist_ok=True)
    todo = [c for c in case_ids if not (outdir / f"{c}.json").exists()]
    log(f"base_{phase}", "start", f"{len(todo)} of {len(case_ids)} episodes to run; think={think} max_new={max_new}")
    if not todo:
        return
    tok, model = load_fp8()
    think_end_id = tok.convert_tokens_to_ids("</think>")
    if think:
        torch.manual_seed(SEED_B)
    eps = [Episode(split, c) for c in todo]
    budget = BUDGET_BYTES
    peak_alloc = peak_res = 0
    t0 = time.time(); last_log = t0; n_done = 0; n_calls = 0
    turn = 0
    while any(not e.done for e in eps):
        turn += 1
        live = [e for e in eps if not e.done]
        lens = {e.cid: len(tok.apply_chat_template(e.msgs, tokenize=True, add_generation_prompt=True, enable_thinking=think)) for e in live}
        live.sort(key=lambda e: -lens[e.cid])
        i = 0
        while i < len(live):
            n = 1
            while i + n < len(live) and est_bytes(n + 1, lens[live[i].cid], max_new) <= budget:
                n += 1
            batch = live[i:i + n]; i += n
            torch.cuda.reset_peak_memory_stats()
            res = gen_batch(tok, model, batch, think, max_new, think_end_id)
            n_calls += 1
            pa, pr = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
            peak_alloc, peak_res = max(peak_alloc, pa), max(peak_res, pr)
            if pr > RESERVED_CAP:
                budget *= 0.85
            torch.cuda.empty_cache()
            for e, r in zip(batch, res):
                act = parse_action(r["visible"])
                old = M.parse_reply(r["visible"])
                r.update(action=act, parse_reply_agrees=(old == act), parsed=act is not None, batch_size=len(batch), turn=turn)
                obs, done, info = e.env.step(act)
                r["observation"] = obs; r["invalid"] = bool(info.get("invalid")) if isinstance(info, dict) else None
                e.turns.append(r)
                if done:
                    e.done = True
                else:
                    e.msgs += [{"role": "assistant", "content": r["visible"]}, {"role": "user", "content": obs}]
                if e.done:
                    sc = e.env.score()
                    rec = {"phase": phase, "case_id": e.cid, "split": split, "model": "Qwen3-8B base (local weights), FP8 on load (fp8_patch.py), no adapter",
                           "think": think, "max_new_tokens_per_turn": max_new, "sampler": ({"temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": SEED_B}
                                                                                          if think else "greedy"),
                           "turns": e.turns, "trajectory": e.env.trajectory, "score": sc,
                           "new_tokens": sum(t["new_tokens"] for t in e.turns), "think_tokens": sum(t["think_tokens"] for t in e.turns),
                           "time": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
                    (outdir / f"{e.cid}.json").write_text(json.dumps(rec, indent=1, default=str))
                    n_done += 1
            el = time.time() - t0
            print(f"{phase} turn {turn} call {n_calls} bs {len(batch)} maxlen {lens[batch[0].cid]} done {n_done}/{len(eps)} {el / 60:.1f}m "
                  f"peak_alloc {pa / 2**30:.2f} peak_res {pr / 2**30:.2f} GiB budget {budget / 2**30:.2f}", flush=True)
            if time.time() - last_log > 1500:
                log(f"base_{phase}", "heartbeat", f"turn {turn}, {n_done}/{len(eps)} episodes done, {el / 60:.1f} min, peak reserved {peak_res / 2**30:.2f} GiB")
                last_log = time.time()
    el = time.time() - t0
    (outdir / "_run_meta.json").write_text(json.dumps({"phase": phase, "episodes": len(eps), "minutes": round(el / 60, 1), "calls": n_calls,
                                                       "peak_allocated_GiB": round(peak_alloc / 2**30, 2), "peak_reserved_GiB": round(peak_res / 2**30, 2),
                                                       "final_budget_GiB": round(budget / 2**30, 2)}, indent=1))
    log(f"base_{phase}", "end", f"{n_done} episodes in {el / 60:.1f} min; peak allocated {peak_alloc / 2**30:.2f} GiB, reserved {peak_res / 2**30:.2f} GiB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=list(PHASES)); ap.add_argument("--pairs", type=int, default=None)
    a = ap.parse_args()
    cfg = PHASES[a.phase]
    hid = [json.loads(l) for l in open(CP / f"cases/{cfg['split']}_hidden.jsonl")]
    by_pair = defaultdict(list)
    for h in hid:
        by_pair[h["pair_id"]].append(h["case_id"])
    if a.phase.startswith("smoke"):
        pairs = sorted(by_pair)[:2]
    elif a.phase == "A":
        pairs = sorted(by_pair)
    else:
        sb = OUT / "subset_B.json"
        if not sb.exists():
            sb.parent.mkdir(parents=True, exist_ok=True); sb.write_text(json.dumps(subset_B(), indent=1))
        pairs = json.loads(sb.read_text())["order"]
    if a.pairs:
        pairs = pairs[:a.pairs]
    cases = [c for p in pairs for c in sorted(by_pair[p])]
    assert all(not c.startswith("final") for c in cases)
    run(a.phase, cases, cfg["split"], cfg["think"], cfg["max_new"])


if __name__ == "__main__":
    main()
