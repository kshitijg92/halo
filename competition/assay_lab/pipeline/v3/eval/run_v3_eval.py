"""V3 evaluation runner (W8). Model rollouts on V3 episode files through the family adapters (v3/envs/) and the EXISTING eval loops,
scored strict per episode by the frozen scorers, with cluster ids for the cluster bootstrap. Used by the train-fit probe, W7's open held-out
sets and the base / JM / V3 comparisons. Never touches final or sealed files (asserted; the V3 path guard is installed).

Per family (budget A everywhere: thinking off, greedy):
  growth : overnight_assay/growth_stage0/model_dev.run_batch (frozen loop) with run_growth_base.make_generate (chat.jinja, 128 new tokens,
           memory-budgeted batching) -- exactly what run_growth_eval.py runs.
  cp     : assay_lab/cellpainting/code/run_base.run (frozen loop + gen_batch: Qwen3 template, enable_thinking=False, 400 new tokens) with only
           the hooks run_cp_eval.py also replaces (Episode -> V3 episode on the frozen env with data root v3/cp/work, load_fp8 -> loader,
           OUT, memory budget) plus log -> the output dir (run_base.log would append to cellpainting/progress.jsonl).
  v2/kill: assay_lab/modal/eval_v2sft.run_split (the V2-SFT loop: chat.jinja, 400 new tokens, batch 40) with the family's frozen
           Env/parse_action/scorer (v2: engine.Env/score_trajectory; kill: kengine.KEnv/kscore).
Loader (GPU): assay_lab/eval/runner/loaders.load(bf16) and, with --adapter, a peft.PeftModel attached UNMERGED plus compat._compat(tok):
  the two loader changes of assay_lab/modal/unmerged.py, replicated here because unmerged.py executes its runner on import and only accepts
  run_growth_eval.py / run_cp_eval.py. --adapter LATEST:<dir> resolves to the highest checkpoint-* (as unmerged.py); a checkpoint path is
  used as given.
--generator scripted: no model weights, no GPU. The 'model' replays each episode's oracle actions through the SAME loops (growth: a scripted
  generate() for run_batch; cp: a scripted run_base.gen_batch that keeps its apply_chat_template call, torch.cuda memory calls stubbed;
  v2/kill: the real tokenizer + a scripted model.generate returning tokenize(oracle reply) + <|im_end|>). Every episode must score strict.
Output (--out DIR): <label>__<family>__<file stem>.jsonl (one record per episode: episode_id, case_id, pair_key, family, split, render,
  cluster, claim_type, gold verdict, predicted verdict, strict, verdict_accuracy, invalid_actions, n_turns, turns) and
  <label>__<family>__<file stem>.summary.json (strict / verdict / per-class recall / invalid rate, clusters, cluster-bootstrap 95% interval).
Usage: python -I -B run_v3_eval.py --episodes FILE --family growth|cp|v2|kill|all --out DIR --label L --model DIR [--adapter DIR|LATEST:DIR]
       [--generator hf|scripted] [--limit N] [--shard K/N] [--mem-budget-gib 40 --reserved-cap-gib 70] [--cp-data-root DIR]"""
import sys
sys.dont_write_bytecode = True
V3 = "/workspace/participant/halo-assay-investigator/assay_lab/v3"
sys.path.insert(0, V3)
import guard  # noqa: E402
guard.install()
sys.path.insert(0, V3 + "/envs")
import _common as C  # noqa: E402

import argparse  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

FAMILIES = ("growth", "cp", "v2", "kill")
RUNNER = C.LAB / "eval/runner"
MODAL = C.LAB / "modal"
MAX_NEW = {"growth": 128, "cp": 400, "v2": 400, "kill": 400}
BOOT_B, BOOT_SEED = 2000, 20261204


def latest(arg):
    """'LATEST:<dir>' -> the highest checkpoint-* holding an adapter (as unmerged.py); 'SELECTED:<json>' -> the checkpoint
    select_ckpt_v3.py chose; anything else is used as given."""
    if arg and arg.startswith("SELECTED:"):
        sel = json.loads(Path(arg[9:]).read_text())
        print("SELECTED_ADAPTER", sel["checkpoint"], sel.get("reason"), flush=True)
        return sel["checkpoint"]
    if not arg or not arg.startswith("LATEST:"):
        return arg
    root = Path(arg[7:])
    cks = sorted((p for p in root.glob("checkpoint-*") if (p / "adapter_model.safetensors").is_file()), key=lambda p: int(p.name.split("-")[-1]))
    assert cks, f"no adapter checkpoint under {root}"
    print("RESOLVED_ADAPTER", cks[-1], flush=True)
    return str(cks[-1])


def stub_fp8():
    """run_base / run_growth_base import fp8_patch at module level; only the fp8 path uses it (same stub as modal/unmerged.py)."""
    for p in (str(C.CP_CODE), str(RUNNER), str(MODAL), str(C.LAB / "eval/growth_base")):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        import fp8_patch  # noqa: F401
    except Exception as e:  # noqa: BLE001
        print("fp8_patch stubbed:", repr(e)[:200], flush=True)
        stub = types.ModuleType("fp8_patch")
        stub.load_fp8 = stub.patch = lambda *a, **k: (_ for _ in ()).throw(SystemExit("fp8 path unavailable"))
        sys.modules["fp8_patch"] = stub


def load_hf(model_dir, adapter, tokenizer_dir=None):
    """loaders.load(bf16) + unmerged PeftModel + compat._compat: modal/unmerged.py's load(), replicated."""
    stub_fp8()
    C.check_pins("assay_lab/eval/runner/loaders.py", "assay_lab/modal/compat.py")
    import loaders
    from compat import _compat
    tok, model = loaders.load("bf16", model_dir, None, tokenizer_dir)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False).eval()
        print("UNMERGED_ADAPTER", adapter, flush=True)
    import transformers
    print("LOADED", model_dir, "adapter", adapter, "transformers", transformers.__version__, flush=True)
    return _compat(tok), model


def load_tok_only(model_dir):
    """Scripted mode: loaders.load's tokenizer setup (padding left) + compat._compat, as load_hf, without weights."""
    from transformers import AutoTokenizer
    if str(MODAL) not in sys.path:
        sys.path.insert(0, str(MODAL))
    C.check_pins("assay_lab/modal/compat.py")
    from compat import _compat
    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.padding_side = "left"
    return _compat(tok)


def oracle_targets(A, ep):
    st, _ = A.decision_states(ep)
    return [s["target"] for s in st]


def waves(eps):
    """Split into groups with unique case_ids (the two renders of a held-out case share its case_id): episode -> wave k, where k is the
    number of earlier episodes with the same case_id, so a file holding every case twice runs as 2 full-size waves; file order kept."""
    out, seen = [], {}
    for ep in eps:
        cid = ep["public"]["case_id"]
        k = seen.get(cid, 0)
        seen[cid] = k + 1
        if k == len(out):
            out.append([])
        out[k].append(ep)
    return out


# ---------------- per-family runs -> {case_id: (score dict, turns)} ----------------
def run_growth(eps, a, tok, model, log):
    A = importlib.import_module("growth_adapter")
    if a.generator == "scripted":
        tok.chat_template = C.CHAT_JINJA.read_text()  # as make_generate does (cfg["template"])
        base = A.scripted_generator(eps)
        expect = {C.chat_jinja_render(s["eval_messages"], add_generation_prompt=True) for ep in eps for s in A.decision_states(ep)[0]}

        def gen(batch):  # make_generate's render call; the oracle reply only if the rendered prompt is the expected eval prompt
            texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch]
            return [base([m])[0] if t in expect else "" for m, t in zip(batch, texts)]
    else:
        stub_fp8()
        C.check_pins("assay_lab/eval/growth_base/run_growth_base.py")
        import run_growth_base as R
        R.log = log
        R.RESERVED_CAP = a.reserved_cap_gib * 2**30
        glog, state = [], {"budget": a.mem_budget_gib * 2**30, "peak_reserved": 0, "peak_alloc": 0, "calls": 0}
        gen = R.make_generate(tok, model, R.BUDGETS["A"], glog, state)
    recs = A.rollout(eps, gen)
    out = {}
    for r in recs:
        last = r["turns"][-1]["raw"] if r["turns"] else ""
        try:
            pv = json.loads(last).get("verdict")
        except (ValueError, AttributeError):
            pv = None
        out[r["case_id"]] = ({"strict": bool(r["strict"]), "verdict_accuracy": bool(r["verdict_accuracy"]), "verdict": pv,
                              "invalid_actions": r["invalid_actions"], "cost": r["cost"]}, r["turns"])
    return out


def run_cp(eps, a, tok, model, log, outdir, phase):
    A = importlib.import_module("cp_adapter")
    stub_fp8()
    C.check_pins("assay_lab/cellpainting/code/run_base.py")
    import run_base as RB
    by = {ep["public"]["case_id"]: ep for ep in eps}

    class V3Episode:
        def __init__(self, split, cid):
            assert not cid.startswith("final"), cid
            self.cid = cid
            self.env = A.new_env(by[cid], a.cp_data_root)
            self.msgs = [{"role": "user", "content": self.env.reset(cid)}]
            self.turns, self.done = [], False
    RB.Episode, RB.OUT, RB.log = V3Episode, Path(outdir), log
    RB.load_fp8 = lambda: (tok, model)
    RB.BUDGET_BYTES, RB.RESERVED_CAP = a.mem_budget_gib * 2**30, a.reserved_cap_gib * 2**30
    if a.generator == "scripted":
        tgt = {cid: oracle_targets(A, ep) for cid, ep in by.items()}
        W3 = C.w3_render()
        expect = {W3.row_of(s["eval_messages"], s["target"])[1] for ep in eps for s in A.decision_states(ep, a.cp_data_root)[0]}

        def gen_batch(tok_, model_, eps_, think, max_new, think_end_id):
            texts = [tok_.apply_chat_template(e.msgs, tokenize=False, add_generation_prompt=True, enable_thinking=think) for e in eps_]
            res = []
            for e, tx in zip(eps_, texts):
                k = len(e.turns)
                t = tgt[e.cid][k] if k < len(tgt[e.cid]) and tx in expect else ""  # wrong template -> no oracle reply
                res.append({"prompt_tokens": len(tok_(tx, add_special_tokens=False)["input_ids"]), "new_tokens": 0, "stop": "eos", "raw": t,
                            "think_tokens": 0, "think_closed": None, "visible": t.strip()})
            return res
        RB.gen_batch = gen_batch
        RB.torch = types.SimpleNamespace(manual_seed=lambda *x: None, cuda=types.SimpleNamespace(
            reset_peak_memory_stats=lambda *x: None, max_memory_allocated=lambda *x: 0, max_memory_reserved=lambda *x: 0, empty_cache=lambda: None))
    pdir = Path(outdir) / phase
    RB.run(phase, list(by), "v3", False, MAX_NEW["cp"])
    out = {}
    for cid in by:
        rec = json.loads((pdir / f"{cid}.json").read_text())
        sc = rec["score"]
        out[cid] = ({"strict": sc["strict"] == 1, "verdict_accuracy": sc["verdict_accuracy"] == 1, "verdict": sc.get("verdict"),
                     "invalid_actions": sc.get("n_invalid"), "cost": sc.get("cost"), "no_verdict": sc.get("no_verdict")}, rec["turns"])
    return out


def run_engine(fam, eps, a, tok, model, outdir, split_name):
    A = importlib.import_module(f"{fam}_adapter")
    import torch
    if str(MODAL) not in sys.path:
        sys.path.insert(0, str(MODAL))
    C.check_pins("assay_lab/modal/eval_v2sft.py")
    import eval_v2sft as EV
    by = {ep["public"]["case_id"]: ep for ep in eps}
    chat = C.CHAT_JINJA.read_text()
    eos = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    run_tok, run_model = tok, model
    if a.generator == "scripted":
        expect = {}
        for ep in eps:
            st, _ = A.decision_states(ep)
            for s in st:
                expect[C.chat_jinja_render(s["eval_messages"], add_generation_prompt=True)] = s["target"]
        last = {}

        class Enc(dict):
            def to(self, *_a, **_k):
                return self

        class TokRec:
            pad_token_id = tok.pad_token_id

            def apply_chat_template(self, msgs, **k):
                return tok.apply_chat_template(msgs, **k)

            def __call__(self, texts, **k):
                last["texts"] = texts
                return Enc(tok(texts, **k))

            def convert_tokens_to_ids(self, x):
                return tok.convert_tokens_to_ids(x)

            def decode(self, ids, **k):
                return tok.decode(ids, **k)

        class Scripted:
            def generate(self, input_ids=None, attention_mask=None, **k):
                outs = [(tok(expect[tx], add_special_tokens=False)["input_ids"] if tx in expect else []) + [eos[0]] for tx in last["texts"]]
                n = max(len(o) for o in outs)
                new_t = torch.tensor([o + [tok.pad_token_id] * (n - len(o)) for o in outs], dtype=input_ids.dtype)
                return torch.cat([input_ids, new_t], dim=1)
        run_tok, run_model = TokRec(), Scripted()
        if not torch.cuda.is_available():
            torch.cuda.get_device_name = lambda *x: "cpu (scripted)"
    ns = types.SimpleNamespace(batch=a.batch, max_new=MAX_NEW[fam], out_dir=str(outdir))
    EV.run_split(ns, run_tok, run_model, chat, eos, a.adapter, 0.0, split_name, {c: by[c]["public"] for c in by}, {c: by[c]["hidden"] for c in by},
                 list(by), lambda c: A.table(by[c]), A.Env, A.parse_action, A.score_fn)
    res = json.loads((Path(outdir) / f"eval_{split_name}.json").read_text())
    out = {}
    for r in res["records"]:
        sc = r["score"]
        out[r["case_id"]] = ({"strict": sc["strict"] == 1, "verdict_accuracy": sc["verdict_accuracy"] == 1, "verdict": sc.get("verdict"),
                              "invalid_actions": sum(t["invalid"] for t in r["turns"]), "no_verdict": sc.get("no_verdict"),
                              "rule_observed": sc.get("rule_observed")}, r["turns"])
    return out


# ---------------- summary ----------------
def cluster_boot(recs, B=BOOT_B, seed=BOOT_SEED):
    by = defaultdict(lambda: [0, 0])
    for r in recs:
        by[r["cluster"]][0] += r["strict"]
        by[r["cluster"]][1] += 1
    keys = sorted(by)
    rng = random.Random(seed)
    vals = []
    for _ in range(B):
        s = n = 0
        for _k in keys:
            c = by[keys[rng.randrange(len(keys))]]
            s += c[0]
            n += c[1]
        vals.append(s / n)
    vals.sort()
    return {"clusters": len(keys), "B": B, "seed": seed, "lo": round(vals[int(0.025 * B)], 4), "hi": round(vals[int(0.975 * B) - 1], 4)}


def summarize(recs):
    n = len(recs)
    c = Counter()
    per_class = defaultdict(lambda: [0, 0])
    per_type = defaultdict(lambda: [0, 0])
    per_render = defaultdict(lambda: [0, 0])
    per_set = defaultdict(lambda: [0, 0])
    for r in recs:
        per_render[str(r.get("render"))][0] += r["strict"]
        per_render[str(r.get("render"))][1] += 1
        per_set[str(r.get("heldout_set"))][0] += r["strict"]
        per_set[str(r.get("heldout_set"))][1] += 1
        c["strict"] += r["strict"]
        c["verdict_accuracy"] += r["verdict_accuracy"]
        c["episodes_with_invalid"] += bool(r["invalid_actions"])
        per_class[r["gold_verdict"]][0] += r["verdict_accuracy"]
        per_class[r["gold_verdict"]][1] += 1
        per_type[str(r["claim_type"])][0] += r["strict"]
        per_type[str(r["claim_type"])][1] += 1
    return {"n": n, "strict": c["strict"], "strict_rate": round(c["strict"] / n, 4) if n else None, "verdict_accuracy": c["verdict_accuracy"],
            "episodes_with_invalid_action": c["episodes_with_invalid"],
            "recall_per_class": {k: f"{v[0]}/{v[1]}" for k, v in sorted(per_class.items())},
            "strict_per_claim_type": {k: f"{v[0]}/{v[1]}" for k, v in sorted(per_type.items())},
            "strict_per_render": {k: f"{v[0]}/{v[1]}" for k, v in sorted(per_render.items())},
            "strict_per_heldout_set": {k: f"{v[0]}/{v[1]}" for k, v in sorted(per_set.items())},
            "cluster_bootstrap_strict_rate_95": cluster_boot(recs) if n else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--family", required=True, help="growth|cp|v2|kill, a comma list, or all (families present in the file)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--model", required=True, help="base model dir (scripted: any dir holding the Qwen3 tokenizer)")
    ap.add_argument("--adapter")
    ap.add_argument("--generator", choices=["hf", "scripted"], default="hf")
    ap.add_argument("--precision", choices=["bf16"], default="bf16")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--batch", type=int, default=40, help="v2/kill generate batch (eval_v2sft default 40)")
    ap.add_argument("--mem-budget-gib", type=float, default=40.0)
    ap.add_argument("--reserved-cap-gib", type=float, default=70.0)
    ap.add_argument("--cp-data-root", default=str(C.CP_WORK))
    ap.add_argument("--tokenizer")
    a = ap.parse_args()
    t0 = time.time()
    ep_path = Path(a.episodes).resolve()
    assert "final" not in str(ep_path) and "/sealed/" not in str(ep_path), "this runner never reads final or sealed files"
    a.adapter = latest(a.adapter)
    eps_all = C.load_jsonl(ep_path)
    present = [f for f in FAMILIES if any(e["family"] == f for e in eps_all)]
    fams = present if a.family == "all" else a.family.split(",")
    assert fams and all(f in present for f in fams), (fams, present)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = out / f"{a.label}__progress.jsonl"

    def log(*x):
        with open(logf, "a") as f:
            f.write(json.dumps([time.strftime("%Y-%m-%d %H:%M:%S"), *[str(y) for y in x]]) + "\n")
    if a.generator == "scripted":
        tok, model = load_tok_only(a.tokenizer or a.model), None
    else:
        tok, model = load_hf(a.model, a.adapter, a.tokenizer)
    load_s = round(time.time() - t0, 1)
    native_template = tok.chat_template
    k, n = (int(x) for x in a.shard.split("/"))
    for fam in fams:
        t1 = time.time()
        tok.chat_template = native_template  # growth's make_generate sets chat.jinja on the tokenizer; CP's gen_batch needs Qwen3's own
        eps = [e for e in eps_all if e["family"] == fam]
        eps = eps[k::n]
        eps = eps[:a.limit] if a.limit else eps
        stem = f"{a.label}__{fam}__{ep_path.stem}" + (f"__s{k}-{n}" if n > 1 else "")
        work = out / f"{stem}__work"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        results = {}
        for w, wave in enumerate(waves(eps)):
            if fam == "growth":
                results.update({(w, c): v for c, v in run_growth(wave, a, tok, model, log).items()})
            elif fam == "cp":
                results.update({(w, c): v for c, v in run_cp(wave, a, tok, model, log, work, f"wave{w}").items()})
            else:
                results.update({(w, c): v for c, v in run_engine(fam, wave, a, tok, model, work, f"{fam}_wave{w}").items()})
        recs = []
        for w, wave in enumerate(waves(eps)):
            for ep in wave:
                sc, turns = results[(w, ep["public"]["case_id"])]
                recs.append({"episode_id": ep["episode_id"], "case_id": ep["public"]["case_id"], "pair_key": ep.get("pair_key"), "family": fam,
                             "split": ep.get("split"), "render": ep.get("render"), "heldout_set": (ep.get("axes") or {}).get("heldout_set"),
                             "cluster": C.cluster_id(ep),
                             "claim_type": (ep.get("axes") or {}).get("claim_type"), "gold_verdict": ep["hidden"]["verdict"],
                             "pred_verdict": sc.get("verdict"), "strict": bool(sc["strict"]), "verdict_accuracy": bool(sc["verdict_accuracy"]),
                             "invalid_actions": sc.get("invalid_actions") or 0, "n_turns": len(turns), "score": sc, "turns": turns})
        with open(out / f"{stem}.jsonl", "w") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        summ = {"label": a.label, "family": fam, "episodes_file": str(ep_path), "episodes_sha256": C.file_sha(ep_path), "generator": a.generator,
                "model": a.model, "adapter": a.adapter, "budget": "A (thinking off, greedy)", "max_new_tokens": MAX_NEW[fam],
                "eval_loop": {"growth": "model_dev.run_batch + run_growth_base.make_generate", "cp": "run_base.run (+gen_batch)",
                              "v2": "eval_v2sft.run_split (engine)", "kill": "eval_v2sft.run_split (kengine)"}[fam],
                "shard": a.shard, "limit": a.limit, **summarize(recs), "load_s": load_s, "eval_s": round(time.time() - t1, 1),
                "adapters_sha256": {p.name: C.file_sha(p) for p in sorted(Path(V3, "envs").glob("*.py"))},
                "runner_sha256": C.file_sha(__file__), "date": subprocess.run(["date"], capture_output=True, text=True).stdout.strip()}
        (out / f"{stem}.summary.json").write_text(json.dumps(summ, indent=1))
        print("V3_EVAL_SUMMARY", json.dumps({k2: summ[k2] for k2 in ("label", "family", "n", "strict", "strict_rate", "verdict_accuracy",
                                                                     "episodes_with_invalid_action", "cluster_bootstrap_strict_rate_95")}), flush=True)


if __name__ == "__main__":
    main()
