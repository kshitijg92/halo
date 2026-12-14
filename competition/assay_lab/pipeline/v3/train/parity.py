"""G6 render parity (W8): every SFT row's context must be byte-equal (string AND token ids) to what that family's eval rollout loop builds for
the same episode, with a scripted generator replaying the oracle actions, and the rolled-out episode must score strict.

The REAL eval loops are driven (imported read-only, bytecode off; only their model/IO hooks are replaced):
  growth : overnight_assay/growth_stage0/model_dev.run_batch (the loop run_growth_eval.py -> run_growth_base.py drives; JM-R's G4 method).
           Scripted generate() renders each prompt exactly as run_growth_base.make_generate does (tok.chat_template = chat.jinja;
           apply_chat_template(m, tokenize=False, add_generation_prompt=True)) and returns the oracle reply.
  cp     : assay_lab/cellpainting/code/run_base.run (the loop run_cp_eval.py drives). Replaced hooks: Episode (V3 episode -> frozen env on
           v3/cp/work, W3's _env_for), load_fp8 (tokenizer only, no weights), gen_batch (keeps its apply_chat_template(e.msgs, tokenize=False,
           add_generation_prompt=True, enable_thinking=False) call, returns the oracle reply as raw/visible), OUT (-> train/work), log
           (-> list), torch.cuda memory calls (CPU stubs). Everything else (lens, batching, env stepping, records, env.score) is run_base's.
  v2/kill: assay_lab/modal/eval_v2sft.run_split (the V2-SFT runner loop), called with the V3 episodes (pub, hid, ids, load_table) and the
           family's frozen Env/parse_action/scorer (v2: engine.Env/score_trajectory; kill: kengine.KEnv/kscore). The tokenizer is the real
           Qwen3 tokenizer (its apply_chat_template and __call__ are recorded); the 'model' is scripted: generate() returns the prompt ids
           followed by tokenize(oracle reply) + <|im_end|>, so run_split's own decode/strip/parse_action produce the reply.
Per row checks (pre-dedup rows, i.e. every decision of every train episode):
  S  string: Halo's render of the row (chat.jinja via tok.apply_chat_template(row, tokenize=False)) == eval prompt + target + '<|im_end|>\\n'
     (multi-turn v2/kill rows: for every turn k, the row render starts with eval_prompt_k + target_k + '<|im_end|>\\n'); growth/cp also:
     the eval loop's message list equals the adapter's eval_messages.
  T  tokens: tok(row_render, add_special_tokens=False) starts with tok(eval_prompt_k, add_special_tokens=False) (the eval's own tokenisation),
     followed by tok(target_k + '<|im_end|>') ; Halo's loss marker (assistant_message_template) occurs exactly once per trained turn.
  R  the reply round-trips: decode(encode(target), skip_special_tokens=True).strip() == target (the eval's history holds the decoded reply).
  E  the scripted episode scores strict through the frozen scorer, and the eval loop asked for exactly n_decisions replies.
Run: ~/agentenv-posttraining-lab/.venv/bin/python -I -B parity.py [--families growth,cp,v2,kill] [--limit N]  -> train/PARITY.json"""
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
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

WORK = Path(V3) / "train/work"
TOK_SHA = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
QWEN3_TEMPLATE_SHA = "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8"


def load_tok():
    from transformers import AutoTokenizer
    assert C.file_sha(C.TOKDIR / "tokenizer.json") == TOK_SHA
    tok = AutoTokenizer.from_pretrained(str(C.TOKDIR))
    assert C.text_sha(tok.chat_template) == QWEN3_TEMPLATE_SHA
    return tok


class Checker:
    def __init__(self, tok, fam):
        self.tok, self.fam = tok, fam
        self.chat = C.CHAT_JINJA.read_text()
        self.marker = tok(C.GEN_PROMPT, add_special_tokens=False)["input_ids"]
        self.c = Counter()
        self.first_diff = None
        self.keys = set()  # row_key of every row checked (compared with the written rows file)

    def ids(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def halo_render(self, msgs):
        return self.tok.apply_chat_template(msgs, tokenize=False, chat_template=self.chat)

    def note(self, what, ep, k, a, b):
        if self.first_diff is None:
            i = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
            self.first_diff = {"check": what, "episode_id": ep["episode_id"], "decision": k, "at_char": i,
                               "eval_context": a[max(0, i - 80):i + 80], "train_context": b[max(0, i - 80):i + 80],
                               "len_eval": len(a), "len_train": len(b)}

    def row(self, ep, row_msgs, turns):
        """turns: [(k, eval_prompt_text, target)] in row order. Counts one row; returns True if every check passes."""
        self.keys.add(C.row_key(row_msgs))
        full = self.halo_render(row_msgs)
        fid = self.ids(full)
        ok_s = ok_t = ok_r = True
        pos = 0
        for k, ev, t in turns:
            want = ev + t + C.END
            if not full.startswith(want):
                ok_s = False
                self.note("string", ep, k, want, full[:len(want)])
            eid = self.ids(ev)
            tid = self.ids(t + "<|im_end|>")
            if fid[:len(eid)] != eid or fid[len(eid):len(eid) + len(tid)] != tid:
                ok_t = False
                self.note("tokens", ep, k, str(eid[-20:]), str(fid[max(0, len(eid) - 20):len(eid)]))
            if self.tok.decode(self.ids(t), skip_special_tokens=True).strip() != t:
                ok_r = False
                self.note("reply_roundtrip", ep, k, t, self.tok.decode(self.ids(t), skip_special_tokens=True))
            pos = len(eid)
        n_marker = sum(1 for i in range(len(fid)) if fid[i:i + len(self.marker)] == self.marker)
        ok_m = n_marker == len(turns)
        self.c["rows"] += 1
        self.c["turns"] += len(turns)
        self.c["string_equal"] += ok_s
        self.c["token_prefix_equal"] += ok_t
        self.c["reply_roundtrip"] += ok_r
        self.c["loss_marker_count_equals_trained_turns"] += ok_m
        self.c["max_row_tokens"] = max(self.c["max_row_tokens"], len(fid))
        del pos
        return ok_s and ok_t and ok_r and ok_m


# ---------------- growth ----------------
def parity_growth(eps, tok):
    A = importlib.import_module("growth_adapter")
    ck = Checker(tok, "growth")
    tok.chat_template = ck.chat          # = run_growth_base.make_generate
    tgt = {}
    rows_by = {}
    for ep in eps:
        rows = A.sft_rows(ep)
        rows_by[ep["public"]["case_id"]] = (ep, rows)
        st, _ = A.decision_states(ep)
        for s in st:
            tgt[(ep["public"]["case_id"], s["k"])] = s["target"]
    assert len(rows_by) == len(eps), "duplicate growth case_id in file"
    seen = {}

    def generate(batch):
        texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch]
        out = []
        for m, tx in zip(batch, texts):
            u = json.loads(m[1]["content"])
            key = (u["case"]["case_id"], len(u["observations"]))
            seen.setdefault(key[0], []).append((m, tx))
            out.append(tgt[key])
        return out
    recs = []
    for i in range(0, len(eps), 64):            # model_dev blocks (run_growth_eval passes everything in one call; batching is irrelevant here)
        recs += A.model_dev.run_batch([(e["public"], e["hidden"]) for e in eps[i:i + 64]], generate)
    by_rec = {r["case_id"]: r for r in recs}
    for cid, (ep, rows) in rows_by.items():
        calls = seen.get(cid, [])
        ck.c["episodes"] += 1
        ck.c["episodes_strict"] += bool(by_rec[cid]["strict"])
        ck.c["episodes_calls_equal_decisions"] += len(calls) == len(rows)
        for k, (line, row, meta) in enumerate(rows):
            m, tx = calls[k] if k < len(calls) else (None, "")
            same_msgs = m is not None and [x["role"] for x in m] == ["system", "user"] and m[0]["content"] == row["messages"][0]["content"] \
                and m[1]["content"] == row["messages"][1]["content"]
            ck.c["eval_messages_equal_row_messages"] += same_msgs
            if not same_msgs:
                ck.note("messages", ep, k, json.dumps(m)[:400] if m else "", json.dumps(row["messages"][:2])[:400])
            ck.row(ep, row["messages"], [(k, tx, row["messages"][2]["content"])])
    return ck


# ---------------- cp ----------------
def parity_cp(eps, tok):
    A = importlib.import_module("cp_adapter")
    ck = Checker(tok, "cp")
    for p in (str(C.CP_CODE), str(C.LAB / "eval/runner")):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        import fp8_patch  # noqa: F401
    except Exception as e:  # noqa: BLE001  (same stub as modal/unmerged.py; the fp8 path is never used)
        stub = types.ModuleType("fp8_patch")
        stub.load_fp8 = stub.patch = lambda *a, **k: (_ for _ in ()).throw(SystemExit(f"fp8 unavailable: {e!r}"))
        sys.modules["fp8_patch"] = stub
    C.check_pins("assay_lab/cellpainting/code/run_base.py")
    import run_base as RB
    by = {ep["public"]["case_id"]: ep for ep in eps}
    assert len(by) == len(eps), "duplicate CP case_id in file"
    tgt = {}
    for ep in eps:
        st, _ = A.decision_states(ep)
        tgt[ep["public"]["case_id"]] = [s["target"] for s in st]
    seen = {}

    class V3Episode:
        def __init__(self, split, cid):
            self.cid = cid
            self.env = A.new_env(by[cid])
            self.msgs = [{"role": "user", "content": self.env.reset(cid)}]
            self.turns, self.done = [], False

    def gen_batch(tok_, model, eps_, think, max_new, think_end_id):
        texts = [tok_.apply_chat_template(e.msgs, tokenize=False, add_generation_prompt=True, enable_thinking=think) for e in eps_]
        res = []
        for e, tx in zip(eps_, texts):
            k = len(e.turns)
            seen.setdefault(e.cid, []).append(([dict(m) for m in e.msgs], tx))
            t = tgt[e.cid][k] if k < len(tgt[e.cid]) else ""
            res.append({"prompt_tokens": len(tok_(tx, add_special_tokens=False)["input_ids"]), "new_tokens": 0, "stop": "eos", "raw": t,
                        "think_tokens": 0, "think_closed": None, "visible": t.strip()})
        return res

    cuda = types.SimpleNamespace(reset_peak_memory_stats=lambda *a: None, max_memory_allocated=lambda *a: 0,
                                 max_memory_reserved=lambda *a: 0, empty_cache=lambda: None)
    out = WORK / "parity_cp"
    shutil.rmtree(out, ignore_errors=True)
    logs = []
    RB.OUT, RB.log, RB.load_fp8, RB.Episode, RB.gen_batch = out, (lambda *a: logs.append(a)), (lambda: (tok, None)), V3Episode, gen_batch
    RB.torch = types.SimpleNamespace(cuda=cuda, manual_seed=lambda *a: None, no_grad=None)
    RB.run("v3_train_scripted", list(by), "v3tr", False, 400)
    for cid, ep in by.items():
        rec = json.loads((out / "v3_train_scripted" / f"{cid}.json").read_text())
        rows = A.sft_rows(ep)
        calls = seen.get(cid, [])
        st, _ = A.decision_states(ep)
        ck.c["episodes"] += 1
        ck.c["episodes_strict"] += rec["score"]["strict"] == 1
        ck.c["episodes_calls_equal_decisions"] += len(calls) == len(rows)
        for k, (line, row, meta) in enumerate(rows):
            m, tx = calls[k] if k < len(calls) else (None, "")
            same = m == st[k]["eval_messages"]
            ck.c["eval_messages_equal_adapter_messages"] += same
            if not same:
                ck.note("messages", ep, k, json.dumps(m)[:400], json.dumps(st[k]["eval_messages"])[:400])
            ck.row(ep, row["messages"], [(k, tx, row["messages"][-1]["content"])])
    ck.c["run_base_log_lines"] = len(logs)
    return ck


# ---------------- v2 / kill ----------------
def parity_engine(fam, eps, tok):
    A = importlib.import_module(f"{fam}_adapter")
    import torch
    ck = Checker(tok, fam)
    sys.path.insert(0, str(C.LAB / "modal"))
    C.check_pins("assay_lab/modal/eval_v2sft.py")
    import eval_v2sft as EV
    by = {ep["public"]["case_id"]: ep for ep in eps}
    assert len(by) == len(eps), f"duplicate {fam} case_id"
    expect = {}
    for ep in eps:
        st, _ = A.decision_states(ep)
        for s in st:
            expect[C.chat_jinja_render(s["eval_messages"], add_generation_prompt=True)] = (ep["public"]["case_id"], s["k"], s["target"])
    eos = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    seen = {}
    last = {}

    class Enc(dict):
        def to(self, *_a, **_k):
            return self

    class TokRec:
        """The real tokenizer; records the rendered prompts run_split asks for."""
        pad_token_id = tok.pad_token_id
        padding_side = "left"

        def apply_chat_template(self, msgs, **k):
            tx = tok.apply_chat_template(msgs, **k)
            hit = expect.get(tx)
            key = hit[0] if hit else "?"
            seen.setdefault(key, []).append(tx)
            return tx

        def __call__(self, texts, **k):
            tok.padding_side = "left"
            enc = tok(texts, **k)
            last["texts"] = texts
            return Enc(enc)

        def convert_tokens_to_ids(self, x):
            return tok.convert_tokens_to_ids(x)

        def decode(self, ids, **k):
            return tok.decode(ids, **k)

    class Scripted:
        def generate(self, input_ids=None, attention_mask=None, **k):
            outs = []
            for tx in last["texts"]:
                hit = expect.get(tx)
                new = (tok(hit[2], add_special_tokens=False)["input_ids"] if hit else []) + [eos[0]]
                outs.append(new)
            n = max(len(o) for o in outs)
            pad = tok.pad_token_id
            new_t = torch.tensor([o + [pad] * (n - len(o)) for o in outs], dtype=input_ids.dtype)
            return torch.cat([input_ids, new_t], dim=1)

    torch.cuda.get_device_name = lambda *a: "cpu (scripted parity run)"
    out = WORK / f"parity_{fam}"
    shutil.rmtree(out, ignore_errors=True)
    a = types.SimpleNamespace(batch=40, max_new=400, out_dir=str(out))
    pub = {c: by[c]["public"] for c in by}
    hid = {c: by[c]["hidden"] for c in by}
    EV.run_split(a, TokRec(), Scripted(), ck.chat, eos, None, 0.0, f"v3_{fam}_train_scripted", pub, hid, list(by), lambda c: A.table(by[c]),
                 A.Env, A.parse_action, A.score_fn)
    res = json.loads((out / f"eval_v3_{fam}_train_scripted.json").read_text())
    recs = {r["case_id"]: r for r in res["records"]}
    ck.c["unmatched_prompts"] = len(seen.get("?", []))
    for cid, ep in by.items():
        rows = A.sft_rows(ep)
        st, _ = A.decision_states(ep)
        calls = seen.get(cid, [])
        r = recs[cid]
        ck.c["episodes"] += 1
        ck.c["episodes_strict"] += r["score"]["strict"] == 1
        ck.c["episodes_calls_equal_decisions"] += len(calls) == len(st) == len(r["turns"])
        ck.c["visible_replies_equal_targets"] += [t["visible"] for t in r["turns"]] == [s["target"] for s in st]
        (line, row, meta), = rows
        ck.row(ep, row["messages"], [(s["k"], calls[s["k"]] if s["k"] < len(calls) else "", s["target"]) for s in st])
    return ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="growth,cp,v2,kill")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default=str(Path(V3) / "train/PARITY.json"))
    ap.add_argument("--input-tmpl", default="{V3}/{fam}/{split}.jsonl", help="episode file per family, e.g. {V3}/wording/rendered/{fam}_{split}.jsonl")
    ap.add_argument("--rows-dir", default=str(Path(V3) / "train/rows"), help="written rows <fam>_<split>.jsonl: every row must be a checked row")
    a = ap.parse_args()
    t0 = time.time()
    tok = load_tok()
    started = subprocess.run(["date"], capture_output=True, text=True).stdout.strip()
    res = {"tool": "assay_lab/v3/train/parity.py", "tool_sha256": C.file_sha(__file__), "started": started, "split": a.split,
           "tokenizer": {"path": str(C.TOKDIR / "tokenizer.json"), "sha256": TOK_SHA, "qwen3_template_sha256": QWEN3_TEMPLATE_SHA},
           "chat_jinja_sha256": C.file_sha(C.CHAT_JINJA), "w3_cp_sft_render_sha256": C.file_sha(C.CP_SFT_RENDER),
           "adapters_sha256": {p.name: C.file_sha(p) for p in sorted(Path(V3, "envs").glob("*.py"))}, "families": {}}
    if Path(a.out).exists():
        prev = json.loads(Path(a.out).read_text())
        res["families"].update(prev.get("families", {}))
    for fam in a.families.split(","):
        t1 = time.time()
        f = Path(a.input_tmpl.format(V3=V3, fam=fam, split=a.split))
        eps = C.load_jsonl(f)[:a.limit] if a.limit else C.load_jsonl(f)
        tok = load_tok()  # fresh per family: growth sets tok.chat_template = chat.jinja, as run_growth_base.make_generate does
        ck = {"growth": parity_growth, "cp": parity_cp}.get(fam, lambda e, t: parity_engine(fam, e, t))(eps, tok)
        c = dict(ck.c)
        passed = (c["rows"] == c["string_equal"] == c["token_prefix_equal"] == c["reply_roundtrip"] == c["loss_marker_count_equals_trained_turns"]
                  and c["episodes"] == c["episodes_strict"] == c["episodes_calls_equal_decisions"] and not c.get("unmatched_prompts"))
        if fam in ("growth",):
            passed = passed and c["eval_messages_equal_row_messages"] == c["rows"]
        if fam == "cp":
            passed = passed and c["eval_messages_equal_adapter_messages"] == c["rows"]
        if fam in ("v2", "kill"):
            passed = passed and c["visible_replies_equal_targets"] == c["episodes"]
        rows_f = Path(a.rows_dir) / f"{fam}_{a.split}.jsonl"
        if rows_f.exists() and not a.limit:
            wk = [C.row_key(r["messages"]) for r in C.load_jsonl(rows_f)]
            c["written_rows"] = len(wk)
            c["written_rows_checked"] = sum(k in ck.keys for k in wk)
            c["written_rows_unique"] = len(set(wk))
            passed = passed and c["written_rows"] == c["written_rows_checked"] == c["written_rows_unique"] > 0
        res["families"][fam] = {"input": str(f.relative_to(C.ROOT)), "input_sha256": C.file_sha(f), "limit": a.limit, "pass": passed,
                                "rows_file": str(rows_f.relative_to(C.ROOT)) if rows_f.exists() else None,
                                "rows_sha256": C.file_sha(rows_f) if rows_f.exists() else None,
                                "eval_loop": {"growth": "overnight_assay/growth_stage0/model_dev.run_batch",
                                              "cp": "assay_lab/cellpainting/code/run_base.run (hooks replaced: Episode, load_fp8, gen_batch, OUT, log, torch.cuda)",
                                              "v2": "assay_lab/modal/eval_v2sft.run_split (engine.Env/score_trajectory; scripted model)",
                                              "kill": "assay_lab/modal/eval_v2sft.run_split (kengine.KEnv/kscore; scripted model)"}[fam],
                                "eval_template": {"growth": "chat.jinja", "cp": "Qwen3-8B HF template, enable_thinking=False"}.get(fam, "chat.jinja"),
                                "counts": c, "first_diff": ck.first_diff, "seconds": round(time.time() - t1, 1)}
        print(fam, "PASS" if passed else "FAIL", json.dumps(c), flush=True)
        if ck.first_diff:
            print("  first diff:", json.dumps(ck.first_diff)[:600], flush=True)
    res["finished"] = subprocess.run(["date"], capture_output=True, text=True).stdout.strip()
    res["runtime_s"] = round(time.time() - t0, 1)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
