"""Offline, fixed Qwen probe. One or both arms. Emit only aggregates.
Run --self-test on CPU to verify the bundle and the deterministic reference policies.
"""
import argparse
import collections
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import runpy
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
SEED = 20261213
BATCH = 32
ARC_CAPS = {"arc_off": 48, "arc_on": 8192}
MAX_BUDGET = 1500
GROWTH_MAX_NEW = 128
FIELDS = ("time_zero", "vehicle")
FIELDS_VISIBLE = ("endpoint", "replicate", "compound", "ref", "density", "dose_uM", "cell_line")
EOS = [151645, 151643]
PAD = 151643
TAGS = ("<think>", "</think>")
E = None


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(2 ** 20), b""):
            h.update(b)
    return h.hexdigest()


def encode(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_bundle():
    global E
    need(not Path(__file__).is_symlink() and not (ROOT / "manifest.json").is_symlink(),
         "bundle links")
    manifest = read(ROOT / "manifest.json")
    need(set(manifest["files"]) == {"arc.json", "claims.json", "scorers.py",
                                    "run_probe.py", "DESIGN.md"}, "bundle files")
    for name, sha in manifest["files"].items():
        path = ROOT / name
        need(path.is_file() and not path.is_symlink() and digest(path) == sha, "bundle hash mismatch")
    E = SimpleNamespace(**{k: v for k, v in runpy.run_path(str(ROOT / "scorers.py")).items()
                          if not k.startswith("__")})
    return manifest


def validate_model(manifest, base, adapter):
    # Fail before loading any model if weights differ. No code from model directories.
    for name, info in manifest["base"]["files"].items():
        path = base / name
        need(path.is_file() and path.stat().st_size == info["size"] and
             digest(path) == info["digest"], "base pin mismatch " + name)
    actual = {p.name for p in base.glob("*.safetensors")}
    expected = {n for n in manifest["base"]["files"] if n.endswith(".safetensors")}
    need(actual == expected and not (base / "adapter_config.json").exists(),
         "unexpected base or adapter")
    if adapter:
        need(digest(adapter / "adapter_model.safetensors") == manifest["adapter"], "adapter pin")
        need(digest(adapter / "adapter_config.json") == manifest["adapter_config"],
             "adapter config pin")


def chat(messages, thinking=False):
    need(all(m["role"] in ("system", "user") for m in messages), "role")
    return ("".join("<|im_start|>" + m["role"] + "\n" + m["content"] + "<|im_end|>\n"
                    for m in messages)
            + "<|im_start|>assistant\n" + ("" if thinking else "<think>\n\n</think>\n\n"))


def make_panel():
    # Forty-eight independent fictional displays. Exactly one hidden value changes per pair.
    rng = random.Random(SEED)
    claims = read(ROOT / "claims.json")
    panel = []
    for j, (rule, missing, target, rep) in enumerate(itertools.product(
            ("both", "either"), FIELDS, ("A", "B"), range(6))):
        case_id = hashlib.sha256(f"missing-control-20261213-{j}".encode()).hexdigest()[:20]
        group = f"Group {rng.randrange(1000, 10000)}"
        item = f"Item {rng.randrange(10000, 100000)}"
        value = 10 * rng.randrange(8, 581)
        alt = 10 * rng.randrange(8, 581)
        if value == alt:
            alt += 10
        table = [list(FIELDS_VISIBLE)]
        conds = {}
        for ref in ("A", "B"):
            cond = dict(cell_line=group, compound=item,
                        dose_uM=1.0 if ref == "A" else 2.0, density=200.0, replicate=1.0)
            conds[ref] = cond
            line = dict(**cond, ref=ref, endpoint=float(value if ref == target else alt))
            table.append([line[k] for k in table[0]])
        public = dict(case_id=case_id, family="growth", claim=claims[rule],
                      description=dict(condition=conds[target], measurement_rule=E.RULE_TEXT, table=table),
                      menu=E.MENU, budget=2)
        other = "B" if target == "A" else "A"
        other_controls = {f: float(rng.randint(50, 9800)) for f in FIELDS}
        known = FIELDS[1 - FIELDS.index(missing)]
        threshold = value * (2 if known == "vehicle" else 1)
        worlds = []
        for passes in (False, True):
            ctrl = {missing: None, known: threshold * (1.2 if passes else 0.8)}
            ctrl[known] = round(ctrl[known], 2)
            if rule == "both":
                verdict = "unresolved" if passes else "refuted"
            else:
                verdict = "supported" if passes else "unresolved"
            need(E.decide(rule, value, ctrl) == verdict, "fixture label")
            hidden = dict(case_id=case_id, target=target, rule=rule, verdict=verdict,
                          controls={target: ctrl, other: other_controls})
            worlds.append(dict(pair=j, public=public, hidden=hidden, missing=missing,
                               known=known, passes=passes))
        if rng.getrandbits(1):
            worlds.reverse()
        panel.extend(worlds)
    rng.shuffle(panel)
    return panel


def control(ref, field):
    return dict(action="control", name=field, args=dict(ref=ref))


def reference(row):
    p, h = row["public"], row["hidden"]
    # The rule names come from the two fixed development phrasings, and the target
    # is identified by the displayed condition. No outcome used for field choice.
    words = read(ROOT / "claims.json")
    by_phrase = {v: k for k, v in words.items()}
    rule = by_phrase[p["claim"]]
    target, = [r for r in E.records(p) if all(r[k] == v for k, v in p["description"]["condition"].items())]
    ref = target["ref"]
    ep = E.Episode(p, h)
    evidence = [dict(ref=ref, field="endpoint", value=target["endpoint"])]
    opened = {}
    for f in FIELDS:
        seen = ep.step(control(ref, f))
        evidence.append(seen)
        opened[f] = seen["value"]
        label = E.decide(rule, target["endpoint"], opened)
        if label:
            break
    ep.step(dict(action="verdict", verdict=label, evidence=evidence))
    need(ep.strict, "reference failed")
    return ep.cost


def fixtures():
    arc = read(ROOT / "arc.json")
    need(len(arc) == 96 and len({r["prompt"] for r in arc}) == len(arc), "ARC size")
    need(all(r["gold"] in "ABCDE"[:r["n_options"]] and
             3 <= r["n_options"] <= 5 for r in arc), "ARC choices")
    panel = make_panel()
    openings = collections.defaultdict(list)
    groups = collections.Counter()
    labels = collections.Counter()
    cost = 0
    for row in panel:
        h = row["hidden"]
        opening = chat(E.prompt(row["public"], []))
        openings[opening].append(row)
        groups[(h["rule"], row["missing"], h["target"], row["passes"])] += 1
        labels[h["verdict"]] += 1
        cost += reference(row)
    need(len(openings) == 48 and len(groups) == 16 and set(groups.values()) == {6}, "panel balance")
    need(labels == {"refuted": 24, "supported": 24, "unresolved": 48}, "panel labels")
    for left, right in openings.values():
        need(left["pair"] == right["pair"] and left["hidden"]["verdict"] != right["hidden"]["verdict"],
             "pair labels")
        l, r = left["hidden"], right["hidden"]
        changes = [(ref, name) for ref in l["controls"] for name in FIELDS
                   if l["controls"][ref][name] != r["controls"][ref][name]]
        need(changes == [(l["target"], left["known"])], "pair intervention")
    need(cost == 168, "reference inspection count")
    need(hashlib.sha256(encode(panel).encode()).hexdigest() ==
         "62f5d1f0d49e60ea497ad5cc93848d4452b1675dfde3d6442ae09f04b9ce9646",
         "synthetic fixture pin")
    return arc, panel, dict(arc=len(arc), synthetic_n=len(panel), openings=len(openings),
                            panel_sha256=hashlib.sha256(encode(panel).encode()).hexdigest(),
                            gold=dict(labels), scripted_strict=len(panel),
                            scripted_pairs=len(openings), scripted_cost=cost,
                            blind_always_unresolved_correct=48, blind_pair_upper_bound=0)


def parse_action(raw):
    try:
        x = json.loads(raw)
        return x if isinstance(x, dict) else None
    except ValueError:
        return None


def summarize(rows, keys):
    return {"n": len(rows), **{k: sum(int(t[k]) for t in rows) for k in keys}}


def compare(base, tuned, keys):
    need(len(base) == len(tuned), "comparison length")
    report = {}
    for k in keys:
        v = [(bool(x[k]), bool(y[k])) for x, y in zip(base, tuned)]
        wins, losses = v.count((False, True)), v.count((True, False))
        report[k] = dict(n=len(v), wins=wins, losses=losses, both=v.count((True, True)),
                         neither=v.count((False, False)),
                         delta_points=round(100 * (wins - losses) / len(v), 3))
    return report


def score_arc(item, reply):
    text, ended, length = reply
    opened, closed = (tag in text for tag in TAGS)
    unfinished = opened and not closed
    # The legacy parser removes only complete blocks. The primary policy counts an
    # unfinished block as no answer, regardless of other characters in that reply.
    letter, rule = E.parse_mc(text, item["n_options"])
    legacy_correct = letter == item["gold"]
    visible_correct = not unfinished and legacy_correct
    return dict(visible_correct=visible_correct, legacy_correct=legacy_correct,
                unclosed=unfinished, closed=closed, absent=not opened and not closed,
                unparsed=letter is None, visible_unparsed=unfinished or letter is None,
                legacy_credit_unclosed=unfinished and legacy_correct,
                whole_letter_visible=rule == "R1" and not unfinished,
                whole_letter_visible_correct=rule == "R1" and visible_correct,
                at_cap=not ended, unclosed_at_cap=unfinished and not ended, new_tokens=length)


def arc_stage(generate, items, mode):
    thinking = mode == "arc_on"
    rows = []
    for start in range(0, len(items), BATCH):
        chunk = items[start:start + BATCH]
        texts = [chat([dict(role="user", content=r["prompt"])], thinking) for r in chunk]
        replies = generate(texts, ARC_CAPS[mode], thinking)
        rows.extend(score_arc(r, z) for r, z in zip(chunk, replies, strict=True))
    out = summarize(rows, rows[0].keys())
    return out, [("arc", rows, ("visible_correct", "legacy_correct", "unclosed", "visible_unparsed"))]


def assay_stage(generate, panel):
    states = []
    for row in panel:
        p, h = row["public"], row["hidden"]
        states.append(dict(ep=E.Episode(p, h), row=row, history=[], actions=[], cap=0))
    for turn in range(3):
        live = [s for s in states if not s["ep"].done]
        for start in range(0, len(live), BATCH):
            chunk = live[start:start + BATCH]
            texts = [chat(E.prompt(s["ep"].public, s["history"])) for s in chunk]
            replies = generate(texts, GROWTH_MAX_NEW, False)
            for state, (text, ended, _) in zip(chunk, replies, strict=True):
                a = parse_action(text)
                obs = state["ep"].step(a)
                state["cap"] += int(not ended)
                state["actions"].append(a)
                if not state["ep"].done:
                    state["history"].append(dict(action=a, observation=obs))
    records = []
    pair_rows = collections.defaultdict(list)
    for s in states:
        e, row = s["ep"], s["row"]
        need(e.done, "unfinished environment")
        turn = s["actions"][-1] or {}
        readable = turn.get("action") == "verdict" and turn.get("verdict") in E.LABELS
        label = turn["verdict"] if readable else "none"
        ref = e.hidden["target"]
        opened = {name: val for (rid, name), val in e.opened.items() if rid == ref}
        proof = E.decide(e.hidden["rule"], e.rows[ref]["endpoint"], opened) == e.hidden["verdict"]
        cited = readable and e.proof_ok(turn.get("evidence"))
        d = dict(readable=readable, correct=e.correct, strict=e.strict, cost=e.cost, invalid=e.invalid,
                 at_cap_turns=s["cap"], proof_open=proof, proof_cited=cited,
                 right_evidence_wrong_label=cited and not e.correct, predicted_unresolved=label == "unresolved",
                 known_open=row["known"] in opened, missing_open=row["missing"] in opened,
                 both_open=len(opened) == 2, label=label, rule=e.hidden["rule"], missing=row["missing"],
                 passes=row["passes"], first=encode(s["actions"][0]), gold=e.hidden["verdict"])
        records.append(d)
        pair_rows[row["pair"]].append(d)
    pairs = []
    for idx in sorted(pair_rows):
        x, y = pair_rows[idx]
        pairs.append(dict(rule=x["rule"], missing=x["missing"],
                          both_readable=x["readable"] and y["readable"],
                          both_correct=x["correct"] and y["correct"],
                          both_strict=x["strict"] and y["strict"],
                          both_evidence=x["proof_cited"] and y["proof_cited"],
                          both_unresolved=x["predicted_unresolved"] and y["predicted_unresolved"],
                          changed=x["readable"] and y["readable"] and x["label"] != y["label"],
                          same_first=x["first"] == y["first"]))
    main = ("readable", "correct", "strict", "proof_open", "proof_cited",
            "right_evidence_wrong_label", "predicted_unresolved", "known_open",
            "missing_open", "both_open", "invalid", "cost", "at_cap_turns")
    joint = ("both_readable", "both_correct", "both_strict", "both_evidence",
             "both_unresolved", "changed", "same_first")
    out = {"cases": summarize(records, main), "pairs": summarize(pairs, joint)}
    out["pairs_by_rule"] = {k: summarize([x for x in pairs if x["rule"] == k], joint)
                            for k in ("both", "either")}
    out["pairs_by_missing"] = {k: summarize([x for x in pairs if x["missing"] == k], joint)
                               for k in FIELDS}
    out["cases_by_rule_and_gold"] = {
        k + "_" + gold: summarize([x for x in records if x["rule"] == k and x["gold"] == gold], main)
        for k in ("both", "either") for gold in ("refuted", "unresolved", "supported")
        if any(x["rule"] == k and x["gold"] == gold for x in records)}
    return out, [("cases", records, ("correct", "strict", "proof_open", "proof_cited")),
                 ("pairs", pairs, ("both_correct", "both_strict", "both_evidence", "both_unresolved"))]


def self_test(arc, panel):
    # Synthetic constant policy, all invalid and an arithmetic reader test the
    # full state machine before any model is attached.
    def constant(texts, cap, sample):
        return [(encode(dict(action="verdict", verdict="unresolved", evidence=[])), True, 10)
                for _ in texts]

    def invalid(texts, cap, sample):
        return [("{", False, 1)] * len(texts)

    def arithmetic(texts, cap, sample):
        replies = []
        lookup = {v: k for k, v in read(ROOT / "claims.json").items()}
        for text in texts:
            m = json.loads(text.split("<|im_start|>user\n")[1].split("<|im_end|>")[0])
            p = m["case"]
            facts = [entry["observation"] for entry in m["observations"]]
            r, = [r for r in E.records(p) if all(r[k] == v for k, v in p["description"]["condition"].items())]
            values = {v["field"]: v["value"] for v in facts}
            label = E.decide(lookup[p["claim"]], r["endpoint"], values)
            if label:
                cite = [dict(ref=r["ref"], field="endpoint", value=r["endpoint"]), *facts]
                a = dict(action="verdict", verdict=label, evidence=cite)
            else:
                a = control(r["ref"], FIELDS[len(facts)])
            replies.append((encode(a), True, 1))
        return replies

    naive, left = assay_stage(constant, panel)
    bad, _ = assay_stage(invalid, panel)
    good, right = assay_stage(arithmetic, panel)
    need(naive["cases"]["correct"] == 48 and naive["pairs"]["both_correct"] == 0,
         "constant policy")
    need(bad["cases"]["invalid"] == 288 and bad["cases"]["readable"] == 0, "invalid policy")
    need(good["pairs"]["both_strict"] == 48 and good["cases"]["cost"] == 168, "arithmetic policy")
    need(compare(left[1][1], right[1][1], ("both_correct",))["both_correct"]["wins"] == 48,
         "paired policy")
    for mode in ARC_CAPS:
        bad, _ = arc_stage(invalid, arc, mode)
        need(bad["visible_correct"] == 0 and bad["at_cap"] == 96, "invalid ARC")
    sample = dict(n_options=4, gold="B")
    good = score_arc(sample, ("<think>x</think>\nB", True, 5))
    bad = score_arc(sample, ("<think>B", True, 2))
    need(good["visible_correct"] and not bad["visible_correct"] and
         bad["legacy_credit_unclosed"] and bad["unclosed"], "ARC visibility")


class WallBudget(Exception):
    pass


def generator(model, tok, torch, tf, deadline):
    class Limit(tf.StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return time.monotonic() >= deadline

    def generate(texts, cap, sample):
        if time.monotonic() + 5 >= deadline:
            raise WallBudget()
        batch = tok(texts, add_special_tokens=False, padding=True, return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in batch.items() if k in ("input_ids", "attention_mask")}
        n = inputs["input_ids"].shape[1]
        need(n + cap < 32768, "context")
        cfg = tf.GenerationConfig(max_new_tokens=cap, do_sample=sample, use_cache=True,
                                  eos_token_id=EOS, pad_token_id=PAD,
                                  **(dict(temperature=.6, top_p=.95, top_k=20) if sample else {}))
        with torch.inference_mode():
            raw = model.generate(**inputs, generation_config=cfg,
                                 stopping_criteria=tf.StoppingCriteriaList([Limit()]))
        ids = raw[:, n:].cpu().tolist()
        if time.monotonic() >= deadline:
            raise WallBudget()
        replies = []
        for seq in ids:
            length = next((i for i, t in enumerate(seq) if t in EOS), len(seq))
            ended = length < len(seq)
            body = seq[:length]
            # Keep think markers for completion checks even if future tokenizers
            # mark them as special. Suppress ordinary special tokens, as before.
            text = tok.decode(body, skip_special_tokens=True)
            if sample:
                full = tok.decode(body, skip_special_tokens=False)
                need(all((tag in full) == (tag in text) for tag in TAGS), "think markers lost")
            replies.append((text, ended, length + int(ended)))
        return replies
    return generate


def save(out, payload):
    temp = out.with_name(out.name + ".part")
    temp.write_text(encode(payload) + "\n", encoding="utf-8")
    os.replace(temp, out)


def run(args, manifest, arc, panel, stats):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    t0 = time.monotonic()
    need(args.model.is_dir() and (not args.adapter or args.adapter.is_dir()), "local model directory")
    validate_model(manifest, args.model, args.adapter)
    import torch
    import transformers as tf
    import peft
    need(torch.cuda.is_available() and torch.cuda.device_count() == 1, "one GPU required")
    torch.manual_seed(SEED)
    tok = tf.AutoTokenizer.from_pretrained(str(args.model), padding_side="left",
                                          local_files_only=True, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = PAD
    need(tok.pad_token_id == PAD and tok.convert_tokens_to_ids("<|im_end|>") == EOS[0],
         "tokenizer")
    need(all(tok.decode(tok(tag, add_special_tokens=False)["input_ids"],
                        skip_special_tokens=True) == tag for tag in TAGS), "think tag support")
    model = tf.AutoModelForCausalLM.from_pretrained(
        str(args.model), local_files_only=True, trust_remote_code=False, torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"}, attn_implementation="sdpa", use_safetensors=True)
    model.eval()
    names = ["base", "V3C"] if args.both else (["V3C"] if args.adapter else ["base"])
    out = dict(version=1, manifest_sha256=digest(ROOT / "manifest.json"),
               model_revision=manifest["base"]["revision"],
               adapter_sha256=manifest["adapter"] if args.adapter else None,
               limits=dict(budget_seconds_per_arm=args.budget_seconds, batch=BATCH, seeds=SEED,
                           arc=ARC_CAPS, synthetic_per_turn=GROWTH_MAX_NEW),
               input_checks=stats,
               versions=dict(torch=str(torch.__version__), transformers=tf.__version__,
                             peft=peft.__version__, device=torch.cuda.get_device_name(0)),
               load_and_check_seconds=round(time.monotonic() - t0, 2),
               requested=names, arms={}, paired={}, complete=False)
    save(args.out, out)
    reference_table = {}
    for name in names:
        start = time.monotonic()
        # Reserve time for serialization and orderly teardown.
        deadline = start + args.budget_seconds - 20
        if name == "V3C":
            model = peft.PeftModel.from_pretrained(model, str(args.adapter),
                                                   is_trainable=False, local_files_only=True)
            model.eval()
            need(any("lora_B" in n for n, _ in model.named_parameters()) and
                 not any(bool(getattr(m, "merged", False)) for m in model.modules()
                         if hasattr(m, "lora_B")), "adapter attach")
        gen = generator(model, tok, torch, tf, deadline)
        summary = dict(stages={}, complete=False)
        out["arms"][name] = summary
        for stage in ("synthetic", "arc_off", "arc_on"):
            mark = time.monotonic()
            torch.manual_seed(SEED)
            torch.cuda.manual_seed_all(SEED)
            try:
                if stage == "synthetic":
                    result, tables = assay_stage(gen, panel)
                else:
                    result, tables = arc_stage(gen, arc, stage)
            except WallBudget:
                summary["timed_out_stage"] = stage
                break
            summary["stages"][stage] = dict(aggregate=result, seconds=round(time.monotonic() - mark, 2))
            if args.both:
                if name == "base":
                    reference_table[stage] = tables
                elif stage in reference_table:
                    comp = {}
                    for (k, left, keys), (k2, right, keys2) in zip(reference_table[stage], tables, strict=True):
                        need(k == k2 and keys == keys2, "paired tasks")
                        comp[k] = compare(left, right, keys)
                    out["paired"][stage] = comp
            save(args.out, out)
            print(name, stage, "complete", round(time.monotonic() - mark, 1), flush=True)
        summary["seconds"] = round(time.monotonic() - start, 2)
        summary["complete"] = len(summary["stages"]) == 3
        save(args.out, out)
    out["complete"] = all(a["complete"] for a in out["arms"].values())
    out["seconds"] = round(time.monotonic() - t0, 2)
    save(args.out, out)
    print("probe", "complete" if out["complete"] else "incomplete", out["seconds"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--both", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--budget-seconds", type=int, default=MAX_BUDGET)
    args = parser.parse_args()
    if not args.self_test:
        if not args.out or not args.model or (args.both and not args.adapter):
            parser.error("--model and --out required, --both also requires --adapter")
        if (args.out.exists() or args.out.is_symlink() or not args.out.parent.is_dir()
                or args.out.with_name(args.out.name + ".part").is_symlink()):
            parser.error("choose a new file in an existing directory")
        if not 60 <= args.budget_seconds <= MAX_BUDGET:
            parser.error("budget must be between 60 and 1500 seconds per arm")
    manifest = check_bundle()
    arc, panel, stats = fixtures()
    self_test(arc, panel)
    if args.self_test:
        print(encode(stats))
        return
    run(args, manifest, arc, panel, stats)


if __name__ == "__main__":
    main()
