"""Frozen, fictional source-attribution and JSON checks. No model answer or item outcome is written."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import runpy
import sys
from types import SimpleNamespace
import urllib.error
import urllib.request
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
INPUTS = ("reader.py", "fixture.py", "DESIGN.md")
MODULES = ("run_eval.py",) + tuple("methods_eval/" + name for name in (
    "__init__.py", "core.py", "client.py", "score.py", "data.py", "shim.py", "vendor/VENDOR.sha256"))
MODES = {
    "methods": dict(enable_thinking=True, temperature=0.6, top_p=0.95, top_k=20, max_tokens=16384),
    "off": dict(enable_thinking=False, temperature=0.0, top_p=1.0, top_k=-1, max_tokens=192),
    "on": dict(enable_thinking=True, temperature=0.6, top_p=0.95, top_k=20, max_tokens=4096),
}
ORIGINS = ("measured_here", "cited")
SCOPES = ("in_scope", "out_of_scope")
TASK = "scope_extract"


def check(ok, msg="failed invariant"):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(obj):
    return sha(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode())


def file_hashes(folder, names):
    out = {}
    for name in names:
        file = folder / name
        check(file.resolve() == file and file.is_file(), "missing source")
        out[name] = sha(file.read_bytes())
    return out


def evaluator_modules(folder):
    sys.path.insert(0, str(folder))
    try:
        import run_eval as ev
    finally:
        sys.path.remove(str(folder))
    for module in (ev, ev.core, ev.CL, ev.SC, ev.shim, ev.data):
        check(Path(module.__file__).resolve().is_relative_to(folder), "evaluator module collision")
    vendor = ev.shim.load()
    check(len(ev.shim.verify_vendor()) == 14, "vendor inventory")
    check(ev.core.DECODING == {k: v for k, v in MODES["methods"].items() if k != "enable_thinking"})
    return ev, vendor


def messages(text):
    return [dict(role="user", content=text)]


def prompt_record(i, task, text):
    return dict(id=f"{task}|{i}|1", task=task, episode_id=str(i), attempt=1, messages=messages(text))


def panels(ev, vendor):
    fx = runpy.run_path(str(HERE / "fixture.py"))
    rows = fx["panel"]()
    ordinary = fx["REQUESTS"]
    extraction = [prompt_record(i, TASK, vendor.BP.render(TASK, {
        "claim_text": item["claim_text"], "paper_text": item["paper_text"]})) for i, item in enumerate(rows)]
    requests = [prompt_record(i, "ordinary", text) for i, (text, _) in enumerate(ordinary)]
    expected = [gold for _, gold in ordinary]
    check(len(rows) == 64 and len(expected) == 16)
    check(len({digest(r["messages"]) for r in extraction + requests}) == 80, "duplicate prompt")
    check(len({(r["block"], r["exclude"], r["nuisance"]) for r in rows}) == 64, "missing contrast")
    for flag in (False, True):
        proof = dict.fromkeys(vendor.PM.FIELDS, "not stated")
        proof["data_origin"] = ORIGINS[flag]
        check(vendor.RM.decide(proof)[0] == SCOPES[flag], "reference rule changed")
    fingerprints = {
        "fictional_rows": digest(rows),
        "ordinary_with_keys": digest(ordinary),
        "methods_prompts": ev.core.prompt_sha([r["messages"] for r in extraction]),
        "ordinary_prompts": ev.core.prompt_sha([r["messages"] for r in requests]),
    }
    return fingerprints, rows, extraction, requests, expected


def manifest(evaluator):
    """Offline inspection only. Does not issue a request or write a file."""
    folder = Path(evaluator).resolve()
    ev, vendor = evaluator_modules(folder)
    prints = panels(ev, vendor)[0]
    return dict(protocol="source-swap-1", files=file_hashes(HERE, INPUTS),
                evaluator=file_hashes(folder, MODULES), inputs=prints, decoding=MODES)


def no_duplicates(items):
    check(len(dict(items)) == len(items), "repeated key")
    return dict(items)


def deny(_):
    raise ValueError("non-JSON constant")


def finite_number(text):
    x = float(text)
    check(math.isfinite(x))
    return x


def parse(text):
    try:
        obj = json.loads(text, object_pairs_hook=no_duplicates, parse_constant=deny, parse_float=finite_number)
        return obj if type(obj) is dict else None
    except (ValueError, OverflowError, RecursionError):
        return None


def identical(obj, gold):
    if type(obj) is not type(gold):
        return False
    if type(gold) is dict:
        return obj.keys() == gold.keys() and all(identical(obj[k], v) for k, v in gold.items())
    if type(gold) is list:
        return len(obj) == len(gold) and all(identical(a, b) for a, b in zip(obj, gold))
    return obj == gold


# Only one full, line-delimited Markdown block can qualify for the separate diagnostic.
FENCE = re.compile(r"`{3}(?:json)?[ \t]*\r?\n(.*?)\r?\n[ \t]*`{3}", re.S)


def delivered(reply, thinking):
    """Preserve the whole final answer. A malformed delimiter or non-stop never earns JSON credit."""
    if reply["finish"] != "stop":
        return "not_stopped", None
    raw = reply["raw"]
    if raw.count("</think>") != int(thinking) or "<think>" in raw:
        return "delimiters", None
    text = raw.partition("</think>")[2] if thinking else raw
    text = text.removesuffix("<|im_end|>").strip(" \n\t\r")
    obj = parse(text)
    if obj is not None:
        return "plain", obj
    match = FENCE.fullmatch(text)
    if match and "```" not in match[1]:
        obj = parse(match[1])
        if obj is not None:
            return "fence", obj
    return "malformed", None


def ordinary_outcome(reply, gold, thinking):
    kind, obj = delivered(reply, thinking)
    if obj is not None:
        kind += "_correct" if identical(obj, gold) else "_other"
    return dict(kind=kind, exact=kind == "plain_correct", with_fence=kind in ("plain_correct", "fence_correct"))


def retry_records(vendor, first, answers):
    """In-memory transcription of BP.p2, verified against BP.p2 in tests.py."""
    out = []
    for row, got in zip(first, answers, strict=True):
        check(got["id"] == row["id"] and got["attempt"] == 1 and not got.get("budget_stop"))
        kind, msg = vendor.BP.parse(TASK, got["visible"])[:2]
        if kind not in vendor.PM.RETRY_KINDS:
            check(kind == "ok")
            continue
        request = vendor.BP.RETRY_EMPTY if kind == "empty" else vendor.BP.RETRY.format(msg=msg)
        turns = row["messages"] + [{"role": "assistant", "content": got["visible"]},
                                   {"role": "user", "content": request}]
        out.append(dict(row, id=f"{TASK}|{row['episode_id']}|2", attempt=2,
                        retry_of_kind=kind, messages=turns))
    return out


def outcome(ev, vendor, item, first, retry):
    result = ev.SC.decide(first["episode_id"], first, retry, vendor.EX, vendor.RM)
    reply = retry if retry is not None else first
    fields = result.get("fields", {})
    origin = fields.get("data_origin", "invalid")
    expected = ORIGINS[item["exclude"]]
    scope = result["pred"]
    check(scope in (*SCOPES, "invalid"))
    kind, obj = delivered(reply, True)
    form = (obj is not None and set(obj) == set(vendor.PM.FIELDS)
            and all(type(x) is dict and set(x) == {"value", "quote"} and type(x["quote"]) is str
                    for x in obj.values()))
    matches = form and obj["data_origin"]["value"] == expected and origin == expected
    quote = obj["data_origin"]["quote"] if matches else ""
    return dict(
        readable=scope in SCOPES, explicit=origin in ORIGINS, origin=origin, source=origin == expected,
        decision=scope, correct=scope == SCOPES[item["exclude"]],
        wrong_reason=any(code != "cited_not_measured" for code in result["reasons"]),
        non_origin_value=any(v != "not stated" for k, v in fields.items() if k != "data_origin"),
        delivery=kind, strict_source=matches and kind == "plain", with_fence=matches,
        literal_source=kind == "plain" and 0 < len(quote) <= 200 and quote in item["paper_text"],
    )


def group_from(rows, keys):
    return {key: sum(row[key] for row in rows) for key in keys}


def levels(rows, by):
    return dict(sorted(Counter(row[by] for row in rows).items()))


def contrasts(items, rows):
    edge = {(item["block"], item["exclude"], item["nuisance"]): result
            for item, result in zip(items, rows, strict=True)}
    pairs, controls, blocks = [], [], []
    for i in range(16):
        for j in (False, True):
            a, b = edge[i, False, j], edge[i, True, j]
            known = a["explicit"] and b["explicit"]
            pairs.append(dict(source=a["source"] and b["source"], both_explicit=known,
                              reversed=known and a["origin"] == ORIGINS[1] and b["origin"] == ORIGINS[0],
                              changed=known and a["origin"] != b["origin"],
                              both_readable=a["readable"] and b["readable"], correct=a["correct"] and b["correct"],
                              strict_source=a["strict_source"] and b["strict_source"]))
            a, b = edge[i, j, False], edge[i, j, True]
            known = a["explicit"] and b["explicit"]
            controls.append(dict(source=a["source"] and b["source"], both_explicit=known,
                                 changed=known and a["origin"] != b["origin"]))
        blocks.append(dict(source=all(x["source"] for x in pairs[-2:]),
                           correct=all(x["correct"] for x in pairs[-2:])))
    return {"flips": pairs, "controls": controls, "blocks": blocks}


def task_counts(ev, vendor, items, rows, parts):
    ref = {str(i): SCOPES[r["exclude"]] for i, r in enumerate(items)}
    pred = {str(i): {"pred": r["decision"]} for i, r in enumerate(rows)}
    counts = ev.SC.counts(vendor.S, vendor.S.predicted(pred, ref), ref, pred, sorted(ref))
    check(counts["n"] - counts["fp"] - counts["fn"] == sum(x["correct"] for x in rows))
    stats = group_from(rows, ("readable", "explicit", "source", "correct", "strict_source",
                               "with_fence", "literal_source", "wrong_reason", "non_origin_value"))
    for name, group in parts.items():
        stats[name] = dict(n=len(group), **group_from(group, group[0]))
    matrix = {v: levels([x for i, x in zip(items, rows, strict=True) if ORIGINS[i["exclude"]] == v], "origin")
              for v in ORIGINS}
    return dict(counts, **stats, origins=matrix, delivery=levels(rows, "delivery"))


def use(replies):
    check(all(r["server_mode"] == "raw" for r in replies), "use the standard vLLM server without a reasoning parser")
    for row in replies:
        for key in ("new_tokens", "prompt_tokens"):
            check(type(row[key]) is int and row[key] >= 0, "incomplete usage")
    return dict(n=len(replies), **group_from(replies, ("new_tokens", "prompt_tokens")),
                length=sum(r["finish"] == "length" for r in replies),
                non_stop=sum(r["finish"] != "stop" for r in replies))


def joint(base, tuned, key, where=None):
    matched = [(x[key], y[key]) for x, y in zip(base, tuned, strict=True)
               if where is None or (x[where] and y[where])]
    table = Counter(matched)
    return dict(n=len(matched), gain=table[(False, True)], loss=table[(True, False)],
                both=table[(True, True)], neither=table[(False, False)])


def paired(base, tuned):
    output = {}
    for phase in ("first", "final"):
        a, b = base[phase], tuned[phase]
        out = {k: joint(a["items"], b["items"], k) for k in ("readable", "source", "correct", "strict_source")}
        out["source_when_both_readable"] = joint(a["items"], b["items"], "source", "readable")
        out["correct_when_both_readable"] = joint(a["items"], b["items"], "correct", "readable")
        for level in ("flips", "controls", "blocks"):
            out[level] = joint(a[level], b[level], "source")
        out["flips_when_both_readable"] = joint(a["flips"], b["flips"], "source", "both_readable")
        output[phase] = out
    for mode in ("off", "on"):
        output[mode] = {k: joint(base[mode], tuned[mode], k) for k in ("exact", "with_fence")}
    return output


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("no redirects")


def loopback_opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect()).open


def client_for(ev, vendor, mode, model, port, seed):
    cfg = MODES[mode]
    url = "http://127.0.0.1:" + str(port)

    class Ordinary(ev.CL.Client):
        def body(self, messages, max_tokens=None):
            x = super().body(messages, max_tokens)
            x["chat_template_kwargs"] = {"enable_thinking": cfg["enable_thinking"]}
            for key in ("temperature", "top_p", "top_k"):
                x[key] = cfg[key]
            x["max_tokens"] = min(x["max_tokens"], cfg["max_tokens"])
            return x

        def tokenize_chat(self, messages, return_token_strs=False):
            body = dict(model=self.model, messages=messages, add_generation_prompt=True,
                        chat_template_kwargs={"enable_thinking": cfg["enable_thinking"]}, add_special_tokens=False)
            if return_token_strs:
                body["return_token_strs"] = True
            return ev.CL.post_json(self.base + "/tokenize", body, 300, retries=2, headers=self.headers)

    cls = ev.CL.Client if mode == "methods" else Ordinary
    # The original client optionally reads an API key. Supply an empty environment to this module only.
    with patch.object(ev.CL, "os", SimpleNamespace(environ={})):
        client = cls(url, model, seed, vendor.RG.visible_part)
    check(not client.headers)
    return client


class Job:
    """One seed. Control the two local vLLM servers outside this class. Keep this object in memory."""
    def __init__(self, evaluator, seed=1):
        check(type(seed) is int and seed in (1, 2, 3), "seed")
        self.seed = seed
        self.folder = Path(evaluator).resolve()
        self.raw_plan = (HERE / "plan.json").read_bytes()
        plan = json.loads(self.raw_plan, object_pairs_hook=no_duplicates)
        check(plan["protocol"] == "source-swap-1" and plan["files"] == file_hashes(HERE, INPUTS), "protocol changed")
        check(plan["evaluator"] == file_hashes(self.folder, MODULES), "evaluator changed")
        check(plan["decoding"] == MODES)
        self.ev, self.vendor = evaluator_modules(self.folder)
        prints, self.items, self.first, self.requests, self.gold = panels(self.ev, self.vendor)
        check(prints == plan["inputs"], "inputs changed")
        self.prints = prints
        self._scores = {}

    def preflight(self):
        return dict(protocol="source-swap-1", seed=self.seed, plan_sha256=sha(self.raw_plan),
                    inputs=dict(self.prints), methods_inputs=64, blocks=16, json_per_mode=16,
                    verified_vendor_files=len(self.ev.shim.verify_vendor()))

    def _client(self, mode, model, port, prompts):
        client = client_for(self.ev, self.vendor, mode, model, port, self.seed)
        check(model in client.served_models(), "wrong served model")
        observed = client.detect_prompt_opens_think(prompts[0]["messages"])
        check(observed["how"] == "tokenize+detokenize" and
              observed["opened_by_prompt"] is MODES[mode]["enable_thinking"], "chat template mismatch")
        return client

    def _methods(self, model, port, scores):
        ev, vendor = self.ev, self.vendor
        cl = self._client("methods", model, port, self.first)
        answers = ev.generate(cl, self.first, 64, "fresh-first")
        retry = retry_records(vendor, self.first, answers)
        again = ev.generate(cl, retry, 64, "fresh-retry")
        later = {r["episode_id"]: r for r in again}
        check(len(later) == len(retry) and set(later) == {x["episode_id"] for x in retry})
        report = dict(retries=len(retry), usage=dict(first=use(answers), retry=use(again)))
        for phase, retries in (("first", {}), ("final", later)):
            rows = [outcome(ev, vendor, item, got, retries.get(got["episode_id"]))
                    for item, got in zip(self.items, answers, strict=True)]
            parts = contrasts(self.items, rows)
            report[phase] = task_counts(ev, vendor, self.items, rows, parts)
            scores[phase] = dict(items=rows, **parts)
        check(report["first"]["invalid"] == len(retry))
        check(report["final"]["invalid"] <= len(retry))
        return report

    def _ordinary(self, model, port, mode, scores):
        client = self._client(mode, model, port, self.requests)
        replies = self.ev.generate(client, self.requests, 16, "plain-json-" + mode)
        rows = [ordinary_outcome(reply, gold, mode == "on")
                for reply, gold in zip(replies, self.gold, strict=True)]
        scores[mode] = rows
        return dict(n=len(rows), **group_from(rows, ("exact", "with_fence")),
                    categories=levels(rows, "kind"), usage=use(replies))

    def run(self, arm, model="checked", port=8000):
        check(arm in ("base", "r3") and arm not in self._scores, "invalid or duplicate arm")
        check(type(model) is str and model and type(port) is int and 0 < port < 65536, "invalid endpoint")
        # Restrict the evaluator module to a proxy-free, redirect-free local transport and restore on exit.
        transport = SimpleNamespace(error=urllib.error, request=SimpleNamespace(
            Request=urllib.request.Request, urlopen=loopback_opener()))
        scores = {}
        with patch.object(self.ev.CL, "urllib", transport):
            methods = self._methods(model, port, scores)
            ordinary = {mode: self._ordinary(model, port, mode, scores) for mode in ("off", "on")}
        result = dict(self.preflight(), arm=arm, complete=True, methods=methods, ordinary=ordinary)
        json.dumps(result, allow_nan=False)
        self._scores[arm] = scores
        return result

    def compare(self):
        check(set(self._scores) == {"base", "r3"}, "both complete arms needed")
        result = paired(self._scores["base"], self._scores["r3"])
        return dict(self.preflight(), complete=True, joint=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluator", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--model", default="checked")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--out", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true")
    action.add_argument("--arm", choices=("base", "r3"))
    args = parser.parse_args()
    job = Job(args.evaluator, args.seed)
    if args.check:
        check(args.out is None)
        print(json.dumps(job.preflight(), sort_keys=True))
        return
    check(args.out and not args.out.exists(), "supply a new --out file")
    report = job.run(args.arm, args.model, args.port)
    with args.out.open("x") as stream:
        json.dump(report, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit("No complete report. " + type(exc).__name__) from None
