"""Check independently authored text with the existing Methods Reader functions. Separate from the pinned comparison."""
import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "methods_eval"))
import run_eval as E  # same client, renderer, retry, parser, rule and metrics

TASK = "scope_extract"
KEYS = {"id", "paper", "claim_text", "paper_text", "exclude"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(fields):
    require(len(fields) == len(dict(fields)), "Duplicate object key.")
    return dict(fields)


def load_rows(data):
    """The two text fields alone go into the message. Keep the reference in the local scoring process."""
    rows = [json.loads(s, object_pairs_hook=unique) for s in data.decode("utf-8").split("\n") if s.strip()]
    require(rows, "Empty input.")
    ids = set()
    for row in rows:
        require(type(row) is dict and set(row) == KEYS, "Expected the five documented fields.")
        for key in ("id", "paper"):
            require(type(row[key]) is str and re.fullmatch(r"[a-zA-Z0-9_.-]{1,96}", row[key]), "Use simple identifiers.")
        require(row["id"] not in ids, "Repeated id.")
        ids.add(row["id"])
        require(type(row["exclude"]) is bool, "Use a Boolean for exclude.")
        for key in ("claim_text", "paper_text"):
            text = row[key]
            require(type(text) is str and text.strip() and "\x00" not in text, "Supply nonempty text.")
    return rows


def prompts(v, rows):
    out = []
    for row in rows:
        key = row["id"]
        text = v.BP.render(TASK, {k: row[k] for k in ("claim_text", "paper_text")})
        out.append(dict(id=f"{TASK}|{key}|1", task=TASK, episode_id=key, attempt=1,
                        messages=[dict(role="user", content=text)]))
    return out


def score(cl, v, rows, first):
    # Use the official file-oriented retry function. Files are private and temporary.
    answers = E.generate(cl, first, 256, "external-first")
    with tempfile.TemporaryDirectory(prefix="reader-") as folder:
        paths = [str(Path(folder)/name) for name in ("first.jsonl", "answers.jsonl", "next.jsonl", "digest.txt")]
        E.core.write_jsonl(paths[0], first, ascii=True)
        E.core.write_jsonl(paths[1], answers, ascii=True)
        with contextlib.redirect_stdout(io.StringIO()):
            v.BP.p2(*paths)
        retry = E.core.read_jsonl(paths[2])
    again = E.generate(cl, retry, 256, "external-retry")
    one = {r["episode_id"]: r for r in answers}
    two = {r["episode_id"]: r for r in again}
    ref = {r["id"]: "out_of_scope" if r["exclude"] else "in_scope" for r in rows}
    group = {r["id"]: r["paper"] for r in rows}
    require(set(one) == set(ref) and len(two) == len(retry), "Missing reply.")
    preds = {i: E.SC.decide(i, one[i], two.get(i), v.EX, v.RM) for i in ref}
    # There are no licensing subgroups in a caller's set. Retain only the all-item totals.
    res = E.SC.score(v.S, ref, group, preds, list(ref), [])
    counts = {k: res[k] for k in ("n", "n_papers", "n_out_of_scope", "tp", "fp", "fn", "invalid", "f1", "f1_ci95")}
    return dict(counts, retries=len(retry))


def self_test(v):
    # Fictional bookkeeping only. A mock reply supplies the provenance field or returns no usable text.
    demo = [
        dict(id="x1", paper="p1", claim_text="Entry A", paper_text="Reported here.", exclude=False),
        dict(id="x2", paper="p2", claim_text="Entry B", paper_text="Quoted from elsewhere.", exclude=True),
        dict(id="x3", paper="p2", claim_text="Entry C", paper_text="Also quoted.", exclude=True),
    ]
    encode = lambda x: b"".join(json.dumps(r).encode() + b"\n" for r in x)
    for bad in ([], demo+demo[:1], [dict(demo[0], exclude=1)], [dict(demo[1], paper_text="")]):
        try:
            load_rows(encode(bad))
        except ValueError:
            continue
        raise AssertionError("Invalid example accepted.")
    rows = load_rows(encode(demo))
    first = prompts(v, rows)
    flipped = [dict(r, exclude=not r["exclude"], paper="other") for r in rows]
    require(first == prompts(v, flipped), "Labels or paper IDs affected the prompts.")

    class Mock:
        def chat(self, messages):
            text = messages[0]["content"]
            fields = dict.fromkeys(v.PM.FIELDS, "not_stated")
            called = len(messages) > 1
            fields["data_origin"] = "measured_here" if "Entry A" in text else "cited"
            failure = "Entry C" in text or ("Entry B" in text and not called)
            return {"visible": "" if failure else json.dumps(fields), "server_mode": "fixture"}

    got = score(Mock(), v, rows, first)
    require([got[k] for k in ("n", "n_papers", "tp","fp","fn","invalid","retries","f1")] ==
            [3,2,1,0,1,1,2,0.6667], "Fixture count mismatch.")
    return {"self_test": "passed", "fictional": True, "model_used": False}


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--self-test", action="store_true")
    action.add_argument("--check", type=Path, metavar="JSONL", help="validate and fingerprint only")
    action.add_argument("--run", type=Path, metavar="JSONL", help="send prompts to your local vLLM server")
    p.add_argument("--expected-sha256")
    p.add_argument("--model")
    p.add_argument("--seed", type=int)
    p.add_argument("--port", type=int)
    a = p.parse_args()
    v = E.shim.load()
    if a.self_test:
        return self_test(v)
    raw = (a.check or a.run).read_bytes()
    h = hashlib.sha256(raw).hexdigest()
    rows = load_rows(raw)
    first = prompts(v, rows)
    out = dict(study="external_methods", official_comparison=False, input_sha256=h, n=len(rows),
               distinct_prompts=len({E.core.prompt_sha(r["messages"]) for r in first}),
               prompts_sha256=E.core.prompt_sha([r["messages"] for r in first]))
    if a.check:
        return out
    require(a.expected_sha256 == h, "Supply the same SHA-256 printed by --check.")
    require(a.port and 1 <= a.port <= 65535 and a.model and a.seed is not None, "Set --port, --model and --seed.")
    import urllib.request
    # No authentication or proxies. Only the caller's own local vLLM endpoint is supported.
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            raise ValueError("Redirects are disabled.")
    urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect()))
    os.environ.pop("VLLM_API_KEY", None)
    client = E.CL.Client("http://127.0.0.1:"+str(a.port), a.model, a.seed, v.RG.visible_part)
    require(a.model in client.served_models(), "Model name differs from the server listing.")
    client.detect_prompt_opens_think(first[0]["messages"])
    return dict(out, model=a.model, seed=a.seed, counts=score(client, v, rows, first))


if __name__ == "__main__":
    try:
        print(json.dumps(main(), allow_nan=False, sort_keys=True))
    except E.CL.ServerError:
        raise SystemExit("The local model server did not complete this run. No score.") from None
