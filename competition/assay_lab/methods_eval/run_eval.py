"""ft-nemotron eval command: Methods-scope extract arm, out_of_scope F1, through an OpenAI-compatible vLLM server.

  python run_eval.py --model <Hub id or path the server serves> --server-url $VLLM_SERVER_URL \\
                     --data <HF dataset id or local dir> --seed N (--out DIR | --out-parent DIR) [--require-complete]

Steps (stdlib only; nothing installed; no token):
  1. check the vendored Methods code against methods_eval/vendor/VENDOR.sha256 and the data against methods_eval/DATA.sha256;
  2. NC claims: fetch each NC paper's JATS XML from Europe PMC (>= 1 s apart), rebuild the extract prompt with the vendored
     pipeline, keep a claim only if its prompt sha256 matches (mismatches are excluded and listed in the result, never scored);
  3. send every extract prompt (one user turn) to /v1/chat/completions with the one-time test's decoding (thinking on,
     temperature 0.6, top-p 0.95, top-k 20, max 16,384 new tokens, seed N);
  4. one retry round for unreadable replies, built by the vendored build_prompts.p2 (the test's retry logic, unchanged);
  5. parse with parse_m, decide with rule_m.decide (exec_methods logic), score with score_run1 (invalid = wrong) and a 95%
     paper-clustered bootstrap CI (B 10,000, seed 20261208).
stdout: exactly one JSON line (F1, CI, tp/fp/fn, invalid, mean new tokens, n, open and NC subset counts). Logs go to stderr.
--out: prompts_p1.jsonl, gen_p1.jsonl, prompts_p2.jsonl, gen_p2.jsonl, preds_extract.jsonl, result.json, nc_rebuild.json,
nc_prompts.jsonl, nc_xml/<k>/ (NC paper text: keep local, do not redistribute).
Exit codes: 0 scored; 2 vendor/data check failed; 3 server/transport failure (no score is printed); 4 bad arguments/out dir;
5 the NC rebuild step failed unexpectedly (a paper that cannot be fetched or rebuilt is NOT this: it is excluded and listed).
6 incomplete data with --require-complete (no score printed)."""
import argparse
import contextlib
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from methods_eval import client as CL  # noqa: E402
from methods_eval import core, data, shim  # noqa: E402
from methods_eval import score as SC  # noqa: E402


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def generate(cl, recs, concurrency, label):
    """Send recs concurrently; returns rows in recs order. Any request that still fails after the client's retries aborts."""
    rows, t0 = {}, time.time()
    if not recs:
        return []
    ex = ThreadPoolExecutor(max_workers=max(1, min(concurrency, len(recs))))
    try:
        futs = {ex.submit(cl.chat, r["messages"]): r for r in recs}
        for i, f in enumerate(as_completed(futs), 1):
            r = futs[f]
            rows[r["id"]] = {"id": r["id"], "task": r["task"], "episode_id": r["episode_id"], "attempt": r["attempt"], **f.result()}
            if i % 10 == 0 or i == len(recs):
                log(f"[{label}] {i}/{len(recs)} done, {time.time() - t0:.0f}s")
    except BaseException:
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    ex.shutdown(wait=True)
    return [rows[r["id"]] for r in recs]


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="the model name the server serves (its --model / --served-model-name)")
    ap.add_argument("--server-url", default=os.environ.get("VLLM_SERVER_URL"), help="default: $VLLM_SERVER_URL")
    ap.add_argument("--data", required=True, help="local directory with claims.jsonl etc., or a public HF dataset id")
    ap.add_argument("--seed", type=int, required=True)
    output = ap.add_mutually_exclusive_group(required=True)
    output.add_argument("--out", help="use this exact output directory")
    output.add_argument("--out-parent", help="create a new run directory under this existing directory")
    ap.add_argument("--require-complete", action="store_true",
                    help="refuse an incomplete evaluation before generating replies")
    ap.add_argument("--data-revision", default="main", help="HF dataset revision (default main)")
    ap.add_argument("--no-nc", action="store_true", help="skip the NC claims (open-licence claims only)")
    ap.add_argument("--nc-xml-dir", help="use local <PMCID>.xml files instead of fetching from Europe PMC")
    ap.add_argument("--concurrency", type=int, default=256, help="parallel requests (default 256: every prompt at once)")
    ap.add_argument("--request-timeout", type=float, default=7200.0, help="seconds per request (default 7200)")
    ap.add_argument("--max-model-len", type=int, default=core.MAX_MODEL_LEN, help="server context length, for the max_tokens cap")
    ap.add_argument("--limit", type=int, help="first N claims only (smoke test; the result is marked partial)")
    ap.add_argument("--overwrite", action="store_true", help="allow an --out that already holds a result.json")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(sys.argv[1:] if argv is None else argv)
    t_start = time.time()
    if a.require_complete and (a.no_nc or a.limit is not None):
        log("--require-complete cannot be combined with --no-nc or --limit")
        return 4
    if a.out_parent is not None:
        a.out = tempfile.mkdtemp(prefix=f"methods_eval_s{a.seed}_", dir=a.out_parent)
    out = Path(a.out)
    log(f"output directory: {out}")
    if (out / "result.json").exists() and not a.overwrite:
        log(f"{out}/result.json exists; pass --overwrite or use a new --out")
        return 4
    if a.no_nc and a.nc_xml_dir:
        log("--no-nc and --nc-xml-dir together make no sense")
        return 4
    out.mkdir(parents=True, exist_ok=True)
    try:
        M = shim.load()
        d = data.load(data.resolve(a.data, out / "data_cache", a.data_revision, log))
    except (shim.VendorError, data.DataError, OSError) as e:
        log(f"check failed: {e}")
        return 2
    log(f"[eval] vendor ok; data ok ({len(d['claims'])} claims, {len(d['open'])} open prompts, {len(d['nc'])} NC claims)")
    try:                                     # reach the server before the (slow) NC fetch
        cl = CL.Client(a.server_url, a.model, a.seed, M.RG.visible_part, timeout=a.request_timeout,
                       max_model_len=a.max_model_len, log=log)
        served = cl.served_models()
    except CL.ServerError as e:
        log(f"[eval] SERVER FAILURE, no score: {e}")
        return 3
    if a.model not in served:
        log(f"[eval] WARNING: --model {a.model!r} not in the server's /v1/models {served}")

    # NC rebuild
    nc_ok, nc_rep = {}, None
    if not a.no_nc:
        import rebuild_nc  # noqa: PLC0415  (top-level script next to this one)
        try:
            nc_ok, nc_rep = rebuild_nc.run(d["nc"], out, Path(a.nc_xml_dir) if a.nc_xml_dir else None)
        except Exception as e:  # noqa: BLE001
            log(f"[eval] NC rebuild step failed: {type(e).__name__}: {e}")
            return 5
        log(f"[eval] NC rebuild: {nc_rep['nc_reproduced']}/{nc_rep['nc_expected']} reproduced; excluded {nc_rep['excluded_claim_ids']}")

    recs = []
    for c in d["claims"]:
        cid = c["claim_id"]
        msgs = d["open"][cid]["messages"] if cid in d["open"] else nc_ok.get(cid)
        if msgs is not None:
            recs.append({"id": f"scope_extract|{cid}|1", "task": "scope_extract", "episode_id": cid, "attempt": 1, "messages": msgs})
    if a.limit:
        recs = recs[:a.limit]
    partial = a.limit is not None or a.no_nc or len(recs) != len(d["claims"])
    if partial and a.require_complete:
        log(f"[eval] incomplete data: {len(recs)}/{len(d['claims'])} prompts available, no score")
        return 6
    if not recs:
        log("[eval] no prompt to send (every claim excluded or --limit 0)")
        return 4
    core.write_jsonl(out / "prompts_p1.jsonl", recs, ascii=True)

    try:
        opens = cl.detect_prompt_opens_think(recs[0]["messages"])
        log(f"[eval] server {cl.base} serves {served}; prompt opens think: {opens}")
        gen1 = generate(cl, recs, a.concurrency, "pass1")
        core.write_jsonl(out / "gen_p1.jsonl", gen1, ascii=True)
        with contextlib.redirect_stdout(sys.stderr):        # build_prompts.p2 prints a summary line; stdout is reserved
            M.BP.p2(str(out / "prompts_p1.jsonl"), str(out / "gen_p1.jsonl"), str(out / "prompts_p2.jsonl"), str(out / "P2.sha256"))
        p2 = core.read_jsonl(out / "prompts_p2.jsonl")
        gen2 = generate(cl, p2, a.concurrency, "retry")
        core.write_jsonl(out / "gen_p2.jsonl", gen2, ascii=True)
    except CL.ServerError as e:
        log(f"[eval] SERVER FAILURE, no score: {e}")
        return 3

    g1 = {g["episode_id"]: g for g in gen1}
    g2 = {g["episode_id"]: g for g in gen2}
    preds = {}
    for r in recs:
        cid = r["episode_id"]
        preds[cid] = SC.decide(cid, g1[cid], g2.get(cid), M.EX, M.RM)
    core.write_jsonl(out / "preds_extract.jsonl", [preds[r["episode_id"]] for r in recs], ascii=True)

    lab = {c["claim_id"]: core.WORD_LABEL[c["matches_reference_conditions"]] for c in d["claims"]}
    pmc = {c["claim_id"]: c["pmcid"] for c in d["claims"]}
    ids = [r["episode_id"] for r in recs]
    open_ids = [e for e in ids if e in d["open"]]
    nc_ids = [e for e in ids if e not in d["open"]]
    res = SC.score(M.S, {e: lab[e] for e in ids}, pmc, preds, open_ids, nc_ids)
    if nc_rep is not None:
        res["nc"].update(n_expected=nc_rep["nc_expected"], n_excluded=nc_rep["nc_excluded"],
                         excluded_claim_ids=nc_rep["excluded_claim_ids"], rebuild_status=nc_rep["status_counts"])
    else:
        res["nc"].update(skipped=True, n_expected=len(d["nc"]))
    modes = {}
    for g in gen1 + gen2:
        modes[g["server_mode"]] = modes.get(g["server_mode"], 0) + 1
    line = {"eval": "methods_scope_extract", "metric": "out_of_scope_f1", "model": a.model, "seed": a.seed, **res,
            "retries": len(p2), "partial": partial, "server_reply_mode": modes,
            "elapsed_s": round(time.time() - t_start, 1)}
    detail = dict(line, decoding=dict(core.DECODING, enable_thinking=True, seed=a.seed), prompt_opens_think=opens,
                  served_models=served, data=str(a.data), data_sha256=d["sha256"], vendor_sha256=shim.verify_vendor(),
                  nc_rebuild=None if nc_rep is None else {k: v for k, v in nc_rep.items() if k != "fetch"})
    (out / "result.json").write_text(json.dumps(detail, indent=1) + "\n")
    print(json.dumps(line, separators=(",", ":")), flush=True)
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    if rc == 3:          # do not wait for in-flight generation threads after a server failure
        os._exit(3)
    sys.exit(rc)
