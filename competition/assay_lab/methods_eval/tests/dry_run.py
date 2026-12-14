"""Offline dry run (owner's machine; CPU; no network): run_eval.py against fake_vllm_server.py replaying the one-time test's
recorded generations, and check that it reproduces the test's extract results on key P exactly, per claim.
Runs replayed:
  r3       (primary)   lightning_run1/lightning_r3_methods_p{1,2}__gen.jsonl. Targets (SCORE_TEST.json, key P, r3_extract):
                       F1 0.800, tp 26, fp 11, fn 2, invalid 1, CI [0.6154, 0.9091], mean new tokens 2421.9; open subset
                       (P_open_licence) tp 24, fp 10, fn 1, n 140, F1 0.8136, CI [0.6087, 0.9231].
  base_on  (extra)     lightning/lightning_methods_p{1,2}__gen.jsonl (untuned Lightning, thinking on; 40 length stops, 22
                       extract retries). Targets (key P, base_on_extract): F1 0.6866, tp 23, fp 16, fn 5, invalid 4,
                       CI [0.4737, 0.8219], mean new tokens 9945.9; open subset tp 20, fp 14, fn 5, invalid 4, F1 0.678.
Per claim: pred, attempt_used, reasons, fields, kind_a1, kind_a2, new_tokens, finish, think_closed equal the test's preds file.
Retry round: run_eval's prompts_p2.jsonl == the scope_extract rows of the test's p2 prompt file, and the server saw exactly those
retry prompts, each answered from the recorded p2 generations (an unknown prompt gets HTTP 404 from the fake server).
Scenarios: S1 r3, split replies, NC from the local test XML; S2 r3, raw replies (content = reasoning + '</think>' + answer +
'<|im_end|>'), NC from the Europe PMC XML fetched by rebuild_nc.py; S3 r3, split, /tokenize missing (fallback), --no-nc;
S4 failure: the server knows none of the first-pass prompts -> run_eval must exit 3 and print nothing on stdout;
S5 base_on, raw replies, NC from the fetched XML.
Usage: python3 -I -B tests/dry_run.py [OUTROOT]     (OUTROOT default: _local_do_not_ship/dryrun; holds NC text: never ship)
Writes tests/DRYRUN_RESULT.json (counts and diffs only, no text)."""
import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG))
from methods_eval import core  # noqa: E402

AL = Path("/workspace/participant/halo-assay-investigator/assay_lab")
RUN1 = AL / "methods_train/baseline/out/lightning_run1"
BASE = AL / "methods_train/baseline/out/lightning"
P1 = AL / "gateA_methods/prompts_methods_p1.jsonl"
LOCAL_XML = AL / "casestudy/raw/europepmc/fulltext"
FETCHED_XML = PKG / "_local_do_not_ship/nc_live1/nc_xml"
SEED, MODEL = 20261214, "TODO/methods-reader-r3"
RUNS = {
    "r3": {"rec": {"p1_prompts": P1, "p1_gen": RUN1 / "lightning_r3_methods_p1__gen.jsonl",
                   "p2_prompts": RUN1 / "prompts_r3_methods_p2.jsonl", "p2_gen": RUN1 / "lightning_r3_methods_p2__gen.jsonl"},
           "preds": AL / "methods_train/test/preds/r3/preds_base_extract.jsonl",
           "target": {"f1": 0.8, "tp": 26, "fp": 11, "fn": 2, "invalid": 1, "n": 163, "f1_ci95": [0.6154, 0.9091],
                      "mean_new_tokens": 2421.9},
           "target_open": {"n": 140, "tp": 24, "fp": 10, "fn": 1, "invalid": 1, "f1": 0.8136}, "open_ci": [0.6087, 0.9231]},
    "base_on": {"rec": {"p1_prompts": P1, "p1_gen": BASE / "lightning_methods_p1__gen.jsonl",
                        "p2_prompts": BASE / "prompts_methods_p2.jsonl", "p2_gen": BASE / "lightning_methods_p2__gen.jsonl"},
                "preds": BASE / "preds_methods/preds_base_extract.jsonl",
                "target": {"f1": 0.6866, "tp": 23, "fp": 16, "fn": 5, "invalid": 4, "n": 163, "f1_ci95": [0.4737, 0.8219],
                           "mean_new_tokens": 9945.9},
                "target_open": {"n": 140, "tp": 20, "fp": 14, "fn": 5, "invalid": 4, "f1": 0.678}},
}
CMP = ("pred", "attempt_used", "reasons", "fields", "kind_a1", "kind_a2", "new_tokens", "finish", "think_closed")


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def scenario(name, outroot, mode, extra, rec, no_tokenize=False):
    out = outroot / name
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*"):
        if f.is_file():
            f.unlink()
    port, logf = free_port(), out / "server_requests.jsonl"
    cmd = [sys.executable, "-I", "-B", str(PKG / "tests/fake_vllm_server.py"), "--port", str(port), "--model", MODEL,
           "--seed", str(SEED), "--log", str(logf), "--mode", mode] + sum([[f"--{k.replace('_', '-')}", str(v)] for k, v in rec.items()], [])
    if no_tokenize:
        cmd.append("--no-tokenize")
    srv = subprocess.Popen(cmd, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2)
                break
            except OSError:
                time.sleep(0.2)
        r = subprocess.run([sys.executable, "-I", "-B", str(PKG / "run_eval.py"), "--model", MODEL,
                            "--server-url", f"http://127.0.0.1:{port}/v1", "--data", str(PKG / "data"), "--seed", str(SEED),
                            "--out", str(out / "run"), "--overwrite", "--concurrency", "32"] + extra,
                           capture_output=True, text=True, timeout=1800)
    finally:
        srv.terminate()
        srv.wait()
    (out / "run_eval.stderr.txt").write_text(r.stderr)
    lines = [x for x in r.stdout.splitlines() if x.strip()]
    res = {"returncode": r.returncode, "stdout_lines": len(lines)}
    if r.returncode != 0 or len(lines) != 1:
        res["error_tail"] = r.stderr[-600:]
        return res, None
    res["result"] = json.loads(lines[0])
    reqs = core.read_jsonl(logf)
    res["server"] = {"requests": len(reqs), "status": {str(k): sum(q["status"] == k for q in reqs) for k in {q["status"] for q in reqs}},
                     "retry_requests": sum(q.get("n_messages") == 3 for q in reqs)}
    return res, out / "run"


def check_claims(run, cfg):
    test = {x["episode_id"]: x for x in core.read_jsonl(cfg["preds"])}
    mine = {x["claim_id"]: x for x in core.read_jsonl(run / "preds_extract.jsonl")}
    diffs = [(e, k, mine[e].get(k), test[e].get(k)) for e in mine for k in CMP if mine[e].get(k) != test[e].get(k)]
    want_p2 = {r["id"]: r for r in core.read_jsonl(cfg["rec"]["p2_prompts"]) if r["task"] == "scope_extract"
               and r["episode_id"] in mine}
    got_p2 = {r["id"]: r for r in core.read_jsonl(run / "prompts_p2.jsonl")}
    p2_same = set(want_p2) == set(got_p2) and all(want_p2[i]["messages"] == got_p2[i]["messages"]
                                                  and want_p2[i]["retry_of_kind"] == got_p2[i]["retry_of_kind"] for i in want_p2)
    return {"claims_compared": len(mine), "claims_missing_from_run": len(set(test) - set(mine)), "field_diffs": diffs[:20],
            "n_field_diffs": len(diffs), "retry_prompts_equal_test": p2_same, "retry_prompts": len(got_p2)}


def main():
    outroot = Path(sys.argv[1]) if len(sys.argv) > 1 else PKG / "_local_do_not_ship/dryrun"
    xml = FETCHED_XML if FETCHED_XML.is_dir() else LOCAL_XML
    report, ok = {"fetched_xml_used": xml == FETCHED_XML}, True
    plan = [("S1_r3_split_localxml", "r3", "split", ["--nc-xml-dir", str(LOCAL_XML)], False),
            ("S2_r3_raw_fetchedxml", "r3", "raw", ["--nc-xml-dir", str(xml)], False),
            ("S3_r3_split_notokenize_nonc", "r3", "split", ["--no-nc"], True),
            ("S4_failure_unknown_prompts", "r3", "split", ["--no-nc"], False),
            ("S5_base_on_raw_fetchedxml", "base_on", "raw", ["--nc-xml-dir", str(xml)], False)]
    for name, run_name, mode, extra, notok in plan:
        cfg = RUNS[run_name]
        rec = dict(cfg["rec"])
        if name.startswith("S4"):
            rec["p1_prompts"] = rec["p2_prompts"]          # first-pass prompts unknown to the server -> HTTP 404
        res, run = scenario(name, outroot, mode, extra, rec, notok)
        if name.startswith("S4"):
            res["pass"] = res["returncode"] == 3 and res["stdout_lines"] == 0 and "SERVER FAILURE" in res.get("error_tail", "")
            ok &= res["pass"]
            report[name] = res
            continue
        if run is None:
            res["pass"] = False
            report[name] = res
            ok = False
            continue
        r = res["result"]
        res["claims"] = check_claims(run, cfg)
        if "--no-nc" in extra:
            want = {**cfg["target_open"], "f1_ci95": cfg["open_ci"]}
            got = {k: r[k] for k in want}
            res["claims"]["claims_missing_from_run"] -= 23            # the NC claims are not run in this scenario
            res["pass"] = (got == want and res["claims"]["n_field_diffs"] == 0 and res["claims"]["claims_missing_from_run"] == 0
                           and res["claims"]["retry_prompts_equal_test"] and r["nc"].get("skipped") is True)
        else:
            got = {k: r[k] for k in cfg["target"]}
            got_open = {k: r["open"][k] for k in cfg["target_open"]}
            res["claims"]["target_diff"] = {k: (got[k], cfg["target"][k]) for k in got if got[k] != cfg["target"][k]}
            res["pass"] = (got == cfg["target"] and got_open == cfg["target_open"] and r["nc"]["n_excluded"] == 0
                           and res["claims"]["n_field_diffs"] == 0 and res["claims"]["claims_missing_from_run"] == 0
                           and res["claims"]["retry_prompts_equal_test"]
                           and res["server"]["retry_requests"] == res["claims"]["retry_prompts"] == r["retries"]
                           and set(res["server"]["status"]) == {"200"})
        ok &= res["pass"]
        report[name] = res
    report["all_pass"] = ok
    (PKG / "tests/DRYRUN_RESULT.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: (v.get("pass") if isinstance(v, dict) else v) for k, v in report.items()}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
