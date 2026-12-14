"""The judge's exact command, offline: run_eval.main with only the documented arguments, the data fetched from an "HF dataset"
and the NC papers fetched from "Europe PMC" (both served from localhost, from bytes loaded before the guard is installed), and
the model served by fake_vllm_server.py replaying the test's r3 generations (a separate process).
A process-wide audit hook refuses every open() under the repo (/workspace/participant/halo-assay-investigator/) outside eval_pkg/, so
the run proves that nothing reads the original Methods code or the repo's data.
Checks: (1) the r3 targets on key P, NC 23/23 rebuilt from the fetched XML, 18 Europe PMC requests >= 1 s apart; (2) a second run
into the same --out with --overwrite works (fresh nc_xml/<k>/) and gives the same line; (3) a third run without --overwrite
exits 4; (4) no open() was refused.
Usage: python3 -I -B tests/judge_path.py   (owner's machine: needs the recorded generations and the fetched XML)"""
import contextlib
import io
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
REPO = "/workspace/participant/halo-assay-investigator/"
AL = Path(REPO) / "assay_lab"
RUN1 = AL / "methods_train/baseline/out/lightning_run1"
REC = {"p1_prompts": AL / "gateA_methods/prompts_methods_p1.jsonl", "p1_gen": RUN1 / "lightning_r3_methods_p1__gen.jsonl",
       "p2_prompts": RUN1 / "prompts_r3_methods_p2.jsonl", "p2_gen": RUN1 / "lightning_r3_methods_p2__gen.jsonl"}
XML = PKG / "_local_do_not_ship/nc_live1/nc_xml"
OUT = PKG / "_local_do_not_ship/judge_path/out"
SEED, MODEL, DS = 20261214, "TODO/methods-reader-r3", "someone/methods-eval"
TARGET = {"f1": 0.8, "f1_ci95": [0.6154, 0.9091], "tp": 26, "fp": 11, "fn": 2, "invalid": 1, "n": 163, "mean_new_tokens": 2421.9}


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def main():
    sys.path.insert(0, str(PKG))
    files = {f"/datasets/{DS}/resolve/main/{n}": (PKG / "data" / n).read_bytes()
             for n in ("claims.jsonl", "prompts_open.jsonl", "nc_claims.jsonl")}
    xml = {f"/europepmc/webservices/rest/{p.stem}/fullTextXML": p.read_bytes() for p in XML.glob("*.xml")}
    hits = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            b = files.get(self.path) or xml.get(self.path)
            if self.path in xml:
                hits.append((time.monotonic(), self.headers.get("User-Agent")))
            self.send_response(200 if b is not None else 404)
            b = b if b is not None else b"{}"
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
    web = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=web.serve_forever, daemon=True).start()
    web_base = f"http://127.0.0.1:{web.server_address[1]}"

    port = free_port()
    vllm = subprocess.Popen([sys.executable, "-I", "-B", str(PKG / "tests/fake_vllm_server.py"), "--port", str(port), "--model", MODEL,
                             "--seed", str(SEED), "--log", str(OUT.parent / "server_requests.jsonl"), "--mode", "raw"]
                            + sum([[f"--{k.replace('_', '-')}", str(v)] for k, v in REC.items()], []), stderr=subprocess.DEVNULL)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(100):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2)
            break
        except OSError:
            time.sleep(0.2)

    import run_eval  # noqa: E402  (imports only methods_eval/*: nothing from the repo yet)
    from methods_eval import nc  # noqa: E402
    nc.EPMC = web_base + "/europepmc/webservices/rest/{pmcid}/fullTextXML"
    os.environ["HF_ENDPOINT"] = web_base
    refused = []
    pkg = str(PKG) + "/"

    def guard(event, args):
        if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            p = os.path.abspath(os.fsdecode(args[0]))
            if p.startswith(REPO) and not (p + "/").startswith(pkg):
                refused.append(p)
                raise PermissionError(f"judge_path guard: refused {p}")
    sys.addaudithook(guard)
    try:                                     # the guard must actually fire: open an original Methods file
        open(AL / "gateA_methods/rule_m.py").close()
        probe = "NOT refused"
    except PermissionError:
        probe = "refused"
        refused.clear()

    argv = ["--model", MODEL, "--server-url", f"http://127.0.0.1:{port}", "--data", DS, "--seed", str(SEED), "--out", str(OUT)]
    res = {}
    try:
        for name, extra in (("run1", ["--overwrite"]), ("run2_same_out_overwrite", ["--overwrite"]), ("run3_no_overwrite", [])):
            buf, t0 = io.StringIO(), len(hits)
            with contextlib.redirect_stdout(buf):
                rc = run_eval.main(argv + extra)
            lines = [x for x in buf.getvalue().splitlines() if x.strip()]
            r = {"rc": rc, "stdout_lines": len(lines)}
            if rc == 0 and len(lines) == 1:
                line = json.loads(lines[0])
                r["got"] = {k: line[k] for k in TARGET}
                r["nc"] = {k: line["nc"][k] for k in ("n", "n_expected", "n_excluded")}
                h = hits[t0:]
                r["epmc_requests"] = len(h)
                r["min_gap_s"] = round(min((b[0] - a[0] for a, b in zip(h, h[1:])), default=0), 3)
                r["user_agents"] = sorted({u for _, u in h})
            res[name] = r
    finally:
        vllm.terminate()
        vllm.wait()
        web.shutdown()
    ok = all(res[n]["rc"] == 0 and res[n]["got"] == TARGET and res[n]["nc"] == {"n": 23, "n_expected": 23, "n_excluded": 0}
             and res[n]["epmc_requests"] == 18 and res[n]["min_gap_s"] >= 1.0 and res[n]["user_agents"] == ["batch-client/1.0"]
             for n in ("run1", "run2_same_out_overwrite")) and res["run3_no_overwrite"]["rc"] == 4 and not refused \
        and probe == "refused"
    out = {"judge_path": "pass" if ok else "FAIL", "guard_probe": probe, **res, "refused_opens": refused[:10],
           "nc_xml_folders": sorted(p.name for p in (OUT / "nc_xml").iterdir())}
    print(json.dumps(out))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
