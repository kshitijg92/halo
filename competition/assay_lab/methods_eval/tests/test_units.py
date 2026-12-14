"""Unit tests (stdlib; CPU; no network beyond 127.0.0.1). Temporary files go under eval_pkg/_local_do_not_ship/.
  1 shim: modules load from vendor/; the vendored parse_m / rule_m / score_run1 selftests pass; a tampered vendor copy is refused
  2 NC pointers: encode/decode round trips; a letter or digit absent from the unit cannot be shipped as a literal, and text not
    taken verbatim from the unit cannot be spelled out from short pieces
  3 visible reply: raw and split server replies, unclosed reasoning, several markers, 'reasoning' vs 'reasoning_content'; and,
    when the recorded test generations are present (owner's machine), every recorded r3 and base reply (both arms, both passes)
    gives back its recorded `visible` in both server modes
  4 client: HTTP 503 is retried; a context-length 400 is answered by /tokenize and a capped max_tokens (offline runner's cap)
  5 data: HF download through a fake HF_ENDPOINT verifies against the pin; a changed data file is refused
Usage: python3 -I -B tests/test_units.py"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG))
from methods_eval import client as CL  # noqa: E402
from methods_eval import core, data, nc, shim  # noqa: E402

AL = Path("/workspace/participant/halo-assay-investigator/assay_lab")
RECORDED = [AL / "methods_train/baseline/out/lightning_run1/lightning_r3_methods_p1__gen.jsonl",
            AL / "methods_train/baseline/out/lightning_run1/lightning_r3_methods_p2__gen.jsonl",
            AL / "methods_train/baseline/out/lightning/lightning_methods_p1__gen.jsonl",
            AL / "methods_train/baseline/out/lightning/lightning_methods_p2__gen.jsonl"]
TMP = PKG / "_local_do_not_ship"


def server(handler_fn):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _go(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n).decode()) if n else None
            code, obj, raw = handler_fn(self.path, body)
            b = raw if raw is not None else json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        do_GET = do_POST = _go
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def t_shim():
    M = shim.load()
    with contextlib.redirect_stdout(io.StringIO()):
        M.PM._selftest()
        M.RM._selftest()
        M.S.selftest()
    TMP.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TMP) as d:
        v = Path(d) / "vendor"
        shutil.copytree(shim.VENDOR, v)
        (v / "rule_m.py").write_text((v / "rule_m.py").read_text() + "\n# edit\n")
        saved, shim.VENDOR = shim.VENDOR, v
        try:
            shim.verify_vendor()
            raise AssertionError("tampered vendor copy accepted")
        except shim.VendorError:
            pass
        finally:
            shim.VENDOR = saved
    return "ok"


def t_nc():
    hay = "The IC50 of sorafenib to 786-O cells was 1.6 ± 0.2 µmol/L.\nprev\nnext\nhint"
    for s in ("786-O", "1.6 ± 0.2 µmol/L", "The IC50 of sorafenib to 786-O ... was 1.6 ± 0.2 µmol/L", "", "..."):
        segs = nc.encode(s, hay)
        assert nc.decode(segs, hay) == s
        assert all(isinstance(x, list) or not any(ch.isalnum() for ch in x) for x in segs), segs
    for s in ("786-O cells were resistant", "Z"):
        try:
            nc.encode(s, hay)
            raise AssertionError(s)
        except nc.NotEncodable:
            pass
    for bad in ([["a", 1]], ["abc"], [[0, 10 ** 6]], [[0, 3], [4, 6]]):
        try:
            nc.decode(bad, hay)
            raise AssertionError(bad)
        except (ValueError, TypeError):
            pass
    return "ok"


def t_visible():
    vp = shim.load().RG.visible_part
    J = '{"exposure_hours": 1}'
    cases = [  # (message, opened_by_prompt, expected visible, expected mode)
        ({"content": "reasoning</think>\n" + J + "<|im_end|>"}, True, J, "raw"),
        ({"content": "reasoning cut by the length limit {\"draft\": 1}"}, True, "", "raw"),
        ({"content": "a</think>b</think>\n" + J}, True, J, "raw"),
        ({"content": J}, False, J, "raw"),
        ({"content": None, "reasoning_content": "never closed"}, True, "", "split"),
        ({"content": "\n" + J + "<|im_end|>", "reasoning_content": "r"}, True, J, "split"),
        ({"content": J, "reasoning_content": ""}, True, J, "split"),
        ({"content": J, "reasoning": "r"}, True, J, "split"),
        ({"content": "x</think>" + J, "reasoning_content": "r"}, True, J, "split"),
    ]
    for msg, opened, want, mode in cases:
        vis, raw, closed, m = CL.visible_from_message(msg, opened, vp)
        assert (vis, m) == (want, mode), (msg, vis, m)
    n = 0
    for f in RECORDED:
        if not f.exists():
            continue
        for g in core.read_jsonl(f):
            assert g["prompt_opens_think"] is True
            v_raw = CL.visible_from_message({"content": g["raw"]}, True, vp)[0]
            content = None if (not g["visible"] and g.get("think_closed") is False) else g["visible"]
            v_split = CL.visible_from_message({"content": content, "reasoning_content": g["raw"]}, True, vp)[0]
            assert v_raw == g["visible"] == v_split, g["id"]
            n += 1
    return f"ok ({n} recorded replies)"


def t_client():
    state = {"n503": 0, "bodies": []}

    def h(path, body):
        if path == "/tokenize":
            return 200, {"tokens": [0] * 20000, "count": 20000}, None
        if path == "/v1/chat/completions":
            state["bodies"].append(body)
            if body["messages"][0]["content"] == "busy" and state["n503"] < 2:
                state["n503"] += 1
                return 503, {"error": "busy"}, None
            if body["max_tokens"] > 32768 - 20000:
                return 400, {"error": {"message": "This model's maximum context length is 32768 tokens. However, you requested "
                                                  "36384 tokens"}}, None
            return 200, {"choices": [{"message": {"content": "r</think>{}<|im_end|>"}, "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 20000, "completion_tokens": 7}}, None
        return 404, {}, None
    srv, base = server(h)
    try:
        import time
        cl = CL.Client(base + "/v1/", "m", 7, shim.load().RG.visible_part)
        saved, time.sleep = time.sleep, (lambda s: None)
        try:
            row = cl.chat([{"role": "user", "content": "busy"}])
        finally:
            time.sleep = saved
        assert state["n503"] == 2 and row["visible"] == "{}" and row["new_tokens"] == 7 and row["server_mode"] == "raw", row
        b = state["bodies"][-1]
        assert b["max_tokens"] == 12768 and b["seed"] == 7 and b["top_k"] == 20 and b["chat_template_kwargs"] == {"enable_thinking": True}
        assert b["skip_special_tokens"] is False and b["temperature"] == 0.6 and b["top_p"] == 0.95
    finally:
        srv.shutdown()
    return "ok"


def t_data():
    files = {n: (PKG / "data" / n).read_bytes() for n in core.DATA_FILES}

    def h(path, body):
        name = path.rsplit("/", 1)[-1]
        if path.startswith("/datasets/someone/methods-eval/resolve/main/") and name in files:
            return 200, None, files[name]
        return 404, {"error": "nope"}, None
    srv, base = server(h)
    TMP.mkdir(exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=TMP) as d:
            os.environ["HF_ENDPOINT"] = base
            got = data.resolve("someone/methods-eval", Path(d) / "cache")
            dd = data.load(got)
            assert len(dd["claims"]) == 163 and len(dd["open"]) == 140 and len(dd["nc"]) == 23
            bad = Path(d) / "bad"
            shutil.copytree(PKG / "data", bad)
            (bad / "claims.jsonl").write_text((bad / "claims.jsonl").read_text().replace('"no"', '"yes"', 1))
            try:
                data.load(bad)
                raise AssertionError("changed data accepted")
            except data.DataError:
                pass
    finally:
        os.environ.pop("HF_ENDPOINT", None)
        srv.shutdown()
    return "ok"


def main():
    out = {}
    for name, fn in (("shim", t_shim), ("nc_pointers", t_nc), ("visible_reply", t_visible), ("client", t_client), ("data", t_data)):
        out[name] = fn()
    print(json.dumps({"test_units": "pass", **out}))


if __name__ == "__main__":
    main()
