"""Self-test of extract_loop.run_loop with a FAKE transport (no network, no Modal, no Nebius). Uses a temporary ledger and output
under extract/selftest/ (deleted and re-created each run); the real ledger extract/nebius_ledger.jsonl is never touched.
Checks: (1) a full run answers every request and writes one ledger row per response; (2) a re-run resumes (nothing re-sent);
(3) --done-from skips requests answered in another file; (4) the budget stop fires before a chunk whose worst case would cross the
stop, and nothing is sent after it; (5) env STOP_USD can lower but never raise the $25 hard stop; (6) non-200 responses are not
treated as done (they are retried on the next run); (7) a disallowed model or max_tokens > 8000 is refused.
Run: python3 -I -B code/selftest_runner.py"""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/corpus2/code")
import extract_loop as L  # noqa: E402

D = Path("/workspace/participant/halo-assay-investigator/assay_lab/corpus2/extract/selftest")
assert "selftest" in str(D)
calls = []


def fake(part, workers, fail_ids=()):
    calls.append([r["req_id"] for r in part])
    out = []
    for r in part:
        if r["req_id"] in fail_ids:
            out.append({"req_id": r["req_id"], "status": 503, "attempts": 4, "error": "fake"})
        else:
            out.append({"req_id": r["req_id"], "status": 200, "attempts": 1, "usage": {"prompt_tokens": 1000, "completion_tokens": 400},
                        "content": json.dumps({"claims": []}), "model": r["model"]})
    return out


def mkreq(i, model="openai/gpt-oss-120b", mt=2000):
    return {"req_id": f"t{i:04d}", "model": model, "max_tokens": mt, "messages": [{"role": "user", "content": "x" * 2000}]}


def main():
    if D.exists():
        shutil.rmtree(D)
    D.mkdir(parents=True)
    req, out, led = D / "req.jsonl", D / "resp.jsonl", D / "ledger.jsonl"
    req.write_text("".join(json.dumps(mkreq(i)) + "\n" for i in range(50)))
    quiet = lambda s: None  # noqa: E731
    os.environ.pop("STOP_USD", None)
    # (6) first run: 3 requests fail with 503
    s = L.run_loop(req, out, "t1", led, lambda p, w: fake(p, w, fail_ids={"t0003", "t0010", "t0040"}), chunk=8, log=quiet)
    assert s["ok"] == 47 and s["bad"] == 3 and len(led.read_text().splitlines()) == 50, s
    # (2)+(6) resume: only the 3 failed ones are re-sent
    calls.clear()
    s = L.run_loop(req, out, "t2", led, fake, chunk=8, log=quiet)
    assert s["ok"] == 3 and sorted(x for c in calls for x in c) == ["t0003", "t0010", "t0040"], (s, calls)
    calls.clear()
    s = L.run_loop(req, out, "t3", led, fake, chunk=8, log=quiet)
    assert s["ok"] == 0 and not calls
    # (3) done-from: a second request file overlapping the first; answered ids are skipped
    req2, out2 = D / "req2.jsonl", D / "resp2.jsonl"
    req2.write_text("".join(json.dumps(mkreq(i)) + "\n" for i in range(40, 60)))
    calls.clear()
    s = L.run_loop(req2, out2, "t4", led, fake, chunk=8, done_from=str(out), log=quiet)
    assert sorted(x for c in calls for x in c) == [f"t{i:04d}" for i in range(50, 60)], calls
    # (4) budget stop: with STOP_USD just above the current ledger total, the next chunk's worst case crosses it
    spent = L.ledger_total(led)
    req3, out3 = D / "req3.jsonl", D / "resp3.jsonl"
    req3.write_text("".join(json.dumps(mkreq(i)) + "\n" for i in range(100, 140)))
    os.environ["STOP_USD"] = str(spent + L.worst_case([mkreq(0)] * 8) * 1.5)
    calls.clear()
    s = L.run_loop(req3, out3, "t5", led, fake, chunk=8, log=quiet)
    stop = float(os.environ["STOP_USD"])
    assert s["stopped"] and 1 <= len(calls) < 5 and s["ok"] == 8 * len(calls), (s, len(calls))
    assert L.ledger_total(led) < stop and L.ledger_total(led) + L.worst_case([mkreq(0)] * 8) >= stop
    # (5) env can lower, never raise
    os.environ["STOP_USD"] = "100"
    assert L.stop_usd() == 25.0
    os.environ["STOP_USD"] = "3.5"
    assert L.stop_usd() == 3.5
    os.environ["STOP_USD"] = "junk"
    assert L.stop_usd() == 25.0
    os.environ.pop("STOP_USD", None)
    # (7) refusals
    bad = D / "bad.jsonl"
    for r in (mkreq(1, model="other/model"), mkreq(1, mt=9000)):
        bad.write_text(json.dumps(r) + "\n")
        try:
            L.run_loop(bad, D / "x.jsonl", "t6", led, fake, log=quiet)
            raise AssertionError("not refused")
        except SystemExit:
            pass
    print(json.dumps({"selftest_runner": "PASS", "ledger_rows": len(led.read_text().splitlines()),
                      "fake_spend_usd": round(L.ledger_total(led), 4), "real_ledger_touched": False}))


if __name__ == "__main__":
    main()
