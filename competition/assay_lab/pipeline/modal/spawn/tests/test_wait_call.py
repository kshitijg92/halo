"""CPU-only unit tests for wait_call.py's retry loop. No Modal client is created: the FunctionCall factory is a fake.
Run: /workspace/participant/.local/share/uv/tools/modal/bin/python -I -B tests/test_wait_call.py   (from assay_lab/modal/spawn)"""
import asyncio
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import modal.exception as mexc  # noqa: E402  (exception classes only; nothing connects)
import wait_call  # noqa: E402

REC = {"kind": "gpu", "label": "spawn_survival_test", "gpu": "H100", "wall_s": 241.3, "start": 1.0, "end": 242.3, "task_id": "ta-x",
       "steps": [{"cmd": ["bash", "-c", "sleep 240; echo done"], "rc": 0, "seconds": 240.1}]}


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class Service:
    """Fake Modal side. `events` drive successive long-poll get(timeout>0) calls:
      exc            raised at once (a network error); the next liveness probe fails too (API down)
      ("flaky", exc) raised at once, but the API answers the probe and the call is still unfinished
      ("slow", exc)  raised after the full long-poll on the fake clock ("not finished yet" when exc is builtin TimeoutError)
      ("result", x)  the call finishes with x (a value, or an exception carried by the result); later gets keep returning it
      value          the call finishes with this value
    When `events` runs out: the final result if set, else a slow builtin TimeoutError."""

    def __init__(self, events, clock):
        self.events, self.clock = list(events), clock
        self.final, self.has_final, self.probe_fail = None, False, 0
        self.log = []

    def _final(self):
        if isinstance(self.final, BaseException):
            raise self.final
        return self.final

    def get(self, timeout):
        self.log.append(("get", timeout))
        if timeout == 0:  # non-blocking re-check / --status
            if self.has_final:
                return self._final()
            raise TimeoutError()
        if not self.events:
            if self.has_final:
                return self._final()
            self.clock.t += timeout
            raise TimeoutError()
        item = self.events.pop(0)
        if isinstance(item, tuple):
            tag, x = item
            if tag == "slow":
                self.clock.t += timeout
                raise x
            if tag == "flaky":
                raise x
            if tag == "result":
                self.final, self.has_final = x, True
                return self._final()
        if isinstance(item, BaseException):
            self.probe_fail += 1
            raise item
        self.final, self.has_final = item, True
        return item

    def num_inputs(self):
        self.log.append(("probe",))
        if self.probe_fail:
            self.probe_fail -= 1
            raise mexc.ConnectionError("probe: Deadline exceeded")
        return 1


class Handle:
    def __init__(self, svc):
        self.svc = svc

    def get(self, timeout=None):
        return self.svc.get(timeout)

    def num_inputs(self):
        return self.svc.num_inputs()

    def cancel(self, *a, **k):
        raise AssertionError("wait_call cancelled the call")


class Harness:
    def __init__(self, events, factory_failures=()):
        self.clock, self.sleeps, self.handles = Clock(), [], 0
        self.svc = Service(events, self.clock)
        self.factory_failures = list(factory_failures)
        self.buf = io.StringIO()
        self.out = wait_call.Out()
        self.out.f = self.buf

    def factory(self, call_id):
        assert call_id == "fc-TEST"
        if self.factory_failures:
            self.svc.probe_fail += 1
            raise self.factory_failures.pop(0)
        self.handles += 1
        return Handle(self.svc)

    def sleep(self, s):
        self.sleeps.append(s)
        self.clock.t += s

    def run(self, **kw):
        return wait_call.wait("fc-TEST", self.out, poll=60, factory=self.factory, classes=wait_call._Classes(mexc),
                              sleep=self.sleep, clock=self.clock, **kw)

    def results(self):
        return [x for x in self.buf.getvalue().splitlines() if x.startswith("JOB_RESULT ")]


class TestWait(unittest.TestCase):
    def test_network_errors_then_result(self):
        h = Harness([ConnectionError("Deadline exceeded"), TimeoutError("rpc"), mexc.ConnectionError("Deadline exceeded"),
                     asyncio.CancelledError(), ("slow", TimeoutError()), OSError("net down"), mexc.ServiceError("unavailable"),
                     REC], factory_failures=[mexc.ConnectionError("from_id: no route")])
        self.assertEqual(h.run(), 0)
        res = h.results()
        self.assertEqual(res, ["JOB_RESULT " + json.dumps(REC)])  # byte-identical to lab_v3.job's print
        self.assertEqual(json.loads(res[0].split(" ", 1)[1]), REC)
        self.assertTrue(all(s > 0 for s in h.sleeps))
        self.assertNotIn("REMOTE_FAILED", h.buf.getvalue())

    def test_long_outage_never_gives_up(self):
        h = Harness([mexc.ConnectionError("Deadline exceeded")] * 200 + [REC])
        self.assertEqual(h.run(max_unknown=5), 0)
        self.assertEqual(max(h.sleeps), 120)
        self.assertGreater(h.clock.t, 200 * 100)  # ~6.6 h of outage survived

    def test_deadline_on_longpoll_while_api_answers_is_not_terminal(self):
        # the observed failure: the long-poll's RPC hits "Deadline exceeded" while short RPCs still work; call still running
        h = Harness([("flaky", mexc.ConnectionError("Deadline exceeded"))] * 10 + [("slow", TimeoutError())] * 3 + [REC])
        self.assertEqual(h.run(max_unknown=5), 0)
        self.assertIn("re-check: call still running", h.buf.getvalue())

    def test_fast_builtin_timeout_is_not_a_hot_loop(self):
        h = Harness([TimeoutError()] * 8 + [REC])
        self.assertEqual(h.run(), 0)
        self.assertEqual(h.sleeps[:6], [5, 10, 20, 40, 80, 120])

    def test_long_pending_no_sleep(self):
        h = Harness([("slow", TimeoutError())] * 25 + [REC])
        self.assertEqual(h.run(), 0)
        self.assertEqual(h.sleeps, [])
        self.assertIn("still running", h.buf.getvalue())

    def test_remote_oserror_result_terminates(self):
        # _process_result re-raises a remote exception with its original type: an OSError from the container must not loop forever
        for exc in (OSError("[Errno 5] Input/output error: /vol/spend"), TimeoutError("remote"), mexc.ConnectionError("remote commit")):
            h = Harness([ConnectionError("blip"), ("result", exc)])
            self.assertEqual(h.run(), 5, exc)
            self.assertIn("REMOTE_FAILED: the same error 3 times", h.buf.getvalue())
            self.assertEqual(h.results(), [])

    def test_remote_marker_terminates_at_once(self):
        exc = TimeoutError()  # even a bare builtin TimeoutError, if it came from the container (append_modal_tb sets __line_cache__)
        exc.__line_cache__ = {}
        h = Harness([("result", exc)])
        self.assertEqual(h.run(), 5)
        self.assertEqual(h.sleeps, [])

    def test_result_seen_on_recheck(self):
        h = Harness([("flaky", ConnectionError("x"))])
        h.svc.final, h.svc.has_final = REC, True  # finished while the long-poll was failing
        self.assertEqual(h.run(), 0)
        self.assertEqual(h.results(), ["JOB_RESULT " + json.dumps(REC)])

    def test_terminal_subclasses_not_retried(self):
        for exc, code in ((mexc.OutputExpiredError(), 3), (mexc.FunctionTimeoutError("28800s"), 4),
                          (mexc.RemoteError("boom"), 5), (mexc.FunctionCallError("boom"), 5), (mexc.InputCancellation("cancelled"), 5),
                          (mexc.InternalFailure("x"), 5)):
            h = Harness([ConnectionError("x"), exc, REC])
            self.assertEqual(h.run(), code, exc)
            self.assertEqual(h.results(), [])
            self.assertEqual(h.svc.events, [REC])  # REC never reached

    def test_differing_errors_bounded_when_api_answers(self):
        h = Harness([("result", None)])
        h.svc.events = []
        errs = iter([ValueError(f"weird {i}") for i in range(100)])

        def bad_get(timeout):
            raise next(errs)
        h.svc.get = bad_get
        self.assertEqual(h.run(max_unknown=4), 6)

    def test_keyboard_interrupt_propagates(self):
        h = Harness([KeyboardInterrupt()])
        with self.assertRaises(KeyboardInterrupt):
            h.run()

    def test_result_file(self):
        d = Path(tempfile.mkdtemp())
        h = Harness([REC])
        self.assertEqual(h.run(result_file=str(d / "r.json")), 0)
        self.assertEqual(json.loads((d / "r.json").read_text()), REC)


class TestStatus(unittest.TestCase):
    def _status(self, svc_setup):
        h = Harness([])
        svc_setup(h.svc)
        rc = wait_call.status("fc-TEST", h.out, factory=h.factory, classes=wait_call._Classes(mexc), sleep=h.sleep)
        return rc, h.buf.getvalue()

    def test_running(self):
        rc, out = self._status(lambda s: None)
        self.assertEqual(rc, 1)
        self.assertIn("STATUS RUNNING", out)

    def test_done(self):
        def setup(s):
            s.final, s.has_final = REC, True
        rc, out = self._status(setup)
        self.assertEqual(rc, 0)
        self.assertIn("JOB_RESULT " + json.dumps(REC), out)

    def test_unknown_after_network_errors(self):
        def setup(s):
            errs = iter([ConnectionError("a"), mexc.ConnectionError("b"), ValueError("c")])

            def g(timeout):
                raise next(errs)
            s.get = g
        rc, out = self._status(setup)
        self.assertEqual(rc, 2)
        self.assertIn("STATUS UNKNOWN", out)

    def test_expired(self):
        def setup(s):
            s.final, s.has_final = mexc.OutputExpiredError(), True
        rc, _ = self._status(setup)
        self.assertEqual(rc, 3)


class TestCallId(unittest.TestCase):
    def test_read(self):
        p = Path(tempfile.mkdtemp()) / "x.log.callid"
        p.write_text("fc-ABC123\n")
        self.assertEqual(wait_call.read_call_id(str(p)), "fc-ABC123")
        self.assertEqual(wait_call.read_call_id("fc-XYZ"), "fc-XYZ")


if __name__ == "__main__":
    unittest.main(verbosity=2)
