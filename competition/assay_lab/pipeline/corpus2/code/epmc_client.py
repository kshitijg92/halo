"""Polite Europe PMC REST client shared by the corpus2 search and fetch steps. Stdlib only.

- Only https://www.ebi.ac.uk/europepmc/webservices/rest/ URLs are allowed (asserted).
- Generic User-Agent 'batch-client/1.0'; no email, name or other personal detail in any request.
- Global rate limit: at most 1 request per GAP seconds across all threads (GAP = 0.25 s -> <= 4 req/s; brief: <= 5 req/s).
- Retry with exponential backoff on 429 / 5xx / network errors (Retry-After honoured, capped); 4xx other than 429 is final.
- Every HTTP attempt is logged to a JSONL ledger: run id, run-start time from `date`, monotonic offset (s) from run start,
  URL, status, bytes, elapsed seconds, attempt number.
Responses are untrusted data: callers write them to disk and parse them as data only."""
import json
import subprocess
import threading
import time
import urllib.error
import urllib.request

BASE = "https://www.ebi.ac.uk/europepmc/webservices/rest/"
UA = "batch-client/1.0"
GAP = 0.25
RETRY_STATUS = {429, 500, 502, 503, 504}


def date_now():
    return subprocess.run(["date", "+%Y-%m-%dT%H:%M:%S%z"], capture_output=True, text=True).stdout.strip()


class Client:
    def __init__(self, ledger_path, run_id, max_attempts=6, timeout=90):
        self.ledger_path = ledger_path
        self.run_id = run_id
        self.run_start = date_now()
        self.t0 = time.monotonic()
        self.lock = threading.Lock()
        self.wlock = threading.Lock()
        self.last = 0.0
        self.max_attempts = max_attempts
        self.timeout = timeout
        self.n = 0

    def _log(self, rec):
        rec = {"run_id": self.run_id, "run_start_date": self.run_start, **rec}
        with self.wlock:
            with open(self.ledger_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

    def _wait(self):
        with self.lock:
            now = time.monotonic()
            w = self.last + GAP - now
            if w > 0:
                time.sleep(w)
            self.last = time.monotonic()
            self.n += 1

    def get(self, url):
        """-> (status or None, body bytes). Retries on 429/5xx/network errors."""
        assert url.startswith(BASE), url
        body, status = b"", None
        for att in range(1, self.max_attempts + 1):
            self._wait()
            t_req = time.monotonic()
            retry_after = None
            try:
                req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    status, body = r.status, r.read()
            except urllib.error.HTTPError as e:
                status = e.code
                try:
                    body = e.read()[:2000]
                except Exception:  # noqa: BLE001
                    body = b""
                ra = e.headers.get("Retry-After") if e.headers else None
                if ra and ra.strip().isdigit():
                    retry_after = min(120, int(ra.strip()))
            except Exception as e:  # noqa: BLE001  network / timeout
                status, body = None, repr(e)[:300].encode()
            self._log({"t_offset_s": round(t_req - self.t0, 3), "url": url, "status": status, "bytes": len(body),
                       "elapsed_s": round(time.monotonic() - t_req, 3), "attempt": att})
            if status is not None and status not in RETRY_STATUS:
                return status, body
            if att < self.max_attempts:
                time.sleep(retry_after if retry_after is not None else min(60, 2 ** att))
        return status, body
