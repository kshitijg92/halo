# Baseten panel, amendment A1 (operational): close ledger connections

Written by the coordinator (Claude Opus 5.5, main session) on Sat Dec  5 13:19:02 PST 2026 (`date`). This is an infrastructure fix only. Requests, decoding, sets, scoring and analysis are unchanged.

## What happened

- **First crash.** panel1 first stopped at 12:57 with `OSError [Errno 24] Too many open files`. It was resumed with `LimitNOFILE=65536` in `launch_panel.sh`, which is not hash-listed.
- **The real cause was a leak.** The open-handle count kept climbing on resume, by about 400 per minute, to 3,369 handles, every one of them `ledger_baseten.sqlite`.
- **Why.** `Ledger.connect()` returned a bare `sqlite3.Connection` used as `with self.connect() as db`. That context manager commits or rolls back but never closes, so each ledger operation left a descriptor open.
- **Stopping the run.** The coordinator stopped the unit at 13:17:32 with `systemctl --user stop`. At the leak rate it would have hit the 65,536 limit before the run finished.

## The fix

- **Code.** `ledger.py`: `connect()` now returns `_ClosingConnection`, a `with` wrapper with the same commit/rollback semantics that also calls `close()`. The old file is kept as `ledger.py.v1`.
- **Use sites.** Every use site is a `with ... as db` block (checked with grep), so nothing else changes.
- **Testing.** The fix was tested on a scratch ledger: 3,000 reserve/settle/spent cycles with no descriptor growth, the cache hit path, and BudgetStop.

## Resume

- **Run id.** The run resumes with the same id, panel1, as section 6 allows after an infrastructure failure.
- **No double charging.** Byte-identical requests already settled come from the ledger cache and are not paid twice.
- **Holds.** Requests in flight at the stop stay as committed holds (unknown outcome), as `ledger.fail(release=False)` semantics require. They count against the $70 stop.

## Hashes

`PREREG_BASETEN_PANEL.sha256` is rewritten to list this amendment and the new `ledger.py`. The original hash file is kept as `PREREG_BASETEN_PANEL.v1.sha256`.
