"""Per-provider cost ledger and request cache for the reference panel. Adapted copy of ../common.py (that file is not modified).

One sqlite file per provider (providers.PROVIDERS[p]["ledger"], in this folder unless a path is given). Every request attempt
RESERVES an upper bound before it is sent and is SETTLED from the returned usage:
  hold = (UTF-8 bytes of the request messages + 1,024) x input price  +  completion cap x output price
  (a BPE token is at least one byte, and 1,024 tokens cover the provider's chat template / system preamble).
  cost = prompt_tokens x input price + completion_tokens x output price  (cached tokens charged at the FULL input price: conservative)
  list_cost = the same with the listed cached-input price (descriptive only).
Hard stop: settled costs + open holds (pending attempts and unknown outcomes) + the new hold must stay <= the stop given by the
caller, which may never exceed the provider's hard_stop_usd. A provider whose hard_stop_usd is 0 refuses every request.
Outcomes: 200 -> settled (usage above the hold, or completion above the cap, is a hard error); 400/401/403/404/422/429/529 -> released
(rejected before sampling); 408/5xx/timeouts/connection errors -> the hold is KEPT (unknown charge).
Cache: a settled 200 response is reused for a byte-identical request body (sha256 of the canonical JSON), so a rerun after an
infrastructure failure replays finished requests instead of paying again. Keys are never stored: the ledger holds request hashes,
tags, usage, costs and the scrubbed parsed response only.
"""
import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
_locks = {}
_glock = threading.Lock()


class BudgetStop(RuntimeError):
    pass


def dump(v):
    return json.dumps(v, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha(s):
    return hashlib.sha256(s.encode() if isinstance(s, str) else s).hexdigest()


class Ledger:
    def __init__(self, provider, provider_cfg, stop_usd, path=None):
        cap = provider_cfg["hard_stop_usd"]
        if not (0 < stop_usd <= cap):
            raise BudgetStop(f"{provider}: stop ${stop_usd:.2f} outside (0, provider hard stop ${cap:.2f}]")
        self.provider = provider
        self.stop_nd = int(round(stop_usd * 1e9))
        self.path = Path(path) if path else HERE / provider_cfg["ledger"]
        assert "final" not in str(self.path) and "/sealed/" not in str(self.path)
        with _glock:
            self.lock = _locks.setdefault(str(self.path), threading.Lock())
        with self.connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS calls (id INTEGER PRIMARY KEY, key TEXT, provider TEXT, model TEXT, run TEXT, tag TEXT,"
                       " hold_nd INTEGER, cost_nd INTEGER, list_cost_nd INTEGER, status TEXT, http_status INTEGER, response TEXT,"
                       " t_start REAL, t_end REAL)")
            db.execute("CREATE INDEX IF NOT EXISTS calls_key ON calls(key, status)")

    def connect(self):
        # Amendment A1 (Dec 5): close every connection on exit. sqlite3's own context manager commits or rolls back but
        # never closes, so each request leaked one file descriptor (panel1 reached 3,369 open handles in about 20 min).
        return _ClosingConnection(self.path)

    def committed_nd(self, db):
        tot, = db.execute("SELECT coalesce(sum(coalesce(cost_nd, hold_nd)),0) FROM calls").fetchone()
        return tot

    def cached(self, key):
        with self.lock, self.connect() as db:
            hit = db.execute("SELECT response FROM calls WHERE key=? AND status='ok' ORDER BY id LIMIT 1", (key,)).fetchone()
        return json.loads(hit[0]) if hit else None

    def reserve(self, key, model, run, tag, hold_nd, use_cache=True):
        """-> ("hit", response) or ("held", row id). Raises BudgetStop if the new hold would cross the stop."""
        with self.lock, self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if use_cache:
                hit = db.execute("SELECT response FROM calls WHERE key=? AND status='ok' ORDER BY id LIMIT 1", (key,)).fetchone()
                if hit:
                    return "hit", json.loads(hit[0])
            used = self.committed_nd(db)
            if used + hold_nd > self.stop_nd:
                raise BudgetStop(f"{self.provider} hard stop: committed ${used / 1e9:.4f} + hold ${hold_nd / 1e9:.4f} > ${self.stop_nd / 1e9:.2f}")
            rid = db.execute("INSERT INTO calls(key,provider,model,run,tag,hold_nd,status,t_start) VALUES(?,?,?,?,?,?,?,?)",
                             (key, self.provider, model, run, tag, hold_nd, "pending", time.time())).lastrowid
        return "held", rid

    def settle(self, rid, cost_nd, list_cost_nd, http_status, response):
        with self.lock, self.connect() as db:
            db.execute("UPDATE calls SET status='ok', cost_nd=?, list_cost_nd=?, http_status=?, response=?, t_end=? WHERE id=?",
                       (cost_nd, list_cost_nd, http_status, dump(response), time.time(), rid))

    def fail(self, rid, http_status, note, release):
        """release=True: rejected before sampling (cost 0). release=False: unknown outcome, the hold stays as committed spend."""
        with self.lock, self.connect() as db:
            db.execute("UPDATE calls SET status=?, cost_nd=?, http_status=?, t_end=? WHERE id=?",
                       (f"error:{note}"[:120], 0 if release else None, http_status, time.time(), rid))

    def spent(self):
        with self.lock, self.connect() as db:
            tot = self.committed_nd(db)
            cost, lcost, n_ok = db.execute("SELECT coalesce(sum(cost_nd),0), coalesce(sum(list_cost_nd),0), count(*) FROM calls"
                                           " WHERE status='ok'").fetchone()
            held, n_open = db.execute("SELECT coalesce(sum(hold_nd),0), count(*) FROM calls WHERE cost_nd IS NULL").fetchone()
        return {"committed_usd": tot / 1e9, "settled_usd": cost / 1e9, "settled_list_price_usd": lcost / 1e9, "open_holds_usd": held / 1e9,
                "requests_ok": n_ok, "open_or_unknown": n_open, "stop_usd": self.stop_nd / 1e9}

    def rows(self, run=None):
        with self.lock, self.connect() as db:
            q = "SELECT id, model, run, tag, hold_nd, cost_nd, list_cost_nd, status, http_status, t_start, t_end FROM calls"
            return db.execute(q + (" WHERE run=?" if run else ""), ((run,) if run else ())).fetchall()

class _ClosingConnection:
    """`with` wrapper: same commit/rollback as sqlite3.Connection's context manager, then close()."""

    def __init__(self, path):
        self.conn = sqlite3.connect(path, timeout=120)

    def __enter__(self):
        return self.conn.__enter__()

    def __exit__(self, *exc):
        try:
            return self.conn.__exit__(*exc)
        finally:
            self.conn.close()
