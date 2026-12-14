"""W7 sealed-step helpers: run a callable with stdout/stderr captured (never echoed), exceptions reduced to their class name;
sha256 / line counts of files. Callers print counts and hashes only."""
import contextlib
import hashlib
import io
import json
from pathlib import Path


def quiet(fn, *a, **k):
    """-> (ok, exc_class_name or None, return value, captured stdout, captured stderr line count). Output is never printed."""
    so, se = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(so), contextlib.redirect_stderr(se):
            rv = fn(*a, **k)
        return True, None, rv, so.getvalue(), len(se.getvalue().splitlines())
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) or e.code is None else "nonint"
        return code in (0, None), f"SystemExit({code})", None, so.getvalue(), len(se.getvalue().splitlines())
    except BaseException as e:  # noqa: BLE001
        return False, type(e).__name__, None, so.getvalue(), len(se.getvalue().splitlines())


def last_json(text):
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                continue
    return None


def nums(d, keys):
    """Only int/float/bool fields (and dicts of them, which hold counts) from d; strings never pass, except a 64-hex sha256."""
    out = {}
    for k in keys:
        v = (d or {}).get(k)
        if isinstance(v, (bool, int, float)) or v is None:
            out[k] = v
        elif isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v):
            out[k] = v
        elif isinstance(v, dict) and all(isinstance(x, (int, float)) for x in v.values()):
            out[k] = {"n_keys": len(v), "sum": sum(v.values())}
    return out


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
