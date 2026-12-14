"""Growth equivalence: exact grid check of a candidate's formal translation against the intent.

Reference truth comes from the FROZEN growth env's decide() (overnight_assay/growth_stage0/growth.py, imported
read-only), with both controls opened and nulls allowed: supported = True, refuted = False, unresolved = None
(Kleene three-valued logic). Translations are evaluated with exact Fractions; any division by zero fails.
"""
import ast
import importlib.util
import itertools
import sys
from decimal import Decimal
from fractions import Fraction

sys.dont_write_bytecode = True
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3")
import guard  # noqa: E402

guard.install()
sys.path.insert(0, "/workspace/participant/halo-assay-investigator/assay_lab/v3/wording")
import common  # noqa: E402,F401

_spec = importlib.util.spec_from_file_location(
    "frozen_growth", "/workspace/participant/halo-assay-investigator/overnight_assay/growth_stage0/growth.py")
frozen_growth = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(frozen_growth)

INTENTS = ("loss", "half", "both", "either")
VERDICT_TO_K = {"supported": True, "refuted": False, "unresolved": None}

E_VALS = ["0", "0.01", "0.5", "1", "1.99", "2", "2.5", "3", "5", "7.77", "10", "12.34", "20", "33.33", "49.99",
          "50", "64", "99.99", "100", "128.5", "250.5", "400", "999", "1234.56", "5000"]


def grid():
    pts = set()
    for es in E_VALS:
        E = Decimal(es)
        Bs = [None, Decimal(0), E - 1, E - Decimal("0.01"), E, E + Decimal("0.01"), E + 1, 2 * E, E / 2, 10 * E]
        Vs = [None, Decimal(0), 2 * E - 1, 2 * E - Decimal("0.01"), 2 * E, 2 * E + Decimal("0.01"), 2 * E + 1, E,
              E / 2, 3 * E, 10 * E, E - Decimal("0.01")]
        for B, V in itertools.product(Bs, Vs):
            if (B is not None and B < 0) or (V is not None and V < 0):
                continue
            pts.add((E, B, V))
    return sorted(pts, key=lambda p: (p[0], -1 if p[1] is None else p[1], -1 if p[2] is None else p[2]))


GRID = grid()


def reference(intent):
    return [VERDICT_TO_K[frozen_growth.decide(intent, E, {"time_zero": B, "vehicle": V})] for E, B, V in GRID]


REF = {i: reference(i) for i in INTENTS}


def grid_stats():
    E_eq_B = sum(1 for E, B, V in GRID if B is not None and E == B)
    half_tie = sum(1 for E, B, V in GRID if V is not None and 2 * E == V)
    zeros = sum(1 for E, B, V in GRID if 0 in (E, B, V))
    nulls = sum(1 for E, B, V in GRID if B is None or V is None)
    return {"points": len(GRID), "ties_endpoint_eq_time_zero": E_eq_B, "ties_2x_endpoint_eq_vehicle": half_tie,
            "points_with_a_zero": zeros, "points_with_a_null": nulls}


# ---- Kleene helpers ------------------------------------------------------------------------------------------
def k_not(a):
    return None if a is None else (not a)


def k_and(vals):
    if any(v is False for v in vals):
        return False
    return None if any(v is None for v in vals) else True


def k_or(vals):
    if any(v is True for v in vals):
        return True
    return None if any(v is None for v in vals) else False


def k_xor(vals):
    if any(v is None for v in vals):
        return None
    return sum(bool(v) for v in vals) == 1


def _cmp(op, a, b):
    if a is None or b is None:
        return None
    return {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b, "==": a == b, "!=": a != b}[op]


def _frac(x):
    return None if x is None else Fraction(x)


# ---- translator A: structured clauses (gpt-oss-120b) ---------------------------------------------------------
def eval_structured(f):
    """Returns (truth_list, error). f = {representable, ambiguous, connective, negate_all, clauses[...]}"""
    if not f.get("representable", False):
        return None, "not_representable"
    if f.get("ambiguous", True):
        return None, "ambiguous"
    cl = f.get("clauses") or []
    con = f.get("connective")
    if con == "single" and len(cl) != 1:
        return None, "single_needs_one_clause"
    if con in ("and", "or", "xor") and len(cl) < 2:
        return None, "connective_needs_two_clauses"
    if con not in ("single", "and", "or", "xor"):
        return None, f"bad_connective:{con}"
    try:
        coefs = [(Fraction(str(c["left_coef"])), c["left_var"], c["op"], Fraction(str(c["right_coef"])), c["right_var"],
                  bool(c.get("negated"))) for c in cl]
    except Exception as e:
        return None, f"bad_clause:{type(e).__name__}"
    out = []
    for E, B, V in GRID:
        env = {"E": _frac(E), "B": _frac(B), "V": _frac(V)}
        vals = []
        for lc, lv, op, rc, rv, neg in coefs:
            if lv not in env or rv not in env or op not in ("<", "<=", ">", ">=", "==", "!="):
                return None, "bad_var_or_op"
            a = None if env[lv] is None else lc * env[lv]
            b = None if env[rv] is None else rc * env[rv]
            v = _cmp(op, a, b)
            vals.append(k_not(v) if neg else v)
        t = vals[0] if con == "single" else {"and": k_and, "or": k_or, "xor": k_xor}[con](vals)
        out.append(k_not(t) if f.get("negate_all") else t)
    return out, None


# ---- translator B: Python boolean expression over E, B, V (Qwen checker call) -------------------------------
_OPS = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!="}


def _ev(n, env):
    if isinstance(n, ast.Expression):
        return _ev(n.body, env)
    if isinstance(n, ast.BoolOp):
        vals = [_ev(v, env) for v in n.values]
        return k_and(vals) if isinstance(n.op, ast.And) else k_or(vals)
    if isinstance(n, ast.UnaryOp):
        v = _ev(n.operand, env)
        if isinstance(n.op, ast.Not):
            return k_not(v)
        if isinstance(n.op, ast.USub):
            return None if v is None else -v
        raise ValueError("unary op")
    if isinstance(n, ast.Compare):
        vals = [_ev(n.left, env)] + [_ev(c, env) for c in n.comparators]
        parts = [_cmp(_OPS[type(op)], vals[i], vals[i + 1]) for i, op in enumerate(n.ops)]
        return k_and(parts)
    if isinstance(n, ast.BinOp):
        a, b = _ev(n.left, env), _ev(n.right, env)
        if a is None or b is None:
            return None
        if isinstance(n.op, ast.Mult):
            return a * b
        if isinstance(n.op, ast.Add):
            return a + b
        if isinstance(n.op, ast.Sub):
            return a - b
        if isinstance(n.op, ast.Div):
            if b == 0:
                raise ZeroDivisionError("division by zero on the grid")
            return a / b
        raise ValueError("binop")
    if isinstance(n, ast.Name):
        if n.id not in env:
            raise ValueError(f"name {n.id}")
        return env[n.id]
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
        return Fraction(str(n.value))
    raise ValueError(type(n).__name__)


def eval_expr(expr):
    if not isinstance(expr, str) or not expr.strip():
        return None, "no_expr"
    expr = expr.replace("≤", "<=").replace("≥", ">=").replace("×", "*")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError:
        return None, "syntax"
    out = []
    try:
        for E, B, V in GRID:
            out.append(_ev(tree, {"E": _frac(E), "B": _frac(B), "V": _frac(V)}))
    except ZeroDivisionError:
        return None, "division_by_zero"
    except Exception as e:
        return None, f"eval:{type(e).__name__}:{str(e)[:40]}"
    return out, None


def diff_count(truth, intent):
    return sum(1 for a, b in zip(truth, REF[intent]) if a != b)


def classify(truth):
    """Which intents (if any) a truth table matches exactly."""
    return [i for i in INTENTS if truth is not None and diff_count(truth, i) == 0]


if __name__ == "__main__":
    import json
    print(json.dumps(grid_stats()))
    # self-test: the intents' own formulas reproduce the frozen decide() on every point, and are distinct
    forms = {"loss": "E < B", "half": "2*E <= V", "both": "E < B and 2*E <= V", "either": "E < B or 2*E <= V"}
    for i, fx in forms.items():
        t, err = eval_expr(fx)
        assert err is None and classify(t) == [i], (i, err, classify(t))
    # near misses must fail
    for i, fx in {"loss": "E <= B", "half": "2*E < V", "both": "E < B or 2*E <= V", "either": "(E < B) != (2*E <= V)",
                  "half_ratio": "E/V <= 0.5"}.items():
        t, err = eval_expr(fx)
        assert err is not None or not classify(t) or classify(t) != [i.split("_")[0]], (i, classify(t))
    s = {"representable": True, "ambiguous": False, "connective": "or", "negate_all": False,
         "clauses": [{"left_coef": 1, "left_var": "E", "op": "<", "right_coef": 1, "right_var": "B", "negated": False},
                     {"left_coef": 1, "left_var": "E", "op": ">", "right_coef": 0.5, "right_var": "V", "negated": True}]}
    t, err = eval_structured(s)
    assert err is None and classify(t) == ["either"], (err, classify(t))
    print("selftest ok")
