"""Shared axis helpers for V3 builders (pure functions, stdlib only)."""
import hashlib

GROWTH_COLS = ("ref", "cell_line", "compound", "dose_uM", "density", "replicate", "endpoint")
# The dev/final challenge order (from growth_stage0/build.py CHALLENGE). Never used in training.
CHALLENGE_ORDER = ("endpoint", "replicate", "compound", "ref", "density", "dose_uM", "cell_line")
REGULAR_ORDER = ("ref", "cell_line", "compound", "dose_uM", "density", "replicate", "endpoint")


def growth_order_class(full_order) -> str:
    """Class of a full 7-column permutation (before any column is dropped). 'heldout' orders never appear in training."""
    full_order = tuple(full_order)
    if sorted(full_order) != sorted(GROWTH_COLS):
        raise ValueError("growth_order_class needs a permutation of all 7 growth columns")
    if full_order == CHALLENGE_ORDER:
        return "heldout"
    h = int(hashlib.sha256("|".join(full_order).encode()).hexdigest(), 16)
    return "heldout" if h % 3 == 0 else "train"


def generic_order_class(schema_id: str, full_order) -> str:
    """Held-out column-order class for v2/kill schemas: sha256(schema|order) mod 3 == 0 is held out."""
    h = int(hashlib.sha256((schema_id + "#" + "|".join(full_order)).encode()).hexdigest(), 16)
    return "heldout" if h % 3 == 0 else "train"


def episode_id(family: str, generator: str, seed: int, key: str) -> str:
    return hashlib.sha256(f"v3/{family}/{generator}/{seed}/{key}".encode()).hexdigest()[:24]
