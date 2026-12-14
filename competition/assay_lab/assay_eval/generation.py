"""Engine-independent pieces of generation: the memory-budgeted static batch plan of the HF engine and the end-of-turn rule.

Qwen3-8B in bf16: K and V of 36 layers x 8 KV heads x 128 dims, 2 bytes each, plus about 80 KB of prefill activations per
prompt token. A batch is the longest remaining prompts, grown while its estimate fits the budget.
"""
from __future__ import annotations

KV_BYTES_PER_TOKEN = 2 * 36 * 8 * 128 * 2
ACT_BYTES_PER_TOKEN = 80_000


def length_order(lens: list) -> list:
    """Indices by prompt length, longest first; ties keep their input order (stable sort)."""
    return sorted(range(len(lens)), key=lambda i: -lens[i])


def group_size(order: list, lens: list, start: int, max_new: int, budget: float) -> int:
    """How many prompts, from order[start] on, the next batch takes under the byte budget (at least one)."""
    longest = lens[order[start]]
    n = 1
    while start + n < len(order) and (n + 1) * ((longest + max_new) * KV_BYTES_PER_TOKEN + longest * ACT_BYTES_PER_TOKEN) <= budget:
        n += 1
    return n


def truncate_at_eos(ids: list, eos_ids: list) -> tuple:
    """-> (ids through the first end-of-turn token, number of new tokens counting it, "eos" | "length")."""
    for q, t in enumerate(ids):
        if t in eos_ids:
            return ids[:q + 1], q + 1, "eos"
    return ids, len(ids), "length"
