"""Text normalisation and word 5-gram hashing shared by the G1b pool-hash export (run_gates.py) and the sealed
hash compare subprocess (sealed_hash_compare.py). Stdlib only; reads no files.

normalise: NFKC, casefold, every {slot} placeholder and every number -> "#", whitespace collapsed.
shingles : word 5-grams (a text shorter than 5 words is one shingle), blake2b-64 hashed."""
import hashlib
import re
import unicodedata

_SLOT = re.compile(r"\{[^{}]*\}")
_NUM = re.compile(r"\d+(?:[.,]\d+)*")
_WORD = re.compile(r"[^\W_]+|#", re.UNICODE)
N = 5


def normalise(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).casefold()
    s = _SLOT.sub(" # ", s)
    s = _NUM.sub(" # ", s)
    return " ".join(s.split())


def words(s: str) -> list:
    return _WORD.findall(normalise(s))


def h64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big")


def shingles(s: str, n: int = N) -> set:
    w = words(s)
    if not w:
        return set()
    if len(w) < n:
        return {h64("\x1f".join(w))}
    return {h64("\x1f".join(w[i:i + n])) for i in range(len(w) - n + 1)}


def full_hash(s: str) -> int:
    return h64(" ".join(words(s)))
