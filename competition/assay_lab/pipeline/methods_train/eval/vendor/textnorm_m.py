"""norm() copied verbatim from gateA_methods/common_m.py (whitespace / hyphen / micro-sign normalisation)."""
import re

HYPH = dict.fromkeys(map(ord, "‐‑‒–—−⁃﹣－"), "-")
SP = dict.fromkeys(map(ord, "       "), " ")


def norm(s):
    s = (s or "").translate(HYPH).translate(SP).replace("μ", "µ")
    return re.sub(r"\s+", " ", s).strip()
