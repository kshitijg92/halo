"""Assay Lab evaluation: one offline command that scores a model on both task families (growth, Cell Painting).

Entry point: ``python competition/assay_lab/run_eval.py`` (see ../README.md). The environments and strict scorers under
``../envs/`` are byte-identical copies of the frozen originals and are sha256-checked at import (``paths.check_envs``).
"""

VERSION = "1.0"
