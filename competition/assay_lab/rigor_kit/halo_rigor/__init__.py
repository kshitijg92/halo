"""halo_rigor: rigor checks for Halo post-training projects.

Five checks (prereg, leakage, baseline-ceiling, determinism, compare) plus a
Halo recipe/run-log reader. Pure standard library. Each check returns a
``Result`` that renders to JSON and to a markdown section.

The display name lives in one place (``BRAND``) so the kit can be renamed
(for example to "Nosy Parker") without touching the checks. The import
package name ``halo_rigor`` is separate and only matters to ``python -m``.
"""

BRAND = "halo_rigor"
__version__ = "0.1.0"
