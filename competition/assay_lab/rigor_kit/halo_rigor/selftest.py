"""Run the kit's tests: ``python -m halo_rigor.selftest`` (add ``-q`` for less output).

Three suites: unit tests on synthetic data, CLI smoke tests, and incident replays on the project's real
artifacts (skipped when the artifacts are not on disk; set HALO_RIGOR_PROJECT_ROOT to point at them).
"""
from __future__ import annotations

import sys
import unittest

from . import BRAND, __version__


def main(argv: list | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    verbosity = 1 if "-q" in argv else 2
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for name in ("test_units", "test_cli", "test_incidents"):
        suite.addTests(loader.loadTestsFromName(f"{__package__}.tests.{name}"))
    print(f"{BRAND} {__version__} selftest")
    result = unittest.TextTestRunner(verbosity=verbosity).run(suite)
    skipped = len(result.skipped)
    print(f"\n{result.testsRun} tests, {len(result.failures)} failures, {len(result.errors)} errors, {skipped} skipped")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
