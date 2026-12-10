"""Smoke tests for repository entry points."""

import importlib
import unittest


class EntrypointTests(unittest.TestCase):
    """Check that lightweight entry points import successfully."""

    def test_main_module_imports(self):
        """The repository-root CLI wrapper should be importable."""
        module = importlib.import_module("main")
        self.assertTrue(hasattr(module, "run"))

    def test_cli_module_imports(self):
        """The packaged CLI implementation should be importable."""
        module = importlib.import_module("molpeel.cli")
        self.assertTrue(callable(module.run))


if __name__ == "__main__":
    unittest.main()
