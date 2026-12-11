"""Smoke tests for repository entry points."""

import importlib
import unittest
from unittest.mock import patch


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

    def test_quick_use_applies_cli_seed_and_transmitter_pair(self):
        from molpeel import cli

        args = ["main.py", "--seed", "7", "--chan_para1", "[14,56,1]", "--tran_data1", "0101"]
        with (patch.object(cli, "DEBUG", False), patch("sys.argv", args),
              patch.object(cli.random, "seed") as python_seed,
              patch.object(cli.np.random, "seed") as numpy_seed,
              patch.object(cli, "print_stage"),
              patch.object(cli, "_validate_pipeline_params", side_effect=StopIteration) as validate):
            with self.assertRaises(StopIteration):
                cli.run()
        python_seed.assert_called_once_with(7)
        numpy_seed.assert_called_once_with(7)
        self.assertEqual(validate.call_args.args[0], {1: [14, 56, 1]})



if __name__ == "__main__":
    unittest.main()
