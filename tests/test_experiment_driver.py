"""Fast checks for trial accounting and resuming a public experiment."""

import importlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

EXPERIMENTS = Path(__file__).resolve().parents[1] / "docs" / "experiments"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, EXPERIMENTS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ExperimentDriverTests(unittest.TestCase):
    def test_missing_middle_channel_does_not_shift_payload_labels(self):
        trials = load_script("trials")
        protocol = json.loads((EXPERIMENTS / "protocol.json").read_text())
        case = trials.resolve_cases(protocol, "E1")[1]
        channels = [SimpleNamespace(start_pos=0, interval=14),
                    SimpleNamespace(start_pos=1077, interval=21)]
        self.assertEqual(trials.match_streams(case["transmitters"], channels, 56), {0: 0, 2: 1})

    def test_resume_retries_error_and_keeps_completed_miss(self):
        driver = load_script("run")
        server = {"trial_workers": 1, "decoder_workers": 1, "blas_threads": 1}
        args = SimpleNamespace(experiment="E1", seed=7, trials=2, resume=False)
        case = {"name": "two"}
        miss = {"elapsed_s": 1.0, "channels": [{"state": "missed", "active_ber": 0.5}]}
        with TemporaryDirectory() as tmp, patch("builtins.print"), patch.object(driver, "git_revision", return_value=None):
            out = Path(tmp)
            records = [("two", 7, "done", miss), ("two", 8, "error", {"traceback": "simulated error"})]
            with patch.object(driver, "run_one", side_effect=records):
                self.assertEqual(driver.execute(args, [case], server, out), 1)
            args.resume = True
            with patch.object(driver, "run_one", return_value=("two", 8, "done", miss)) as retry:
                self.assertEqual(driver.execute(args, [case], server, out), 0)
                retry.assert_called_once_with(case, 8, 1)
            with sqlite3.connect(out / "trials.sqlite") as db:
                self.assertEqual(db.execute("SELECT count(*) FROM trials WHERE status='done'").fetchone()[0], 2)
            args.seed = 9
            with self.assertRaisesRegex(ValueError, "Checkpoint differs"):
                driver.execute(args, [case], server, out)


    def test_original_grids_keep_the_native_case_and_trial_counts(self):
        with patch.object(sys, "path", [str(EXPERIMENTS), *sys.path]):
            launcher = load_script("original")
        counts = {"E1": (1, 50), "E2": (18, 500), "E3": (6, 5),
                  "E4": (2250, 50), "E5": (546, 200), "E6": (1, 1)}
        for exp, expected in counts.items():
            with self.subTest(experiment=exp):
                module = importlib.import_module("benchmarks." + launcher.MODULES[exp])
                cases, defaults, repetitions = launcher.conditions(exp, module)
                self.assertEqual((len(defaults), repetitions), expected)
                self.assertTrue(set(defaults) <= cases.keys())
                if exp == "E1":
                    self.assertEqual(defaults, ["four"])
                if exp == "E2":
                    self.assertEqual((cases["50-bits"], cases["2000-bits"]), (50, 2000))
                if exp == "E4":
                    self.assertEqual(cases["297-at-59dB"], (59, 297))

    def test_original_preamble_subset_keeps_native_or_explicit_seed_range(self):
        from benchmarks import preamble_sequence_benchmark as benchmark

        with patch.object(benchmark, "write_header"), patch.object(benchmark, "append_row"), \
                patch.object(benchmark, "summarize"), patch("builtins.print"), \
                patch.object(benchmark, "run_one_case") as trial:
            benchmark.main(cases=[("1010101", 2)], repetitions=2)
            self.assertEqual([c.args[-1] for c in trial.call_args_list], [42300, 42301])
            trial.reset_mock()
            benchmark.main(cases=[("1010101", 2)], first_seed=7, repetitions=2)
            self.assertEqual([c.args[-1] for c in trial.call_args_list], [7, 8])


if __name__ == "__main__":
    unittest.main()
