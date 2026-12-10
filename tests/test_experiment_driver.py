"""Fast checks for trial accounting and resuming a public experiment."""

import importlib.util
import json
from pathlib import Path
import sqlite3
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


if __name__ == "__main__":
    unittest.main()
