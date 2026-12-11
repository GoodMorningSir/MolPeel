"""Fast checks for trial accounting and resuming a public experiment."""

import csv
import importlib
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

EXPERIMENTS = Path(__file__).resolve().parents[1] / "benchmarks"


def load_script(name):
    return importlib.import_module("benchmarks.shared." + name)


class ExperimentDriverTests(unittest.TestCase):
    def test_missing_middle_channel_does_not_shift_payload_labels(self):
        trials = load_script("packet_trials")
        protocol = json.loads((EXPERIMENTS / "config" / "tutorial_cases.json").read_text())
        case = trials.resolve_cases(protocol, "E6")[1]
        channels = [SimpleNamespace(start_pos=0, interval=14),
                    SimpleNamespace(start_pos=1077, interval=21)]
        self.assertEqual(trials.match_streams(case["transmitters"], channels, 56), {0: 0, 2: 1})

    def test_tutorial_ids_match_catalog_and_load_earlier_profiles(self):
        driver = load_script("catalog")
        trials = load_script("packet_trials")
        profile = json.loads((EXPERIMENTS / "config" / "tutorial_cases.json").read_text())
        keys = {key for key, (_, action, _) in driver.EXPERIMENTS.items() if action == "benchmark"}
        self.assertEqual(keys, set(profile["experiments"]))
        earlier = dict(profile)
        earlier.pop("schema_version")
        earlier["experiments"] = {"E6": profile["experiments"]["E4"]}
        cases = trials.resolve_cases(profile, "E4")
        self.assertEqual([row["name"] for row in cases], ["two-known", "four-known"])
        self.assertEqual(trials.resolve_cases(earlier, "E4"), cases)

    def test_resume_retries_error_and_keeps_completed_miss(self):
        driver = load_script("checkpoint_runner")
        server = {"trial_workers": 1, "decoder_workers": 1, "blas_threads": 1}
        args = SimpleNamespace(experiment="E6", seed=7, trials=2, resume=False)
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
        launcher = load_script("sweep_runner")
        counts = {"E6": (1, 50), "E11": (18, 500), "E17": (6, 5),
                  "E12": (2250, 50), "E13": (546, 200), "E4": (1, 1)}
        for exp, expected in counts.items():
            with self.subTest(experiment=exp):
                module = importlib.import_module("benchmarks." + launcher.MODULES[exp])
                cases, defaults, repetitions = launcher.conditions(exp, module)
                self.assertEqual((len(defaults), repetitions), expected)
                self.assertTrue(set(defaults) <= cases.keys())
                if exp == "E6":
                    self.assertEqual(defaults, ["four"])
                if exp == "E11":
                    self.assertEqual((cases["50-bits"], cases["2000-bits"]), (50, 2000))
                if exp == "E12":
                    self.assertEqual(cases["297-at-59dB"], (59, 297))

    def test_original_preamble_subset_keeps_native_or_explicit_seed_range(self):
        from benchmarks import E_17_shared_preambles as benchmark

        with patch.object(benchmark, "write_header"), patch.object(benchmark, "append_row"), \
                patch.object(benchmark, "summarize"), patch("builtins.print"), \
                patch.object(benchmark, "run_one_case") as trial:
            benchmark.main(cases=[("1010101", 2)], repetitions=2)
            self.assertEqual([c.args[-1] for c in trial.call_args_list], [42300, 42301])
            trial.reset_mock()
            benchmark.main(cases=[("1010101", 2)], first_seed=7, repetitions=2)
            self.assertEqual([c.args[-1] for c in trial.call_args_list], [7, 8])


class PaperExperimentTests(unittest.TestCase):
    def test_sensitivity_draw_changes_only_selected_receiver_parameter(self):
        from numpy.testing import assert_allclose
        trial = load_script("channel_model_trials")
        spec = [{"offset": 50, "interval": 14, "amplitude": 1.0}]
        base, = trial.receiver_parameters(spec, "baseline", 0, 61000)
        mild, = trial.receiver_parameters(spec, "D", 0.1, 61000)
        strong, = trial.receiver_parameters(spec, "D", 0.2, 61000)
        for key in base.keys() - {"D"}:
            self.assertEqual(base[key], mild[key])
        self.assertAlmostEqual(strong["D"] - base["D"], 2 * (mild["D"] - base["D"]))
        self.assertNotEqual(mild["D"], base["D"])
        tx = trial.molpeel.ChannelModel_Tx(14, 50, 1.0)
        wave = trial.calibrated_pulse(base)
        assert_allclose(wave, tx.generate_clean_probe().raw_data[50:50 + len(wave)], atol=1e-10)

    def test_preamble_replay_recognizes_both_concurrency_levels(self):
        replay = load_script("result_metrics")
        for count in (3, 4):
            with self.subTest(count=count):
                scores = {f"tx{tx}_recv(%)": "75" for tx in range(1, count + 1)}
                rows = [dict(scores, Transmitter_Count=str(count), Preamble_Bits=bits)
                        for bits in ("1101001", "1111111", "1010101")]
                result = replay.preambles(rows)["preambles.csv"]
                self.assertEqual(len(result), 3 * count)
                self.assertEqual({row["BER_pct"] for row in result}, {25.0})

    def test_interval_snapshot_missing_true_candidate_never_counts_as_a_hit(self):
        replay = load_script("result_metrics")
        ranks = {"per_event": {"event": {"rank": 2}}}
        fit = {"leave_one_event_out": {"baseline_top_score": ranks, "pairwise_logistic": ranks},
               "candidate_recall": {"per_event": {"event": {"candidate_has_true": False}}}}
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "fit.json"
            source.write_text(json.dumps(fit))
            events = replay.native_scorer_events("interval", source)
        self.assertEqual([r["learned"] for r in replay.scorer_metrics(events)["scorers.csv"]], [0, 0])

    def test_figure_9d_distinguishes_accessed_links_from_full_access_trials(self):
        paper = load_script("protocol_runner")
        case = paper.cases_for("9d")[1]
        ok = {"state": "decoded", "active_ber": 0.0}
        err = {"state": "decoded", "active_ber": 0.25}
        miss = {"state": "missed", "active_ber": 0.5}
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            with sqlite3.connect(out / "trials.sqlite") as db:
                db.execute("CREATE TABLE trials (name, seed, status, result)")
                for seed, channels in enumerate(([ok, err], [miss, err])):
                    db.execute("INSERT INTO trials VALUES (?, ?, 'done', ?)",
                               (case["name"], seed, json.dumps({"channels": channels})))
            paper.summarize_simulations("9d", [case], out)
            with (out / "panel.csv").open() as f:
                rows = {row["metric"]: row for row in csv.DictReader(f)}
            accessed = rows["post_ber_accessed_links"]
            full = rows["post_ber_full_access_trials"]
            self.assertEqual((accessed["eligible_observations"], full["eligible_observations"]), ("3", "2"))
            self.assertAlmostEqual(float(accessed["mean_pct"]), 50 / 3)
            self.assertEqual(float(full["mean_pct"]), 12.5)

    def test_scorer_replay_preserves_missing_candidates_in_the_denominator(self):
        replay = load_script("result_metrics")
        events = [{"learner": "interval", "event": "a", "baseline": "", "learned": "2"},
                  {"learner": "interval", "event": "b", "baseline": "1", "learned": "1"}]
        top1, top3 = replay.scorer_metrics(events)["scorers.csv"]
        self.assertEqual((top1["baseline"], top1["learned"]), (50.0, 50.0))
        self.assertEqual((top3["baseline"], top3["learned"]), (50.0, 100.0))

    def test_sensitivity_replay_counts_each_seed_once_and_skips_missing_scores(self):
        replay = load_script("result_metrics")
        one = dict(parameter="D", sigma="0.1", seed="1", tx1_encoded_bit_accuracy_pct="100",
                   tx2_encoded_bit_accuracy_pct="100", tx3_encoded_bit_accuracy_pct="")
        two = dict(one, seed="2", tx1_encoded_bit_accuracy_pct="80", tx3_encoded_bit_accuracy_pct="70")
        tables = replay.sensitivity([one, two])
        self.assertEqual([r["ber_pct"] for r in tables["means.csv"]], [10, 0, 30])
        self.assertEqual(len(tables["boxes.csv"]), 3)
        precise = dict(one, tx1_encoded_bit_accuracy_pct="95.48872180451127")
        box = replay.sensitivity([precise])["boxes.csv"][0]
        self.assertAlmostEqual(box["med"], 100 - 95.488722, places=10)
        with self.assertRaisesRegex(ValueError, "Duplicate trial"):
            replay.sensitivity([one, one])


if __name__ == "__main__":
    unittest.main()
