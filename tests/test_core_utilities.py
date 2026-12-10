"""Lightweight behavioral tests for core utilities."""

import io
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import molpeel
from molpeel.cli import (
    _get_default_generator,
    _resolve_generator,
    _validate_pipeline_params,
    get_run_params,
)
from molpeel.sim import ChannelModel, MCModel


class CoreUtilityTests(unittest.TestCase):
    """Exercise small, deterministic helpers without long simulations."""

    def test_default_generator_tracks_configured_size(self):
        """Default runs should use Settings.GENERATOR_SIZE, not a fixed matrix."""
        previous_size = molpeel.Settings.GENERATOR_SIZE
        try:
            molpeel.Settings.GENERATOR_SIZE = 4
            generator = _get_default_generator()
            self.assertEqual(generator, molpeel.Settings.GENERATOR_BANK[4])
            self.assertIsNot(generator, molpeel.Settings.GENERATOR_BANK[4])
        finally:
            molpeel.Settings.GENERATOR_SIZE = previous_size

    def test_missing_generator_resolves_to_settings_default(self):
        """CLI runs without --generator should fall back to Settings."""
        previous_size = molpeel.Settings.GENERATOR_SIZE
        try:
            molpeel.Settings.GENERATOR_SIZE = 5
            with patch.object(sys, "argv", ["main.py"]):
                params = get_run_params()
            self.assertIsNone(params["generator"])
            self.assertEqual(
                _resolve_generator(params["generator"]),
                molpeel.Settings.GENERATOR_BANK[5],
            )
        finally:
            molpeel.Settings.GENERATOR_SIZE = previous_size

    def test_generate_preamble_bits_returns_binary_string(self):
        """Generated preamble bits should be a non-empty binary string."""
        preamble = molpeel.generate_preamble_bits(molpeel.Settings.PREAMBLE_NUM)
        self.assertIsInstance(preamble, str)
        self.assertTrue(preamble)
        self.assertTrue(set(preamble).issubset({"0", "1"}))

    def test_legacy_triangular_preamble_orders(self):
        """Legacy PREAMBLE_NUM values should keep triangular spacing."""
        previous = molpeel.Settings.PREAMBLE_BITS
        try:
            molpeel.Settings.PREAMBLE_BITS = None
            self.assertEqual(molpeel.generate_preamble_bits(3), "1101001")
            self.assertEqual(molpeel.get_preamble_peak_offsets(3), [0, 1, 3, 6])
            self.assertEqual(molpeel.generate_preamble_bits(4), "11010010001")
            self.assertEqual(molpeel.get_preamble_peak_offsets(4), [0, 1, 3, 6, 10])
        finally:
            molpeel.Settings.PREAMBLE_BITS = previous

    def test_custom_preamble_bits_override_legacy_generator(self):
        """Exact preamble strings should be usable for ablation sweeps."""
        previous = molpeel.Settings.PREAMBLE_BITS
        try:
            molpeel.Settings.PREAMBLE_BITS = "1010101"
            self.assertEqual(molpeel.generate_preamble_bits(molpeel.Settings.PREAMBLE_NUM), "1010101")
            self.assertEqual(molpeel.get_preamble_peak_offsets(molpeel.Settings.PREAMBLE_NUM), [0, 2, 4, 6])
            self.assertEqual(molpeel.get_preamble_peak_count(molpeel.Settings.PREAMBLE_NUM), 4)
        finally:
            molpeel.Settings.PREAMBLE_BITS = previous

    def test_invalid_custom_preamble_rejected(self):
        """Custom preambles must be useful binary synchronization headers."""
        previous = molpeel.Settings.PREAMBLE_BITS
        try:
            molpeel.Settings.PREAMBLE_BITS = "0000000"
            with self.assertRaises(ValueError):
                molpeel.generate_preamble_bits(molpeel.Settings.PREAMBLE_NUM)
        finally:
            molpeel.Settings.PREAMBLE_BITS = previous

    def test_pipeline_validation_accepts_default_triangular_coverage(self):
        """The default 7-bit triangular preamble should fit G=4, extend=3."""
        previous_bits = molpeel.Settings.PREAMBLE_BITS
        previous_num = molpeel.Settings.PREAMBLE_NUM
        previous_extend = molpeel.Settings.DEFAULT_EXTENDED_BITS_NUM
        previous_oracle = molpeel.Settings.ORACLE_CHANNEL_PARAMS_ENABLED
        previous_full_oracle = molpeel.Settings.FULL_ORACLE_CHANNEL_INFO_ENABLED
        try:
            molpeel.Settings.PREAMBLE_BITS = None
            molpeel.Settings.PREAMBLE_NUM = 3
            molpeel.Settings.DEFAULT_EXTENDED_BITS_NUM = 3
            molpeel.Settings.ORACLE_CHANNEL_PARAMS_ENABLED = False
            molpeel.Settings.FULL_ORACLE_CHANNEL_INFO_ENABLED = False
            generator = molpeel.Settings.GENERATOR_BANK[4]
            chan_para = {
                1: [14, 56, 1.0],
                2: [17, 859, 1.0],
                3: [21, 1406, 1.0],
                4: [24, 2057, 1.0],
            }
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                _validate_pipeline_params(chan_para, generator)
            self.assertNotIn("Extension coverage", buffer.getvalue())
        finally:
            molpeel.Settings.PREAMBLE_BITS = previous_bits
            molpeel.Settings.PREAMBLE_NUM = previous_num
            molpeel.Settings.DEFAULT_EXTENDED_BITS_NUM = previous_extend
            molpeel.Settings.ORACLE_CHANNEL_PARAMS_ENABLED = previous_oracle
            molpeel.Settings.FULL_ORACLE_CHANNEL_INFO_ENABLED = previous_full_oracle

    def test_pipeline_validation_recommends_generator_size_first(self):
        """Longer triangular preambles should produce aligned G/extend advice."""
        previous_bits = molpeel.Settings.PREAMBLE_BITS
        previous_num = molpeel.Settings.PREAMBLE_NUM
        previous_extend = molpeel.Settings.DEFAULT_EXTENDED_BITS_NUM
        previous_oracle = molpeel.Settings.ORACLE_CHANNEL_PARAMS_ENABLED
        previous_full_oracle = molpeel.Settings.FULL_ORACLE_CHANNEL_INFO_ENABLED
        try:
            molpeel.Settings.PREAMBLE_BITS = None
            molpeel.Settings.PREAMBLE_NUM = 4
            molpeel.Settings.DEFAULT_EXTENDED_BITS_NUM = 3
            molpeel.Settings.ORACLE_CHANNEL_PARAMS_ENABLED = False
            molpeel.Settings.FULL_ORACLE_CHANNEL_INFO_ENABLED = False
            generator = molpeel.Settings.GENERATOR_BANK[4]
            chan_para = {
                1: [14, 56, 1.0],
                2: [17, 859, 1.0],
                3: [21, 1406, 1.0],
                4: [24, 2057, 1.0],
            }
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                _validate_pipeline_params(chan_para, generator)
            output = buffer.getvalue()
            self.assertIn("Extension coverage (168 samples)", output)
            self.assertIn("preamble duration (264 samples)", output)
            self.assertIn("Settings.GENERATOR_SIZE to at least 7", output)
            self.assertIn("DEFAULT_EXTENDED_BITS_NUM to at least 5", output)
        finally:
            molpeel.Settings.PREAMBLE_BITS = previous_bits
            molpeel.Settings.PREAMBLE_NUM = previous_num
            molpeel.Settings.DEFAULT_EXTENDED_BITS_NUM = previous_extend
            molpeel.Settings.ORACLE_CHANNEL_PARAMS_ENABLED = previous_oracle
            molpeel.Settings.FULL_ORACLE_CHANNEL_INFO_ENABLED = previous_full_oracle

    def test_partial_triangular_preamble_matching_recovers_missing_peak(self):
        """Triangular spacing should identify timing from a peak subset."""
        previous_enabled = molpeel.Settings.PREAMBLE_PARTIAL_MATCH_ENABLED
        previous_min_peaks = molpeel.Settings.PREAMBLE_PARTIAL_MATCH_MIN_PEAKS
        try:
            molpeel.Settings.PREAMBLE_PARTIAL_MATCH_ENABLED = True
            molpeel.Settings.PREAMBLE_PARTIAL_MATCH_MIN_PEAKS = 3
            d, interval, err = molpeel.StationaryProcessor.non_continuous_matching(
                [15, 35, 65],
                4,
                [0, 1, 3, 6],
            )
            self.assertAlmostEqual(d, 5.0)
            self.assertAlmostEqual(interval, 10.0)
            self.assertAlmostEqual(err, 0.0)
        finally:
            molpeel.Settings.PREAMBLE_PARTIAL_MATCH_ENABLED = previous_enabled
            molpeel.Settings.PREAMBLE_PARTIAL_MATCH_MIN_PEAKS = previous_min_peaks

    def test_interval_bounds_reject_timing_aliases(self):
        """Explicit interval bounds should reject harmonic timing aliases."""
        previous_enabled = molpeel.Settings.PREAMBLE_PARTIAL_MATCH_ENABLED
        try:
            molpeel.Settings.PREAMBLE_PARTIAL_MATCH_ENABLED = False
            d, interval, err = molpeel.StationaryProcessor.non_continuous_matching(
                [0, 7, 21, 42],
                4,
                [0, 1, 3, 6],
                interval_min=10,
                interval_max=30,
            )
            self.assertIsNone(d)
            self.assertIsNone(interval)
            self.assertEqual(err, float("inf"))

            d, interval, err = molpeel.StationaryProcessor.non_continuous_matching(
                [0, 23, 69, 138],
                4,
                [0, 1, 3, 6],
                interval_min=10,
                interval_max=30,
            )
            self.assertAlmostEqual(d, 0.0)
            self.assertAlmostEqual(interval, 23.0)
            self.assertAlmostEqual(err, 0.0)
        finally:
            molpeel.Settings.PREAMBLE_PARTIAL_MATCH_ENABLED = previous_enabled

    def test_default_molpeel_channel_matches_legacy_one_bit_peak(self):
        """The fitted default channel should preserve legacy one-bit amplitude."""
        legacy_betas = [3, 0.025, 1.5, 1, 0, 0.1]
        saved_betas = list(ChannelModel.default_betas)

        def one_bit_peak(betas):
            model = MCModel(ChannelParam=betas)
            model.setInterval(14)
            model.setConsisTxOffset(0)
            return float(model.send("1", AddNoise=False).max())

        try:
            legacy_peak = one_bit_peak(legacy_betas)
            default_peak = one_bit_peak(saved_betas)
            self.assertAlmostEqual(default_peak, legacy_peak, places=12)
        finally:
            ChannelModel.set_default_betas(saved_betas)

    def test_interval_candidates_force_protocol_interval(self):
        """Candidate interval sets should snap timing to protocol values."""
        previous_enabled = molpeel.Settings.PREAMBLE_PARTIAL_MATCH_ENABLED
        try:
            molpeel.Settings.PREAMBLE_PARTIAL_MATCH_ENABLED = False
            d, interval, err = molpeel.StationaryProcessor.non_continuous_matching(
                [5, 29, 77, 149],
                4,
                [0, 1, 3, 6],
                interval_min=10,
                interval_max=30,
                interval_candidates=[14, 17, 21, 24],
            )
            self.assertAlmostEqual(interval, 24.0)
            self.assertIsNotNone(d)
            self.assertLess(err, 1e-9)

            d, interval, err = molpeel.StationaryProcessor.non_continuous_matching(
                [5, 28, 74, 143],
                4,
                [0, 1, 3, 6],
                interval_min=10,
                interval_max=30,
                interval_candidates=[14, 17, 21, 24],
            )
            self.assertIn(interval, [14, 17, 21, 24])
            self.assertNotEqual(interval, 23)
        finally:
            molpeel.Settings.PREAMBLE_PARTIAL_MATCH_ENABLED = previous_enabled

    def test_interval_range_unions_accept_multiple_windows(self):
        """Interval range unions should accept disjoint legal windows."""
        previous_enabled = molpeel.Settings.PREAMBLE_PARTIAL_MATCH_ENABLED
        try:
            molpeel.Settings.PREAMBLE_PARTIAL_MATCH_ENABLED = False
            d, interval, err = molpeel.StationaryProcessor.non_continuous_matching(
                [5, 21, 53, 101],
                4,
                [0, 1, 3, 6],
                interval_ranges=[(10, 12), (15, 17)],
            )
            self.assertAlmostEqual(interval, 16.0)
            self.assertAlmostEqual(d, 5.0)
            self.assertAlmostEqual(err, 0.0)

            d, interval, err = molpeel.StationaryProcessor.non_continuous_matching(
                [5, 19, 47, 89],
                4,
                [0, 1, 3, 6],
                interval_ranges=[(10, 12), (15, 17)],
            )
            self.assertIsNone(d)
            self.assertIsNone(interval)
            self.assertEqual(err, float("inf"))
        finally:
            molpeel.Settings.PREAMBLE_PARTIAL_MATCH_ENABLED = previous_enabled

    def test_interval_constraint_modes_build_estimator_args(self):
        """Config modes should map cleanly to estimator kwargs."""
        old_mode = molpeel.Settings.INTERVAL_CONSTRAINT_MODE
        old_global = molpeel.Settings.INTERVAL_GLOBAL_CONSTRAINTS
        old_per_channel = molpeel.Settings.INTERVAL_PER_CHANNEL_CONSTRAINTS
        try:
            molpeel.Settings.INTERVAL_CONSTRAINT_MODE = "none"
            self.assertEqual(
                molpeel.Settings.get_interval_estimator_args(1),
                {"interval_ranges": None, "interval_candidates": None},
            )

            molpeel.Settings.INTERVAL_CONSTRAINT_MODE = "global"
            molpeel.Settings.INTERVAL_GLOBAL_CONSTRAINTS = [(10, 12), (15, 17)]
            self.assertEqual(
                molpeel.Settings.get_interval_estimator_args(2),
                {
                    "interval_ranges": [(10.0, 12.0), (15.0, 17.0)],
                    "interval_candidates": [],
                },
            )

            molpeel.Settings.INTERVAL_CONSTRAINT_MODE = "per_channel"
            molpeel.Settings.INTERVAL_PER_CHANNEL_CONSTRAINTS = {
                1: [14],
                2: [(15, 19)],
            }
            self.assertEqual(
                molpeel.Settings.get_interval_estimator_args(1),
                {
                    "interval_ranges": [(14.0, 14.0)],
                    "interval_candidates": [14],
                },
            )
            self.assertEqual(
                molpeel.Settings.get_interval_estimator_args(2),
                {
                    "interval_ranges": [(15.0, 19.0)],
                    "interval_candidates": [],
                },
            )
        finally:
            molpeel.Settings.INTERVAL_CONSTRAINT_MODE = old_mode
            molpeel.Settings.INTERVAL_GLOBAL_CONSTRAINTS = old_global
            molpeel.Settings.INTERVAL_PER_CHANNEL_CONSTRAINTS = old_per_channel

    def test_convolutional_encode_preserves_binary_output(self):
        """Convolutional encoding should return a binary string."""
        generators = [[1, 1, 1], [1, 0, 1], [1, 0, 0]]
        encoded = molpeel.convolutional_encode("1011", generators, len(generators[0]))
        self.assertIsInstance(encoded, str)
        self.assertTrue(encoded)
        self.assertTrue(set(encoded).issubset({"0", "1"}))

    def test_received_signal_container_initializes(self):
        """`yRxData` should expose the received-data buffer attribute."""
        signal = molpeel.yRxData()
        self.assertTrue(hasattr(signal, "yRxData"))


if __name__ == "__main__":
    unittest.main()
