"""Tests for deterministic channel-template residual correction."""

import unittest

import numpy as np

import molpeel


class ResidualManagementTests(unittest.TestCase):
    """Verify that known-prefix fitting improves a biased channel template."""

    def setUp(self):
        self.original_enabled = molpeel.Settings.RESIDUAL_CHANNEL_CORRECTION_ENABLED
        self.original_rate = (
            molpeel.Settings.RESIDUAL_INITIAL_CORRECTION_LEARNING_RATE
        )
        molpeel.Settings.RESIDUAL_CHANNEL_CORRECTION_ENABLED = True
        molpeel.Settings.RESIDUAL_INITIAL_CORRECTION_LEARNING_RATE = 1.0

    def tearDown(self):
        molpeel.Settings.RESIDUAL_CHANNEL_CORRECTION_ENABLED = self.original_enabled
        molpeel.Settings.RESIDUAL_INITIAL_CORRECTION_LEARNING_RATE = (
            self.original_rate
        )

    def _make_channel(self):
        signal = np.zeros(200)
        signal[[4, 14, 34]] = 1.0
        channel = molpeel.ChanneModel_Rx(
            interval=10,
            peak1_x=4,
            yRx=signal,
            n_preamble=2,
            n_peak=3,
        )
        channel.key_point2 = [11, 0.0]
        return channel

    def test_regularized_prefix_fit_reduces_template_error(self):
        channel = self._make_channel()
        prefix = "1101001"
        base = channel.generate_wave_prediction(
            prefix,
            include_correction=False,
        )
        true_correction = np.zeros(channel.sig_end)
        true_correction[1:8] = np.array(
            [0.05, 0.18, 0.32, 0.25, 0.12, -0.05, -0.08]
        )
        observed = np.array(base, copy=True)
        for bit_index, bit in enumerate(prefix):
            if bit != "1":
                continue
            start = bit_index * channel.interval
            end = min(start + channel.sig_end, len(observed))
            observed[start:end] += true_correction[:end - start]

        diagnostics = channel.learn_waveform_correction(
            prefix,
            observed,
            max_norm_ratio=1.0,
        )

        self.assertIsNotNone(diagnostics)
        self.assertLess(
            diagnostics["mse_after"],
            diagnostics["mse_before"],
        )
        self.assertGreater(
            np.linalg.norm(channel.waveform_correction_profile),
            0.0,
        )

    def test_exact_probe_does_not_learn_an_extra_correction(self):
        channel = self._make_channel()
        exact = np.linspace(0.0, 1.0, channel.sig_end)
        channel.set_exact_bit_waveform(exact)

        diagnostics = channel.learn_waveform_correction("11", np.ones(50))

        self.assertIsNone(diagnostics)
        np.testing.assert_allclose(
            channel.waveform_correction_profile,
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
