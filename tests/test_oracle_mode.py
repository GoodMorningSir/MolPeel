"""Tests for the known-channel-parameter ablation path."""

import unittest

import numpy as np

import molpeel
from molpeel.cli import (
    _build_full_oracle_channels,
    _find_effective_channel_delay,
    _find_oracle_preamble_peak,
)


class OracleModeTests(unittest.TestCase):
    """Exercise exact timing initialization without running a full benchmark."""

    def setUp(self):
        self._previous_preamble_bits = molpeel.Settings.PREAMBLE_BITS
        molpeel.Settings.PREAMBLE_BITS = None

    def tearDown(self):
        molpeel.Settings.PREAMBLE_BITS = self._previous_preamble_bits

    def test_known_preamble_peak_uses_exact_interval_pattern(self):
        interval = 10
        phase = 3
        signal = np.zeros(80)
        for i in range(4):
            signal[phase + (i * (i + 1) // 2) * interval] = 2.0

        self.assertEqual(
            _find_oracle_preamble_peak(signal, interval, n_peak=4),
            phase,
        )

    def test_known_preamble_peak_accepts_custom_offsets(self):
        interval = 10
        phase = 4
        signal = np.zeros(90)
        for offset in [0, 2, 4, 6]:
            signal[phase + offset * interval] = 2.0

        self.assertEqual(
            _find_oracle_preamble_peak(
                signal,
                interval,
                n_peak=4,
                peak_offsets=[0, 2, 4, 6],
            ),
            phase,
        )

    def test_effective_delay_skips_subthreshold_propagation_samples(self):
        waveform = np.array([0.0, 0.01, 0.05, 0.2, 2.0, 10.0, 5.0])
        self.assertEqual(
            _find_effective_channel_delay(waveform, peak_pos=5),
            3,
        )

    def test_channel_template_clone_applies_timing_and_amplitude(self):
        signal = np.zeros(80)
        signal[[2, 12, 32]] = 1.0
        channel = molpeel.ChanneModel_Rx(
            interval=10,
            peak1_x=2,
            yRx=signal,
            n_preamble=2,
            n_peak=3,
        )
        channel.key_point2 = [8, 0.25]

        cloned = channel.clone_with_known_timing(
            interval=12,
            amplitude_scale=2.0,
            yRx=signal,
        )

        self.assertEqual(cloned.interval, 12)
        self.assertEqual(cloned.key_point1, [2, 2.0])
        self.assertEqual(cloned.key_point2, [8, 0.5])

    def test_decoder_accepts_exact_initial_start_positions(self):
        signal = np.zeros(80)
        signal[[2, 12, 32]] = 1.0
        channel = molpeel.ChanneModel_Rx(
            interval=10,
            peak1_x=2,
            yRx=signal,
            n_preamble=2,
            n_peak=3,
        )
        channel.key_point2 = [8, 0.25]

        decoder = molpeel.DynamicDecoder(
            signal,
            [channel],
            start_pos_list=[17],
            detect_new_signals=False,
        )

        self.assertFalse(decoder.detect_new_signals)
        self.assertEqual(decoder.chnl_pred_list[0].start_pos, 17)
        self.assertEqual(decoder.chnl_pred_list[0].pred_end, 17)

    def test_full_oracle_fits_each_isolated_channel_independently(self):
        tx1 = molpeel.ChannelModel_Tx(
            10,
            5,
            1.0,
            n_preamble=molpeel.Settings.PREAMBLE_NUM,
        )
        tx2 = molpeel.ChannelModel_Tx(
            12,
            40,
            0.5,
            n_preamble=molpeel.Settings.PREAMBLE_NUM,
        )
        signal1 = tx1.transmit("101")
        signal2 = tx2.transmit("011")
        probe1 = tx1.generate_clean_probe()
        probe2 = tx2.generate_clean_probe()
        mixed = signal1 + signal2
        mixed.lock()
        stationary = molpeel.StationaryProcessor(
            n_preamble=molpeel.Settings.PREAMBLE_NUM
        )

        channels, starts = _build_full_oracle_channels(
            mixed,
            {1: signal1, 2: signal2},
            {1: probe1, 2: probe2},
            {1: [10, 5, 1.0], 2: [12, 40, 0.5]},
            stationary,
        )

        self.assertGreaterEqual(starts[0], 5)
        self.assertGreaterEqual(starts[1], 40)
        self.assertEqual([channel.interval for channel in channels], [10, 12])
        self.assertNotEqual(channels[0].key_point1[1], channels[1].key_point1[1])
        delay1 = starts[0] - 5
        np.testing.assert_allclose(
            channels[0].generate_bit_waveform(1),
            probe1.raw_data[
                5 + delay1:5 + delay1 + channels[0].sig_end
            ],
        )


if __name__ == "__main__":
    unittest.main()
