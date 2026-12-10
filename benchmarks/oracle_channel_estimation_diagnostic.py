"""Visualize timing-oracle channel templates against exact clean responses."""

import csv
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import molpeel
from benchmarks.runtime import output_dir
from molpeel.cli import (
    _build_oracle_channels,
    _prepare_oracle_received_signal,
)


OUTPUT_DIR = output_dir(Path(__file__).resolve().parent / "oracle_channel_diagnostics")
SEED = 20260623
BIT_LENGTH = 20
INTERVALS = [14, 17, 21, 24]
OFFSETS = [50, 853, 1400, 2051]
AMPLITUDES = [1.0, 1.0, 1.0, 1.0]


def random_bitstr(length):
    return "".join(random.choice("01") for _ in range(length))


def build_diagnostics(seed=SEED):
    """Generate comparison plots and return per-channel error metrics."""
    random.seed(seed)
    np.random.seed(seed)

    generator = molpeel.Settings.GENERATOR_BANK[
        molpeel.Settings.GENERATOR_SIZE
    ]
    chan_para = {
        idx: [INTERVALS[idx - 1], OFFSETS[idx - 1], AMPLITUDES[idx - 1]]
        for idx in range(1, 5)
    }

    transmitters = {}
    mixed_signal = molpeel.yRxData()
    clean_probes = {}
    for idx, (interval, offset, amplitude) in chan_para.items():
        tx = molpeel.ChannelModel_Tx(
            interval,
            offset,
            amplitude,
            n_preamble=molpeel.Settings.PREAMBLE_NUM,
            viterbi_gen=generator,
        )
        transmitters[idx] = tx
        payload_signal = tx.transmit(random_bitstr(BIT_LENGTH))
        clean_probes[idx] = tx.generate_clean_probe()
        mixed_signal += payload_signal

    processed_mixed = _prepare_oracle_received_signal(mixed_signal, chan_para)
    stationary = molpeel.StationaryProcessor(
        n_preamble=molpeel.Settings.PREAMBLE_NUM
    )
    estimated_channels, estimated_starts = _build_oracle_channels(
        processed_mixed,
        chan_para,
        stationary,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(
        len(estimated_channels),
        2,
        figsize=(14, 3.4 * len(estimated_channels)),
        constrained_layout=True,
    )
    metrics = []

    for row, (idx, estimated_channel) in enumerate(
        zip(chan_para, estimated_channels)
    ):
        interval, offset, _ = chan_para[idx]
        effective_start = estimated_starts[row]
        channel_delay = effective_start - offset
        estimated = estimated_channel.generate_bit_waveform(1)
        base_estimated = (
            estimated_channel._generate_parametric_bit_waveform()
        )
        probe = clean_probes[idx].raw_data
        exact = np.asarray(
            probe[effective_start:effective_start + estimated_channel.sig_end]
        )
        if len(exact) < len(estimated):
            exact = np.pad(exact, (0, len(estimated) - len(exact)))

        residual = estimated - exact
        base_residual = base_estimated - exact
        mse = float(np.mean(residual ** 2))
        nrmse = float(
            np.linalg.norm(residual) / max(np.linalg.norm(exact), 1e-12)
        )
        base_nrmse = float(
            np.linalg.norm(base_residual)
            / max(np.linalg.norm(exact), 1e-12)
        )
        correlation = float(np.corrcoef(estimated, exact)[0, 1])
        estimated_peak = int(np.argmax(estimated))
        exact_peak = int(np.argmax(exact))
        estimated_peak_value = float(np.max(estimated))
        exact_peak_value = float(np.max(exact))

        metrics.append({
            "channel": idx,
            "interval": interval,
            "offset": offset,
            "effective_start": effective_start,
            "channel_delay": channel_delay,
            "base_nrmse": base_nrmse,
            "mse": mse,
            "nrmse": nrmse,
            "correlation": correlation,
            "estimated_peak": estimated_peak,
            "exact_peak": exact_peak,
            "peak_position_error": estimated_peak - exact_peak,
            "estimated_peak_value": estimated_peak_value,
            "exact_peak_value": exact_peak_value,
            "peak_amplitude_ratio": (
                estimated_peak_value / max(exact_peak_value, 1e-12)
            ),
        })

        x = np.arange(len(estimated))
        axes[row, 0].plot(x, exact, label="Exact clean response", linewidth=2)
        axes[row, 0].plot(
            x,
            base_estimated,
            label="Base two-keypoint template",
            linestyle=":",
            linewidth=2,
        )
        axes[row, 0].plot(
            x,
            estimated,
            label="Residual-corrected template",
            linestyle="--",
            linewidth=2,
        )
        axes[row, 0].axvline(exact_peak, color="C0", alpha=0.25)
        axes[row, 0].axvline(estimated_peak, color="C1", alpha=0.25)
        axes[row, 0].set_title(
            f"Channel {idx}: interval={interval}, physical offset={offset}, "
            f"effective start={effective_start}\n"
            f"base NRMSE={base_nrmse:.4f}, corrected NRMSE={nrmse:.4f}"
        )
        axes[row, 0].set_xlabel("Samples relative to effective receive start")
        axes[row, 0].set_ylabel("Amplitude")
        axes[row, 0].grid(alpha=0.25)
        axes[row, 0].legend()

        axes[row, 1].plot(x, residual, color="C3")
        axes[row, 1].axhline(0.0, color="black", linewidth=0.8)
        axes[row, 1].fill_between(x, residual, 0.0, color="C3", alpha=0.2)
        axes[row, 1].set_title(
            f"Residual: estimate - exact\n"
            f"peak error={estimated_peak - exact_peak} samples, "
            f"amplitude ratio="
            f"{estimated_peak_value / max(exact_peak_value, 1e-12):.3f}"
        )
        axes[row, 1].set_xlabel("Samples relative to effective receive start")
        axes[row, 1].set_ylabel("Residual")
        axes[row, 1].grid(alpha=0.25)

    image_path = OUTPUT_DIR / "timing_oracle_vs_exact_channels.png"
    figure.suptitle(
        "Timing-oracle estimated templates versus exact clean channel responses",
        fontsize=15,
    )
    figure.savefig(image_path, dpi=180)
    plt.close(figure)

    csv_path = OUTPUT_DIR / "timing_oracle_channel_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=list(metrics[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(metrics)

    signal_processor = molpeel.SignalProcessor()
    normally_processed = signal_processor.process_signal(mixed_signal, x_offset=1)
    filtered = signal_processor.kalman_filter(normally_processed)
    filtered = signal_processor.adaptive_threshold_filter(filtered)
    filtered = signal_processor.retain_peak_points_filter(
        peak_points_num=stationary.n_peak + molpeel.Settings.PEAK_POINT_EXCE_CUT,
        yrx_data=filtered,
    )
    normal_channel, _ = stationary.estimate_channel(
        normally_processed,
        filtered,
        interval_dev=0,
        start_pos_dev=1,
    )

    first_interval, first_offset, _ = chan_para[1]
    timing_global_start = estimated_starts[0]
    timing_wave = estimated_channels[0].generate_bit_waveform(1)
    normal_wave = normal_channel.generate_bit_waveform(1)
    exact_probe = clean_probes[1].raw_data
    normal_global_start = len(mixed_signal.yRxData) - len(normal_channel.yRx)
    window_start = min(first_offset, timing_global_start, normal_global_start)
    window_end = max(
        timing_global_start + len(timing_wave),
        normal_global_start + len(normal_wave),
    )
    global_x = np.arange(window_start, window_end)
    exact_global = np.asarray(exact_probe[window_start:window_end])
    if len(exact_global) < len(global_x):
        exact_global = np.pad(
            exact_global,
            (0, len(global_x) - len(exact_global)),
        )
    timing_global = np.zeros(len(global_x))
    normal_global = np.zeros(len(global_x))
    timing_start = timing_global_start - window_start
    normal_start = normal_global_start - window_start
    timing_global[timing_start:timing_start + len(timing_wave)] = timing_wave
    normal_global[normal_start:normal_start + len(normal_wave)] = normal_wave

    alignment_figure, alignment_axis = plt.subplots(
        figsize=(12, 5),
        constrained_layout=True,
    )
    alignment_axis.plot(
        global_x,
        exact_global,
        label="Exact clean response",
        linewidth=2.5,
    )
    alignment_axis.plot(
        global_x,
        timing_global,
        label=f"Timing oracle effective start={timing_global_start}",
        linestyle="--",
        linewidth=2,
    )
    alignment_axis.plot(
        global_x,
        normal_global,
        label=f"Normal estimated effective start={normal_global_start}",
        linestyle="-.",
        linewidth=2,
    )
    alignment_axis.axvline(
        first_offset,
        color="C1",
        alpha=0.3,
        label="Physical tx_offset",
    )
    alignment_axis.axvline(
        normal_global_start,
        color="C2",
        alpha=0.3,
        label="Normal decoder origin",
    )
    alignment_axis.set_title(
        "Why free-position estimation can outperform exact tx_offset\n"
        f"physical offset={first_offset}, "
        f"timing-oracle effective start={timing_global_start}, "
        f"normal effective start={normal_global_start}, "
        f"timing delay={timing_global_start - first_offset} samples"
    )
    alignment_axis.set_xlabel("Global sample index")
    alignment_axis.set_ylabel("Amplitude")
    alignment_axis.grid(alpha=0.25)
    alignment_axis.legend()
    alignment_path = OUTPUT_DIR / "normal_vs_timing_oracle_alignment.png"
    alignment_figure.savefig(alignment_path, dpi=180)
    plt.close(alignment_figure)

    return image_path, alignment_path, csv_path, metrics


if __name__ == "__main__":
    image_path, alignment_path, csv_path, metrics = build_diagnostics()
    print(f"Image: {image_path}")
    print(f"Alignment image: {alignment_path}")
    print(f"Metrics: {csv_path}")
    for row in metrics:
        print(row)
