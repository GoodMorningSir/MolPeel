"""Generate a mixture of two, three, or four transmitters and recover their payloads."""

import argparse
import random
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import molpeel
from molpeel.cli import build_receiver


# Each case uses the first N packets. Offsets and symbol intervals are in samples.
PACKETS = (
    (14, 56, "0101001101011010"),
    (17, 859, "1001001101100101"),
    (21, 1133, "0010110111000110"),
    (24, 1469, "1110001010010110"),
)
DEFAULT_PLOTS = {
    2: Path("molpeel-demo.png"),
    3: Path("results/three-transmitters.png"),
    4: Path("results/four-transmitters.png"),
}


def plot_residual(decoder, output):
    first, second = decoder.chnl_pred_list
    preamble_end = second.start_pos + len(second.preamble_bits) * second.interval
    start = max(0, second.start_pos - 5 * second.interval)
    end = min(len(decoder.yRx), preamble_end + 4 * second.interval)
    samples = np.arange(start, end)
    observed = decoder.yRx[start:end]
    first_wave = first.pred[start:end]
    residual = observed - first_wave
    scale = max(np.max(np.abs(observed)), np.finfo(float).eps)

    fig, axes = plt.subplots(3, 1, figsize=(8.4, 4.25), sharex=True,
                             height_ratios=[0.25, 1, 1], layout="constrained")
    ribbon, upper, lower = axes
    ribbon.set_ylim(0, 1)
    ribbon.set_axis_off()
    ribbon.text(second.start_pos - 0.35 * second.interval, 0.5, "Tx 2 preamble",
                ha="right", va="center", fontsize=10, color="#235e56")
    for index, bit in enumerate(second.preamble_bits):
        left = second.start_pos + index * second.interval
        ribbon.axvspan(left, left + second.interval, color="#dceee7", ec="white")
        ribbon.text(left + 0.5 * second.interval, 0.5, str(bit), va="center",
                    ha="center", fontsize=11, fontweight="bold", color="#20584f")

    panels = [
        (upper, observed, first_wave, "Received signal", "Mixture", "Tx 1 fit", "#a6572c"),
        (lower, residual, second.pred[start:end], "After subtracting Tx 1", "Residual", "Tx 2 fit", "#167062"),
    ]
    for ax, signal, fit, title, label, model_label, color in panels:
        ax.axvspan(second.start_pos, preamble_end, color="#eaf4ef", linewidth=0)
        ax.plot(samples, signal / scale, color="#243c53", lw=1.65, label=label)
        ax.plot(samples, fit / scale, color=color, lw=1.7, ls="--", label=model_label)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1.015), ncol=2,
                  frameon=False, fontsize=9, borderaxespad=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#a3b2b9")
        ax.grid(axis="y", color="#d5dfe3", lw=0.65)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0, labelsize=9)
    # Use one concentration scale so the reader can see what subtraction removed.
    lower.sharey(upper)
    upper.autoscale(axis="y")
    lower.set_xlim(samples[0], samples[-1])
    lower.set_xlabel("Sample index from the aligned start of Tx 1")
    fig.supylabel("Relative concentration", fontsize=10)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


def plot_multiple_transmitters(decoder, observation, overlap, output):
    """Show the shared packet window and what the receiver sees at each arrival."""
    channels = decoder.chnl_pred_list
    fig, axes = plt.subplots(len(channels) + 1, 1, figsize=(8.4, 2.0 + len(channels)),
                             height_ratios=[1.6] + [1] * len(channels), layout="constrained")
    scale = max(np.max(np.abs(observation)), np.finfo(float).eps)

    overview = axes[0]
    overview.plot(observation / scale, color="#243c53", lw=1)
    left, right = overlap
    overview.axvspan(left, right, color="#f4d49b", alpha=0.7,
                     label=f"All {len(channels)} packets active ({right - left} samples)")
    overview.set(xlim=(0, len(observation) - 1), xlabel="Sample index in the exported mixture")
    overview.set_title("Observed mixture", loc="left", fontsize=12, fontweight="bold")
    overview.legend(loc="lower right", bbox_to_anchor=(1, 1.015), frameon=False, fontsize=9)

    explained = np.zeros_like(decoder.yRx)
    for number, (ax, channel) in enumerate(zip(axes[1:], channels), start=1):
        if number > 1:
            ax.sharex(axes[1])
            ax.sharey(axes[1])
        interval = channel.interval
        prefix_end = len(channel.preamble_bits)
        begin = max(0, channel.start_pos - 2 * interval)
        end = min(len(explained), channel.start_pos + (prefix_end + 3) * interval)
        symbols = (np.arange(begin, end) - channel.start_pos) / interval
        residual = decoder.yRx[begin:end] - explained[begin:end]
        ax.axvspan(0, prefix_end, color="#e3f1eb", label="Shared preamble")
        ax.plot(symbols, residual / scale, color="#243c53", lw=1.55, label="Remaining signal")
        ax.plot(symbols, channel.pred[begin:end] / scale, "--", color="#167062",
                lw=1.65, label="Channel fit")
        ax.set_ylabel(f"Tx {number}", rotation=0, ha="right", va="center", fontweight="bold")
        ax.set_xlim(-2, prefix_end + 3)
        ax.tick_params(axis="x", labelbottom=number == len(channels))
        if number == 1:
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=3,
                      borderaxespad=0, frameon=False, fontsize=9)
        explained += channel.pred

    for ax in axes:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#a3b2b9")
        ax.grid(axis="y", color="#d5dfe3", lw=0.65)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0, labelsize=8)
    axes[-1].set_xlabel("Coded symbols from each transmitter’s detected start")
    fig.supylabel("Relative concentration", fontsize=10)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transmitters", type=int, choices=tuple(DEFAULT_PLOTS), default=2,
                        help="Number of overlapping packets to generate (default: 2).")
    parser.add_argument("--output", type=Path, help="Override the example's waveform plot path.")
    parser.add_argument("--save-trace", type=Path, metavar="CSV",
                        help="Save the observed mixture as one concentration sample per row.")
    parser.add_argument("--verbose", action="store_true", help="Show channel discovery diagnostics.")
    args = parser.parse_args()
    output = args.output or DEFAULT_PLOTS[args.transmitters]
    if args.save_trace is not None and args.save_trace.resolve() == output.resolve():
        parser.error("--output and --save-trace require different file paths")
    random.seed(7)
    np.random.seed(7)
    generator = molpeel.Settings.GENERATOR_BANK[molpeel.Settings.GENERATOR_SIZE]
    packets = PACKETS[:args.transmitters]
    mixture = molpeel.yRxData()
    encoded_lengths = []
    for interval, offset, payload in packets:
        tx = molpeel.ChannelModel_Tx(interval, offset, 1.0,
                                     n_preamble=molpeel.Settings.PREAMBLE_NUM,
                                     viterbi_gen=generator)
        mixture += tx.transmit(payload)
        encoded_lengths.append(len(tx.encode_data[0]))

    diagnostics = nullcontext() if args.verbose else redirect_stdout(StringIO())
    with diagnostics:
        decoder = build_receiver(mixture, generator)
        streams = decoder.decode(MAX_SIGNAL_NUM=len(packets))
    if len(streams) != len(packets):
        raise SystemExit(f"Discovered {len(streams)} of {len(packets)} transmitters.")
    prefix_length = len(molpeel.generate_preamble_bits(molpeel.Settings.PREAMBLE_NUM)
                        + molpeel.Settings.CHECK_CODE)
    for index, ((_, _, sent), stream, end) in enumerate(zip(packets, streams, encoded_lengths), 1):
        received = molpeel.viterbi_decode(stream[prefix_length:end], generator, len(generator[0]))
        print(f"Tx {index}  sent {sent}  recovered {received}")
        if received != sent:
            raise SystemExit(f"Payload mismatch on transmitter {index}")
    if len(packets) == 2:
        plot_residual(decoder, output)
    else:
        last_start = max(offset for _, offset, _ in packets)
        first_end = min(offset + interval * length
                        for (interval, offset, _), length in zip(packets, encoded_lengths))
        print(f"All {len(packets)} packets active on input samples [{last_start}, {first_end}).")
        plot_multiple_transmitters(decoder, mixture.yRxData, (last_start, first_end), output)
    print(f"Waveform saved to {output}")
    if args.save_trace is not None:
        args.save_trace.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(args.save_trace, mixture.yRxData, delimiter=",")
        print(f"Trace saved to {args.save_trace}")


if __name__ == "__main__":
    main()
