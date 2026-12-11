"""Diagnose extrema interval fitting on a reproducible multi-transmitter case.

The script compares the current combination-based extrema fit with a
Hough-style analytic shortcut:

    peak pair -> interval candidates
    d = peak - interval * preamble_offset -> start candidates
    robust preamble geometry score -> final interval/start

It is intentionally verbose-friendly so long runs expose their current stage.
"""

import argparse
import io
import json
import random
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import molpeel
from molpeel import cli


INTERVALS = [14, 17, 21, 24]
OFFSETS = [50, 853, 1400, 2051]
AMPLITUDES = [1.0, 1.0, 1.0, 1.0]


def log(verbose, message):
    if verbose:
        now = time.strftime("%H:%M:%S", time.localtime())
        print(f"[{now}] {message}", flush=True)


def reset_runtime_ids():
    molpeel.ChannelModel_Tx.next_id = 0
    molpeel.ChanneModel_Rx.next_id = 0
    molpeel.SignalProcessor.next_id = 0
    molpeel.StationaryProcessor.next_id = 0
    molpeel.DynamicDecoder.next_id = 0


def random_bitstr(length):
    return "".join(random.choice("01") for _ in range(length))


def build_case(seed, tx_count, bit_length, generator):
    random.seed(seed)
    np.random.seed(seed)
    tran_data = {idx: random_bitstr(bit_length) for idx in range(1, tx_count + 1)}
    chan_para = {
        idx: [INTERVALS[idx - 1], OFFSETS[idx - 1], AMPLITUDES[idx - 1]]
        for idx in range(1, tx_count + 1)
    }
    transmitters = {}
    isolated = {}
    yRx0 = molpeel.yRxData()
    for idx, params in chan_para.items():
        tx = molpeel.ChannelModel_Tx(
            params[0],
            params[1],
            params[2],
            n_preamble=molpeel.Settings.PREAMBLE_NUM,
            viterbi_gen=generator,
        )
        transmitters[idx] = tx
        signal = tx.transmit(tran_data[idx])
        isolated[idx] = signal
        yRx0 += signal
    return tran_data, chan_para, transmitters, isolated, yRx0


def run_decoder(yRx0, generator, verbose):
    signal_processor = molpeel.SignalProcessor()
    energy_scorer = None
    if molpeel.Settings.CHANNEL_ESTIMATION_ENERGY_SCORER == "online_linear":
        energy_scorer = molpeel.EnergyTimingOnlineScorer()
    stationary = molpeel.StationaryProcessor(
        n_preamble=molpeel.Settings.PREAMBLE_NUM,
        energy_scorer=energy_scorer,
    )

    log(verbose, "processing mixed signal")
    yRx = signal_processor.process_signal(yRx0, x_offset=1)
    filtered_yRx = signal_processor.kalman_filter(yRx)
    filtered_yRx = signal_processor.adaptive_threshold_filter(filtered_yRx)
    filtered_yRx = signal_processor.retain_peak_points_filter(
        peak_points_num=stationary.n_peak + molpeel.Settings.PEAK_POINT_EXCE_CUT,
        yrx_data=filtered_yRx,
    )

    log(verbose, "estimating initial channel")
    chnl_info1, _ = stationary.estimate_channel(
        yRx,
        filtered_yRx,
        interval_dev=0,
        start_pos_dev=1,
        channel_index=1,
        **molpeel.Settings.get_interval_estimator_args(1),
    )
    chnl_info1.reset_start_pos()
    if energy_scorer is not None:
        energy_scorer.learn_from_channel(chnl_info1, channel_index=1)
    cli._learn_known_prefix_correction(chnl_info1)

    decoder = molpeel.DynamicDecoder(
        chnl_info1.yRx,
        [chnl_info1],
        generator,
        energy_scorer=energy_scorer,
    )
    log(verbose, "running dynamic decoder")
    if verbose:
        decoded_bits = decoder.decode(MAX_SIGNAL_NUM=4)
        captured = ""
    else:
        stdout = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stdout):
            decoded_bits = decoder.decode(MAX_SIGNAL_NUM=4)
        captured = stdout.getvalue()
    return signal_processor, stationary, yRx, decoder, decoded_bits, captured


def crop_signal(signal, raw_crop, length):
    arr = np.asarray(signal.yRxData, dtype=float)
    end = raw_crop + length
    if len(arr) < end:
        arr = np.pad(arr, (0, end - len(arr)))
    return arr[raw_crop:end]


def local_max(values, center, radius):
    low = max(0, int(round(center)) - radius)
    high = min(len(values), int(round(center)) + radius + 1)
    if high <= low:
        return 0.0
    return float(np.max(values[low:high]))


def hough_interval_candidates(peaks, peak_offsets, low, high, top_k):
    votes = {}
    peaks = sorted(int(peak) for peak in peaks)
    for left_index, left_peak in enumerate(peaks):
        for right_peak in peaks[left_index + 1:]:
            gap = right_peak - left_peak
            for offset_index, left_offset in enumerate(peak_offsets):
                for right_offset in peak_offsets[offset_index + 1:]:
                    offset_gap = right_offset - left_offset
                    if offset_gap <= 0:
                        continue
                    interval = int(round(float(gap) / float(offset_gap)))
                    if interval < low or interval > high:
                        continue
                    err = abs(gap - interval * offset_gap)
                    votes.setdefault(interval, {"votes": 0, "err": 0.0})
                    votes[interval]["votes"] += 1
                    votes[interval]["err"] += err
    ranked = sorted(
        votes,
        key=lambda interval: (
            -votes[interval]["votes"],
            votes[interval]["err"] / max(votes[interval]["votes"], 1),
            interval,
        ),
    )
    return ranked[:top_k], votes


def hough_fit(signal, peaks, preamble, peak_offsets, *, low, high, top_k):
    positive = np.maximum(np.asarray(signal, dtype=float), 0.0)
    peaks = sorted(int(peak) for peak in peaks)
    intervals, interval_votes = hough_interval_candidates(
        peaks,
        peak_offsets,
        low,
        high,
        top_k,
    )
    one_offsets = list(peak_offsets)
    one_set = set(one_offsets)
    zero_offsets = [
        index for index, bit in enumerate(str(preamble))
        if bit == "0" and index not in one_set
    ]
    nonzero = positive[positive > 0]
    hit_floor = 0.05 * float(np.max(positive)) if len(positive) else 0.0
    if len(nonzero):
        median = float(np.median(nonzero))
        mad = float(np.median(np.abs(nonzero - median)))
        hit_floor = max(hit_floor, median + 0.5 * mad)

    candidates = []
    for interval in intervals:
        radius = max(1, int(round(max(2.0, 0.10 * interval))))
        max_start = min(
            len(positive) - 1,
            int(round(molpeel.Settings.CHANNEL_ESTIMATION_EXTREMA_MAX_START_INTERVALS * interval)),
        )
        start_votes = {}
        for peak in peaks:
            for offset in one_offsets:
                start = int(round(peak - interval * offset))
                if 0 <= start <= max_start:
                    start_votes[start] = start_votes.get(start, 0) + 1
        ranked_starts = sorted(
            start_votes,
            key=lambda start: (
                -start_votes[start],
                molpeel.Settings.CHANNEL_ESTIMATION_EXTREMA_LATE_START_WEIGHT
                * start / max(interval, 1),
                start,
            ),
        )[:32]
        for start in ranked_starts:
            hit_count = 0
            one_support = 0.0
            matched = []
            matched_offsets = []
            for offset_index, offset in enumerate(one_offsets):
                expected = start + interval * offset
                support = local_max(positive, expected, radius)
                one_support += np.log1p(max(support, 0.0))
                if support >= hit_floor:
                    hit_count += 1
                    nearest = min(peaks, key=lambda peak: abs(peak - expected))
                    if abs(nearest - expected) <= radius:
                        matched.append(nearest)
                        matched_offsets.append(offset)
            if hit_count < molpeel.Settings.CHANNEL_ESTIMATION_EXTREMA_MIN_HITS:
                continue

            zero_support = sum(
                np.log1p(max(local_max(positive, start + interval * offset, radius), 0.0))
                for offset in zero_offsets
            )
            late_penalty = (
                molpeel.Settings.CHANNEL_ESTIMATION_EXTREMA_LATE_START_WEIGHT
                * start / max(interval, 1)
            )
            if len(matched) >= 2:
                d_ref, s_ref, err = molpeel.StationaryProcessor.compute_sequence_with_fixed_interval(
                    matched,
                    matched_offsets,
                    interval,
                )
            else:
                d_ref, s_ref, err = float(start), float(interval), float("inf")
            if d_ref is None or s_ref is None:
                continue
            matched_offset_count = len(set(matched_offsets))
            missing_matched_count = max(0, len(one_offsets) - matched_offset_count)
            vote_count = interval_votes[interval]["votes"]
            vote_err = interval_votes[interval]["err"] / max(vote_count, 1)
            score = (
                2.5 * hit_count
                + one_support
                - 0.55 * zero_support
                - 0.40 * err
                - late_penalty
            )
            candidates.append({
                "score": float(score),
                "start": float(d_ref),
                "interval": float(s_ref),
                "err": float(err),
                "hit_count": int(hit_count),
                "matched_peak_count": int(matched_offset_count),
                "missing_matched_count": int(missing_matched_count),
                "one_support": float(one_support),
                "zero_support": float(zero_support),
                "late_penalty": float(late_penalty),
                "raw_start": int(start),
                "start_votes": int(start_votes.get(start, 0)),
                "interval_votes": int(vote_count),
                "interval_vote_err": float(vote_err),
                "matched": matched,
                "matched_offsets": matched_offsets,
            })
    candidates.sort(
        key=lambda item: (
            -item["score"],
            -item["hit_count"],
            item["start"],
            item["err"],
        )
    )
    return intervals, interval_votes, candidates


def make_plot(out_path, processed, pred_bg, true_tx4, residual, filtered, peaks, candidates, true_start):
    x0 = max(0, true_start - 220)
    x1 = min(len(processed), true_start + 620)
    x = np.arange(x0, x1)
    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True)
    axes[0].plot(x, processed[x0:x1], color="black", label="mixed yRx")
    axes[0].plot(x, pred_bg[x0:x1], color="tab:blue", alpha=0.75, label="decoded first 3")
    axes[0].plot(x, true_tx4[x0:x1], color="tab:green", alpha=0.9, label="true tx4")
    axes[0].axvline(true_start, color="tab:green", linestyle="--", label="true tx4 start")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(x, residual[x0:x1], color="tab:red", label="decoded residual")
    axes[1].plot(x, true_tx4[x0:x1], color="tab:green", alpha=0.65, label="true tx4")
    axes[1].axvline(true_start, color="tab:green", linestyle="--")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    f_arr = np.asarray(filtered.yRxData, dtype=float)
    tail_start = peaks["tail_start"]
    f_x = np.arange(tail_start, tail_start + len(f_arr))
    mask = (f_x >= x0) & (f_x < x1)
    axes[2].plot(f_x[mask], f_arr[mask], color="tab:purple", label="filtered residual")
    visible = [peak for peak in peaks["global"] if x0 <= peak < x1]
    if visible:
        axes[2].scatter(visible, [f_arr[peak - tail_start] for peak in visible],
                        color="orange", s=42, label="detected peaks")
    for candidate in candidates[:3]:
        start = candidate["start"] + tail_start
        interval = candidate["interval"]
        for offset in molpeel.get_preamble_peak_offsets(molpeel.Settings.PREAMBLE_NUM):
            axes[2].axvline(start + interval * offset, color="red", alpha=0.25)
    axes[2].axvline(true_start, color="tab:green", linestyle="--")
    axes[2].legend()
    axes[2].grid(alpha=0.25)
    axes[2].set_xlabel("processed sample index")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=3102)
    parser.add_argument("--tx-count", type=int, default=4)
    parser.add_argument("--bit-length", type=int, default=20)
    parser.add_argument("--target-tx", type=int, default=4)
    parser.add_argument("--interval-min", type=int, default=5)
    parser.add_argument("--interval-max", type=int, default=50)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--out-dir", default="benchmarks/diagnostics")
    args = parser.parse_args()

    molpeel.logger.disable()
    generator = molpeel.Settings.GENERATOR_BANK[molpeel.Settings.GENERATOR_SIZE]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log(args.verbose, "building synthetic case")
    reset_runtime_ids()
    tran_data, chan_para, _txs, isolated, yRx0 = build_case(
        args.seed,
        args.tx_count,
        args.bit_length,
        generator,
    )
    log(args.verbose, f"tran_data={tran_data}")
    log(args.verbose, f"chan_para={chan_para}")

    signal_processor, stationary, yRx, decoder, decoded_bits, captured = run_decoder(
        yRx0,
        generator,
        args.verbose,
    )
    processed = np.asarray(yRx.yRxData, dtype=float)
    raw_crop = len(yRx0.yRxData) - len(processed)
    true_start = int(chan_para[args.target_tx][1]) - raw_crop
    true_interval = int(chan_para[args.target_tx][0])
    true_tx4 = crop_signal(isolated[args.target_tx], raw_crop, len(processed))

    pred_bg = np.zeros_like(processed)
    for item in decoder.chnl_pred_list[: args.target_tx - 1]:
        pred_bg += item.pred
    residual = processed - pred_bg

    tail_start = max(0, true_start - 160)
    tail = residual[tail_start:]
    log(args.verbose, f"filtering residual tail from {tail_start}")
    filtered = signal_processor.kalman_filter(tail)
    filtered = signal_processor.adaptive_threshold_filter(filtered)
    filtered = signal_processor.retain_peak_points_filter(
        peak_points_num=stationary.n_peak + molpeel.Settings.PEAK_POINT_EXCE_CUT,
        yrx_data=filtered,
    )
    peak_points = stationary.detect(filtered).extract_peaks()
    global_peaks = [tail_start + int(peak) for peak in peak_points]

    old_d, old_s, old_err = stationary.non_continuous_matching(
        peak_points,
        stationary.n_peak,
        stationary.preamble_peak_offsets,
        interval_min=args.interval_min,
        interval_max=args.interval_max,
    )
    intervals, interval_votes, candidates = hough_fit(
        tail,
        peak_points,
        stationary.preamble,
        stationary.preamble_peak_offsets[: stationary.n_peak],
        low=args.interval_min,
        high=args.interval_max,
        top_k=args.top_k,
    )

    summary = {
        "seed": args.seed,
        "raw_crop": raw_crop,
        "target_tx": args.target_tx,
        "true_start_processed": true_start,
        "true_interval": true_interval,
        "decoded_intervals": [int(item.interval) for item in decoder.chnl_pred_list],
        "decoded_starts": [int(item.start_pos) for item in decoder.chnl_pred_list],
        "tail_start": tail_start,
        "peak_points_local": peak_points,
        "peak_points_global": global_peaks,
        "old_combination": {"d": old_d, "interval": old_s, "err": old_err},
        "hough_intervals": intervals,
        "hough_interval_votes": interval_votes,
        "hough_top_candidates": candidates[:10],
        "captured_output_tail": captured[-3000:],
    }
    summary_path = out_dir / f"extrema_hough_seed{args.seed}_tx{args.target_tx}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_path = out_dir / f"extrema_hough_seed{args.seed}_tx{args.target_tx}.png"
    make_plot(
        plot_path,
        processed,
        pred_bg,
        true_tx4,
        residual,
        filtered,
        {"tail_start": tail_start, "global": global_peaks},
        candidates,
        true_start,
    )

    print(f"summary={summary_path}")
    print(f"plot={plot_path}")
    print(f"true_interval={true_interval}")
    print(f"old_combination_interval={old_s}")
    if candidates:
        print(f"hough_best={candidates[0]}")
    else:
        print("hough_best=None")
    if args.verbose:
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
