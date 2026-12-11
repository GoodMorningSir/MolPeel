"""Collect extend-aware interval-ranker training rows.

This collector keeps the part that matters for runtime distribution: known
channel extend-bit hypotheses are still used to build residual windows.  It
does not run full channel fitting for each hypothesis.  Instead it extracts
cheap extrema/pairwise interval features and writes them incrementally.
"""

import argparse
import csv
import io
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from itertools import product
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import molpeel
import molpeel.processing.dynamic_decoder as dynamic_decoder_module
from molpeel.viterbi import hypothesis_extended_viterbi_decode
from benchmarks.shared.interval_diagnostics import (
    AMPLITUDES,
    INTERVALS,
    OFFSETS,
    build_case,
    hough_fit,
    reset_runtime_ids,
)


FIELDNAMES = [
    "seed",
    "target_tx",
    "event_id",
    "search_start",
    "trigger_t",
    "extend_rank",
    "extend_count",
    "true_interval",
    "interval",
    "is_true_interval",
    "candidate_score",
    "start_local",
    "start_global",
    "raw_start",
    "err",
    "hit_count",
    "matched_peak_count",
    "missing_matched_count",
    "one_support",
    "zero_support",
    "late_penalty",
    "start_votes",
    "interval_votes",
    "interval_vote_err",
    "peak_count",
    "window_start",
    "window_end",
    "residual_energy",
    "residual_roughness",
]


def log(verbose, message):
    if verbose:
        now = time.strftime("%H:%M:%S", time.localtime())
        print(f"[{now}] {message}", flush=True)


def parse_seeds(args):
    if args.seeds:
        return [int(item.strip()) for item in args.seeds.split(",") if item.strip()]
    if args.seed_start is None:
        rng = random.SystemRandom()
        return [rng.randrange(0, 2**32) for _ in range(int(args.num_seeds))]
    return list(range(int(args.seed_start), int(args.seed_start) + int(args.num_seeds)))


def random_bitstr(length):
    return "".join(random.choice("01") for _ in range(length))


def true_interval_estimator_args(chan_para, channel_index):
    interval = int(chan_para[int(channel_index)][0])
    return {
        "interval_ranges": [(interval, interval)],
        "interval_candidates": [interval],
    }


def run_decoder_until_known(seed, args, generator, verbose):
    random.seed(seed)
    np.random.seed(seed)
    reset_runtime_ids()

    tran_data, chan_para, _txs, _isolated, yRx0 = build_case(
        seed,
        args.tx_count,
        args.bit_length,
        generator,
    )

    signal_processor = molpeel.SignalProcessor()
    energy_scorer = None
    if molpeel.Settings.CHANNEL_ESTIMATION_ENERGY_SCORER == "online_linear":
        energy_scorer = molpeel.EnergyTimingOnlineScorer()
    stationary = molpeel.StationaryProcessor(
        n_preamble=molpeel.Settings.PREAMBLE_NUM,
        energy_scorer=energy_scorer,
    )

    yRx = signal_processor.process_signal(yRx0, x_offset=1)
    filtered_yRx = signal_processor.kalman_filter(yRx)
    filtered_yRx = signal_processor.adaptive_threshold_filter(filtered_yRx)
    filtered_yRx = signal_processor.retain_peak_points_filter(
        peak_points_num=stationary.n_peak + molpeel.Settings.PEAK_POINT_EXCE_CUT,
        yrx_data=filtered_yRx,
    )

    chnl_info1, _ = stationary.estimate_channel(
        yRx,
        filtered_yRx,
        interval_dev=0,
        start_pos_dev=1,
        channel_index=1,
        **true_interval_estimator_args(chan_para, 1),
    )
    chnl_info1.reset_start_pos()
    if energy_scorer is not None:
        energy_scorer.learn_from_channel(chnl_info1, channel_index=1)
    try:
        from molpeel import cli

        cli._learn_known_prefix_correction(chnl_info1)
    except Exception:
        pass

    decoder = molpeel.DynamicDecoder(
        chnl_info1.yRx,
        [chnl_info1],
        generator,
        energy_scorer=energy_scorer,
    )
    runtime = {
        "tran_data": tran_data,
        "chan_para": chan_para,
        "raw_crop": len(yRx0.yRxData) - len(yRx.yRxData),
        "signal_processor": signal_processor,
        "stationary": stationary,
        "yRx": yRx,
        "decoder": decoder,
    }
    known_count = int(args.target_tx) - 1
    log(verbose, f"seed={seed}: decoding first {known_count} channels")
    original_interval_spec = molpeel.DynamicDecoder._new_signal_interval_spec
    original_extend_decode = dynamic_decoder_module.hypothesis_extended_viterbi_decode

    def known_interval_spec(chnl_pred_list):
        channel_index = len(chnl_pred_list) + 1
        if channel_index <= known_count:
            return true_interval_estimator_args(chan_para, channel_index)
        return original_interval_spec(chnl_pred_list)

    def known_extend_decode(encoded_bits_with_preamble, generators, *inner_args, **inner_kwargs):
        candidates = original_extend_decode(
            encoded_bits_with_preamble,
            generators,
            *inner_args,
            **inner_kwargs,
        )
        for index, channel in enumerate(decoder.chnl_pred_list, start=1):
            if index <= known_count and encoded_bits_with_preamble == channel.bits:
                correct_bits = true_encoded_bits(runtime, index)
                return filter_true_extend_candidates(candidates, correct_bits)
        return candidates

    molpeel.DynamicDecoder._new_signal_interval_spec = staticmethod(
        known_interval_spec
    )
    dynamic_decoder_module.hypothesis_extended_viterbi_decode = known_extend_decode
    try:
        if verbose:
            decoder.decode(MAX_SIGNAL_NUM=known_count)
        else:
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                decoder.decode(MAX_SIGNAL_NUM=known_count)
    finally:
        molpeel.DynamicDecoder._new_signal_interval_spec = staticmethod(
            original_interval_spec
        )
        dynamic_decoder_module.hypothesis_extended_viterbi_decode = (
            original_extend_decode
        )

    return runtime


def true_encoded_bits(runtime, channel_index):
    generator = runtime["decoder"].generator
    constraint_length = len(generator[0])
    payload = runtime["tran_data"][int(channel_index)]
    encoded_payload = molpeel.convolutional_encode(
        payload,
        generator,
        constraint_length,
    )
    preamble = runtime["stationary"].preamble
    return f"{preamble}{molpeel.Settings.CHECK_CODE}{encoded_payload}"


def filter_true_extend_candidates(candidates, correct_bits):
    if not candidates:
        return []
    def overlap_errors(candidate):
        n = min(len(candidate), len(correct_bits))
        return sum(1 for left, right in zip(candidate[:n], correct_bits[:n]) if left != right)
    return [min(candidates, key=lambda candidate: (overlap_errors(candidate), len(candidate)))]


def build_extend_lists(runtime, args):
    decoder = runtime["decoder"]
    lists = []
    for index, channel in enumerate(decoder.chnl_pred_list, start=1):
        candidates = hypothesis_extended_viterbi_decode(
            channel.bits,
            decoder.generator,
            extend_decode_num=int(args.extend_decode_num),
            premble_num=channel.n_preamble,
        )
        correct_bits = true_encoded_bits(runtime, index)
        lists.append(filter_true_extend_candidates(candidates, correct_bits))
    return lists


def constrain_known_channels_to_true_intervals(runtime, target_tx):
    target_tx = int(target_tx)
    decoder = runtime["decoder"]
    constrained = []
    for index, channel in enumerate(decoder.chnl_pred_list[: target_tx - 1], start=1):
        true_interval = int(runtime["chan_para"][index][0])
        channel._ChannelPredictionItem__interval = true_interval
        channel._ChannelPredictionItem__chnl_info.interval = true_interval
        rebuilt = channel.generate_waveform_from_bits(channel.bits)
        channel._ChannelPredictionItem__pred = rebuilt
        channel._ChannelPredictionItem__pred_end = (
            int(channel.start_pos) + len(channel.bits) * true_interval
        )
        constrained.append(true_interval)
    return constrained


def segment_waveform(channel, bit_sequence, start, end):
    segment = np.zeros(max(0, int(end) - int(start)), dtype=float)
    if len(segment) == 0:
        return segment
    current_pos = int(channel.start_pos)
    interval = int(channel.interval)
    for bit_char in bit_sequence:
        bit_wave = channel.generate_bit_waveform(int(bit_char))
        wave_start = current_pos
        wave_end = current_pos + len(bit_wave)
        overlap_start = max(int(start), wave_start)
        overlap_end = min(int(end), wave_end)
        if overlap_end > overlap_start:
            src_start = overlap_start - wave_start
            src_end = src_start + (overlap_end - overlap_start)
            dst_start = overlap_start - int(start)
            dst_end = dst_start + (overlap_end - overlap_start)
            segment[dst_start:dst_end] += bit_wave[src_start:src_end]
        current_pos += interval
        if current_pos >= int(end):
            break
    return segment


def safe_corr(left, right):
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    n = min(len(left), len(right))
    if n <= 1:
        return 0.0
    left = left[:n]
    right = right[:n]
    left_std = float(np.std(left))
    right_std = float(np.std(right))
    if left_std <= 1e-12 or right_std <= 1e-12:
        return 0.0
    value = float(np.corrcoef(left, right)[0, 1])
    return value if np.isfinite(value) else 0.0


def percentile_costs(values):
    values = list(values)
    n = len(values)
    if n <= 1:
        return [0.0] * n
    order = sorted(range(n), key=lambda idx: (float(values[idx]), idx))
    out = [0.0] * n
    denom = float(n - 1)
    for rank, idx in enumerate(order):
        out[idx] = rank / denom
    return out


def select_prefilter_combinations_light(decoder, extend_lists, search_start, end, top_k):
    """Select extend-bit combinations without full-length background synthesis."""
    combinations = list(product(*extend_lists))
    if len(combinations) <= int(top_k):
        return combinations

    max_interval = max(int(item.interval) for item in decoder.chnl_pred_list)
    feature_start = max(0, int(search_start) - max_interval * 2)
    feature_end = int(end)
    if feature_end <= feature_start:
        return combinations[: int(top_k)]

    y_segment = np.asarray(
        decoder.yRx[feature_start:feature_end],
        dtype=float,
    )
    pre_len = max(0, int(search_start) - feature_start)
    post_offset = pre_len

    segment_cache = []
    rank_maps = []
    for channel, bits_list in zip(decoder.chnl_pred_list, extend_lists):
        waves = [
            segment_waveform(channel, bits, feature_start, feature_end)
            for bits in bits_list
        ]
        segment_cache.append(waves)
        rank_maps.append({bits: idx for idx, bits in enumerate(bits_list)})

    feature_rows = []
    for combination in combinations:
        background = np.zeros_like(y_segment)
        abs_corrs = []
        neg_corrs = []
        candidate_rank_sum = 0.0
        for channel_pos, bits in enumerate(combination):
            bits_rank = rank_maps[channel_pos][bits]
            wave = segment_cache[channel_pos][bits_rank]
            background += wave
            candidate_rank_sum += bits_rank
        residual = y_segment - background
        post_residual = residual[post_offset:]
        pre_residual = residual[:pre_len]
        energy = (
            float(np.mean(post_residual * post_residual))
            if len(post_residual)
            else 0.0
        )
        roughness = (
            float(np.mean(np.diff(post_residual) ** 2))
            if len(post_residual) > 1
            else 0.0
        )
        pre_energy = (
            float(np.mean(pre_residual * pre_residual))
            if len(pre_residual)
            else 0.0
        )
        for channel_pos, bits in enumerate(combination):
            wave = segment_cache[channel_pos][rank_maps[channel_pos][bits]]
            corr = safe_corr(residual, wave)
            abs_corrs.append(abs(corr))
            neg_corrs.append(max(0.0, -corr))
        feature_rows.append(
            {
                "energy_roughness_score": energy + 0.1 * roughness,
                "pre_residual_energy": pre_energy,
                "mean_abs_known_corr": float(np.mean(abs_corrs))
                if abs_corrs
                else 0.0,
                "max_abs_known_corr": float(np.max(abs_corrs))
                if abs_corrs
                else 0.0,
                "mean_negative_known_corr": float(np.mean(neg_corrs))
                if neg_corrs
                else 0.0,
                "max_negative_known_corr": float(np.max(neg_corrs))
                if neg_corrs
                else 0.0,
                "candidate_rank_sum": float(candidate_rank_sum),
            }
        )

    weights = getattr(
        molpeel.Settings,
        "RESIDUAL_CANDIDATE_PREFILTER_LEARNED_WEIGHTS",
        {},
    )
    normalized = {
        feature: percentile_costs(row.get(feature, 0.0) for row in feature_rows)
        for feature in weights
    }
    scored = []
    for idx, combination in enumerate(combinations):
        score = 0.0
        for feature, weight in weights.items():
            score += float(weight) * float(normalized[feature][idx])
        scored.append((score, idx, combination))
    scored.sort(key=lambda item: (item[0], item[1]))
    return [combination for _score, _idx, combination in scored[: int(top_k)]]


def combination_background_segment(decoder, combination, start, end):
    background = np.zeros(max(0, int(end) - int(start)), dtype=float)
    for channel, bits in zip(decoder.chnl_pred_list, combination):
        background += segment_waveform(channel, bits, start, end)
    return background


def window_interval_rows(seed, args, runtime, search_start, trigger_t, combinations):
    yRx = np.asarray(runtime["yRx"].yRxData, dtype=float)
    decoder = runtime["decoder"]
    signal_processor = runtime["signal_processor"]
    stationary = runtime["stationary"]
    true_interval = int(runtime["chan_para"][int(args.target_tx)][0])

    prefix_symbols = (
        len(str(stationary.preamble))
        + len(molpeel.Settings.CHECK_CODE)
        + int(args.window_extra_bits)
    )
    window_start = max(0, int(search_start))
    window_end = min(
        len(yRx),
        window_start + max(1, prefix_symbols) * int(args.interval_max),
    )
    if window_end <= window_start:
        return []

    rows = []
    event_id = f"{seed}:tx{int(args.target_tx)}:{int(trigger_t)}:{int(search_start)}"
    for extend_rank, combination in enumerate(combinations, start=1):
        background = combination_background_segment(
            decoder,
            combination,
            window_start,
            window_end,
        )
        residual = yRx[window_start:window_end] - background
        if len(residual) == 0:
            continue

        filtered = signal_processor.kalman_filter(residual)
        filtered = signal_processor.adaptive_threshold_filter(filtered)
        filtered = signal_processor.retain_peak_points_filter(
            peak_points_num=stationary.n_peak
            + molpeel.Settings.PEAK_POINT_EXCE_CUT,
            yrx_data=filtered,
        )
        peak_points = stationary.detect(filtered).extract_peaks()
        if len(peak_points) < 2:
            continue

        _intervals, _votes, candidates = hough_fit(
            residual,
            peak_points,
            stationary.preamble,
            stationary.preamble_peak_offsets[: stationary.n_peak],
            low=int(args.interval_min),
            high=int(args.interval_max),
            top_k=int(args.interval_top_k),
        )
        if not candidates:
            continue

        residual_energy = float(np.mean(residual * residual))
        residual_roughness = (
            float(np.mean(np.diff(residual) ** 2)) if len(residual) > 1 else 0.0
        )
        for candidate in candidates:
            interval = int(round(float(candidate["interval"])))
            rows.append(
                {
                    "seed": int(seed),
                    "target_tx": int(args.target_tx),
                    "event_id": event_id,
                    "search_start": int(search_start),
                    "trigger_t": int(trigger_t),
                    "extend_rank": int(extend_rank),
                    "extend_count": int(len(combinations)),
                    "true_interval": int(true_interval),
                    "interval": int(interval),
                    "is_true_interval": int(interval == true_interval),
                    "candidate_score": float(candidate.get("score", 0.0)),
                    "start_local": float(candidate.get("start", 0.0)),
                    "start_global": float(candidate.get("start", 0.0))
                    + float(window_start),
                    "raw_start": float(candidate.get("raw_start", 0.0)),
                    "err": float(candidate.get("err", 0.0)),
                    "hit_count": int(candidate.get("hit_count", 0)),
                    "matched_peak_count": int(
                        candidate.get("matched_peak_count", 0)
                    ),
                    "missing_matched_count": int(
                        candidate.get("missing_matched_count", 0)
                    ),
                    "one_support": float(candidate.get("one_support", 0.0)),
                    "zero_support": float(candidate.get("zero_support", 0.0)),
                    "late_penalty": float(candidate.get("late_penalty", 0.0)),
                    "start_votes": int(candidate.get("start_votes", 0)),
                    "interval_votes": int(candidate.get("interval_votes", 0)),
                    "interval_vote_err": float(
                        candidate.get("interval_vote_err", 0.0)
                    ),
                    "peak_count": int(len(peak_points)),
                    "window_start": int(window_start),
                    "window_end": int(window_end),
                    "residual_energy": residual_energy,
                    "residual_roughness": residual_roughness,
                }
            )
    return rows


def collect_seed(seed, args, verbose=False):
    molpeel.logger.disable()
    if int(args.inner_workers) > 0:
        molpeel.Settings.PROCESSING_MULTI_PROCESSING_NUM = int(args.inner_workers)
    old_prefilter_top_k = molpeel.Settings.RESIDUAL_CANDIDATE_PREFILTER_TOP_K
    molpeel.Settings.RESIDUAL_CANDIDATE_PREFILTER_TOP_K = int(args.prefilter_top_k)
    try:
        generator = molpeel.Settings.GENERATOR_BANK[
            molpeel.Settings.GENERATOR_SIZE
        ]
        runtime = run_decoder_until_known(seed, args, generator, verbose)
        decoder = runtime["decoder"]
        yRx = np.asarray(runtime["yRx"].yRxData, dtype=float)
        if len(decoder.chnl_pred_list) < int(args.target_tx) - 1:
            return [], {
                "seed": seed,
                "target_tx": int(args.target_tx),
                "skipped": True,
                "reason": "not_enough_known_channels",
                "known_channels": len(decoder.chnl_pred_list),
            }
        constrained_intervals = constrain_known_channels_to_true_intervals(
            runtime,
            int(args.target_tx),
        )

        true_start = (
            int(runtime["chan_para"][int(args.target_tx)][1])
            - int(runtime["raw_crop"])
        )
        trigger_t = int(true_start)
        base_waveform = np.zeros_like(yRx, dtype=float)
        for channel in decoder.chnl_pred_list:
            base_waveform += channel.pred
        search_starts = decoder._new_signal_search_starts(trigger_t, base_waveform)
        if not search_starts:
            search_starts = [trigger_t]
        search_starts = [int(item) for item in search_starts[: int(args.search_top_k)]]

        extend_lists = build_extend_lists(runtime, args)
        total_combinations = int(np.prod([len(item) for item in extend_lists]))
        log(
            verbose,
            f"seed={seed}: search_starts={search_starts}, "
            f"extend_lists={[len(item) for item in extend_lists]}, "
            f"all={total_combinations}",
        )

        rows = []
        event_summaries = []
        prefix_symbols = (
            len(str(runtime["stationary"].preamble))
            + len(molpeel.Settings.CHECK_CODE)
            + int(args.window_extra_bits)
        )
        for search_start in search_starts:
            window_end = min(
                len(yRx),
                max(0, int(search_start))
                + max(1, prefix_symbols) * int(args.interval_max),
            )
            selected = select_prefilter_combinations_light(
                decoder,
                extend_lists,
                search_start,
                window_end,
                int(args.prefilter_top_k),
            )
            event_rows = window_interval_rows(
                seed,
                args,
                runtime,
                search_start,
                trigger_t,
                selected,
            )
            rows.extend(event_rows)
            intervals = sorted({int(row["interval"]) for row in event_rows})
            true_interval = int(runtime["chan_para"][int(args.target_tx)][0])
            event_summaries.append(
                {
                    "search_start": int(search_start),
                    "selected_extend_count": len(selected),
                    "row_count": len(event_rows),
                    "candidate_intervals": intervals,
                    "has_true_interval": true_interval in intervals,
                }
            )
            log(
                verbose,
                f"seed={seed}: start={search_start}, rows={len(event_rows)}, "
                f"has_true={true_interval in intervals}",
            )

        return rows, {
            "seed": seed,
            "target_tx": int(args.target_tx),
            "skipped": False,
            "true_start": int(true_start),
            "true_interval": int(runtime["chan_para"][int(args.target_tx)][0]),
            "known_intervals": [int(item.interval) for item in decoder.chnl_pred_list],
            "constrained_known_intervals": constrained_intervals,
            "known_starts": [int(item.start_pos) for item in decoder.chnl_pred_list],
            "search_starts": search_starts,
            "event_summaries": event_summaries,
            "row_count": len(rows),
        }
    finally:
        molpeel.Settings.RESIDUAL_CANDIDATE_PREFILTER_TOP_K = old_prefilter_top_k


def collect_seed_worker(payload):
    seed, args = payload
    return collect_seed(seed, args, verbose=False)


def write_rows(path, rows, append):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and append
    with path.open("a" if append else "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)
        handle.flush()


def write_summary(path, summaries):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")


def existing_seed_targets_from_rows(path):
    if not Path(path).exists():
        return set()
    pairs = set()
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                seed = int(row.get("seed", ""))
                target_tx = int(row.get("target_tx", ""))
            except Exception:
                continue
            pairs.add((seed, target_tx))
    return pairs


def existing_seed_targets_from_summaries(summaries):
    pairs = set()
    for summary in summaries:
        try:
            seed = int(summary.get("seed", ""))
            target_tx = int(summary.get("target_tx", ""))
        except Exception:
            continue
        pairs.add((seed, target_tx))
    return pairs


def ensure_rows_schema(path, default_target_tx=4):
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        if "target_tx" in fieldnames:
            return
        rows = list(reader)
    migrated = []
    for row in rows:
        migrated_row = dict(row)
        migrated_row["target_tx"] = int(default_target_tx)
        migrated.append(migrated_row)
    path.with_suffix(path.suffix + ".bak").write_text(
        path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(migrated)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default=None)
    parser.add_argument("--seed-start", type=int, default=None)
    parser.add_argument("--num-seeds", type=int, default=5)
    parser.add_argument("--tx-count", type=int, default=4)
    parser.add_argument("--target-tx", type=int, nargs="+", default=[3, 4])
    parser.add_argument("--bit-length", type=int, default=20)
    parser.add_argument(
        "--extend-decode-num",
        type=int,
        default=molpeel.Settings.DEFAULT_EXTENDED_BITS_NUM,
    )
    parser.add_argument("--prefilter-top-k", type=int, default=128)
    parser.add_argument("--search-top-k", type=int, default=4)
    parser.add_argument("--interval-min", type=int, default=5)
    parser.add_argument("--interval-max", type=int, default=50)
    parser.add_argument("--interval-top-k", type=int, default=16)
    parser.add_argument("--window-extra-bits", type=int, default=2)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--inner-workers", type=int, default=1)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--out-dir",
        default="train/interval_ranker_training",
    )
    parser.add_argument("--append", action="store_true", default=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    rows_path = out_dir / "interval_ranker_candidate_rows.csv"
    summary_path = out_dir / "interval_ranker_collection_summary.json"
    if rows_path.exists() and args.overwrite:
        rows_path.unlink()
        summary_path.unlink(missing_ok=True)
    ensure_rows_schema(rows_path)

    seeds = parse_seeds(args)
    target_txs = [int(item) for item in args.target_tx]
    existing_pairs = existing_seed_targets_from_rows(rows_path)
    summaries = []
    if summary_path.exists() and not args.overwrite:
        try:
            summaries = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summaries = []
    existing_pairs.update(existing_seed_targets_from_summaries(summaries))
    total_rows = 0
    log(args.verbose, f"collecting seeds={seeds} target_txs={target_txs} append=true")
    if int(args.workers) <= 1:
        for target_tx in target_txs:
            run_args = argparse.Namespace(**vars(args))
            run_args.target_tx = int(target_tx)
            for seed in seeds:
                if (int(seed), int(target_tx)) in existing_pairs:
                    log(args.verbose, f"skip existing seed={seed} tx{target_tx}")
                    continue
                log(args.verbose, f"collect seed={seed} tx{target_tx}")
                rows, summary = collect_seed(seed, run_args, verbose=args.verbose)
                if rows:
                    write_rows(rows_path, rows, append=True)
                existing_pairs.add((int(seed), int(target_tx)))
                summaries.append(summary)
                total_rows += len(rows)
                write_summary(summary_path, summaries)
                log(
                    args.verbose,
                    f"finished seed={seed} tx{target_tx}: rows={len(rows)}",
                )
    else:
        with ProcessPoolExecutor(max_workers=int(args.workers)) as executor:
            futures = {}
            for target_tx in target_txs:
                run_args = argparse.Namespace(**vars(args))
                run_args.target_tx = int(target_tx)
                for seed in seeds:
                    if (int(seed), int(target_tx)) in existing_pairs:
                        log(args.verbose, f"skip existing seed={seed} tx{target_tx}")
                        continue
                    futures[executor.submit(collect_seed_worker, (seed, run_args))] = (
                        seed,
                        target_tx,
                    )
            for future in as_completed(futures):
                seed, target_tx = futures[future]
                rows, summary = future.result()
                if rows:
                    write_rows(rows_path, rows, append=True)
                existing_pairs.add((int(seed), int(target_tx)))
                summaries.append(summary)
                total_rows += len(rows)
                write_summary(summary_path, summaries)
                log(
                    args.verbose,
                    f"finished seed={seed} tx{target_tx}: rows={len(rows)}",
                )

    print(f"rows={rows_path}")
    print(f"summary={summary_path}")
    print(f"seed_count={len(seeds)}")
    print(f"target_txs={target_txs}")
    print(f"row_count={total_rows}")


if __name__ == "__main__":
    main()
