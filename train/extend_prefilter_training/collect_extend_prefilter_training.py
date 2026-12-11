"""Collect lightweight training rows for extend-bit prefilter ranking.

The fourth transmitter creates a large Cartesian product of known-channel
extension hypotheses.  This collector hooks the cheap prefilter entry point,
records all combinations before they are truncated, labels them against the
benchmark ground truth, and stops the run immediately after collection.

Only known-link features are collected here.  The rows intentionally avoid
new-channel interval, CTPT, template-fit, and channel-estimation outputs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


BASE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BASE_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import molpeel
from molpeel import cli, logger
from molpeel.processing.dynamic_decoder import DynamicDecoder
from molpeel.viterbi import convolutional_encode


DEFAULT_OUT_DIR = Path(__file__).resolve().parent
DEFAULT_ROWS_PATH = DEFAULT_OUT_DIR / "extend_prefilter_training_rows.csv"
DEFAULT_SUMMARY_PATH = DEFAULT_OUT_DIR / "extend_prefilter_collection_summary.json"


class _DiscardOutput:
    def write(self, text):
        return len(text)

    def flush(self):
        return None


@dataclass
class _CollectedEvent(Exception):
    rows: List[dict]
    summary: dict


def _reset_runtime_ids():
    molpeel.ChannelModel_Tx.next_id = 0
    molpeel.ChanneModel_Rx.next_id = 0
    molpeel.SignalProcessor.next_id = 0
    molpeel.StationaryProcessor.next_id = 0
    molpeel.DynamicDecoder.next_id = 0


def _random_bitstr(length: int) -> str:
    return "".join(random.choice("01") for _ in range(length))


def _runtime_case(seed: int, bit_length: int, intervals, offsets, amplitudes):
    generator = molpeel.Settings.GENERATOR_BANK[
        molpeel.Settings.GENERATOR_SIZE
    ]
    random.seed(seed)
    np.random.seed(seed)
    tran_data = {
        idx: _random_bitstr(bit_length)
        for idx in range(1, 5)
    }
    runtime_params = {
        "seed": seed,
        "generator": generator,
    }
    chan_para = {}
    for idx in range(1, 5):
        chan_para[idx] = [
            intervals[idx - 1],
            offsets[idx - 1],
            amplitudes[idx - 1],
        ]
        runtime_params[f"chan_para{idx}"] = chan_para[idx]
        runtime_params[f"tran_data{idx}"] = tran_data[idx]
    encoded = {
        idx: (
            molpeel.generate_preamble_bits(molpeel.Settings.PREAMBLE_NUM)
            + molpeel.Settings.CHECK_CODE
            + convolutional_encode(
                tran_data[idx],
                generator,
                len(generator[0]),
            )
        )
        for idx in range(1, 5)
    }
    return runtime_params, tran_data, chan_para, encoded


def _hamming(left: str, right: str) -> int:
    return sum(a != b for a, b in zip(left, right))


def _safe_mean(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.mean(values))


def _safe_energy(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.mean(values * values))


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def _candidate_label(
    combination: Sequence[str],
    channel_items,
    true_encoded: Dict[int, str],
) -> dict:
    tail_hamming_total = 0
    tail_bits_total = 0
    full_hamming_total = 0
    full_bits_total = 0
    per_channel = {}
    for channel_index, bits in enumerate(combination, start=1):
        truth = true_encoded.get(channel_index, "")
        known_len = len(channel_items[channel_index - 1].bits)
        full_len = min(len(bits), len(truth))
        full_hamming = _hamming(bits[:full_len], truth[:full_len])
        tail_len = max(0, full_len - known_len)
        tail_hamming = _hamming(
            bits[known_len:known_len + tail_len],
            truth[known_len:known_len + tail_len],
        )
        full_hamming_total += full_hamming
        full_bits_total += full_len
        tail_hamming_total += tail_hamming
        tail_bits_total += tail_len
        per_channel[f"tx{channel_index}_known_len"] = known_len
        per_channel[f"tx{channel_index}_candidate_len"] = len(bits)
        per_channel[f"tx{channel_index}_tail_bits"] = tail_len
        per_channel[f"tx{channel_index}_tail_hamming"] = tail_hamming
        per_channel[f"tx{channel_index}_tail_accuracy"] = (
            1.0 - tail_hamming / tail_len if tail_len else 0.0
        )
    return {
        **per_channel,
        "tail_hamming_total": tail_hamming_total,
        "tail_bits_total": tail_bits_total,
        "tail_exact": int(tail_bits_total > 0 and tail_hamming_total == 0),
        "tail_accuracy": (
            1.0 - tail_hamming_total / tail_bits_total
            if tail_bits_total
            else 0.0
        ),
        "full_hamming_total": full_hamming_total,
        "full_bits_total": full_bits_total,
        "full_exact": int(full_bits_total > 0 and full_hamming_total == 0),
        "full_accuracy": (
            1.0 - full_hamming_total / full_bits_total
            if full_bits_total
            else 0.0
        ),
    }


def _collect_rows_for_event(
    decoder,
    abnorml_t: int,
    combinations: Iterable[Tuple[str, ...]],
    true_encoded: Dict[int, str],
    seed: int,
) -> Tuple[List[dict], dict]:
    combinations = list(combinations)
    channel_items = list(decoder.chnl_pred_list)
    known_channels = len(channel_items)
    max_interval = max(int(item.interval) for item in channel_items)
    prefix_bits = (
        len(decoder.stationary_processor.preamble)
        + len(molpeel.Settings.CHECK_CODE)
        + 2
    )
    post_start = max(0, int(abnorml_t))
    post_end = min(len(decoder.yRx), post_start + prefix_bits * max_interval)
    guard = max_interval * 2
    feature_start = max(0, post_start - guard)
    feature_end = post_end
    if feature_end <= feature_start:
        return [], {
            "seed": seed,
            "search_start": int(abnorml_t),
            "known_channels": known_channels,
            "total_combinations": len(combinations),
            "rows": 0,
            "reason": "empty_feature_window",
        }

    y_segment = np.asarray(decoder.yRx[feature_start:feature_end], dtype=float)
    pre_len = max(0, post_start - feature_start)
    post_offset = pre_len

    candidate_maps = []
    waveform_cache = []
    candidate_indices = []
    for channel_pos, channel in enumerate(channel_items):
        seen = {}
        ordered = []
        for combination in combinations:
            bits = combination[channel_pos]
            if bits not in seen:
                seen[bits] = len(ordered)
                ordered.append(bits)
        candidate_maps.append(seen)
        candidate_indices.append(ordered)
        cache = {}
        for bits in ordered:
            wave = channel.generate_waveform_from_bits(bits)
            cache[bits] = np.asarray(wave[feature_start:feature_end], dtype=float)
        waveform_cache.append(cache)

    rows = []
    for combination_id, combination in enumerate(combinations):
        per_channel_waves = [
            waveform_cache[channel_pos][bits]
            for channel_pos, bits in enumerate(combination)
        ]
        known_wave = np.sum(per_channel_waves, axis=0)
        residual = y_segment - known_wave
        post_residual = residual[post_offset:]
        pre_residual = residual[:pre_len]

        roughness = (
            _safe_energy(np.diff(post_residual))
            if post_residual.size > 1
            else 0.0
        )
        energy = _safe_energy(post_residual)
        pre_energy = _safe_energy(pre_residual)
        positive_energy = _safe_energy(np.maximum(post_residual, 0.0))
        negative_energy = _safe_energy(np.maximum(-post_residual, 0.0))
        onset_contrast = (
            energy / max(pre_energy, 1e-12)
            if pre_residual.size
            else 0.0
        )

        abs_corrs = []
        neg_corrs = []
        signed_corrs = []
        pre_abs_corrs = []
        for wave in per_channel_waves:
            corr = _safe_corr(residual, wave)
            signed_corrs.append(corr)
            abs_corrs.append(abs(corr))
            neg_corrs.append(max(0.0, -corr))
            if pre_len:
                pre_abs_corrs.append(abs(_safe_corr(pre_residual, wave[:pre_len])))
            else:
                pre_abs_corrs.append(0.0)

        label = _candidate_label(combination, channel_items, true_encoded)
        candidate_rank_sum = 0
        candidate_rank_max = 0
        candidate_rank_product = 1
        row = {
            "seed": seed,
            "event_id": f"{seed}:{int(abnorml_t)}:{known_channels}",
            "search_start": int(abnorml_t),
            "known_channels": known_channels,
            "total_combinations": len(combinations),
            "combination_id": combination_id,
            "feature_start": feature_start,
            "feature_end": feature_end,
            "post_start": post_start,
            "post_end": post_end,
            "residual_energy": energy,
            "residual_roughness": roughness,
            "energy_roughness_score": energy + 0.1 * roughness,
            "pre_residual_energy": pre_energy,
            "positive_energy": positive_energy,
            "negative_energy": negative_energy,
            "onset_contrast": onset_contrast,
            "mean_abs_known_corr": float(np.mean(abs_corrs)),
            "max_abs_known_corr": float(np.max(abs_corrs)),
            "mean_negative_known_corr": float(np.mean(neg_corrs)),
            "max_negative_known_corr": float(np.max(neg_corrs)),
            "mean_pre_abs_known_corr": float(np.mean(pre_abs_corrs)),
            "max_pre_abs_known_corr": float(np.max(pre_abs_corrs)),
            "known_wave_energy": _safe_energy(known_wave[post_offset:]),
            "residual_abs_mean": float(np.mean(np.abs(post_residual)))
            if post_residual.size
            else 0.0,
        }
        for channel_pos, bits in enumerate(combination, start=1):
            rank = candidate_maps[channel_pos - 1][bits]
            candidate_rank_sum += rank
            candidate_rank_max = max(candidate_rank_max, rank)
            candidate_rank_product *= rank + 1
            row[f"tx{channel_pos}_candidate_rank"] = rank
            row[f"tx{channel_pos}_signed_known_corr"] = signed_corrs[channel_pos - 1]
            row[f"tx{channel_pos}_abs_known_corr"] = abs_corrs[channel_pos - 1]
            row[f"tx{channel_pos}_negative_known_corr"] = neg_corrs[channel_pos - 1]
        row.update({
            "candidate_rank_sum": candidate_rank_sum,
            "candidate_rank_max": candidate_rank_max,
            "candidate_rank_product": candidate_rank_product,
        })
        row.update(label)
        rows.append(row)

    baseline_ranked = sorted(
        rows,
        key=lambda item: (
            float(item["energy_roughness_score"]),
            int(item["combination_id"]),
        ),
    )
    for rank, row in enumerate(baseline_ranked, start=1):
        row["baseline_prefilter_rank"] = rank

    min_hamming = min(row["tail_hamming_total"] for row in rows) if rows else None
    exact_count = sum(int(row["tail_exact"]) for row in rows)
    best_baseline_rank = min(
        (
            int(row["baseline_prefilter_rank"])
            for row in rows
            if row["tail_hamming_total"] == min_hamming
        ),
        default=None,
    )
    exact_baseline_rank = min(
        (
            int(row["baseline_prefilter_rank"])
            for row in rows
            if int(row["tail_exact"]) == 1
        ),
        default=None,
    )
    summary = {
        "seed": seed,
        "search_start": int(abnorml_t),
        "known_channels": known_channels,
        "total_combinations": len(combinations),
        "rows": len(rows),
        "exact_count": exact_count,
        "min_tail_hamming": min_hamming,
        "best_min_hamming_baseline_rank": best_baseline_rank,
        "best_exact_baseline_rank": exact_baseline_rank,
        "candidate_counts": [len(items) for items in candidate_indices],
        "feature_window": [feature_start, feature_end],
        "post_window": [post_start, post_end],
    }
    return rows, summary


def collect_seed(seed: int, args) -> Tuple[List[dict], dict]:
    runtime_params, _tran_data, _chan_para, true_encoded = _runtime_case(
        seed,
        args.bit_length,
        args.intervals,
        args.offsets,
        args.amplitudes,
    )
    original_prefilter = DynamicDecoder._prefilter_new_signal_combinations

    def patched_prefilter(self, abnorml_t, combinations):
        combinations = list(combinations)
        if (
            len(self.chnl_pred_list) == args.known_channels
            and len(combinations) >= args.min_combinations
        ):
            rows, summary = _collect_rows_for_event(
                self,
                abnorml_t,
                combinations,
                true_encoded,
                seed,
            )
            raise _CollectedEvent(rows, summary)
        return original_prefilter(self, abnorml_t, combinations)

    previous_debug = cli.DEBUG
    previous_log_enabled = logger.LOG_ENABLED
    previous_progress = molpeel.Settings.DECODER_PROGRESS_FORCE_PRINT
    DynamicDecoder._prefilter_new_signal_combinations = patched_prefilter
    cli.DEBUG = False
    logger.disable()
    molpeel.Settings.DECODER_PROGRESS_FORCE_PRINT = False
    try:
        _reset_runtime_ids()
        if args.verbose:
            print(f"[collect] seed={seed} starting")
            cli.run(runtime_params=runtime_params, write_accuracy_csv=False)
        else:
            sink = _DiscardOutput()
            with redirect_stdout(sink), redirect_stderr(sink):
                cli.run(runtime_params=runtime_params, write_accuracy_csv=False)
    except _CollectedEvent as collected:
        if args.verbose:
            print(f"[collect] seed={seed} collected {len(collected.rows)} rows")
            print(json.dumps(collected.summary, indent=2, sort_keys=True))
        return collected.rows, collected.summary
    except Exception as exc:
        return [], {
            "seed": seed,
            "error": repr(exc),
            "rows": 0,
        }
    finally:
        DynamicDecoder._prefilter_new_signal_combinations = original_prefilter
        cli.DEBUG = previous_debug
        logger.set_enabled(previous_log_enabled)
        molpeel.Settings.DECODER_PROGRESS_FORCE_PRINT = previous_progress

    return [], {
        "seed": seed,
        "error": "target_prefilter_event_not_reached",
        "rows": 0,
    }


def _fieldnames(rows: Sequence[dict]) -> List[str]:
    preferred = [
        "seed",
        "event_id",
        "search_start",
        "known_channels",
        "total_combinations",
        "combination_id",
        "baseline_prefilter_rank",
        "tail_exact",
        "tail_hamming_total",
        "tail_bits_total",
        "tail_accuracy",
        "full_exact",
        "full_hamming_total",
        "full_bits_total",
        "full_accuracy",
    ]
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    return [key for key in preferred if key in keys] + [
        key for key in keys if key not in preferred
    ]


def _write_rows_stream(path: Path, rows: Sequence[dict], state: dict):
    if not rows:
        return
    if state.get("fieldnames") is None:
        state["fieldnames"] = _fieldnames(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not state.get("header_written", False)
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=state["fieldnames"])
        if write_header:
            writer.writeheader()
            state["header_written"] = True
        writer.writerows(rows)


def _write_summary_stream(path: Path, args, seeds, summaries, row_count):
    summary = {
        "rows_path": str(args.rows_out),
        "seed_count": len(seeds),
        "collected_seed_count": sum(
            1 for item in summaries if item.get("rows", 0) > 0
        ),
        "row_count": row_count,
        "summaries": sorted(summaries, key=lambda item: item.get("seed", -1)),
        "config": {
            "bit_length": args.bit_length,
            "known_channels": args.known_channels,
            "min_combinations": args.min_combinations,
            "intervals": args.intervals,
            "offsets": args.offsets,
            "amplitudes": args.amplitudes,
            "generator_size": molpeel.Settings.GENERATOR_SIZE,
            "extend_bits": molpeel.Settings.DEFAULT_EXTENDED_BITS_NUM,
            "preamble": molpeel.generate_preamble_bits(
                molpeel.Settings.PREAMBLE_NUM
            ),
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--seed-start", type=int, default=3101)
    parser.add_argument("--seed-count", type=int, default=10)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--bit-length", type=int, default=20)
    parser.add_argument("--known-channels", type=int, default=3)
    parser.add_argument("--min-combinations", type=int, default=512)
    parser.add_argument("--intervals", type=int, nargs="+", default=[14, 17, 21, 24])
    parser.add_argument("--offsets", type=int, nargs="+", default=[50, 853, 1400, 2051])
    parser.add_argument("--amplitudes", type=float, nargs="+", default=[1.0, 1.0, 1.0, 1.0])
    parser.add_argument("--rows-out", type=Path, default=DEFAULT_ROWS_PATH)
    parser.add_argument("--summary-out", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to an existing rows CSV instead of replacing it.",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    seeds = (
        args.seeds
        if args.seeds
        else list(range(args.seed_start, args.seed_start + args.seed_count))
    )
    args.rows_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    if not args.append:
        args.rows_out.unlink(missing_ok=True)
        args.summary_out.unlink(missing_ok=True)

    row_count = 0
    summaries: List[dict] = []
    existing_fieldnames = None
    if args.append and args.rows_out.exists():
        with args.rows_out.open() as handle:
            reader = csv.reader(handle)
            existing_fieldnames = next(reader, None)
    stream_state = {
        "fieldnames": existing_fieldnames,
        "header_written": args.append and args.rows_out.exists(),
    }
    if args.workers <= 1:
        for seed in seeds:
            rows, summary = collect_seed(seed, args)
            summaries.append(summary)
            _write_rows_stream(args.rows_out, rows, stream_state)
            row_count += len(rows)
            _write_summary_stream(
                args.summary_out,
                args,
                seeds,
                summaries,
                row_count,
            )
            print(
                f"[collect] seed={seed} rows={len(rows)} "
                f"exact={summary.get('exact_count')} "
                f"min_hamming={summary.get('min_tail_hamming')} "
                f"baseline_rank={summary.get('best_min_hamming_baseline_rank')} "
                f"rows_written={row_count}"
            )
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(collect_seed, seed, args): seed for seed in seeds}
            for future in as_completed(futures):
                seed = futures[future]
                rows, summary = future.result()
                summaries.append(summary)
                _write_rows_stream(args.rows_out, rows, stream_state)
                row_count += len(rows)
                _write_summary_stream(
                    args.summary_out,
                    args,
                    seeds,
                    summaries,
                    row_count,
                )
                print(
                    f"[collect] seed={seed} rows={len(rows)} "
                    f"exact={summary.get('exact_count')} "
                    f"min_hamming={summary.get('min_tail_hamming')} "
                    f"baseline_rank={summary.get('best_min_hamming_baseline_rank')} "
                    f"rows_written={row_count}"
                )

    _write_summary_stream(args.summary_out, args, seeds, summaries, row_count)
    print(f"[collect] wrote rows: {args.rows_out} ({row_count} rows)")
    print(f"[collect] wrote summary: {args.summary_out}")


if __name__ == "__main__":
    main()
