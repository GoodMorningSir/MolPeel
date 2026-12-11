#!/usr/bin/env python3
"""E16, E19–E22. Three-sender pulse, timing and coding ablations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch
from io import StringIO
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import molpeel
from molpeel import cli
from molpeel.models.channel_model import ChannelModel_Tx
from molpeel.processing.dynamic_decoder import (
    ChannelPredictionItem,
    DynamicDecoder,
)
from molpeel.processing.signal_processor import SignalProcessor
from molpeel.processing.stationary_detector import StationaryProcessor
from molpeel.sim.SimBase import ChannelModel
from benchmarks.shared.worker_runtime import prepare_batch
from benchmarks.E_06_discovery_and_runtime import (
    parse_cli_output,
    random_bitstr,
    reset_runtime_ids,
)


TX_COUNT = 3
BIT_LENGTH = 20
PREAMBLE = "1101001"
INTERVALS = [14, 17, 21]
OFFSETS = [50, 853, 1400]
AMPLITUDES = [1.0, 1.0, 1.0]
SEEDS = list(range(50000, 50200))
REQUIRED_COVERAGE = len(PREAMBLE) * max(INTERVALS)
RESULT_COLUMNS = [
    "experiment",
    "condition",
    "seed",
    "generator_size",
    "extend_bits",
    "response_mode",
    "estimation_mode",
    "known_interval",
    "known_start",
    "extension_coverage",
    "required_coverage",
    "coverage_sufficient",
    "discovery_success",
    "exact_decode_success",
    "pred_channel_count",
    "runtime_ms",
    "tx1_encoded_accuracy",
    "tx2_encoded_accuracy",
    "tx3_encoded_accuracy",
    "tx1_recv_accuracy",
    "tx2_recv_accuracy",
    "tx3_recv_accuracy",
    "pred1_interval",
    "pred2_interval",
    "pred3_interval",
    "pred1_start",
    "pred2_start",
    "pred3_start",
    "interval_mae",
    "start_mae",
    "crop_start",
    "fft_interval_top1_hit",
    "fft_interval_top4_hit",
    "fft_start_hit",
    "fft_proposals_json",
    "exception_type",
    "exception_message",
]


_CONTEXT: dict = {}
_ORIG_CHANNELMODEL = ChannelModel.channelmodel
_ORIG_PROCESS_SIGNAL = SignalProcessor.process_signal
_ORIG_ESTIMATE_CHANNEL = StationaryProcessor.estimate_channel
_ORIG_DETECT_NEW_SIGNAL = DynamicDecoder._detect_new_signal


def _half_sine_like(reference: np.ndarray) -> np.ndarray:
    """Return a nonnegative half sine with reference support and peak."""
    reference = np.asarray(reference, dtype=float)
    result = np.zeros_like(reference)
    support = np.flatnonzero(reference > 1e-3)
    if support.size == 0:
        support = np.flatnonzero(reference > 0)
    if support.size == 0:
        return result
    low, high = int(support[0]), int(support[-1])
    count = high - low + 1
    phase = np.linspace(
        math.pi / (count + 1),
        math.pi - math.pi / (count + 1),
        count,
    )
    pulse = np.sin(phase)
    peak = float(np.max(reference))
    pulse *= peak / max(float(np.max(pulse)), 1e-12)
    result[low : high + 1] = pulse
    return result


def _patched_channelmodel(b, t):
    reference = _ORIG_CHANNELMODEL(b, t)
    if _CONTEXT.get("response_mode") == "sine":
        return _half_sine_like(reference)
    return reference


def _patched_process_signal(self, yrx_data, x_offset=1):
    raw_len = len(yrx_data.yRxData)
    result = _ORIG_PROCESS_SIGNAL(self, yrx_data, x_offset=x_offset)
    if _CONTEXT and _CONTEXT.get("crop_start") is None:
        _CONTEXT["crop_start"] = max(0, raw_len - len(result.yRxData))
    return result


def _next_pow2(value: int) -> int:
    return 1 << max(1, int(value - 1).bit_length())


def _gaussian_filter(values, sigma):
    values = np.asarray(values, dtype=float)
    if sigma <= 0:
        return values.copy()
    try:
        from scipy.ndimage import gaussian_filter1d

        return gaussian_filter1d(values, sigma=float(sigma), mode="nearest")
    except Exception:
        radius = max(1, int(round(3.0 * float(sigma))))
        x = np.arange(-radius, radius + 1, dtype=float)
        kernel = np.exp(-(x * x) / max(2.0 * float(sigma) ** 2, 1e-12))
        kernel /= max(float(np.sum(kernel)), 1e-12)
        return np.convolve(values, kernel, mode="same")


def _robust_scale(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 1.0
    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - median)))
    if mad > 1e-12:
        return 1.4826 * mad
    return max(float(np.std(finite)), float(np.mean(np.abs(finite))), 1.0)


def _prepare_period_signal(values):
    values = np.asarray(values, dtype=float)
    positive = np.maximum(values, 0.0)
    envelope = _gaussian_filter(positive, 2.0)
    background = _gaussian_filter(positive, max(24.0, len(positive) / 48.0))
    whitened = np.maximum(envelope - 0.5 * background, 0.0)
    whitened /= max(_robust_scale(whitened), 1e-12)
    return whitened - float(np.mean(whitened))


def _zscore(scores):
    if not scores:
        return {}
    values = np.asarray(list(scores.values()), dtype=float)
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    scale = 1.4826 * mad if mad > 1e-12 else float(np.std(values))
    scale = max(scale, 1e-12)
    return {key: float((value - median) / scale) for key, value in scores.items()}


def estimate_intervals_frequency(values, min_interval=5, max_interval=50, top_k=4):
    """FFT autocorrelation + cepstrum + harmonic-comb interval ranking."""
    x = _prepare_period_signal(values)
    if len(x) < min_interval + 2:
        return []
    max_interval = min(int(max_interval), max(1, len(x) // 2))
    n_fft = _next_pow2(2 * len(x))
    spectrum = np.fft.rfft(x, n=n_fft)
    corr = np.fft.irfft(spectrum * np.conj(spectrum), n=n_fft)[: len(x)]
    corr0 = max(float(corr[0]), 1e-12)
    autocorr = {
        lag: float(corr[lag] / corr0)
        for lag in range(min_interval, max_interval + 1)
    }
    log_power = np.log(np.abs(spectrum) ** 2 + 1e-12)
    cep = np.fft.irfft(log_power, n=n_fft)[: len(x)]
    cepstrum = {
        lag: float(cep[lag])
        for lag in range(min_interval, max_interval + 1)
    }
    comb_fft = _next_pow2(4 * len(x))
    power = np.abs(np.fft.rfft(x * np.hanning(len(x)), n=comb_fft)) ** 2
    power[0] = 0.0
    power /= max(float(np.median(power[1:])) + 1e-12, 1e-12)
    comb = {}
    for interval in range(min_interval, max_interval + 1):
        values_at_harmonics = []
        for harmonic in range(1, 9):
            idx = int(round((harmonic / float(interval)) * comb_fft))
            if idx <= 0 or idx >= len(power):
                break
            values_at_harmonics.append(
                float(np.max(power[max(1, idx - 1) : min(len(power), idx + 2)]))
            )
        comb[interval] = (
            float(np.mean(np.log1p(values_at_harmonics)))
            if values_at_harmonics
            else 0.0
        )
    za, zc, zh = _zscore(autocorr), _zscore(cepstrum), _zscore(comb)
    direct = {
        interval: (
            0.45 * za.get(interval, 0.0)
            + 0.25 * zc.get(interval, 0.0)
            + 0.30 * zh.get(interval, 0.0)
        )
        for interval in range(min_interval, max_interval + 1)
    }
    rows = []
    for interval in range(min_interval, max_interval + 1):
        folded = 0.0
        for multiple in range(2, 11):
            lag = interval * multiple
            if lag > max_interval:
                break
            folded += max(0.0, direct.get(lag, 0.0)) / math.sqrt(multiple)
        rows.append(
            {
                "interval": interval,
                "score": 0.35 * direct[interval] + 0.65 * folded,
                "autocorr": autocorr[interval],
                "cepstrum": cepstrum[interval],
                "comb": comb[interval],
            }
        )
    rows.sort(key=lambda item: item["score"], reverse=True)
    selected = []
    for row in rows:
        if all(abs(row["interval"] - old["interval"]) > 1 for old in selected):
            selected.append(row)
        if len(selected) >= int(top_k):
            break
    return selected


def _coded_sync_kernel(interval, key_point, preamble_bits=PREAMBLE):
    interval = max(1, int(interval))
    key_point = max(0, int(round(key_point)))
    radius = max(1, min(5, interval // 5))
    sigma = max(1.0, interval / 8.0)
    length = key_point + (len(preamble_bits) - 1) * interval + radius + 1
    kernel = np.zeros(length, dtype=float)
    x = np.arange(-radius, radius + 1, dtype=float)
    pulse = np.exp(-(x * x) / max(2.0 * sigma * sigma, 1e-12))
    pulse /= max(float(np.sum(pulse)), 1e-12)
    for bit_idx, bit in enumerate(preamble_bits):
        center = key_point + bit_idx * interval
        low, high = max(0, center - radius), min(length, center + radius + 1)
        src_low = low - (center - radius)
        src_high = src_low + (high - low)
        kernel[low:high] += (1.0 if bit == "1" else -0.45) * pulse[src_low:src_high]
    norm = float(np.linalg.norm(kernel))
    return kernel / norm if norm > 1e-12 else kernel


def recall_start_positions(values, interval, key_point, recall_count=8):
    positive = np.maximum(np.asarray(values, dtype=float), 0.0)
    envelope = _gaussian_filter(positive, 2.0)
    envelope /= max(_robust_scale(envelope), 1e-12)
    kernel = _coded_sync_kernel(interval, key_point)
    if len(envelope) < len(kernel) or len(kernel) == 0:
        return []
    response = np.convolve(envelope, kernel[::-1], mode="valid")
    order = np.argsort(response)[::-1]
    selected = []
    separation = max(1, int(interval) // 3)
    for rel in order:
        rel = int(rel)
        if all(abs(rel - old["start_rel"]) > separation for old in selected):
            selected.append({"start_rel": rel, "score": float(response[rel])})
        if len(selected) >= recall_count:
            break
    return selected


def _channel_key_point(decoder):
    try:
        item = decoder.chnl_pred_list[0]
        info = getattr(item, "_ChannelPredictionItem__chnl_info")
        return int(round(info.key_point1[0]))
    except Exception:
        return 3


def _fft_proposal(decoder, trigger, channel_index):
    background = np.zeros_like(decoder.yRx, dtype=float)
    for item in decoder.chnl_pred_list:
        background += np.asarray(item.pred, dtype=float)
    residual = np.asarray(decoder.yRx, dtype=float) - background
    low = max(0, int(trigger) - 256)
    high = min(len(residual), int(trigger) + 2048)
    segment = residual[low:high]
    ranked = estimate_intervals_frequency(segment, 5, 50, top_k=4)
    key_point = _channel_key_point(decoder)
    pairs = []
    for rank, interval_row in enumerate(ranked, start=1):
        starts = recall_start_positions(
            segment,
            interval_row["interval"],
            key_point,
            recall_count=8,
        )
        for start_row in starts:
            pairs.append(
                {
                    "channel_index": channel_index,
                    "interval": int(interval_row["interval"]),
                    "interval_rank": rank,
                    "interval_score": float(interval_row["score"]),
                    "start": int(low + start_row["start_rel"]),
                    "start_score": float(start_row["score"]),
                    "combined_score": float(
                        start_row["score"] + 0.2 * interval_row["score"]
                    ),
                }
            )
    pairs.sort(key=lambda item: item["combined_score"], reverse=True)
    best = pairs[0] if pairs else None
    return ranked, pairs, best


def _patched_estimate_channel(self, *args, **kwargs):
    channel_index = int(kwargs.get("channel_index") or 1)
    exact_intervals = _CONTEXT.get("exact_intervals") or {}
    candidates = None
    if _CONTEXT.get("known_interval") and channel_index in exact_intervals:
        candidates = [int(exact_intervals[channel_index])]
    elif _CONTEXT.get("estimation_mode") == "fft" and channel_index >= 2:
        candidates = (_CONTEXT.get("fft_intervals") or {}).get(channel_index)
    if candidates:
        kwargs["interval_candidates"] = list(dict.fromkeys(map(int, candidates)))
        kwargs["interval_ranges"] = [(value, value) for value in kwargs["interval_candidates"]]
        kwargs["interval_min"] = min(kwargs["interval_candidates"])
        kwargs["interval_max"] = max(kwargs["interval_candidates"])
    return _ORIG_ESTIMATE_CHANNEL(self, *args, **kwargs)


def _patched_detect_new_signal(self, abnorml_t, state_id=None, extend_decode_num=None):
    if extend_decode_num is None:
        extend_decode_num = int(molpeel.Settings.DEFAULT_EXTENDED_BITS_NUM)
    channel_index = len(self.chnl_pred_list) + 1
    replacement_start = int(abnorml_t)
    if _CONTEXT.get("known_start") and channel_index <= TX_COUNT:
        crop_start = int(_CONTEXT.get("crop_start") or 0)
        replacement_start = max(0, OFFSETS[channel_index - 1] - crop_start)
        _CONTEXT.setdefault("known_start_injections", []).append(
            {
                "channel_index": channel_index,
                "trigger": int(abnorml_t),
                "start": replacement_start,
            }
        )
    elif _CONTEXT.get("estimation_mode") == "fft" and channel_index >= 2:
        ranked, pairs, best = _fft_proposal(self, abnorml_t, channel_index)
        intervals = [int(item["interval"]) for item in ranked]
        _CONTEXT.setdefault("fft_intervals", {})[channel_index] = intervals
        record = {
            "channel_index": channel_index,
            "trigger": int(abnorml_t),
            "top_intervals": intervals,
            "best": best,
            "pairs": pairs[:16],
        }
        _CONTEXT.setdefault("fft_proposals", []).append(record)
        if best is not None:
            replacement_start = max(0, int(best["start"]))
    return _ORIG_DETECT_NEW_SIGNAL(
        self,
        replacement_start,
        state_id=state_id,
        extend_decode_num=int(extend_decode_num),
    )


def decode_condition(runtime_params):
    with (patch.object(ChannelModel, "channelmodel", staticmethod(_patched_channelmodel)),
          patch.object(SignalProcessor, "process_signal", _patched_process_signal),
          patch.object(StationaryProcessor, "estimate_channel", _patched_estimate_channel),
          patch.object(DynamicDecoder, "_detect_new_signal", _patched_detect_new_signal)):
        return cli.run(runtime_params=runtime_params, write_accuracy_csv=False)


DESIGN_IDS = {2: "E16", 3: "E22", 4: "E20-E21", 5: "E19"}


def conditions_for_experiment(experiment: int):
    base = {
        "generator_size": 5,
        "extend_bits": 3,
        "response_mode": "gamma",
        "estimation_mode": "extrema",
        "known_interval": False,
        "known_start": False,
    }
    if experiment == 2:
        return [
            {**base, "condition": "gamma"},
            {**base, "condition": "sine", "response_mode": "sine"},
        ]
    if experiment == 3:
        return [
            {**base, "condition": "extrema"},
            {**base, "condition": "fft", "estimation_mode": "fft"},
        ]
    if experiment == 4:
        rows = [
            {**base, "condition": f"generator_size_{size}", "generator_size": size}
            for size in range(3, 11)
        ]
        rows.extend(
            {
                **base,
                "condition": f"extend_bits_{extend}",
                "extend_bits": extend,
            }
            for extend in range(1, 6)
        )
        return rows
    if experiment == 5:
        return [
            {**base, "condition": "baseline"},
            {**base, "condition": "known_interval", "known_interval": True},
            {**base, "condition": "known_start", "known_start": True},
            {
                **base,
                "condition": "known_interval_and_start",
                "known_interval": True,
                "known_start": True,
            },
        ]
    raise ValueError(f"Unsupported experiment: {experiment}")


def _reset_case_state(condition):
    global _CONTEXT
    _CONTEXT = {
        **condition,
        "crop_start": None,
        "exact_intervals": {idx + 1: value for idx, value in enumerate(INTERVALS)},
        "fft_intervals": {},
        "fft_proposals": [],
        "known_start_injections": [],
    }
    settings = molpeel.Settings
    settings.PREAMBLE_BITS = PREAMBLE
    settings.GENERATOR_SIZE = int(condition["generator_size"])
    settings.DEFAULT_EXTENDED_BITS_NUM = int(condition["extend_bits"])
    settings.CHANNEL_ESTIMATION_METHOD = "extrema"
    settings.INTERVAL_CONSTRAINT_MODE = "none"
    settings.ORACLE_CHANNEL_PARAMS_ENABLED = False
    settings.FULL_ORACLE_CHANNEL_INFO_ENABLED = False
    settings.PROCESSING_MULTI_PROCESSING_NUM = int(os.environ.get("MOLPEEL_DECODER_WORKERS", "1"))
    reset_runtime_ids()
    ChannelPredictionItem.next_id = 0


def _accuracy_groups(acc_rates):
    values = list(acc_rates or [])
    midpoint = len(values) // 2
    encoded = values[:midpoint]
    payload = values[midpoint:]
    encoded = encoded[:TX_COUNT] + [None] * max(0, TX_COUNT - len(encoded))
    payload = payload[:TX_COUNT] + [None] * max(0, TX_COUNT - len(payload))
    return encoded[:TX_COUNT], payload[:TX_COUNT]


def _mean_or_none(values):
    vals = [float(value) for value in values if value not in (None, "")]
    return float(np.mean(vals)) if vals else None


def _fft_metrics(proposals, crop_start):
    interval_top1 = []
    interval_top4 = []
    start_hits = []
    for record in proposals:
        idx = int(record.get("channel_index", 0))
        if idx < 2 or idx > TX_COUNT:
            continue
        truth_interval = INTERVALS[idx - 1]
        truth_start = OFFSETS[idx - 1] - int(crop_start or 0)
        top = list(record.get("top_intervals") or [])
        interval_top1.append(bool(top and top[0] == truth_interval))
        interval_top4.append(truth_interval in top[:4])
        best = record.get("best") or {}
        start_hits.append(
            best.get("start") is not None
            and abs(int(best["start"]) - truth_start) <= 4
        )
    def fraction(items):
        return float(np.mean(items)) if items else None
    return fraction(interval_top1), fraction(interval_top4), fraction(start_hits)


def run_case(task):
    experiment, condition, seed = task
    condition = dict(condition)
    started = time.time()
    _reset_case_state(condition)
    random.seed(seed)
    np.random.seed(seed)
    generator = molpeel.Settings.GENERATOR_BANK[int(condition["generator_size"])]
    runtime_params = {"seed": int(seed), "generator": generator}
    for idx in range(1, TX_COUNT + 1):
        runtime_params[f"chan_para{idx}"] = [
            INTERVALS[idx - 1],
            OFFSETS[idx - 1],
            AMPLITUDES[idx - 1],
        ]
        runtime_params[f"tran_data{idx}"] = random_bitstr(BIT_LENGTH)

    row = {
        "experiment": DESIGN_IDS[experiment],
        "condition": condition["condition"],
        "seed": seed,
        "generator_size": condition["generator_size"],
        "extend_bits": condition["extend_bits"],
        "response_mode": condition["response_mode"],
        "estimation_mode": condition["estimation_mode"],
        "known_interval": int(bool(condition["known_interval"])),
        "known_start": int(bool(condition["known_start"])),
        "extension_coverage": (
            int(condition["extend_bits"])
            * int(condition["generator_size"])
            * min(INTERVALS)
        ),
        "required_coverage": REQUIRED_COVERAGE,
    }
    row["coverage_sufficient"] = int(
        row["extension_coverage"] >= row["required_coverage"]
    )
    try:
        sink = StringIO()
        with redirect_stdout(sink), redirect_stderr(sink):
            _, channels, acc_rates, _ = decode_condition(runtime_params)
        output = sink.getvalue()
        parsed_acc, _, parsed_count, channel_meta = parse_cli_output(output)
        if parsed_acc is not None:
            acc_rates = parsed_acc
        pred_count = int(parsed_count) if parsed_count is not None else len(channels or [])
        encoded, payload = _accuracy_groups(acc_rates)
        row["pred_channel_count"] = pred_count
        row["discovery_success"] = int(pred_count == TX_COUNT)
        row["exact_decode_success"] = int(
            pred_count == TX_COUNT
            and all(value is not None and float(value) >= 99.999 for value in payload)
        )
        for idx in range(TX_COUNT):
            row[f"tx{idx + 1}_encoded_accuracy"] = encoded[idx]
            row[f"tx{idx + 1}_recv_accuracy"] = payload[idx]
            meta = channel_meta[idx] if idx < len(channel_meta) else {}
            row[f"pred{idx + 1}_interval"] = meta.get("interval")
            row[f"pred{idx + 1}_start"] = meta.get("start_pos")
        interval_errors = []
        start_errors = []
        crop_start = int(_CONTEXT.get("crop_start") or 0)
        for idx, meta in enumerate(channel_meta[:TX_COUNT]):
            if meta.get("interval") is not None:
                interval_errors.append(abs(int(meta["interval"]) - INTERVALS[idx]))
            if meta.get("start_pos") is not None:
                truth_start = max(0, OFFSETS[idx] - crop_start)
                start_errors.append(abs(int(meta["start_pos"]) - truth_start))
        row["interval_mae"] = _mean_or_none(interval_errors)
        row["start_mae"] = _mean_or_none(start_errors)
        row["crop_start"] = crop_start
        fft_proposals = list(_CONTEXT.get("fft_proposals") or [])
        fft_top1, fft_top4, fft_start = _fft_metrics(fft_proposals, crop_start)
        row["fft_interval_top1_hit"] = fft_top1
        row["fft_interval_top4_hit"] = fft_top4
        row["fft_start_hit"] = fft_start
        row["fft_proposals_json"] = json.dumps(fft_proposals, ensure_ascii=False)
        row["exception_type"] = ""
        row["exception_message"] = ""
    except Exception as exc:
        row.update(
            {
                "pred_channel_count": 0,
                "discovery_success": 0,
                "exact_decode_success": 0,
                "interval_mae": None,
                "start_mae": None,
                "crop_start": _CONTEXT.get("crop_start"),
                "fft_proposals_json": json.dumps(
                    _CONTEXT.get("fft_proposals") or [], ensure_ascii=False
                ),
                "exception_type": type(exc).__name__,
                "exception_message": str(exc) + "\n" + traceback.format_exc(limit=8),
            }
        )
    row["runtime_ms"] = (time.time() - started) * 1000.0
    for column in RESULT_COLUMNS:
        row.setdefault(column, None)
    return row


def _write_rows(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _read_rows(path: Path):
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _number(row, key, default=0.0):
    try:
        value = row.get(key)
        if value in (None, "", "None", "nan"):
            return default
        return float(value)
    except Exception:
        return default


def _wilson(successes, total, z=1.96):
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    radius = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denom
    return 100 * (center - radius), 100 * (center + radius)


def summarize(experiment: int, conditions, rows, output_dir: Path):
    summary_columns = [
        "condition",
        "n",
        "discovery_successes",
        "discovery_success_rate_pct",
        "discovery_wilson_low_pct",
        "discovery_wilson_high_pct",
        "exact_decode_successes",
        "exact_decode_success_rate_pct",
        "tx1_recv_mean_pct",
        "tx2_recv_mean_pct",
        "tx3_recv_mean_pct",
        "interval_mae",
        "start_mae",
        "runtime_mean_ms",
        "runtime_std_ms",
        "exceptions",
        "generator_size",
        "extend_bits",
        "extension_coverage",
        "required_coverage",
        "coverage_sufficient",
        "fft_interval_top1_rate_pct",
        "fft_interval_top4_rate_pct",
        "fft_start_hit_rate_pct",
    ]
    summaries = []
    for condition in conditions:
        name = condition["condition"]
        group = [row for row in rows if row.get("condition") == name]
        n = len(group)
        discovered = sum(int(_number(row, "discovery_success")) for row in group)
        exact = sum(int(_number(row, "exact_decode_success")) for row in group)
        low, high = _wilson(discovered, n)
        runtimes = [_number(row, "runtime_ms") for row in group]
        summary = {
            "condition": name,
            "n": n,
            "discovery_successes": discovered,
            "discovery_success_rate_pct": 100 * discovered / max(n, 1),
            "discovery_wilson_low_pct": low,
            "discovery_wilson_high_pct": high,
            "exact_decode_successes": exact,
            "exact_decode_success_rate_pct": 100 * exact / max(n, 1),
            "interval_mae": float(np.mean([_number(r, "interval_mae") for r in group])) if group else 0,
            "start_mae": float(np.mean([_number(r, "start_mae") for r in group])) if group else 0,
            "runtime_mean_ms": float(np.mean(runtimes)) if runtimes else 0,
            "runtime_std_ms": float(np.std(runtimes)) if runtimes else 0,
            "exceptions": sum(bool(row.get("exception_type")) for row in group),
            "generator_size": condition["generator_size"],
            "extend_bits": condition["extend_bits"],
            "extension_coverage": condition["generator_size"] * condition["extend_bits"] * min(INTERVALS),
            "required_coverage": REQUIRED_COVERAGE,
        }
        summary["coverage_sufficient"] = int(
            summary["extension_coverage"] >= REQUIRED_COVERAGE
        )
        for idx in range(1, TX_COUNT + 1):
            # Missing channels count as zero accuracy in aggregate decoding quality.
            summary[f"tx{idx}_recv_mean_pct"] = float(
                np.mean([_number(row, f"tx{idx}_recv_accuracy", 0.0) for row in group])
            ) if group else 0.0
        for source, target in [
            ("fft_interval_top1_hit", "fft_interval_top1_rate_pct"),
            ("fft_interval_top4_hit", "fft_interval_top4_rate_pct"),
            ("fft_start_hit", "fft_start_hit_rate_pct"),
        ]:
            vals = [
                _number(row, source)
                for row in group
                if row.get(source) not in (None, "", "None")
            ]
            summary[target] = 100 * float(np.mean(vals)) if vals else ""
        summaries.append(summary)

    summary_path = output_dir / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_columns)
        writer.writeheader()
        writer.writerows(summaries)

    errors = [row for row in rows if row.get("exception_type")]
    _write_rows(output_dir / "errors.csv", errors)
    config = {
        "experiment": DESIGN_IDS[experiment],
        "tx_count": TX_COUNT,
        "bit_length": BIT_LENGTH,
        "preamble": PREAMBLE,
        "intervals": INTERVALS,
        "offsets": OFFSETS,
        "amplitudes": AMPLITUDES,
        "seeds": sorted({int(row["seed"]) for row in rows}),
        "conditions": conditions,
        "primary_success_definition": "pred_channel_count == 3",
        "exact_decode_definition": "all three payload receive accuracies equal 100%",
        "fft_first_channel_method": "extrema",
        "known_timing_scope": "estimation only; anomaly detection remains enabled",
    }
    (output_dir / "experiment_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_conclusion(experiment, summaries, output_dir)
    write_plots(experiment, summaries, output_dir)
    write_manifest(output_dir)


def write_conclusion(experiment, summaries, output_dir):
    lines = [f"=== {DESIGN_IDS[experiment]} Summary ==="]
    for item in summaries:
        lines.append(
            f"condition={item['condition']}: "
            f"discovery={item['discovery_successes']}/{item['n']} "
            f"({float(item['discovery_success_rate_pct']):.2f}%), "
            f"exact_decode={item['exact_decode_successes']}/{item['n']} "
            f"({float(item['exact_decode_success_rate_pct']):.2f}%), "
            f"recv=[tx1={float(item['tx1_recv_mean_pct']):.2f}%, "
            f"tx2={float(item['tx2_recv_mean_pct']):.2f}%, "
            f"tx3={float(item['tx3_recv_mean_pct']):.2f}%], "
            f"interval_mae={float(item['interval_mae']):.3f}, "
            f"start_mae={float(item['start_mae']):.3f}, "
            f"avg_time={float(item['runtime_mean_ms']):.2f}ms, "
            f"exceptions={item['exceptions']}"
        )
    if summaries:
        best = max(summaries, key=lambda item: (float(item["discovery_success_rate_pct"]), float(item["exact_decode_success_rate_pct"])))
        lines.append(
            f"Best by discovery/exact-decode ordering: {best['condition']} "
            f"({float(best['discovery_success_rate_pct']):.2f}% / "
            f"{float(best['exact_decode_success_rate_pct']):.2f}%)."
        )
    (output_dir / "conclusion.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_plots(experiment, summaries, output_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [item["condition"] for item in summaries]
    x = np.arange(len(names))
    width = 0.38
    fig, ax = plt.subplots(figsize=(max(8, len(names) * 0.8), 5))
    ax.bar(x - width / 2, [float(i["discovery_success_rate_pct"]) for i in summaries], width, label="3-channel discovery")
    ax.bar(x + width / 2, [float(i["exact_decode_success_rate_pct"]) for i in summaries], width, label="exact payload decode")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Success rate (%)")
    ax.set_xticks(x, names, rotation=35, ha="right")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "success_rates.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(max(8, len(names) * 0.8), 5))
    for idx in range(1, TX_COUNT + 1):
        ax.plot(x, [float(i[f"tx{idx}_recv_mean_pct"]) for i in summaries], marker="o", label=f"tx{idx}")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Mean payload receive accuracy (%)")
    ax.set_xticks(x, names, rotation=35, ha="right")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "receive_accuracy.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(max(8, len(names) * 0.8), 5))
    ax.bar(x, [float(i["runtime_mean_ms"]) / 1000.0 for i in summaries])
    ax.set_ylabel("Mean runtime (s)")
    ax.set_xticks(x, names, rotation=35, ha="right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "runtime.png", dpi=180)
    plt.close(fig)

    if experiment in (3, 5):
        fig, ax = plt.subplots(figsize=(max(8, len(names) * 0.8), 5))
        ax.bar(x - width / 2, [float(i["interval_mae"]) for i in summaries], width, label="interval MAE")
        ax.bar(x + width / 2, [float(i["start_mae"]) for i in summaries], width, label="start MAE")
        ax.set_ylabel("Mean absolute error (samples)")
        ax.set_xticks(x, names, rotation=35, ha="right")
        ax.grid(axis="y", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "timing_error.png", dpi=180)
        plt.close(fig)


def write_manifest(output_dir):
    manifest_path = output_dir / "SHA256SUMS.txt"
    lines = []
    for path in sorted(output_dir.iterdir()):
        if not path.is_file() or path.name == manifest_path.name:
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.name}")
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_experiment(experiment, output_dir, workers, seeds):
    conditions = conditions_for_experiment(experiment)
    output_dir.mkdir(parents=True, exist_ok=True)
    prepare_batch(output_dir, DESIGN_IDS[experiment], seeds, __file__)
    partial_path = output_dir / "raw_results.partial.csv"
    existing = _read_rows(partial_path)
    completed = {(row.get("condition"), int(row.get("seed"))) for row in existing}
    rows = list(existing)
    print(f"{DESIGN_IDS[experiment]}: {len(conditions)} conditions, {len(seeds)} seeds")
    for condition in conditions:
        name = condition["condition"]
        pending = [seed for seed in seeds if (name, int(seed)) not in completed]
        print(f"[{DESIGN_IDS[experiment]}] condition={name}, pending={len(pending)}")
        if not pending:
            continue
        tasks = [(experiment, condition, int(seed)) for seed in pending]
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            futures = {pool.submit(run_case, task): task for task in tasks}
            done_count = 0
            for future in as_completed(futures):
                row = future.result()
                # One retry for infrastructure/runtime exceptions.
                if row.get("exception_type"):
                    row = run_case(futures[future])
                rows.append(row)
                done_count += 1
                rows.sort(key=lambda item: (item.get("condition", ""), int(item.get("seed", 0))))
                _write_rows(partial_path, rows)
                if done_count % 5 == 0 or done_count == len(tasks):
                    print(
                        f"[{DESIGN_IDS[experiment]}] {name}: {done_count}/{len(tasks)} "
                        f"completed; last_seed={row['seed']} "
                        f"success={row['discovery_success']}"
                    )
    rows.sort(key=lambda item: (item.get("condition", ""), int(item.get("seed", 0))))
    _write_rows(output_dir / "raw_results.csv", rows)
    summarize(experiment, conditions, rows, output_dir)
    expected = len(conditions) * len(seeds)
    if len(rows) != expected:
        raise RuntimeError(f"{DESIGN_IDS[experiment]}: expected {expected} rows, got {len(rows)}")
    print(f"{DESIGN_IDS[experiment]} complete: {len(rows)} rows in {output_dir}")


def smoke_checks():
    reference = np.zeros(20)
    reference[4:15] = np.linspace(1, 11, 11)
    sine = _half_sine_like(reference)
    assert np.flatnonzero(sine > 0)[0] == 4
    assert np.flatnonzero(sine > 0)[-1] == 14
    assert abs(float(np.max(sine)) - float(np.max(reference))) < 1e-9
    synthetic = np.zeros(800)
    for pos in range(40, 760, 17):
        synthetic[pos] = 1.0
    ranked = estimate_intervals_frequency(synthetic, 5, 50, top_k=8)
    assert 17 in [item["interval"] for item in ranked], ranked
    print("Unit smoke checks passed")


def main():
    parser = argparse.ArgumentParser()
    groups = {"E16": 2, "E19": 5, "E20": 4, "E21": 4, "E22": 3}
    parser.add_argument("--experiment", choices=groups, help="E20 and E21 share the coding grid")
    parser.add_argument("--output-root", type=Path, help="directory for CSVs, configuration and checkpoints")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed-count", type=int, default=50)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    smoke_checks()
    if args.smoke:
        for experiment in (2, 3, 4, 5):
            condition = conditions_for_experiment(experiment)[-1]
            row = run_case((experiment, condition, SEEDS[0]))
            print(
                f"smoke experiment={experiment} condition={condition['condition']} "
                f"success={row['discovery_success']} exception={row['exception_type']}"
            )
            if row["exception_type"]:
                print(row["exception_message"])
        return
    if args.experiment is None:
        parser.error("--experiment is required unless --smoke is used")
    seeds = SEEDS[: max(1, min(int(args.seed_count), len(SEEDS)))]
    run_experiment(
        groups[args.experiment],
        args.output_root or PROJECT_ROOT / "results" / args.experiment.lower(),
        max(1, int(args.workers)),
        seeds,
    )


if __name__ == "__main__":
    main()
