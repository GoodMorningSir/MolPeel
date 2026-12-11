#!/usr/bin/env python3
"""E14. Absolute Gaussian perturbations on the second transmitter."""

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
from molpeel.processing.signal_processor import SignalProcessor
from molpeel.sim.SimBase import ChannelModel
from benchmarks.E_06_discovery_and_runtime import parse_cli_output
from benchmarks.shared.worker_runtime import prepare_batch


TX_COUNT = 2
BIT_LENGTH = 20
PREAMBLE = "1101001"
GENERATOR_SIZE = 5
EXTEND_BITS = 3
SEEDS = list(range(60000, 60050))
BASE_CHANNEL = [3.0, 0.025, 1.5, 1.0, 0.0, 0.1]
BASE_TX = {
    1: {"interval": 14, "start": 50, "amplitude": 1.0, "D": 0.025, "x": 1.5},
    2: {"interval": 17, "start": 853, "amplitude": 1.0, "D": 0.025, "x": 1.5},
}
PARAMETER_IDS = {"interval": 1, "start": 2, "amplitude": 3, "D": 4, "x": 5}
LOWER_BOUNDS = {"interval": 5.0, "start": 0.0, "amplitude": 1e-9, "D": 1e-9, "x": 1e-9}
CONDITIONS = [
    {"condition": "baseline", "parameter": "baseline", "sigma": 0.0, "severity": "baseline"},
    {"condition": "interval_sigma_1", "parameter": "interval", "sigma": 1.0, "severity": "low"},
    {"condition": "interval_sigma_5", "parameter": "interval", "sigma": 5.0, "severity": "high"},
    {"condition": "start_sigma_10", "parameter": "start", "sigma": 10.0, "severity": "low"},
    {"condition": "start_sigma_50", "parameter": "start", "sigma": 50.0, "severity": "high"},
    {"condition": "amplitude_sigma_0.1", "parameter": "amplitude", "sigma": 0.1, "severity": "low"},
    {"condition": "amplitude_sigma_0.5", "parameter": "amplitude", "sigma": 0.5, "severity": "high"},
    {"condition": "D_sigma_0.0025", "parameter": "D", "sigma": 0.0025, "severity": "low"},
    {"condition": "D_sigma_0.0125", "parameter": "D", "sigma": 0.0125, "severity": "high"},
    {"condition": "x_sigma_0.15", "parameter": "x", "sigma": 0.15, "severity": "low"},
    {"condition": "x_sigma_0.75", "parameter": "x", "sigma": 0.75, "severity": "high"},
]

RESULT_COLUMNS = [
    "condition", "parameter", "severity", "sigma", "seed", "normal_z",
    "base_value", "requested_value", "actual_value", "clipped",
    "tx1_interval", "tx1_start", "tx1_amplitude", "tx1_D", "tx1_x",
    "tx2_interval", "tx2_start", "tx2_amplitude", "tx2_D", "tx2_x",
    "tx1_channel_param_json", "tx2_channel_param_json",
    "tx1_observed_channel_param_json", "tx2_observed_channel_param_json",
    "pred_channel_count", "discovery_success", "exact_decode_success",
    "tx1_send_accuracy_pct", "tx2_send_accuracy_pct",
    "tx1_recv_accuracy_pct", "tx2_recv_accuracy_pct",
    "tx1_ber_pct", "tx2_ber_pct",
    "pred1_interval", "pred2_interval", "pred1_start", "pred2_start",
    "tx1_interval_abs_error", "tx2_interval_abs_error", "interval_mae",
    "tx1_start_abs_error", "tx2_start_abs_error", "start_mae",
    "crop_start", "runtime_ms", "attempts", "exception_type", "exception_message",
]

SUMMARY_COLUMNS = [
    "condition", "parameter", "severity", "sigma", "n",
    "requested_mean", "requested_std", "actual_mean", "actual_std", "actual_min", "actual_max",
    "clipped_count", "discovery_successes", "discovery_success_rate_pct",
    "discovery_wilson_low_pct", "discovery_wilson_high_pct",
    "exact_decode_successes", "exact_decode_success_rate_pct",
    "exact_decode_wilson_low_pct", "exact_decode_wilson_high_pct",
    "tx1_recv_mean_pct", "tx2_recv_mean_pct", "tx1_ber_mean_pct", "tx2_ber_mean_pct",
    "interval_mae", "start_mae", "runtime_mean_ms", "runtime_std_ms", "exceptions",
]

PAIRED_COLUMNS = [
    "condition", "parameter", "severity", "sigma", "seed",
    "delta_discovery_success", "delta_exact_decode_success",
    "delta_tx1_recv_accuracy_pct", "delta_tx2_recv_accuracy_pct",
    "delta_tx1_ber_pct", "delta_tx2_ber_pct",
    "delta_interval_mae", "delta_start_mae", "delta_runtime_ms",
]


_ORIG_TX_CLASS = molpeel.ChannelModel_Tx
_ORIG_PROCESS_SIGNAL = SignalProcessor.process_signal
_CONTEXT: dict = {}


def log(message: str, output_dir: Path | None = None) -> None:
    """Print a timestamped progress line and append it to the experiment log."""
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, flush=True)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "run_log.txt").open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def _patched_process_signal(self, yrx_data, x_offset=1):
    raw_len = len(yrx_data.yRxData)
    result = _ORIG_PROCESS_SIGNAL(self, yrx_data, x_offset=x_offset)
    if _CONTEXT.get("crop_start") is None:
        _CONTEXT["crop_start"] = max(0, raw_len - len(result.yRxData))
    return result


def _channel_param_vector(tx_params: dict) -> list[float]:
    result = list(BASE_CHANNEL)
    result[1] = float(tx_params["D"])
    result[2] = float(tx_params["x"])
    return [float(value) for value in result]


def _tx_factory(interval, tx_offset, amplitude=1.0, n_preamble=None, viterbi_gen=None, ChannelParam=None):
    queue = _CONTEXT.get("channel_param_queue")
    if not queue:
        raise RuntimeError("E14/E15 ChannelParam queue was not initialized")
    expected = [float(value) for value in queue.pop(0)]
    obj = _ORIG_TX_CLASS(
        interval,
        tx_offset,
        amplitude=amplitude,
        n_preamble=n_preamble,
        viterbi_gen=viterbi_gen,
        ChannelParam=expected,
    )
    observed = [
        float(value)
        for value in obj._model.simTx.ChannelParam.betas[0][0]
    ]
    if not np.allclose(observed, expected, rtol=0.0, atol=1e-14):
        raise AssertionError(f"ChannelParam injection mismatch: expected={expected}, observed={observed}")
    _CONTEXT.setdefault("observed_channel_params", []).append(observed)
    return obj


def decode_condition(runtime_params):
    with (patch.object(SignalProcessor, "process_signal", _patched_process_signal),
          patch.object(molpeel, "ChannelModel_Tx", _tx_factory)):
        return cli.run(runtime_params=runtime_params, write_accuracy_csv=False)


def _reset_runtime_state() -> None:
    _ORIG_TX_CLASS.next_id = 0
    molpeel.ChanneModel_Rx.next_id = 0
    molpeel.SignalProcessor.next_id = 0
    molpeel.StationaryProcessor.next_id = 0
    molpeel.DynamicDecoder.next_id = 0
    ChannelModel.set_default_betas(list(BASE_CHANNEL))
    settings = molpeel.Settings
    settings.PREAMBLE_BITS = PREAMBLE
    settings.GENERATOR_SIZE = GENERATOR_SIZE
    settings.DEFAULT_EXTENDED_BITS_NUM = EXTEND_BITS
    settings.CHANNEL_ESTIMATION_METHOD = "extrema"
    settings.INTERVAL_CONSTRAINT_MODE = "none"
    settings.ORACLE_CHANNEL_PARAMS_ENABLED = False
    settings.FULL_ORACLE_CHANNEL_INFO_ENABLED = False
    settings.PROCESSING_MULTI_PROCESSING_NUM = int(os.environ.get("MOLPEEL_DECODER_WORKERS", "1"))


def _normal_z(seed: int, parameter: str) -> float:
    if parameter == "baseline":
        return 0.0
    sequence = np.random.SeedSequence([int(seed), PARAMETER_IDS[parameter], 20260722])
    return float(np.random.default_rng(sequence).standard_normal())


def build_effective_params(condition: dict, seed: int) -> dict:
    """Create deterministic TX parameters for one condition and seed."""
    tx1 = dict(BASE_TX[1])
    tx2 = dict(BASE_TX[2])
    parameter = condition["parameter"]
    sigma = float(condition["sigma"])
    z_value = _normal_z(seed, parameter)
    if parameter == "baseline":
        base_value = requested = actual = 0.0
        clipped = False
    else:
        base_value = float(tx2[parameter])
        requested = base_value + sigma * z_value
        lower = LOWER_BOUNDS[parameter]
        bounded = max(lower, requested)
        clipped = bool(requested < lower)
        if parameter in {"interval", "start"}:
            actual = int(round(bounded))
            actual = max(int(lower), actual)
        else:
            actual = float(bounded)
        tx2[parameter] = actual
    return {
        "tx1": tx1,
        "tx2": tx2,
        "normal_z": z_value,
        "base_value": base_value,
        "requested_value": requested,
        "actual_value": actual,
        "clipped": clipped,
    }


def _payloads(seed: int) -> tuple[str, str]:
    rng = random.Random(int(seed))
    return tuple("".join(rng.choice("01") for _ in range(BIT_LENGTH)) for _ in range(TX_COUNT))


def _split_accuracy(acc_rates) -> tuple[list, list]:
    values = list(acc_rates or [])
    if len(values) >= 2 * TX_COUNT:
        return values[:TX_COUNT], values[TX_COUNT:2 * TX_COUNT]
    midpoint = len(values) // 2
    send = values[:midpoint]
    recv = values[midpoint:]
    return (
        send[:TX_COUNT] + [None] * max(0, TX_COUNT - len(send)),
        recv[:TX_COUNT] + [None] * max(0, TX_COUNT - len(recv)),
    )


def _mean_available(values):
    available = [float(value) for value in values if value not in (None, "")]
    return float(np.mean(available)) if available else None


def _base_row(condition: dict, seed: int, effective: dict) -> dict:
    tx1, tx2 = effective["tx1"], effective["tx2"]
    cp1, cp2 = _channel_param_vector(tx1), _channel_param_vector(tx2)
    return {
        "condition": condition["condition"],
        "parameter": condition["parameter"],
        "severity": condition["severity"],
        "sigma": condition["sigma"],
        "seed": seed,
        "normal_z": effective["normal_z"],
        "base_value": effective["base_value"],
        "requested_value": effective["requested_value"],
        "actual_value": effective["actual_value"],
        "clipped": int(effective["clipped"]),
        "tx1_interval": tx1["interval"], "tx1_start": tx1["start"],
        "tx1_amplitude": tx1["amplitude"], "tx1_D": tx1["D"], "tx1_x": tx1["x"],
        "tx2_interval": tx2["interval"], "tx2_start": tx2["start"],
        "tx2_amplitude": tx2["amplitude"], "tx2_D": tx2["D"], "tx2_x": tx2["x"],
        "tx1_channel_param_json": json.dumps(cp1),
        "tx2_channel_param_json": json.dumps(cp2),
    }


def _run_once(condition: dict, seed: int) -> dict:
    started = time.time()
    effective = build_effective_params(condition, seed)
    row = _base_row(condition, seed, effective)
    tx1, tx2 = effective["tx1"], effective["tx2"]
    cp1, cp2 = _channel_param_vector(tx1), _channel_param_vector(tx2)
    _reset_runtime_state()
    global _CONTEXT
    _CONTEXT = {
        "crop_start": None,
        "channel_param_queue": [cp1, cp2],
        "observed_channel_params": [],
    }
    payload1, payload2 = _payloads(seed)
    runtime_params = {
        "seed": int(seed),
        "generator": molpeel.Settings.GENERATOR_BANK[GENERATOR_SIZE],
        "chan_para1": [tx1["interval"], tx1["start"], tx1["amplitude"]],
        "chan_para2": [tx2["interval"], tx2["start"], tx2["amplitude"]],
        "tran_data1": payload1,
        "tran_data2": payload2,
    }
    random.seed(int(seed))
    np.random.seed(int(seed))
    sink = StringIO()
    with redirect_stdout(sink), redirect_stderr(sink):
        _, channels, acc_rates, _ = decode_condition(runtime_params)
    parsed_acc, _, parsed_count, channel_meta = parse_cli_output(sink.getvalue())
    if parsed_acc is not None:
        acc_rates = parsed_acc
    pred_count = int(parsed_count) if parsed_count is not None else len(channels or [])
    send_acc, recv_acc = _split_accuracy(acc_rates)
    observed = list(_CONTEXT.get("observed_channel_params", []))
    if len(observed) != TX_COUNT or _CONTEXT.get("channel_param_queue"):
        raise AssertionError(f"Expected two consumed ChannelParam vectors, observed={observed}")
    row["tx1_observed_channel_param_json"] = json.dumps(observed[0])
    row["tx2_observed_channel_param_json"] = json.dumps(observed[1])
    row["pred_channel_count"] = pred_count
    row["discovery_success"] = int(pred_count == TX_COUNT)
    for idx in range(TX_COUNT):
        row[f"tx{idx + 1}_send_accuracy_pct"] = send_acc[idx]
        row[f"tx{idx + 1}_recv_accuracy_pct"] = recv_acc[idx]
        row[f"tx{idx + 1}_ber_pct"] = None if recv_acc[idx] is None else 100.0 - float(recv_acc[idx])
        meta = channel_meta[idx] if idx < len(channel_meta) else {}
        row[f"pred{idx + 1}_interval"] = meta.get("interval")
        row[f"pred{idx + 1}_start"] = meta.get("start_pos")
    row["exact_decode_success"] = int(
        pred_count == TX_COUNT
        and all(value is not None and float(value) >= 99.999 for value in recv_acc)
    )
    crop_start = int(_CONTEXT.get("crop_start") or 0)
    row["crop_start"] = crop_start
    interval_errors, start_errors = [], []
    for idx, truth in enumerate((tx1, tx2), 1):
        pred_interval = row.get(f"pred{idx}_interval")
        pred_start = row.get(f"pred{idx}_start")
        interval_error = None if pred_interval is None else abs(float(pred_interval) - float(truth["interval"]))
        truth_start = max(0, int(truth["start"]) - crop_start)
        start_error = None if pred_start is None else abs(float(pred_start) - float(truth_start))
        row[f"tx{idx}_interval_abs_error"] = interval_error
        row[f"tx{idx}_start_abs_error"] = start_error
        if interval_error is not None:
            interval_errors.append(interval_error)
        if start_error is not None:
            start_errors.append(start_error)
    row["interval_mae"] = _mean_available(interval_errors)
    row["start_mae"] = _mean_available(start_errors)
    row["runtime_ms"] = (time.time() - started) * 1000.0
    row["exception_type"] = ""
    row["exception_message"] = ""
    return row


def run_case(task) -> dict:
    condition, seed = task
    last_row = None
    for attempt in (1, 2):
        try:
            row = _run_once(dict(condition), int(seed))
            row["attempts"] = attempt
            return _complete_row(row)
        except Exception as exc:
            effective = build_effective_params(condition, seed)
            last_row = _base_row(condition, seed, effective)
            last_row.update({
                "runtime_ms": None,
                "attempts": attempt,
                "exception_type": type(exc).__name__,
                "exception_message": str(exc) + "\n" + traceback.format_exc(limit=12),
                "pred_channel_count": 0,
                "discovery_success": 0,
                "exact_decode_success": 0,
            })
    return _complete_row(last_row or {})


def _complete_row(row: dict) -> dict:
    return {column: row.get(column) for column in RESULT_COLUMNS}


def _write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _number(row: dict, key: str, default=None):
    try:
        value = row.get(key)
        if value in (None, "", "None", "nan"):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    radius = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denom
    return 100.0 * (center - radius), 100.0 * (center + radius)


def _values(group: list[dict], key: str, missing=None) -> list[float]:
    values = []
    for row in group:
        value = _number(row, key, missing)
        if value is not None:
            values.append(value)
    return values


def summarize(rows: list[dict], output_dir: Path) -> tuple[list[dict], list[dict]]:
    summaries = []
    for condition in CONDITIONS:
        group = [row for row in rows if row.get("condition") == condition["condition"]]
        n = len(group)
        discovery = sum(int(_number(row, "discovery_success", 0)) for row in group)
        exact = sum(int(_number(row, "exact_decode_success", 0)) for row in group)
        d_low, d_high = _wilson(discovery, n)
        e_low, e_high = _wilson(exact, n)
        requested = _values(group, "requested_value")
        actual = _values(group, "actual_value")
        runtime = _values(group, "runtime_ms")
        tx1_recv = [_number(row, "tx1_recv_accuracy_pct", 0.0) for row in group]
        tx2_recv = [_number(row, "tx2_recv_accuracy_pct", 0.0) for row in group]
        summary = {
            "condition": condition["condition"], "parameter": condition["parameter"],
            "severity": condition["severity"], "sigma": condition["sigma"], "n": n,
            "requested_mean": float(np.mean(requested)) if requested else 0.0,
            "requested_std": float(np.std(requested)) if requested else 0.0,
            "actual_mean": float(np.mean(actual)) if actual else 0.0,
            "actual_std": float(np.std(actual)) if actual else 0.0,
            "actual_min": float(np.min(actual)) if actual else 0.0,
            "actual_max": float(np.max(actual)) if actual else 0.0,
            "clipped_count": sum(int(_number(row, "clipped", 0)) for row in group),
            "discovery_successes": discovery,
            "discovery_success_rate_pct": 100.0 * discovery / max(n, 1),
            "discovery_wilson_low_pct": d_low, "discovery_wilson_high_pct": d_high,
            "exact_decode_successes": exact,
            "exact_decode_success_rate_pct": 100.0 * exact / max(n, 1),
            "exact_decode_wilson_low_pct": e_low, "exact_decode_wilson_high_pct": e_high,
            "tx1_recv_mean_pct": float(np.mean(tx1_recv)) if tx1_recv else 0.0,
            "tx2_recv_mean_pct": float(np.mean(tx2_recv)) if tx2_recv else 0.0,
            "tx1_ber_mean_pct": 100.0 - float(np.mean(tx1_recv)) if tx1_recv else 100.0,
            "tx2_ber_mean_pct": 100.0 - float(np.mean(tx2_recv)) if tx2_recv else 100.0,
            "interval_mae": float(np.mean(_values(group, "interval_mae"))) if _values(group, "interval_mae") else 0.0,
            "start_mae": float(np.mean(_values(group, "start_mae"))) if _values(group, "start_mae") else 0.0,
            "runtime_mean_ms": float(np.mean(runtime)) if runtime else 0.0,
            "runtime_std_ms": float(np.std(runtime)) if runtime else 0.0,
            "exceptions": sum(bool(row.get("exception_type")) for row in group),
        }
        summaries.append(summary)
    _write_csv(output_dir / "summary.csv", summaries, SUMMARY_COLUMNS)

    baseline = {int(row["seed"]): row for row in rows if row.get("condition") == "baseline"}
    paired = []
    for row in rows:
        if row.get("condition") == "baseline":
            continue
        base = baseline.get(int(row["seed"]))
        if base is None:
            continue
        delta = {
            "condition": row["condition"], "parameter": row["parameter"],
            "severity": row["severity"], "sigma": row["sigma"], "seed": row["seed"],
        }
        for key in (
            "discovery_success", "exact_decode_success", "tx1_recv_accuracy_pct",
            "tx2_recv_accuracy_pct", "tx1_ber_pct", "tx2_ber_pct",
            "interval_mae", "start_mae", "runtime_ms",
        ):
            left, right = _number(row, key), _number(base, key)
            delta[f"delta_{key}"] = None if left is None or right is None else left - right
        paired.append(delta)
    _write_csv(output_dir / "paired_deltas.csv", paired, PAIRED_COLUMNS)
    errors = [row for row in rows if row.get("exception_type")]
    _write_csv(output_dir / "errors.csv", errors, RESULT_COLUMNS)
    return summaries, paired


def write_plots(summaries: list[dict], output_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    baseline = next(item for item in summaries if item["condition"] == "baseline")
    parameters = ["interval", "start", "amplitude", "D", "x"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, parameter in zip(axes.flat, parameters):
        items = [baseline] + [item for item in summaries if item["parameter"] == parameter]
        labels = ["0"] + [str(item["sigma"]) for item in items[1:]]
        xpos = np.arange(len(items))
        ax.plot(xpos, [item["discovery_success_rate_pct"] for item in items], marker="o", label="Discovery")
        ax.plot(xpos, [item["exact_decode_success_rate_pct"] for item in items], marker="o", label="Exact decode")
        ax.plot(xpos, [item["tx2_recv_mean_pct"] for item in items], marker="o", label="TX2 accuracy")
        ax.set_title(parameter)
        ax.set_xticks(xpos, labels)
        ax.set_xlabel("Gaussian sigma")
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=8)
    axes.flat[-1].axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "parameter_sensitivity.png", dpi=180)
    plt.close(fig)

    names = [item["condition"] for item in summaries]
    xpos = np.arange(len(names))
    width = 0.38
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(xpos - width / 2, [item["interval_mae"] for item in summaries], width, label="Interval MAE")
    ax.bar(xpos + width / 2, [item["start_mae"] for item in summaries], width, label="Start MAE")
    ax.set_xticks(xpos, names, rotation=35, ha="right")
    ax.set_ylabel("Mean absolute error (samples)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "timing_error.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(xpos, [item["runtime_mean_ms"] / 1000.0 for item in summaries])
    ax.set_xticks(xpos, names, rotation=35, ha="right")
    ax.set_ylabel("Mean runtime (s)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "runtime.png", dpi=180)
    plt.close(fig)


def write_conclusion(summaries: list[dict], output_dir: Path) -> None:
    lines = ["=== E14 Absolute Parameter Sensitivity ==="]
    for item in summaries:
        lines.append(
            f"{item['condition']}: discovery={item['discovery_successes']}/{item['n']} "
            f"({item['discovery_success_rate_pct']:.2f}%), exact={item['exact_decode_successes']}/{item['n']} "
            f"({item['exact_decode_success_rate_pct']:.2f}%), TX2_recv={item['tx2_recv_mean_pct']:.2f}%, "
            f"TX2_BER={item['tx2_ber_mean_pct']:.2f}%, interval_MAE={item['interval_mae']:.3f}, "
            f"start_MAE={item['start_mae']:.3f}, clipped={item['clipped_count']}, "
            f"exceptions={item['exceptions']}"
        )
    nonbaseline = [item for item in summaries if item["condition"] != "baseline"]
    if nonbaseline:
        worst = min(nonbaseline, key=lambda item: (item["exact_decode_success_rate_pct"], item["tx2_recv_mean_pct"]))
        lines.append(
            f"Most sensitive condition by exact-decode/TX2-accuracy ordering: {worst['condition']} "
            f"({worst['exact_decode_success_rate_pct']:.2f}% / {worst['tx2_recv_mean_pct']:.2f}%)."
        )
    (output_dir / "conclusion.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_config(output_dir: Path, workers: int, seeds: list[int]) -> None:
    config = {
        "experiment": "E14",
        "tx_count": TX_COUNT,
        "bit_length": BIT_LENGTH,
        "preamble": PREAMBLE,
        "generator_size": GENERATOR_SIZE,
        "extend_bits": EXTEND_BITS,
        "seeds": seeds,
        "workers": workers,
        "base_tx": BASE_TX,
        "base_channel_param": BASE_CHANNEL,
        "channel_param_mapping": {"D": 1, "x": 2},
        "conditions": CONDITIONS,
        "perturbation": "TX2 parameter = base + sigma * N(0,1); TX1 fixed",
        "bounds": LOWER_BOUNDS,
        "rounding": "interval and start use Python round then integer conversion",
        "primary_success_definition": "pred_channel_count == 2",
        "exact_decode_definition": "both payload receive accuracies equal 100%",
        "missing_channel_aggregation": "missing receive accuracy counts as 0%, BER as 100%",
    }
    (output_dir / "experiment_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def write_checksums(output_dir: Path) -> None:
    target = output_dir / "SHA256SUMS.txt"
    lines = []
    for path in sorted(output_dir.iterdir()):
        if path.is_file() and path.name != target.name:
            lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_results(rows: list[dict], seeds: list[int]) -> None:
    expected = len(CONDITIONS) * len(seeds)
    keys = [(row.get("condition"), int(row.get("seed"))) for row in rows]
    if len(rows) != expected or len(set(keys)) != expected:
        raise RuntimeError(f"Expected {expected} unique rows, found rows={len(rows)}, unique={len(set(keys))}")
    expected_keys = {(item["condition"], seed) for item in CONDITIONS for seed in seeds}
    if set(keys) != expected_keys:
        missing = sorted(expected_keys - set(keys))[:20]
        raise RuntimeError(f"Missing result keys: {missing}")
    for row in rows:
        if float(row["tx1_interval"]) != 14 or float(row["tx1_start"]) != 50 or float(row["tx1_amplitude"]) != 1.0:
            raise AssertionError(f"TX1 changed unexpectedly: {row}")
        if row["condition"] == "baseline":
            expected_values = (17.0, 853.0, 1.0, 0.025, 1.5)
            actual_values = tuple(float(row[key]) for key in ("tx2_interval", "tx2_start", "tx2_amplitude", "tx2_D", "tx2_x"))
            if actual_values != expected_values:
                raise AssertionError(f"Baseline mismatch: {actual_values}")


def run_smoke(output_dir: Path) -> None:
    smoke_conditions = [
        next(item for item in CONDITIONS if item["condition"] == name)
        for name in ("baseline", "start_sigma_10", "D_sigma_0.0025")
    ]
    rows = []
    for condition in smoke_conditions:
        first = build_effective_params(condition, SEEDS[0])
        second = build_effective_params(condition, SEEDS[0])
        if first != second:
            raise AssertionError(f"Perturbation is not reproducible for {condition['condition']}")
        log(f"Smoke starting: {condition['condition']} seed={SEEDS[0]}", output_dir)
        row = run_case((condition, SEEDS[0]))
        if row.get("exception_type"):
            raise RuntimeError(row["exception_message"])
        rows.append(row)
        log(
            f"Smoke passed: {condition['condition']} pred={row['pred_channel_count']} "
            f"TX1_CP={row['tx1_observed_channel_param_json']} TX2_CP={row['tx2_observed_channel_param_json']}",
            output_dir,
        )
    _write_csv(output_dir / "smoke_results.csv", rows, RESULT_COLUMNS)


def run_experiment(output_dir: Path, workers: int, seeds: list[int]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    prepare_batch(output_dir, "E14", seeds, __file__)
    partial_path = output_dir / "raw_results.partial.csv"
    existing = _read_csv(partial_path)
    completed = {(row.get("condition"), int(row.get("seed"))) for row in existing}
    tasks = [
        (condition, seed)
        for condition in CONDITIONS
        for seed in seeds
        if (condition["condition"], seed) not in completed
    ]
    rows = list(existing)
    log(f"Formal run: expected={len(CONDITIONS) * len(seeds)}, resumed={len(existing)}, pending={len(tasks)}, workers={workers}", output_dir)
    if tasks:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            futures = {pool.submit(run_case, task): task for task in tasks}
            for done_count, future in enumerate(as_completed(futures), 1):
                row = future.result()
                rows.append(row)
                rows.sort(key=lambda item: (item.get("condition", ""), int(item.get("seed", 0))))
                _write_csv(partial_path, rows, RESULT_COLUMNS)
                if done_count % 5 == 0 or done_count == len(tasks):
                    log(
                        f"Progress {done_count}/{len(tasks)}; condition={row['condition']} seed={row['seed']} "
                        f"discovery={row['discovery_success']} exception={row['exception_type'] or 'none'}",
                        output_dir,
                    )
    rows.sort(key=lambda item: (item.get("condition", ""), int(item.get("seed", 0))))
    validate_results(rows, seeds)
    _write_csv(output_dir / "raw_results.csv", rows, RESULT_COLUMNS)
    summaries, _ = summarize(rows, output_dir)
    write_plots(summaries, output_dir)
    write_conclusion(summaries, output_dir)
    write_config(output_dir, workers, seeds)
    write_checksums(output_dir)
    log(f"Experiment complete: {len(rows)} validated rows", output_dir)
    write_checksums(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed-count", type=int, default=50)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    workers = max(1, int(args.workers))
    seeds = SEEDS[:max(1, min(int(args.seed_count), len(SEEDS)))]
    if args.smoke:
        run_smoke(args.output_dir)
    else:
        run_experiment(args.output_dir, workers, seeds)


if __name__ == "__main__":
    main()
