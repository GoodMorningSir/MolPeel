#!/usr/bin/env python3
"""E15. Relative Gaussian perturbations on three transmitters."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmarks.shared import absolute_sensitivity_batch as base


molpeel = base.molpeel
cli = base.cli
TX_COUNT = 3
BIT_LENGTH = 20
PREAMBLE = "1101001"
GENERATOR_SIZE = 5
EXTEND_BITS = 3
SEEDS = list(range(61000, 61200))
BASE_CHANNEL = [3.0, 0.025, 1.5, 1.0, 0.0, 0.1]
BASE_TX = {
    1: {"interval": 14, "start": 50, "amplitude": 1.0, "D": 0.025, "x": 1.5},
    2: {"interval": 17, "start": 853, "amplitude": 1.0, "D": 0.025, "x": 1.5},
    3: {"interval": 21, "start": 1400, "amplitude": 1.0, "D": 0.025, "x": 1.5},
}
PARAMETER_IDS = {"interval": 1, "start": 2, "amplitude": 3, "D": 4, "x": 5}
LOWER_BOUNDS = {"interval": 5.0, "start": 0.0, "amplitude": 1e-9, "D": 1e-9, "x": 1e-9}
SIGMA_LEVELS = {
    "interval": [0.1, 0.2, 0.3, 0.4, 0.5],
    "start": [0.1, 0.2, 0.3, 0.4, 0.5],
    "amplitude": [0.1, 0.2, 0.3, 0.4, 0.5],
    "D": [0.1, 0.2, 0.3, 0.4, 0.5],
    "x": [0.1, 0.2, 0.3, 0.4, 0.5],
}
CONDITIONS = [{"condition": "baseline", "parameter": "baseline", "sigma": 0.0}]
for _parameter, _levels in SIGMA_LEVELS.items():
    for _sigma in _levels:
        CONDITIONS.append({
            "condition": f"{_parameter}_pct_{int(round(_sigma * 100))}",
            "parameter": _parameter,
            "sigma": float(_sigma),
        })


RESULT_COLUMNS = ["condition", "parameter", "sigma", "seed"]
for _tx_id in range(1, TX_COUNT + 1):
    RESULT_COLUMNS.extend([
        f"tx{_tx_id}_normal_z", f"tx{_tx_id}_base_value",
        f"tx{_tx_id}_requested_value", f"tx{_tx_id}_actual_value",
        f"tx{_tx_id}_clipped", f"tx{_tx_id}_interval", f"tx{_tx_id}_start",
        f"tx{_tx_id}_amplitude", f"tx{_tx_id}_D", f"tx{_tx_id}_x",
        f"tx{_tx_id}_channel_param_json", f"tx{_tx_id}_observed_channel_param_json",
    ])
RESULT_COLUMNS.extend(["pred_channel_count"])
for _tx_id in range(1, TX_COUNT + 1):
    RESULT_COLUMNS.extend([
        f"tx{_tx_id}_encoded_bit_accuracy_pct",
        f"tx{_tx_id}_restored_bit_accuracy_pct",
    ])
RESULT_COLUMNS.extend(["runtime_ms", "attempts", "exception_type", "exception_message"])

SUMMARY_COLUMNS = ["condition", "parameter", "sigma", "runs"]
for _tx_id in range(1, TX_COUNT + 1):
    SUMMARY_COLUMNS.extend([
        f"tx{_tx_id}_encoded_bit_accuracy_mean_pct",
        f"tx{_tx_id}_encoded_bit_accuracy_observed_n",
        f"tx{_tx_id}_restored_bit_accuracy_mean_pct",
        f"tx{_tx_id}_restored_bit_accuracy_observed_n",
    ])


def _normal_z(seed: int, parameter: str, tx_id: int) -> float:
    if parameter == "baseline":
        return 0.0
    sequence = np.random.SeedSequence([
        int(seed), PARAMETER_IDS[parameter], int(tx_id), 20260723,
    ])
    return float(np.random.default_rng(sequence).standard_normal())


def build_effective_params(condition: dict, seed: int) -> dict:
    """Independently perturb the selected parameter on TX1, TX2, and TX3."""
    parameter = condition["parameter"]
    sigma = float(condition["sigma"])
    result = {"tx": {}, "draws": {}}
    for tx_id in range(1, TX_COUNT + 1):
        params = dict(BASE_TX[tx_id])
        if parameter == "baseline":
            draw = {
                "z": 0.0, "base": None, "requested": None,
                "actual": None, "clipped": False,
            }
        else:
            z_value = _normal_z(seed, parameter, tx_id)
            base_value = float(params[parameter])
            requested = base_value + base_value * sigma * z_value
            lower = LOWER_BOUNDS[parameter]
            bounded = max(lower, requested)
            clipped = requested < lower
            if parameter in {"interval", "start"}:
                actual = max(int(lower), int(round(bounded)))
            else:
                actual = float(bounded)
            params[parameter] = actual
            draw = {
                "z": z_value, "base": base_value, "requested": requested,
                "actual": actual, "clipped": bool(clipped),
            }
        result["tx"][tx_id] = params
        result["draws"][tx_id] = draw
    return result


def _payloads(seed: int) -> list[str]:
    rng = random.Random(int(seed))
    return [
        "".join(rng.choice("01") for _ in range(BIT_LENGTH))
        for _ in range(TX_COUNT)
    ]


def _channel_param_vector(params: dict) -> list[float]:
    vector = list(BASE_CHANNEL)
    vector[1] = float(params["D"])
    vector[2] = float(params["x"])
    return [float(value) for value in vector]


def _base_row(condition: dict, seed: int, effective: dict) -> dict:
    row = {
        "condition": condition["condition"],
        "parameter": condition["parameter"],
        "sigma": condition["sigma"],
        "seed": int(seed),
    }
    for tx_id in range(1, TX_COUNT + 1):
        params = effective["tx"][tx_id]
        draw = effective["draws"][tx_id]
        row.update({
            f"tx{tx_id}_normal_z": draw["z"],
            f"tx{tx_id}_base_value": draw["base"],
            f"tx{tx_id}_requested_value": draw["requested"],
            f"tx{tx_id}_actual_value": draw["actual"],
            f"tx{tx_id}_clipped": int(draw["clipped"]),
            f"tx{tx_id}_interval": params["interval"],
            f"tx{tx_id}_start": params["start"],
            f"tx{tx_id}_amplitude": params["amplitude"],
            f"tx{tx_id}_D": params["D"],
            f"tx{tx_id}_x": params["x"],
            f"tx{tx_id}_channel_param_json": json.dumps(_channel_param_vector(params)),
        })
    return row


def _split_direct_accuracies(acc_rates) -> tuple[list, list]:
    values = list(acc_rates or [])
    midpoint = len(values) // 2
    encoded = values[:midpoint]
    restored = values[midpoint:]
    encoded = encoded[:TX_COUNT] + [None] * max(0, TX_COUNT - len(encoded))
    restored = restored[:TX_COUNT] + [None] * max(0, TX_COUNT - len(restored))
    return encoded, restored


def _complete_row(row: dict) -> dict:
    return {column: row.get(column) for column in RESULT_COLUMNS}


def _run_once(condition: dict, seed: int) -> dict:
    started = time.time()
    effective = build_effective_params(condition, seed)
    row = _base_row(condition, seed, effective)
    base._reset_runtime_state()
    channel_params = [
        _channel_param_vector(effective["tx"][tx_id])
        for tx_id in range(1, TX_COUNT + 1)
    ]
    base._CONTEXT = {
        "crop_start": None,
        "channel_param_queue": [list(item) for item in channel_params],
        "observed_channel_params": [],
    }
    runtime_params = {
        "seed": int(seed),
        "generator": molpeel.Settings.GENERATOR_BANK[GENERATOR_SIZE],
    }
    payloads = _payloads(seed)
    for tx_id in range(1, TX_COUNT + 1):
        params = effective["tx"][tx_id]
        runtime_params[f"chan_para{tx_id}"] = [
            params["interval"], params["start"], params["amplitude"],
        ]
        runtime_params[f"tran_data{tx_id}"] = payloads[tx_id - 1]
    random.seed(int(seed))
    np.random.seed(int(seed))
    sink = StringIO()
    with redirect_stdout(sink), redirect_stderr(sink):
        _, channels, acc_rates, _ = base.decode_condition(runtime_params)
    parsed_acc, _, parsed_count, _ = base.parse_cli_output(sink.getvalue())
    if parsed_acc is not None:
        acc_rates = parsed_acc
    pred_count = int(parsed_count) if parsed_count is not None else len(channels or [])
    encoded, restored = _split_direct_accuracies(acc_rates)
    observed = list(base._CONTEXT.get("observed_channel_params", []))
    if len(observed) != TX_COUNT or base._CONTEXT.get("channel_param_queue"):
        raise AssertionError(
            f"Expected three consumed ChannelParam vectors, observed={observed}"
        )
    row["pred_channel_count"] = pred_count
    for tx_id in range(1, TX_COUNT + 1):
        row[f"tx{tx_id}_observed_channel_param_json"] = json.dumps(observed[tx_id - 1])
        row[f"tx{tx_id}_encoded_bit_accuracy_pct"] = encoded[tx_id - 1]
        row[f"tx{tx_id}_restored_bit_accuracy_pct"] = restored[tx_id - 1]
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
            })
    return _complete_row(last_row or {})


def _numbers(rows: list[dict], key: str) -> list[float]:
    values = []
    for row in rows:
        value = base._number(row, key)
        if value is not None:
            values.append(float(value))
    return values


def summarize(rows: list[dict], output_dir: Path) -> list[dict]:
    summaries = []
    for condition in CONDITIONS:
        group = [row for row in rows if row.get("condition") == condition["condition"]]
        item = {
            "condition": condition["condition"],
            "parameter": condition["parameter"],
            "sigma": condition["sigma"],
            "runs": len(group),
        }
        for tx_id in range(1, TX_COUNT + 1):
            for source, label in (
                (f"tx{tx_id}_encoded_bit_accuracy_pct", "encoded_bit_accuracy"),
                (f"tx{tx_id}_restored_bit_accuracy_pct", "restored_bit_accuracy"),
            ):
                values = _numbers(group, source)
                item[f"tx{tx_id}_{label}_mean_pct"] = (
                    float(np.mean(values)) if values else None
                )
                item[f"tx{tx_id}_{label}_observed_n"] = len(values)
        summaries.append(item)
    base._write_csv(output_dir / "performance_summary.csv", summaries, SUMMARY_COLUMNS)
    errors = [row for row in rows if row.get("exception_type")]
    base._write_csv(output_dir / "errors.csv", errors, RESULT_COLUMNS)
    return summaries


def _write_accuracy_plot(
    summaries: list[dict], output_dir: Path, metric: str, filename: str, title: str,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    baseline = next(item for item in summaries if item["condition"] == "baseline")
    parameters = list(SIGMA_LEVELS)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, parameter in zip(axes.flat, parameters):
        items = [baseline] + [
            item for item in summaries if item["parameter"] == parameter
        ]
        labels = ["0%"] + [f"{item['sigma'] * 100:g}%" for item in items[1:]]
        xpos = np.arange(len(items))
        for tx_id in range(1, TX_COUNT + 1):
            ax.plot(
                xpos,
                [item[f"tx{tx_id}_{metric}_mean_pct"] for item in items],
                marker="o",
                label=f"TX{tx_id}",
            )
        ax.set_title(parameter)
        ax.set_xticks(xpos, labels)
        ax.set_xlabel("Relative Gaussian sigma")
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=8)
    axes.flat[-1].axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_dir / filename, dpi=180)
    plt.close(fig)


def write_plots(summaries: list[dict], output_dir: Path) -> None:
    _write_accuracy_plot(
        summaries,
        output_dir,
        "encoded_bit_accuracy",
        "encoded_bit_accuracy.png",
        "Direct encoded-bit accuracy",
    )
    _write_accuracy_plot(
        summaries,
        output_dir,
        "restored_bit_accuracy",
        "restored_bit_accuracy.png",
        "Restored payload-bit accuracy",
    )


def write_conclusion(summaries: list[dict], output_dir: Path) -> None:
    lines = [
        "=== E15 Relative Parameter Sensitivity ===",
        "Only encoded-bit and restored-bit accuracies are reported.",
    ]
    for item in summaries:
        fields = []
        for tx_id in range(1, TX_COUNT + 1):
            encoded = item[f"tx{tx_id}_encoded_bit_accuracy_mean_pct"]
            encoded_n = item[f"tx{tx_id}_encoded_bit_accuracy_observed_n"]
            restored = item[f"tx{tx_id}_restored_bit_accuracy_mean_pct"]
            restored_n = item[f"tx{tx_id}_restored_bit_accuracy_observed_n"]
            fields.append(
                f"TX{tx_id}[encoded={encoded:.4f}% (n={encoded_n}), "
                f"restored={restored:.4f}% (n={restored_n})]"
            )
        lines.append(f"{item['condition']}: " + "; ".join(fields))
    (output_dir / "performance.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def write_config(output_dir: Path, workers: int, seeds: list[int]) -> None:
    config = {
        "experiment": "E15",
        "tx_count": TX_COUNT,
        "bit_length": BIT_LENGTH,
        "preamble": PREAMBLE,
        "generator_size": GENERATOR_SIZE,
        "extend_bits": EXTEND_BITS,
        "seeds": seeds,
        "runs_per_condition": len(seeds),
        "workers": workers,
        "base_tx": BASE_TX,
        "base_channel_param": BASE_CHANNEL,
        "sigma_levels": SIGMA_LEVELS,
        "conditions": CONDITIONS,
        "perturbation": (
            "For the selected parameter, TX1/TX2/TX3 each receive an independent "
            "base + base*relative_sigma*N(0,1) perturbation, where relative_sigma "
            "is 10%, 20%, 30%, 40%, or 50%. The same per-seed/per-TX z value is "
            "reused across the five relative sigma levels."
        ),
        "bounds": LOWER_BOUNDS,
        "reported_performance": [
            "direct encoded-bit accuracy from CLI",
            "restored payload-bit accuracy from CLI",
        ],
        "missing_accuracy_policy": "leave missing; do not impute zero",
    }
    (output_dir / "experiment_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def validate_results(rows: list[dict], seeds: list[int]) -> None:
    expected = len(CONDITIONS) * len(seeds)
    keys = [(row.get("condition"), int(row.get("seed"))) for row in rows]
    if len(rows) != expected or len(set(keys)) != expected:
        raise RuntimeError(
            f"Expected {expected} unique rows, found rows={len(rows)}, unique={len(set(keys))}"
        )
    expected_keys = {
        (condition["condition"], seed)
        for condition in CONDITIONS
        for seed in seeds
    }
    if set(keys) != expected_keys:
        raise RuntimeError(f"Missing keys: {sorted(expected_keys - set(keys))[:20]}")
    for row in rows:
        parameter = row["parameter"]
        for tx_id in range(1, TX_COUNT + 1):
            for field in ("interval", "start", "amplitude", "D", "x"):
                if parameter not in {"baseline", field}:
                    actual = float(row[f"tx{tx_id}_{field}"])
                    expected_value = float(BASE_TX[tx_id][field])
                    if actual != expected_value:
                        raise AssertionError(
                            f"Non-target parameter changed: condition={row['condition']} "
                            f"tx={tx_id} field={field} actual={actual} expected={expected_value}"
                        )


def run_smoke(output_dir: Path) -> None:
    names = ("baseline", "interval_pct_10", "D_pct_50")
    rows = []
    for name in names:
        condition = next(item for item in CONDITIONS if item["condition"] == name)
        first = build_effective_params(condition, SEEDS[0])
        second = build_effective_params(condition, SEEDS[0])
        if first != second:
            raise AssertionError(f"Non-reproducible perturbation: {name}")
        base.log(f"Smoke starting: {name} seed={SEEDS[0]}", output_dir)
        row = run_case((condition, SEEDS[0]))
        if row.get("exception_type"):
            raise RuntimeError(row["exception_message"])
        rows.append(row)
        base.log(
            f"Smoke passed: {name} pred={row['pred_channel_count']} "
            f"observed_CP={[row[f'tx{i}_observed_channel_param_json'] for i in range(1, 4)]}",
            output_dir,
        )
    base._write_csv(output_dir / "smoke_results.csv", rows, RESULT_COLUMNS)


def run_experiment(output_dir: Path, workers: int, seeds: list[int]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    base.prepare_batch(output_dir, "E15", seeds, __file__, base.__file__)
    partial_path = output_dir / "raw_results.partial.csv"
    existing = base._read_csv(partial_path)
    completed = {(row.get("condition"), int(row.get("seed"))) for row in existing}
    tasks = [
        (condition, seed)
        for condition in CONDITIONS
        for seed in seeds
        if (condition["condition"], seed) not in completed
    ]
    rows = list(existing)
    base.log(
        f"Formal run: expected={len(CONDITIONS) * len(seeds)}, resumed={len(existing)}, "
        f"pending={len(tasks)}, workers={workers}",
        output_dir,
    )
    if tasks:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            futures = {pool.submit(run_case, task): task for task in tasks}
            for done_count, future in enumerate(as_completed(futures), 1):
                row = future.result()
                rows.append(row)
                if done_count % 20 == 0 or done_count == len(tasks):
                    rows.sort(
                        key=lambda item: (
                            item.get("condition", ""), int(item.get("seed", 0))
                        )
                    )
                    base._write_csv(partial_path, rows, RESULT_COLUMNS)
                    base.log(
                        f"Progress {done_count}/{len(tasks)}; condition={row['condition']} "
                        f"seed={row['seed']} pred={row['pred_channel_count']} "
                        f"exception={row['exception_type'] or 'none'}",
                        output_dir,
                    )
    rows.sort(
        key=lambda item: (item.get("condition", ""), int(item.get("seed", 0)))
    )
    validate_results(rows, seeds)
    base._write_csv(output_dir / "raw_results.csv", rows, RESULT_COLUMNS)
    summaries = summarize(rows, output_dir)
    write_plots(summaries, output_dir)
    write_conclusion(summaries, output_dir)
    write_config(output_dir, workers, seeds)
    base.write_checksums(output_dir)
    base.log(f"Experiment complete: {len(rows)} validated rows", output_dir)
    base.write_checksums(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "e15",
    )
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--seed-count", type=int, default=200)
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
