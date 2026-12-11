"""E17 and E18. Sweep synchronization preamble sequences on small transmitter counts.

The default configuration intentionally stays light: three 7-bit preambles,
one and two transmitters, five seeds per case.  Increase
``TRANSMITTER_COUNTS`` to include 3/4 only when a candidate preamble is already
promising on the cheap cases.
"""

if __name__ == "__main__":
    if __package__:
        from .shared.catalog import run_numbered
    else:
        from shared.catalog import run_numbered

    run_numbered("E17")

import csv
import random
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import molpeel
from benchmarks.shared.worker_runtime import output_dir
from molpeel import cli
from benchmarks.E_06_discovery_and_runtime import (
    _DiscardOutput,
    random_bitstr,
    reset_runtime_ids,
    split_acc_rates,
)


TIMES_PER_CASE = 5
TRANSMITTER_COUNTS = [1, 2]
BIT_LENGTH = 20
PREAMBLE_CANDIDATES = list(molpeel.Settings.PREAMBLE_CANDIDATES)

INTERVALS = [14, 17, 21, 24]
OFFSETS = [50, 853, 1400, 2051]
AMPLITUDES = [1.0, 1.0, 1.0, 1.0]

RESULT_CSV = output_dir(BASE_DIR) / "preamble_sequence_analysis.csv"


def run_one_case(preamble_bits, transmitter_count, seed, *, require_full_discovery=False):
    """Run one preamble/transmitter-count/seed combination."""
    molpeel.Settings.PREAMBLE_BITS = preamble_bits
    generator = molpeel.Settings.GENERATOR_BANK[
        molpeel.Settings.GENERATOR_SIZE
    ]

    random.seed(seed)
    np.random.seed(seed)

    runtime_params = {
        "seed": seed,
        "generator": generator,
    }
    for idx in range(1, transmitter_count + 1):
        runtime_params[f"chan_para{idx}"] = [
            INTERVALS[(idx - 1) % len(INTERVALS)],
            OFFSETS[(idx - 1) % len(OFFSETS)],
            AMPLITUDES[(idx - 1) % len(AMPLITUDES)],
        ]
        runtime_params[f"tran_data{idx}"] = random_bitstr(BIT_LENGTH)

    start_time = time.time()
    try:
        reset_runtime_ids()
        output_sink = _DiscardOutput()
        with redirect_stdout(output_sink), redirect_stderr(output_sink):
            _, chnl_pred_list, acc_rates, tx_count = cli.run(
                runtime_params=runtime_params,
                write_accuracy_csv=False,
            )
        elapsed_ms = (time.time() - start_time) * 1000.0
        success = (len(chnl_pred_list) if require_full_discovery else tx_count) == transmitter_count
    except Exception as exc:
        elapsed_ms = None
        acc_rates = []
        chnl_pred_list = []
        success = False
        print(
            f"[ERROR] preamble={preamble_bits}, tx={transmitter_count}, "
            f"seed={seed}: {exc}"
        )

    chnl_pred_count = len(chnl_pred_list)
    while success and chnl_pred_count < transmitter_count:
        acc_rates.insert(chnl_pred_count, 50.0)
        acc_rates.append(50.0)
        chnl_pred_count += 1

    send_vals, recv_vals = split_acc_rates(acc_rates, transmitter_count)
    return {
        "preamble_bits": preamble_bits,
        "preamble_len": len(preamble_bits),
        "transmitter_count": transmitter_count,
        "seed": seed,
        "success": success,
        "execution_time_ms": elapsed_ms,
        "send_vals": send_vals,
        "recv_vals": recv_vals,
    }


def write_header():
    """Create the result CSV."""
    with RESULT_CSV.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            "Preamble_Bits",
            "Preamble_Length",
            "Transmitter_Count",
            "Seed",
            "Success",
            "Execution_Time(ms)",
            "tx1_send(%)",
            "tx2_send(%)",
            "tx3_send(%)",
            "tx4_send(%)",
            "tx1_recv(%)",
            "tx2_recv(%)",
            "tx3_recv(%)",
            "tx4_recv(%)",
        ])


def append_row(result):
    """Append one run result."""
    send_vals = result["send_vals"]
    recv_vals = result["recv_vals"]
    row = [
        result["preamble_bits"],
        result["preamble_len"],
        result["transmitter_count"],
        result["seed"],
        int(result["success"]),
        (
            f"{result['execution_time_ms']:.2f}"
            if result["execution_time_ms"] is not None
            else "N/A"
        ),
    ]
    for idx in range(4):
        row.append(f"{send_vals[idx]:.2f}" if idx < len(send_vals) else "N/A")
    for idx in range(4):
        row.append(f"{recv_vals[idx]:.2f}" if idx < len(recv_vals) else "N/A")

    with RESULT_CSV.open("a", newline="", encoding="utf-8") as csvfile:
        csv.writer(csvfile).writerow(row)


def summarize(results):
    """Print compact per-preamble summary statistics."""
    print("\n=== Preamble sweep summary ===")
    for preamble_bits in PREAMBLE_CANDIDATES:
        for tx_count in TRANSMITTER_COUNTS:
            group = [
                item for item in results
                if item["preamble_bits"] == preamble_bits
                and item["transmitter_count"] == tx_count
            ]
            if not group:
                continue
            successes = sum(1 for item in group if item["success"])
            times = [
                item["execution_time_ms"]
                for item in group
                if item["execution_time_ms"] is not None
            ]
            recv_by_tx = []
            for idx in range(tx_count):
                vals = [
                    item["recv_vals"][idx]
                    for item in group
                    if len(item["recv_vals"]) > idx
                ]
                recv_by_tx.append(float(np.mean(vals)) if vals else float("nan"))
            avg_time = float(np.mean(times)) if times else float("nan")
            recv_text = ", ".join(
                f"tx{idx + 1}={value:.2f}%"
                for idx, value in enumerate(recv_by_tx)
            )
            print(
                f"preamble={preamble_bits}, tx={tx_count}: "
                f"success={successes}/{len(group)}, "
                f"avg_time={avg_time:.2f}ms, recv=[{recv_text}]"
            )


def main(cases=None, first_seed=None, repetitions=TIMES_PER_CASE):
    """Run the configured preamble sweep."""
    write_header()
    results = []
    base_seed = 42000
    case_index = 0

    for preamble_bits in PREAMBLE_CANDIDATES:
        molpeel.validate_preamble_bits(preamble_bits)
        for tx_count in TRANSMITTER_COUNTS:
            start = base_seed + case_index * 100 if first_seed is None else first_seed
            case_index += 1
            if cases is not None and (preamble_bits, tx_count) not in cases:
                continue
            for trial in range(repetitions):
                seed = start + trial
                print(
                    f"Running preamble={preamble_bits}, "
                    f"tx={tx_count}, seed={seed}"
                )
                result = run_one_case(preamble_bits, tx_count, seed)
                append_row(result)
                results.append(result)

    summarize(results)
    print(f"\nCSV written to: {RESULT_CSV}")
