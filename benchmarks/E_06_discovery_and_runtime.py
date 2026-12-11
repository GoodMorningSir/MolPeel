"""E6. Benchmark decoding performance versus transmitter count.

This script launches the `molpeel.cli` entry point many times for different
numbers of active transmitters, collects success and accuracy statistics, and
writes summary and error-bar CSV outputs.
"""

if __name__ == "__main__":
    if __package__:
        from .shared.catalog import run_numbered
    else:
        from shared.catalog import run_numbered

    run_numbered("E6")

import random
import numpy as np
import json
import sys
import os
import csv
import time
import re
from io import StringIO
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
import math
from pathlib import Path
MAX_WORKERS = int(os.environ.get("BENCHMARK_MAX_WORKERS", "25"))


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
CLI_MODULE = "molpeel.cli"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import molpeel
from benchmarks.shared.worker_runtime import output_dir
from molpeel import cli
import traceback

times_per_transmitter = 50
transmitter_counts = [4]
bit_length = 20

transmitter_stats = {}

intervals = [14, 17, 21, 24]
offsets = [50, 853, 1400, 2051]
amplitudes = [1.0, 1.0, 1.0, 1.0]


ACC_LAYOUT = "grouped"
SEED_FILE = Path(os.environ.get("BENCHMARK_SEED_FILE", PROJECT_ROOT / "seed.txt"))
DETAIL_CSV_PATH = output_dir(BASE_DIR) / "transmitter_count_details.csv"


class _DiscardOutput:
    """Minimal stdout sink for quiet in-process benchmark runs."""

    def write(self, text):
        return len(text)

    def flush(self):
        return None


def _extract_marker_json(line, start_marker, end_marker):
    """Return JSON payload enclosed by two log markers, if present."""
    if start_marker not in line or end_marker not in line:
        return None
    start_idx = line.find(start_marker) + len(start_marker)
    end_idx = line.find(end_marker)
    if start_idx == -1 or end_idx == -1 or end_idx < start_idx:
        return None
    return json.loads(line[start_idx:end_idx])


def load_seed_list(seed_file=SEED_FILE):
    """Load deterministic benchmark seeds from a text file if it exists."""
    seed_file = Path(seed_file)
    if not seed_file.exists():
        return []

    text = seed_file.read_text(encoding="utf-8", errors="replace")
    seeds = [int(match) for match in re.findall(r"\bseed\s+(\d+)\b", text)]
    if not seeds:
        seeds = [
            int(line.strip())
            for line in text.splitlines()
            if re.fullmatch(r"\d+", line.strip())
        ]
    return seeds


def reset_runtime_ids():
    """Reset diagnostic identifiers so persistent workers mimic fresh runs."""
    molpeel.ChannelModel_Tx.next_id = 0
    molpeel.ChanneModel_Rx.next_id = 0
    molpeel.SignalProcessor.next_id = 0
    molpeel.StationaryProcessor.next_id = 0
    molpeel.DynamicDecoder.next_id = 0


def split_acc_rates(acc, t_count):
    """Split accuracy values into send and receive groups.

    Args:
        acc (list[float]): Flat accuracy list parsed from the CLI entry point.
        t_count (int): Number of active transmitters.

    Returns:
        tuple[list[float], list[float]]: Send-side and receive-side accuracy
        values.
    """
    if not acc:
        return [], []
    if len(acc) < 2 * t_count:
        return [], []

    if ACC_LAYOUT == "interleaved":
        send_vals = [acc[2*(i-1)] for i in range(1, t_count+1)]
        recv_vals = [acc[2*(i-1)+1] for i in range(1, t_count+1)]
    else:  # "grouped"
        send_vals = [acc[i-1] for i in range(1, t_count+1)]
        recv_vals = [acc[t_count + (i-1)] for i in range(1, t_count+1)]

    return send_vals, recv_vals

def random_bitstr(length):
    """Generate a random binary string.

    Args:
        length (int): Requested bit-string length.

    Returns:
        str: Randomly generated binary payload.
    """
    return ''.join(random.choice('01') for _ in range(length))

def parse_cli_output(output_text):
    """Parse CLI output for accuracy and channel-count markers.

    Args:
        output_text (str): Captured standard output from `molpeel.cli`.

    Returns:
        tuple[list[float] | None, int | None, int | None, list[dict]]:
        Parsed accuracy values, transmitter count, decoded-channel count, and
        decoded-channel metadata.
    """
    try:
        lines = output_text.strip().split('\n')
        acc_rates = None
        tx_count = None
        chnl_pred_count = None
        channel_meta = []

        for line in lines:
            if 'ACC_RATES_START:' in line and ':ACC_RATES_END' in line:
                acc_rates = _extract_marker_json(
                    line,
                    'ACC_RATES_START:',
                    ':ACC_RATES_END',
                )

            if 'TX_COUNT_START:' in line and ':TX_COUNT_END' in line:
                start_marker = 'TX_COUNT_START:'
                end_marker = ':TX_COUNT_END'
                start_idx = line.find(start_marker) + len(start_marker)
                end_idx = line.find(end_marker)
                if start_idx != -1 and end_idx != -1:
                    tx_count = int(line[start_idx:end_idx])

            if 'CHNL_PRED_COUNT_START:' in line and ':CHNL_PRED_COUNT_END' in line:
                start_marker = 'CHNL_PRED_COUNT_START:'
                end_marker = ':CHNL_PRED_COUNT_END'
                start_idx = line.find(start_marker) + len(start_marker)
                end_idx = line.find(end_marker)
                if start_idx != -1 and end_idx != -1:
                    chnl_pred_count = int(line[start_idx:end_idx])

            if 'CHNL_META_START:' in line and ':CHNL_META_END' in line:
                channel_meta = _extract_marker_json(
                    line,
                    'CHNL_META_START:',
                    ':CHNL_META_END',
                ) or []

        return acc_rates, tx_count, chnl_pred_count, channel_meta
    except Exception as e:
        molpeel.logger.log(f"Error parsing output: {e}")
        return None, None, None, []

def write_results_to_csv():
    """Create the transmitter-count summary CSV file."""
    csv_path = os.path.join(output_dir(BASE_DIR), 'transmitter_count_analysis.csv')

    with open(csv_path, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        headers = [
            'Transmitter_Count', 'Total_Tests', 'Success_Times', 'Fail_Times', 'Success_Rate(%)',
            'Avg_Execution_Time(ms)', 'Std_Execution_Time(ms)'
        ]
        for i in range(1, 5):
            headers.extend([f'Avg_tx{i}_send_accuracy(%)', ])
        for i in range(1, 5):
            headers.extend([f'Avg_tx{i}_recv_accuracy(%)'])
        writer.writerow(headers)

    print(f"CSV file created with headers: {csv_path}")


def write_detail_csv_header(max_tx=4):
    """Create the per-seed benchmark detail CSV file."""
    headers = [
        "transmitter_count",
        "seed",
        "success",
        "execution_time_ms",
        "tx_count",
        "pred_channel_count",
    ]
    for i in range(1, max_tx + 1):
        headers.append(f"tx{i}_send_accuracy")
    for i in range(1, max_tx + 1):
        headers.append(f"tx{i}_recv_accuracy")
    for i in range(1, max_tx + 1):
        headers.append(f"pred{i}_interval")
        headers.append(f"pred{i}_start_pos")
        headers.append(f"pred{i}_pred_end")
        headers.append(f"pred{i}_bits_len")
    headers.extend([
        "true_intervals",
        "true_offsets",
        "true_amplitudes",
        "acc_rates_json",
        "channel_meta_json",
    ])
    with open(DETAIL_CSV_PATH, "w", newline="", encoding="utf-8") as csvfile:
        csv.writer(csvfile).writerow(headers)
    print(f"Detail CSV file created with headers: {DETAIL_CSV_PATH}")


def write_detail_row(detail, max_tx=4):
    """Append one per-seed benchmark detail row."""
    send_vals, recv_vals = split_acc_rates(
        detail.get("acc_rates"),
        detail.get("transmitter_count", 0),
    )
    channel_meta = detail.get("channel_meta") or []

    row = [
        detail.get("transmitter_count"),
        detail.get("seed"),
        detail.get("success"),
        (
            f"{detail.get('execution_time', 0.0):.2f}"
            if detail.get("execution_time") is not None else ""
        ),
        detail.get("tx_count"),
        detail.get("pred_channel_count"),
    ]
    for i in range(max_tx):
        row.append(f"{send_vals[i]:.2f}" if i < len(send_vals) else "")
    for i in range(max_tx):
        row.append(f"{recv_vals[i]:.2f}" if i < len(recv_vals) else "")
    for i in range(max_tx):
        if i < len(channel_meta):
            meta = channel_meta[i]
            row.extend([
                meta.get("interval", ""),
                meta.get("start_pos", ""),
                meta.get("pred_end", ""),
                meta.get("bits_len", ""),
            ])
        else:
            row.extend(["", "", "", ""])
    row.extend([
        json.dumps(detail.get("true_intervals", []), ensure_ascii=False),
        json.dumps(detail.get("true_offsets", []), ensure_ascii=False),
        json.dumps(detail.get("true_amplitudes", []), ensure_ascii=False),
        json.dumps(detail.get("acc_rates", []), ensure_ascii=False),
        json.dumps(channel_meta, ensure_ascii=False),
    ])
    with open(DETAIL_CSV_PATH, "a", newline="", encoding="utf-8") as csvfile:
        csv.writer(csvfile).writerow(row)


def format_iteration_summary(iteration, total_iterations, detail):
    """Build a compact per-seed progress line."""
    send_vals, recv_vals = split_acc_rates(
        detail.get("acc_rates"),
        detail.get("transmitter_count", 0),
    )
    meta_parts = []
    for idx, meta in enumerate(detail.get("channel_meta") or [], start=1):
        meta_parts.append(
            f"ch{idx}:i={meta.get('interval')},s={meta.get('start_pos')},"
            f"end={meta.get('pred_end')}"
        )
    send_txt = ",".join(f"{val:.1f}" for val in send_vals) or "-"
    recv_txt = ",".join(f"{val:.1f}" for val in recv_vals) or "-"
    meta_txt = "; ".join(meta_parts) or "-"
    status = "ok" if detail.get("success") else "fail"
    return (
        f"Running {CLI_MODULE}, iteration {iteration}/{total_iterations}, "
        f"tx={detail.get('transmitter_count')}, seed={detail.get('seed')}, "
        f"status={status}, pred={detail.get('pred_channel_count')}/"
        f"{detail.get('tx_count')}, send=[{send_txt}], recv=[{recv_txt}], "
        f"meta=[{meta_txt}]"
    )


def write_result_row(transmitter_count, stats):
    """Append one transmitter-count summary row to the CSV file.

    Args:
        transmitter_count (int): Number of transmitters represented by the row.
        stats (dict): Aggregated statistics for that transmitter count.
    """
    csv_path = os.path.join(output_dir(BASE_DIR), 'transmitter_count_analysis.csv')

    with open(csv_path, 'a', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)

        total_tests = stats['success_times'] + stats['fail_times']
        success_rate = (stats['success_times'] / total_tests * 100) if total_tests > 0 else 0

        avg_time = np.mean(stats['execution_times']) if stats['execution_times'] else 0
        std_time = np.std(stats['execution_times']) if stats['execution_times'] else 0

        row = [
            transmitter_count, total_tests, stats['success_times'], stats['fail_times'],
            f"{success_rate:.2f}",
            f"{avg_time:.2f}", f"{std_time:.2f}"
        ]

        send_list = []
        recv_list = []
        for i in range(1, 5):
            if i <= transmitter_count and stats['accuracy_list']:
                send_accs, recv_accs = [], []
                for acc_list in stats['accuracy_list']:
                    svals, rvals = split_acc_rates(acc_list, transmitter_count)
                    if len(svals) >= i and len(rvals) >= i:
                        send_accs.append(svals[i-1])
                        recv_accs.append(rvals[i-1])
                if send_accs:
                    send_list.append(f"{np.mean(send_accs):.2f}")
                else:
                    send_list.append("0.00")
                if recv_accs:
                    recv_list.append(f"{np.mean(recv_accs):.2f}")
                else:
                    recv_list.append("0.00")
            else:
                send_list.append("N/A")
                recv_list.append("N/A")
        row.extend(send_list)
        row.extend(recv_list)
        writer.writerow(row)
        print(f"Result for transmitter count {transmitter_count} written to CSV")


def write_errorbar_summary(transmitter_stats, max_tx=4):
    """Write summary statistics with error bars for each transmitter count.

    Args:
        transmitter_stats (dict): Aggregated transmitter-count statistics.
        max_tx (int): Maximum number of transmitters to report.
    """
    csv_path = os.path.join(output_dir(BASE_DIR), 'transmitter_count_errorbars.csv')

    with open(csv_path, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)

        headers = [
            'Transmitter_Count',
            'Total_Tests',
            'Success_Rate(%)',
            'Success_Rate_Std(%)',
            'Avg_Execution_Time(ms)',
            'Std_Execution_Time(ms)'
        ]

        for i in range(1, max_tx + 1):
            headers.extend([f'tx{i}_send_mean(%)', f'tx{i}_send_std(%)'])
        for i in range(1, max_tx + 1):
            headers.extend([f'tx{i}_recv_mean(%)', f'tx{i}_recv_std(%)'])

        writer.writerow(headers)

        for t_count in sorted(transmitter_stats.keys()):
            stats = transmitter_stats[t_count]
            success_times = stats['success_times']
            fail_times = stats['fail_times']
            total_tests = success_times + fail_times

            if total_tests > 0:
                p = success_times / total_tests
                success_rate = p * 100.0
                success_rate_std = math.sqrt(p * (1.0 - p) / total_tests) * 100.0
            else:
                success_rate = 0.0
                success_rate_std = 0.0

            if stats['execution_times']:
                avg_time = float(np.mean(stats['execution_times']))
                std_time = float(np.std(stats['execution_times']))
            else:
                avg_time = 0.0
                std_time = 0.0

            row = [
                t_count,
                total_tests,
                f"{success_rate:.2f}",
                f"{success_rate_std:.2f}",
                f"{avg_time:.2f}",
                f"{std_time:.2f}"
            ]

            acc_list = stats['accuracy_list']

            for i in range(1, max_tx + 1):
                if i <= t_count and acc_list:
                    send_vals = []
                    recv_vals = []
                    for acc in acc_list:
                        svals, rvals = split_acc_rates(acc, t_count)
                        if len(svals) >= i and len(rvals) >= i:
                            send_vals.append(svals[i-1])
                            recv_vals.append(rvals[i-1])

                    if send_vals:
                        send_mean = float(np.mean(send_vals))
                        send_std = float(np.std(send_vals))
                        recv_mean = float(np.mean(recv_vals))
                        recv_std = float(np.std(recv_vals))
                        row.extend([
                            f"{send_mean:.2f}",
                            f"{send_std:.2f}",
                            f"{recv_mean:.2f}",
                            f"{recv_std:.2f}"
                        ])
                    else:
                        row.extend(["N/A", "N/A", "N/A", "N/A"])
                else:
                    row.extend(["N/A", "N/A", "N/A", "N/A"])

            writer.writerow(row)

    print(f"Errorbar summary CSV written to: {csv_path}")


def run_one_experiment(args):
    """Run one benchmark case in a worker process.

    Args:
        args (tuple): Packed experiment arguments.

    Returns:
        dict: Per-seed result and diagnostic details.
    """
    (transmitter_count,
     seed,
     bit_length,
     intervals,
     offsets,
     amplitudes,
     *optional_args) = args
    verbose = bool(optional_args[0]) if optional_args else False

    generator = molpeel.Settings.GENERATOR_BANK[
        molpeel.Settings.GENERATOR_SIZE
    ]

    random.seed(seed)
    np.random.seed(seed)

    tran_data = {}
    chan_para = {}

    for j in range(1, transmitter_count + 1):
        tran_data[j] = random_bitstr(bit_length)
        interval = intervals[(j - 1) % len(intervals)]
        offset = offsets[(j - 1) % len(offsets)]
        amplitude = amplitudes[(j - 1) % len(amplitudes)]
        chan_para[j] = [interval, offset, amplitude]

    runtime_params = {
        'seed': seed,
        'generator': generator,
    }
    for j in range(1, transmitter_count + 1):
        runtime_params[f'chan_para{j}'] = chan_para[j]
        runtime_params[f'tran_data{j}'] = tran_data[j]

    start_time = time.time()
    channel_meta = []
    output_text = ""
    try:
        reset_runtime_ids()
        if verbose:
            print(
                f"[Benchmark] Start tx={transmitter_count}, seed={seed}, "
                f"bit_length={bit_length}"
            )
            print(f"[Benchmark] chan_para={chan_para}")
            print(f"[Benchmark] tran_data={tran_data}")
            print(
                f"[Benchmark] preamble={molpeel.generate_preamble_bits(molpeel.Settings.PREAMBLE_NUM)}, "
                f"generator_size={molpeel.Settings.GENERATOR_SIZE}, "
                f"extend_bits={molpeel.Settings.DEFAULT_EXTENDED_BITS_NUM}"
            )
            previous_log_enabled = molpeel.logger.LOG_ENABLED
            previous_progress_print = (
                molpeel.Settings.DECODER_PROGRESS_FORCE_PRINT
            )
            molpeel.logger.enable()
            molpeel.Settings.DECODER_PROGRESS_FORCE_PRINT = True
            _, chnl_pred_list, acc_rates, tx_count = cli.run(
                runtime_params=runtime_params,
                write_accuracy_csv=False,
            )
            molpeel.logger.set_enabled(previous_log_enabled)
            molpeel.Settings.DECODER_PROGRESS_FORCE_PRINT = (
                previous_progress_print
            )
        else:
            output_sink = StringIO()
            with redirect_stdout(output_sink), redirect_stderr(output_sink):
                _, chnl_pred_list, acc_rates, tx_count = cli.run(
                    runtime_params=runtime_params,
                    write_accuracy_csv=False,
                )
            output_text = output_sink.getvalue()
            parsed_acc_rates, parsed_tx_count, parsed_chnl_count, channel_meta = (
                parse_cli_output(output_text)
            )
            if parsed_acc_rates is not None:
                acc_rates = parsed_acc_rates
            if parsed_tx_count is not None:
                tx_count = parsed_tx_count
        if verbose:
            print(
                f"[Benchmark] Done tx={transmitter_count}, seed={seed}, "
                f"pred_channels={len(chnl_pred_list)}, acc_rates={acc_rates}"
            )
        execution_time = (time.time() - start_time) * 1000.0
        chnl_pred_count = len(chnl_pred_list)
        success = True
    except Exception:
        if verbose:
            try:
                molpeel.logger.set_enabled(previous_log_enabled)
                molpeel.Settings.DECODER_PROGRESS_FORCE_PRINT = (
                    previous_progress_print
                )
            except Exception:
                pass
        execution_time = None
        acc_rates = None
        tx_count = None
        chnl_pred_count = None
        success = False
        error_text = traceback.format_exc()
        try:
            log_path = os.path.join(output_dir(BASE_DIR), 'error_runs.log')
            timestamp = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
            with open(log_path, 'a', encoding='utf-8') as lf:
                lf.write('=' * 80 + '\n')
                lf.write(f'ERROR RUN: {timestamp}\n')
                lf.write(f'Transmitter_Count: {transmitter_count}\n')
                lf.write(f'Seed: {seed}\n')
                lf.write(f'Bit_length: {bit_length}\n')
                lf.write('Chan_para: ' + json.dumps(chan_para, ensure_ascii=False) + '\n')
                lf.write('Tran_data: ' + json.dumps(tran_data, ensure_ascii=False) + '\n')
                lf.write('Traceback:\n')
                lf.write(error_text)
                lf.write('=' * 80 + '\n\n')
        except Exception as e:
            try:
                molpeel.logger.log(f"Failed to write error log: {e}")
            except Exception:
                pass
    true_intervals = [chan_para[j][0] for j in range(1, transmitter_count + 1)]
    true_offsets = [chan_para[j][1] for j in range(1, transmitter_count + 1)]
    true_amplitudes = [chan_para[j][2] for j in range(1, transmitter_count + 1)]
    if success:
        assert tx_count is not None, "tx_count is None"
        assert chnl_pred_count is not None, "chnl_pred_count is None"
        assert tx_count == transmitter_count, f"Expected tx_count {transmitter_count}, got {tx_count}"
        assert chnl_pred_count<= transmitter_count, f"Expected chnl_pred_count <= {transmitter_count}, got {chnl_pred_count}"
        actual_pred_channel_count = chnl_pred_count
        pad_index = chnl_pred_count
        while pad_index < transmitter_count:
            acc_rates.insert(pad_index, 50.0)
            acc_rates.append(50.0)
            pad_index += 1

        return {
            "transmitter_count": transmitter_count,
            "seed": seed,
            "success": True,
            "execution_time": execution_time,
            "acc_rates": acc_rates,
            "tx_count": tx_count,
            "pred_channel_count": actual_pred_channel_count,
            "channel_meta": channel_meta,
            "true_intervals": true_intervals,
            "true_offsets": true_offsets,
            "true_amplitudes": true_amplitudes,
        }
    else:
        return {
            "transmitter_count": transmitter_count,
            "seed": seed,
            "success": False,
            "execution_time": None,
            "acc_rates": None,
            "tx_count": tx_count,
            "pred_channel_count": chnl_pred_count,
            "channel_meta": channel_meta,
            "true_intervals": true_intervals,
            "true_offsets": true_offsets,
            "true_amplitudes": true_amplitudes,
        }


def run_debug_experiment(
    transmitter_count=4,
    seed=3102,
    *,
    length=bit_length,
):
    """Run one benchmark case with live decoder progress/log output."""
    return run_one_experiment((
        transmitter_count,
        seed,
        length,
        intervals,
        offsets,
        amplitudes,
        True,
    ))


def main(seeds=None, counts=None, workers=MAX_WORKERS):
    """Run the multi-transmitter scaling benchmark."""
    counts = transmitter_counts if counts is None else counts
    seed_list = load_seed_list() if seeds is None else list(seeds)
    seeds_per_transmitter = (
        seed_list
        if seed_list
        else [random.randint(0, 2 ** 32 - 1) for _ in range(times_per_transmitter)]
    )
    total_iterations = len(counts) * len(seeds_per_transmitter)
    current_iteration = 0
    if seed_list:
        print(f"Using {len(seed_list)} supplied seeds")
    else:
        print(f"No seed file found at {SEED_FILE}; generated random seeds")

    for transmitter_count in counts:
        transmitter_stats[transmitter_count] = {
            'success_times': 0,
            'fail_times': 0,
            'accuracy_list': [],
            'execution_times': []
        }

    write_results_to_csv()
    write_detail_csv_header(max_tx=4)

    for transmitter_count in counts:
        print(f"\n=== Testing transmitter Count: {transmitter_count} ===")

        task_args = []
        for seed in seeds_per_transmitter:
            task_args.append((
                transmitter_count,
                seed,
                bit_length,
                intervals,
                offsets,
                amplitudes
            ))

        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(run_one_experiment, task)
                for task in task_args
            ]
            for future in as_completed(futures):
                detail = future.result()
                t_count = detail["transmitter_count"]
                success = detail["success"]
                execution_time = detail["execution_time"]
                acc_rates = detail["acc_rates"]
                current_iteration += 1
                print(format_iteration_summary(
                    current_iteration,
                    total_iterations,
                    detail,
                ))
                write_detail_row(detail, max_tx=4)

                stats = transmitter_stats[t_count]

                if success:
                    stats['success_times'] += 1
                    if acc_rates:
                        stats['accuracy_list'].append(acc_rates)
                    stats['execution_times'].append(execution_time)
                else:
                    stats['fail_times'] += 1

        stats = transmitter_stats[transmitter_count]
        total_tests = stats['success_times'] + stats['fail_times']
        success_rate = (stats['success_times'] / total_tests * 100) if total_tests > 0 else 0

        print(f"\n--- transmitter Count {transmitter_count} Results ---")
        print(f"Success times: {stats['success_times']}")
        print(f"Fail times: {stats['fail_times']}")
        print(f"Success rate: {success_rate:.2f}%")

        if stats['execution_times']:
            avg_time = np.mean(stats['execution_times'])
            std_time = np.std(stats['execution_times'])
            print(f"Average execution time: {avg_time:.2f} ms")
            print(f"Standard deviation of execution time: {std_time:.2f} ms")

        if stats['accuracy_list']:
            print("Accuracy results:")
            for j in range(1, transmitter_count + 1):
                if len(stats['accuracy_list']) > 0:
                    send_accs = []
                    recv_accs = []
                    for acc_list in stats['accuracy_list']:
                        svals, rvals = split_acc_rates(acc_list, transmitter_count)
                        if len(svals) >= j and len(rvals) >= j:
                            send_accs.append(svals[j - 1])
                            recv_accs.append(rvals[j - 1])

                    if send_accs:
                        avg_send = np.mean(send_accs)
                        avg_recv = np.mean(recv_accs)
                        print(f"  tx{j}_send_accuracy: {avg_send:.2f}%")
                        print(f"  tx{j}_recv_accuracy: {avg_recv:.2f}%")

        write_result_row(transmitter_count, stats)


    total_success = sum(stats['success_times'] for stats in transmitter_stats.values())
    total_fail = sum(stats['fail_times'] for stats in transmitter_stats.values())
    total_tests = total_success + total_fail

    print(f"\n=== Overall Statistics ===")
    print(f"Total Success times: {total_success}")
    print(f"Total Fail times: {total_fail}")
    print(f"Overall Success Rate: {(total_success / total_tests * 100):.2f}%")

    all_execution_times = []
    for stats in transmitter_stats.values():
        if stats['execution_times']:
            all_execution_times.extend(stats['execution_times'])

    if all_execution_times:
        overall_avg_time = np.mean(all_execution_times)
        overall_std_time = np.std(all_execution_times)
        print(f"\n=== Overall Execution Time ===")
        print(f"Overall average execution time: {overall_avg_time:.2f} ms")
        print(f"Overall standard deviation: {overall_std_time:.2f} ms")

    csv_path = os.path.join(output_dir(BASE_DIR), 'transmitter_count_analysis.csv')
    with open(csv_path, 'a', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([f"\n=== Overall Statistics ==="])
        writer.writerow([f"Total Success times: {total_success}, Total Fail times: {total_fail}, Overall Success Rate: {(total_success / total_tests * 100):.2f}%"])
        if all_execution_times:
            writer.writerow([f"Overall average execution time: {overall_avg_time:.2f} ms, Overall standard deviation: {overall_std_time:.2f} ms"])
    write_errorbar_summary(transmitter_stats, max_tx=4)
