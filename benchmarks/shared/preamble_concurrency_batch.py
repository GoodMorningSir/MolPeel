#!/usr/bin/env python3
"""E18. Compare shared preambles with three or four concurrent transmitters."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmarks import E_17_shared_preambles as benchmark


def run_task(task):
    preamble_bits, transmitter_count, seed = task
    benchmark.molpeel.Settings.PROCESSING_MULTI_PROCESSING_NUM = int(os.environ.get("MOLPEEL_DECODER_WORKERS", "1"))
    return benchmark.run_one_case(preamble_bits, transmitter_count, seed, require_full_discovery=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--transmitters", type=int, choices=(3, 4), default=4)
    parser.add_argument("--times-per-case", type=int, default=200)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    benchmark.TRANSMITTER_COUNTS = [args.transmitters]
    benchmark.PREAMBLE_CANDIDATES = ["1101001", "1111111", "1010101"]
    times = max(1, int(args.times_per_case))
    workers = max(1, int(args.workers))
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    benchmark.RESULT_CSV = output_dir / "preamble_sequence_analysis.csv"
    benchmark.write_header()

    tasks = []
    case_index = 0
    base_seed = 42000
    for preamble_bits in benchmark.PREAMBLE_CANDIDATES:
        benchmark.molpeel.validate_preamble_bits(preamble_bits)
        for transmitter_count in benchmark.TRANSMITTER_COUNTS:
            for trial in range(times):
                seed = base_seed + case_index * times + trial
                tasks.append((preamble_bits, transmitter_count, seed))
            case_index += 1

    results = []
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
        futures = {pool.submit(run_task, task): task for task in tasks}
        for completed, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            benchmark.append_row(result)
            results.append(result)
            if completed % 20 == 0 or completed == len(tasks):
                print(f"E18: {completed}/{len(tasks)} completed", flush=True)

    results.sort(key=lambda item: (item["preamble_bits"], item["seed"]))
    benchmark.write_header()
    for result in results:
        benchmark.append_row(result)

    summary = StringIO()
    with redirect_stdout(summary):
        benchmark.summarize(results)
    conclusion = summary.getvalue().lstrip()
    (output_dir / "conclusion.txt").write_text(conclusion, encoding="utf-8")

    config = {
        "experiment": "E18",
        "times_per_condition": times,
        "workers": workers,
        "transmitter_counts": benchmark.TRANSMITTER_COUNTS,
        "preamble_candidates": benchmark.PREAMBLE_CANDIDATES,
        "bit_length": benchmark.BIT_LENGTH,
        "seed_ranges": {
            preamble: [base_seed + idx * times, base_seed + (idx + 1) * times - 1]
            for idx, preamble in enumerate(benchmark.PREAMBLE_CANDIDATES)
        },
    }
    (output_dir / "experiment_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    manifest_lines = []
    for path in sorted(output_dir.iterdir()):
        if path.name == "SHA256SUMS.txt" or not path.is_file():
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest_lines.append(f"{digest}  {path.name}")
    (output_dir / "SHA256SUMS.txt").write_text(
        "\n".join(manifest_lines) + "\n", encoding="utf-8"
    )
    print(conclusion, end="", flush=True)


if __name__ == "__main__":
    main()
