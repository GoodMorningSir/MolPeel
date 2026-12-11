"""Dump onset-start training banks from real decoder residuals.

For each seed, the script runs the normal dynamic decoder until the next
target transmitter would trigger new-signal discovery.  At that exact trigger,
it stops before the expensive extend-bit/channel-candidate expansion and saves:

* processed mixed ``y_rx``
* known-channel background waveform
* residual ``y_rx - background``
* trigger time and true effective start

This supports offline tuning/learning of the pre-extension onset score.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

import numpy as np

import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import molpeel
from train.common import (
    build_repro_case,
    generator_from_settings,
    known_background,
    parse_seed_file,
    reset_runtime,
    init_decoder_for_case,
)


DEFAULT_OUT_DIR = PROJECT_ROOT / "train" / "onset_start" / "bank"
DEFAULT_INDEX = DEFAULT_OUT_DIR / "onset_bank_index.csv"
INDEX_FIELDNAMES = [
    "seed",
    "status",
    "npz_path",
    "target_tx",
    "known_channels",
    "trigger_t",
    "true_start",
    "true_interval",
    "raw_crop",
    "interval_scale",
    "preamble_len",
    "y_len",
]


@dataclass
class _CapturedOnset(Exception):
    trigger_t: int
    known_channels: int
    background: np.ndarray


def _log(verbose: bool, message: str) -> None:
    if verbose:
        now = time.strftime("%H:%M:%S", time.localtime())
        print(f"[{now}] {message}", flush=True)


def _rel(path: Path) -> str:
    path = Path(path)
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except Exception:
        return str(path)


def _parse_seeds(args) -> list[int]:
    if args.seeds:
        return [int(item.strip()) for item in args.seeds.split(",") if item.strip()]
    seeds = parse_seed_file(args.seed_file) if args.seed_file else []
    if seeds:
        return seeds[: int(args.max_seeds)] if args.max_seeds else seeds
    count = int(args.max_seeds) if int(args.max_seeds) else int(args.num_seeds)
    rng = (
        random.Random(int(args.seed_start))
        if args.seed_start is not None
        else random.SystemRandom()
    )
    return [rng.randrange(0, 2**32) for _ in range(count)]


def _existing_seeds(index_path: Path, target_tx: int) -> set[int]:
    if not index_path.exists():
        return set()
    seeds: set[int] = set()
    with index_path.open("r", newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            try:
                row_seed = int(row.get("seed", ""))
            except Exception:
                continue
            try:
                row_target = int(row.get("target_tx", target_tx))
            except Exception:
                row_target = target_tx
            if row_target == target_tx:
                seeds.add(row_seed)
    return seeds


def _ensure_index_schema(index_path: Path, default_target_tx: int = 4) -> None:
    if not index_path.exists() or index_path.stat().st_size == 0:
        return
    with index_path.open("r", newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)
        fieldnames = list(reader.fieldnames or [])
        if "target_tx" in fieldnames:
            return
        rows = list(reader)
    migrated = []
    for row in rows:
        migrated_row = dict(row)
        migrated_row["target_tx"] = int(default_target_tx)
        migrated.append(migrated_row)
    index_path.with_suffix(index_path.suffix + ".bak").write_text(
        index_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    with index_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(
            csvfile,
            fieldnames=INDEX_FIELDNAMES,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(migrated)


def _append_csv_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    fieldnames = INDEX_FIELDNAMES
    if not write_header:
        with path.open("r", newline="", encoding="utf-8") as csvfile:
            reader = csv.reader(csvfile)
            try:
                fieldnames = next(reader)
            except StopIteration:
                write_header = True
    with path.open("a", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(
            csvfile,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def collect_one(seed: int, args) -> dict:
    _log(args.verbose, f"seed={seed} reset runtime")
    reset_runtime()
    _log(args.verbose, f"seed={seed} build tx={args.tx_count} repro case")
    generator = generator_from_settings()
    _tran_data, chan_para, _txs, _isolated, y_rx0 = build_repro_case(
        seed,
        int(args.tx_count),
        int(args.bit_length),
        generator,
    )
    _log(args.verbose, f"seed={seed} init decoder")
    decoder, y_rx, raw_crop = init_decoder_for_case(y_rx0, generator)

    target_tx = int(args.target_tx)
    original_detect = molpeel.DynamicDecoder._detect_new_signal
    captured_event = None

    def capture_or_continue(self, abnorml_t, state_id=None, extend_decode_num=None):
        if len(self.chnl_pred_list) == target_tx - 1:
            _log(
                args.verbose,
                f"seed={seed} captured onset trigger={int(abnorml_t)} "
                f"known_channels={len(self.chnl_pred_list)}",
            )
            raise _CapturedOnset(
                trigger_t=int(abnorml_t),
                known_channels=len(self.chnl_pred_list),
                background=known_background(self),
            )
        if extend_decode_num is None:
            return original_detect(self, abnorml_t, state_id)
        return original_detect(self, abnorml_t, state_id, extend_decode_num)

    molpeel.DynamicDecoder._detect_new_signal = capture_or_continue
    try:
        _log(args.verbose, f"seed={seed} decode until tx{target_tx} onset")
        if args.verbose:
            decoder.decode(MAX_SIGNAL_NUM=target_tx)
        else:
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                decoder.decode(MAX_SIGNAL_NUM=target_tx)
    except _CapturedOnset as captured:
        captured_event = captured
    finally:
        molpeel.DynamicDecoder._detect_new_signal = original_detect

    if captured_event is None:
        _log(
            args.verbose,
            f"seed={seed} onset not captured; "
            f"known_channels={len(decoder.chnl_pred_list)}",
        )
        return {
            "seed": seed,
            "status": "not_captured",
            "known_channels": len(decoder.chnl_pred_list),
        }

    _log(args.verbose, f"seed={seed} save onset npz")
    true_interval = int(chan_para[target_tx][0])
    true_start = int(chan_para[target_tx][1]) - int(raw_crop)
    y_arr = np.asarray(y_rx.yRxData, dtype=np.float64)
    background = np.asarray(captured_event.background, dtype=np.float64)
    residual = y_arr - background
    interval_scale = max(1, max(int(item.interval) for item in decoder.chnl_pred_list))
    preamble_len = len(str(decoder.stationary_processor.preamble))
    out_dir = Path(args.out_dir)
    npz_dir = out_dir / "npz"
    npz_dir.mkdir(parents=True, exist_ok=True)
    npz_path = npz_dir / f"onset_seed{seed}_tx{target_tx}.npz"
    np.savez_compressed(
        npz_path,
        y_rx=y_arr,
        background=background,
        residual=residual,
        trigger_t=np.asarray([captured_event.trigger_t], dtype=np.int64),
        true_start=np.asarray([true_start], dtype=np.int64),
        true_interval=np.asarray([true_interval], dtype=np.int64),
        interval_scale=np.asarray([interval_scale], dtype=np.int64),
        preamble_len=np.asarray([preamble_len], dtype=np.int64),
    )
    _log(args.verbose, f"seed={seed} onset npz saved path={_rel(npz_path)}")

    return {
        "seed": seed,
        "status": "captured",
        "npz_path": _rel(npz_path),
        "target_tx": target_tx,
        "known_channels": captured_event.known_channels,
        "trigger_t": captured_event.trigger_t,
        "true_start": true_start,
        "true_interval": true_interval,
        "raw_crop": int(raw_crop),
        "interval_scale": interval_scale,
        "preamble_len": preamble_len,
        "y_len": int(len(y_arr)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-file", default="")
    parser.add_argument("--seeds", default="")
    parser.add_argument("--seed-start", type=int, default=None)
    parser.add_argument("--num-seeds", type=int, default=10)
    parser.add_argument("--max-seeds", type=int, default=0)
    parser.add_argument("--tx-count", type=int, default=4)
    parser.add_argument("--target-tx", type=int, nargs="+", default=[3, 4])
    parser.add_argument("--bit-length", type=int, default=20)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "onset_bank_index.csv"
    _ensure_index_schema(index_path)
    seeds = _parse_seeds(args)
    target_txs = [int(item) for item in args.target_tx]
    _log(
        args.verbose,
        f"start onset collection seeds={len(seeds)} target_tx={target_txs} "
        f"out_dir={_rel(out_dir)} append=true",
    )
    existing_by_target = {
        target_tx: _existing_seeds(index_path, target_tx)
        for target_tx in target_txs
    }
    rows = []
    skipped = 0
    for target_tx in target_txs:
        run_args = argparse.Namespace(**vars(args))
        run_args.target_tx = int(target_tx)
        existing_seeds = existing_by_target[target_tx]
        for index, seed in enumerate(seeds, start=1):
            if int(seed) in existing_seeds:
                skipped += 1
                _log(
                    args.verbose,
                    f"skip existing onset tx{target_tx} "
                    f"{index}/{len(seeds)} seed={seed}",
                )
                continue
            _log(
                args.verbose,
                f"collect onset tx{target_tx} {index}/{len(seeds)} seed={seed}",
            )
            row = collect_one(int(seed), run_args)
            rows.append(row)
            _append_csv_row(index_path, row)
            existing_seeds.add(int(seed))
            _log(
                args.verbose,
                f"seed={seed} tx{target_tx} status={row.get('status')}",
            )

    summary = {
        "new_rows": len(rows),
        "skipped_existing": skipped,
        "captured": sum(1 for row in rows if row.get("status") == "captured"),
        "target_txs": target_txs,
        "index_path": _rel(index_path),
        "append_mode": True,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
