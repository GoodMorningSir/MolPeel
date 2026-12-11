"""Dump final-stage new-signal candidates for offline vote-ranker training.

This captures candidates after the expensive extend-bit expansion and channel
estimation have already run, but before the current hand-written ranker commits
one candidate.  Each row expands the vote components and discovery/onset
metrics so learning experiments can rerank the cached bank without rerunning
the slow decoder path.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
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
    init_decoder_for_case,
    parse_seed_file,
    reset_runtime,
)


DEFAULT_OUT_DIR = PROJECT_ROOT / "train" / "candidate_vote" / "bank"
DEFAULT_ROWS = DEFAULT_OUT_DIR / "candidate_vote_bank.csv"
DEFAULT_JSONL = DEFAULT_OUT_DIR / "candidate_vote_bank.jsonl"
DEFAULT_PICKLE_DIR = DEFAULT_OUT_DIR / "pickle"


@dataclass
class _CapturedVote(Exception):
    rows: list[dict]
    candidates: list
    trigger_t: int
    known_channels: int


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
    seeds = parse_seed_file(args.seed_file)
    if seeds:
        return seeds[: int(args.max_seeds)] if args.max_seeds else seeds
    count = int(args.max_seeds) if int(args.max_seeds) else int(args.num_seeds)
    rng = random.Random(int(args.seed_start))
    return [rng.randrange(0, 2**32) for _ in range(count)]


def _jsonable(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
        return value if np.isfinite(value) else str(value)
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(val) for key, val in value.items()}
    if isinstance(value, (str, int, float, bool)) or value is None:
        if isinstance(value, float) and not np.isfinite(value):
            return str(value)
        return value
    return str(value)


def _f(value, default=0.0):
    try:
        value = float(value)
    except Exception:
        return default
    return value if np.isfinite(value) else default


def _candidate_row(seed, event_id, rank, item, true_interval, true_start, target_tx):
    score, mse, chnl, combination, quality = item
    quality = dict(quality or {})
    vote = molpeel.DynamicDecoder._candidate_vote_score_static(quality)
    interval = int(getattr(chnl, "interval", 0))
    start_pos = int(quality.get("start_pos", -1))
    trigger_t = int(quality.get("trigger_t", -1))
    late_start_intervals = 0.0
    if interval > 0 and trigger_t >= 0 and start_pos >= 0:
        late_start_intervals = max(0.0, (float(start_pos) - float(trigger_t)) / float(interval))

    row = {
        "seed": int(seed),
        "target_tx": int(target_tx),
        "event_id": event_id,
        "candidate_rank_current": int(rank),
        "sort_key_json": json.dumps(_jsonable(score), ensure_ascii=False),
        "quality_json": json.dumps(_jsonable(quality), ensure_ascii=False),
        "vote_json": json.dumps(_jsonable(vote), ensure_ascii=False),
        "mse": _f(mse, float("inf")),
        "interval": interval,
        "start_pos": start_pos,
        "search_start": int(quality.get("search_start", -1)),
        "trigger_t": trigger_t,
        "true_interval": int(true_interval),
        "true_start": int(true_start),
        "start_error": abs(start_pos - int(true_start)) if start_pos >= 0 else float("inf"),
        "interval_correct": int(interval == int(true_interval)),
        "combination_json": json.dumps(_jsonable(combination), ensure_ascii=False),
        "vote_total": _f(vote.get("total")),
        "vote_structural": _f(vote.get("structural")),
        "vote_template": _f(vote.get("template")),
        "vote_ctpt": _f(vote.get("ctpt")),
        "vote_adaptive": _f(vote.get("adaptive")),
        "vote_mse": _f(vote.get("mse")),
        "vote_causal": _f(vote.get("causal")),
        "vote_causal_penalty": _f(vote.get("causal_penalty")),
        "late_start_intervals": late_start_intervals,
    }
    for key, value in quality.items():
        if key.startswith("_"):
            continue
        if isinstance(value, (str, int, float, bool, np.integer, np.floating)) or value is None:
            row[f"quality_{key}"] = _jsonable(value)
    return row


def collect_one(seed: int, args) -> tuple[list[dict], list]:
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
    decoder, _y_rx, raw_crop = init_decoder_for_case(y_rx0, generator)

    target_tx = int(args.target_tx)
    true_interval = int(chan_para[target_tx][0])
    true_start = int(chan_para[target_tx][1]) - int(raw_crop)
    original_process = molpeel.DynamicDecoder._process_detection_candidates
    captured_event = None

    def capture_candidates(self, candidates, abnorml_t, state_id, trigger_t=None):
        nonlocal captured_event
        if len(self.chnl_pred_list) == target_tx - 1:
            event_trigger = int(trigger_t if trigger_t is not None else abnorml_t)
            _log(
                args.verbose,
                f"seed={seed} captured raw candidates={len(candidates)} "
                f"trigger={event_trigger} known_channels={len(self.chnl_pred_list)}",
            )
            _log(args.verbose, f"seed={seed} apply interval support")
            supported = self._apply_interval_support_to_candidates(candidates)
            _log(args.verbose, f"seed={seed} strip interval payload")
            stripped = self._strip_interval_ranker_candidate_payload(supported)
            _log(args.verbose, f"seed={seed} rank stripped candidates")
            ranked = sorted(stripped or [], key=lambda item: item[0])
            event_id = f"{seed}:tx{target_tx}:trigger{event_trigger}"
            _log(
                args.verbose,
                f"seed={seed} build candidate rows ranked={len(ranked)}",
            )
            rows = [
                _candidate_row(
                    seed,
                    event_id,
                    rank,
                    item,
                    true_interval,
                    true_start,
                    target_tx,
                )
                for rank, item in enumerate(ranked, start=1)
            ]
            captured_event = _CapturedVote(
                rows=rows,
                candidates=ranked,
                trigger_t=int(trigger_t if trigger_t is not None else abnorml_t),
                known_channels=len(self.chnl_pred_list),
            )
            raise captured_event
        return original_process(self, candidates, abnorml_t, state_id, trigger_t=trigger_t)

    molpeel.DynamicDecoder._process_detection_candidates = capture_candidates
    try:
        _log(args.verbose, f"seed={seed} decode until tx{target_tx} candidate bank")
        if args.verbose:
            decoder.decode(MAX_SIGNAL_NUM=target_tx)
        else:
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                decoder.decode(MAX_SIGNAL_NUM=target_tx)
    except _CapturedVote:
        pass
    finally:
        molpeel.DynamicDecoder._process_detection_candidates = original_process

    if captured_event is None:
        _log(
            args.verbose,
            f"seed={seed} candidate bank not captured; "
            f"known_channels={len(decoder.chnl_pred_list)}",
        )
        return [], []
    _log(
        args.verbose,
        f"seed={seed} captured candidate rows={len(captured_event.rows)}",
    )
    return captured_event.rows, captured_event.candidates


def _read_csv_fieldnames(path: Path) -> list[str] | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    with path.open("r", newline="", encoding="utf-8") as csvfile:
        reader = csv.reader(csvfile)
        try:
            return next(reader)
        except StopIteration:
            return None


def _existing_seeds(rows_path: Path, target_tx: int) -> set[int]:
    if not rows_path.exists():
        return set()
    seeds: set[int] = set()
    with rows_path.open("r", newline="", encoding="utf-8") as csvfile:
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


def _append_csv_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    existing_fieldnames = _read_csv_fieldnames(path)
    write_header = existing_fieldnames is None
    fieldnames = existing_fieldnames or sorted({key for row in rows for key in row.keys()})
    with path.open("a", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(
            csvfile,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-file", default=str(PROJECT_ROOT / "seed.txt"))
    parser.add_argument("--seeds", default="")
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--num-seeds", type=int, default=10)
    parser.add_argument("--max-seeds", type=int, default=0)
    parser.add_argument("--tx-count", type=int, default=4)
    parser.add_argument("--target-tx", type=int, default=4)
    parser.add_argument("--bit-length", type=int, default=20)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.set_defaults(pickle_bank=True, verbose=True)
    parser.add_argument(
        "--pickle-bank",
        dest="pickle_bank",
        action="store_true",
        help="Save replayable candidate objects for fast outcome labeling (default).",
    )
    parser.add_argument(
        "--no-pickle-bank",
        dest="pickle_bank",
        action="store_false",
        help="Do not save replayable candidate pickle files.",
    )
    parser.add_argument(
        "--verbose",
        dest="verbose",
        action="store_true",
        help="Print per-seed/per-stage progress (default).",
    )
    parser.add_argument(
        "--quiet",
        dest="verbose",
        action="store_false",
        help="Suppress progress logs.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "candidate_vote_bank.csv"
    jsonl_path = out_dir / "candidate_vote_bank.jsonl"
    pickle_dir = out_dir / "pickle"
    if args.pickle_bank:
        pickle_dir.mkdir(parents=True, exist_ok=True)

    seeds = _parse_seeds(args)
    _log(
        args.verbose,
        f"start candidate-vote collection seeds={len(seeds)} "
        f"target_tx={args.target_tx} out_dir={_rel(out_dir)} append=true "
        f"pickle_bank={bool(args.pickle_bank)}",
    )
    existing_seeds = _existing_seeds(rows_path, int(args.target_tx))
    total_new_rows = 0
    skipped = 0
    with jsonl_path.open("a", encoding="utf-8") as jsonl:
        for index, seed in enumerate(seeds, start=1):
            if int(seed) in existing_seeds:
                skipped += 1
                _log(args.verbose, f"skip existing vote {index}/{len(seeds)} seed={seed}")
                continue
            _log(args.verbose, f"collect vote {index}/{len(seeds)} seed={seed}")
            rows, candidates = collect_one(int(seed), args)
            _log(args.verbose, f"seed={seed} append jsonl rows={len(rows)}")
            for row in rows:
                jsonl.write(json.dumps(row, ensure_ascii=False) + "\n")
            jsonl.flush()
            if args.pickle_bank and candidates:
                _log(args.verbose, f"seed={seed} save pickle candidates={len(candidates)}")
                with (pickle_dir / f"candidate_vote_seed{seed}.pkl").open("wb") as pf:
                    pickle.dump(candidates, pf)
            _log(args.verbose, f"seed={seed} append csv rows={len(rows)}")
            _append_csv_rows(rows_path, rows)
            total_new_rows += len(rows)
            existing_seeds.add(int(seed))
            _log(args.verbose, f"seed={seed} candidates={len(rows)}")

    summary = {
        "seeds": len(seeds),
        "new_rows": total_new_rows,
        "skipped_existing": skipped,
        "rows_path": _rel(rows_path),
        "jsonl_path": _rel(jsonl_path),
        "pickle_bank": bool(args.pickle_bank),
        "append_mode": True,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
