"""Train a final-stage candidate vote ranker from a cached candidate bank.

This trainer expects an outcome label such as ``outcome_score`` or
``tx4_recv_accuracy`` to already be present in the bank.  It intentionally does
not use interval/start geometry as the objective: the final ranker should learn
which candidate produces the best downstream decoding accuracy.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import pickle
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import molpeel
from train.common import (
    build_repro_case,
    generator_from_settings,
    init_decoder_for_case,
    reset_runtime,
)


DEFAULT_ROWS = PROJECT_ROOT / "train" / "candidate_vote" / "bank" / "candidate_vote_bank.csv"
DEFAULT_OUT = PROJECT_ROOT / "train" / "candidate_vote" / "vote_ranker_config.json"


EXCLUDE_PREFIXES = (
    "combination",
    "sort_key",
)
EXCLUDE_COLUMNS = {
    "seed",
    "event_id",
    "candidate_rank_current",
    "true_interval",
    "true_start",
    "interval_correct",
    "start_error",
    "tx_send_accuracy",
    "tx_recv_accuracy",
    "outcome_score",
    "replay_status",
}


class CandidateBankUnpickler(pickle.Unpickler):
    """Read archived receiver objects saved before the package rename."""

    def find_class(self, module, name):
        if module == "AdaptMolMAC.models.channel_model" and name == "ChanneModel_Rx":
            return molpeel.ChanneModel_Rx
        return super().find_class(module, name)


def _safe_float(value):
    try:
        value = float(value)
    except Exception:
        return None
    return value if np.isfinite(value) else None


def _read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as csvfile:
        return list(csv.DictReader(csvfile))


def _write_rows(path: Path, rows: list[dict]) -> None:
    fieldnames = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _add_geometric_score(rows: list[dict]) -> None:
    for row in rows:
        interval_correct = _safe_float(row.get("interval_correct", ""))
        start_error = _safe_float(row.get("start_error", ""))
        true_interval = _safe_float(row.get("true_interval", ""))
        if interval_correct is None:
            interval_correct = 0.0
        if start_error is None:
            start_error = 1e9
        if true_interval is None or true_interval <= 0:
            true_interval = 1.0
        start_penalty = min(float(start_error) / max(float(true_interval), 1.0), 10.0)
        row["geometric_score"] = str(10.0 * float(interval_correct) - start_penalty)


def _log(verbose: bool, message: str) -> None:
    if verbose:
        now = time.strftime("%H:%M:%S", time.localtime())
        print(f"[{now}] {message}", flush=True)


def _calc_acc(send_bits, recv_bits) -> float:
    send_bits = "" if send_bits is None else str(send_bits)
    recv_bits = "" if recv_bits is None else str(recv_bits)
    if len(send_bits) == 0 or len(recv_bits) < len(send_bits):
        return 50.0
    correct = sum(send_bits[i] == recv_bits[i] for i in range(len(send_bits)))
    return max((float(correct) / float(len(send_bits))) * 100.0, 50.0)


def _target_accuracy(tran_data, transmitters, decoded_bits, target_tx, generator, preamble_len):
    target_index = int(target_tx) - 1
    if target_index < 0 or target_index >= len(decoded_bits):
        return 50.0, 50.0, 50.0

    encoded_send = transmitters[int(target_tx)].encode_data[0]
    encoded_recv = decoded_bits[target_index]
    send_accuracy = _calc_acc(encoded_send, encoded_recv)

    prefix_len = int(preamble_len) + len(molpeel.Settings.CHECK_CODE)
    recv_dec_bits = encoded_recv[prefix_len:len(encoded_send)]
    try:
        payload_recv = molpeel.viterbi_decode(
            recv_dec_bits,
            generator,
            len(generator[0]),
        )
    except Exception:
        payload_recv = ""
    recv_accuracy = _calc_acc(tran_data[int(target_tx)], payload_recv)
    outcome = 0.4 * send_accuracy + 0.6 * recv_accuracy
    return send_accuracy, recv_accuracy, outcome


def _candidate_row_key(row: dict) -> tuple[str, int]:
    return str(row.get("event_id", "")), int(row.get("candidate_rank_current", 0))


def _rows_need_label(rows: list[dict], label_column: str) -> bool:
    if not rows:
        return False
    if label_column not in rows[0]:
        return True
    return any(_safe_float(row.get(label_column, "")) is None for row in rows)


def _auto_replay_outcome_labels(rows_path: Path, rows: list[dict], args) -> list[dict]:
    target_tx = int(args.replay_target_tx)
    tx_count = int(args.tx_count)
    bit_length = int(args.bit_length)
    rows_by_seed: dict[int, list[dict]] = {}
    for row in rows:
        if _safe_float(row.get("outcome_score", "")) is not None:
            continue
        try:
            seed = int(row["seed"])
        except Exception:
            continue
        rows_by_seed.setdefault(seed, []).append(row)

    if not rows_by_seed:
        return rows

    max_events = int(args.replay_max_events)
    labelled_events = 0
    generator = generator_from_settings()
    _log(
        args.verbose,
        f"auto replay outcome labels seeds={len(rows_by_seed)} "
        f"target_tx={target_tx}",
    )

    for seed_index, (seed, seed_rows) in enumerate(rows_by_seed.items(), start=1):
        if max_events and labelled_events >= max_events:
            break
        _log(args.verbose, f"replay seed {seed_index}/{len(rows_by_seed)} seed={seed}")
        reset_runtime()
        tran_data, _chan_para, transmitters, _isolated, y_rx0 = build_repro_case(
            seed,
            tx_count,
            bit_length,
            generator,
        )
        decoder, _y_rx, _raw_crop = init_decoder_for_case(y_rx0, generator)
        needed = {_candidate_row_key(row): row for row in seed_rows}
        pickle_path = rows_path.parent / "pickle" / f"candidate_vote_seed{seed}.pkl"
        replay_candidates = None
        if pickle_path.exists():
            with pickle_path.open("rb") as pf:
                replay_candidates = CandidateBankUnpickler(pf).load()
            _log(
                args.verbose,
                f"seed={seed} loaded pickle candidates={len(replay_candidates)}",
            )
        else:
            _log(
                args.verbose,
                f"seed={seed} no pickle bank found; falling back to slow "
                "candidate regeneration",
            )
        original_detect = molpeel.DynamicDecoder._detect_new_signal
        original_process = molpeel.DynamicDecoder._process_detection_candidates
        captured = {"done": False}

        def replay_ranked_candidates(self, ranked, abnorml_t, state_id, trigger_t=None):
            event_trigger = int(trigger_t if trigger_t is not None else abnorml_t)
            event_id = f"{seed}:tx{target_tx}:trigger{event_trigger}"
            event_rows = {
                rank: row
                for (row_event, rank), row in needed.items()
                if row_event == event_id
            }
            if not event_rows:
                captured["done"] = True
                raise RuntimeError("_candidate_vote_replay_done")

            _log(
                args.verbose,
                f"seed={seed} replay event={event_id} candidates={len(ranked)}",
            )

            for rank, item in enumerate(ranked, start=1):
                row = event_rows.get(rank)
                if row is None:
                    continue
                decoder_copy = copy.deepcopy(self)
                _score, mse, chnl, combination, quality = copy.deepcopy(item)
                _log(
                    args.verbose,
                    f"seed={seed} replay rank={rank}/{len(ranked)} "
                    f"interval={int(getattr(chnl, 'interval', -1))} "
                    f"start={int(quality.get('start_pos', -1)) if isinstance(quality, dict) else -1}",
                )
                try:
                    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                        accepted = decoder_copy._process_detection_result(
                            mse,
                            chnl,
                            combination,
                            quality,
                            abnorml_t,
                            state_id,
                            trigger_t=trigger_t,
                        )
                        decoded_bits = (
                            decoder_copy.decode(MAX_SIGNAL_NUM=tx_count)
                            if accepted
                            else [item.bits for item in decoder_copy.chnl_pred_list]
                        )
                    send_acc, recv_acc, outcome = _target_accuracy(
                        tran_data,
                        transmitters,
                        decoded_bits,
                        target_tx,
                        generator,
                        len(str(decoder_copy.stationary_processor.preamble)),
                    )
                    row["tx_send_accuracy"] = f"{send_acc:.12g}"
                    row["tx_recv_accuracy"] = f"{recv_acc:.12g}"
                    row["outcome_score"] = f"{outcome:.12g}"
                    row["replay_status"] = "ok"
                except Exception as exc:
                    row["tx_send_accuracy"] = "50.0"
                    row["tx_recv_accuracy"] = "50.0"
                    row["outcome_score"] = "50.0"
                    row["replay_status"] = f"error:{type(exc).__name__}"
                _log(
                    args.verbose,
                    f"seed={seed} rank={rank} outcome={row['outcome_score']} "
                    f"recv={row['tx_recv_accuracy']}",
                )

            captured["done"] = True
            raise RuntimeError("_candidate_vote_replay_done")

        def capture_detect_and_replay(self, abnorml_t, state_id=None, extend_decode_num=None):
            if len(self.chnl_pred_list) != target_tx - 1 or replay_candidates is None:
                if extend_decode_num is None:
                    return original_detect(self, abnorml_t, state_id)
                return original_detect(self, abnorml_t, state_id, extend_decode_num)
            ranked = sorted(copy.deepcopy(replay_candidates), key=lambda item: item[0])
            return replay_ranked_candidates(
                self,
                ranked,
                abnorml_t,
                state_id,
                trigger_t=abnorml_t,
            )

        def capture_process_and_replay(self, candidates, abnorml_t, state_id, trigger_t=None):
            if len(self.chnl_pred_list) != target_tx - 1:
                return original_process(
                    self,
                    candidates,
                    abnorml_t,
                    state_id,
                    trigger_t=trigger_t,
                )
            supported = self._apply_interval_support_to_candidates(candidates)
            stripped = self._strip_interval_ranker_candidate_payload(supported)
            ranked = sorted(stripped or [], key=lambda item: item[0])
            return replay_ranked_candidates(
                self,
                ranked,
                abnorml_t,
                state_id,
                trigger_t=trigger_t,
            )

        molpeel.DynamicDecoder._detect_new_signal = capture_detect_and_replay
        molpeel.DynamicDecoder._process_detection_candidates = capture_process_and_replay
        try:
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                decoder.decode(MAX_SIGNAL_NUM=target_tx)
        except RuntimeError as exc:
            if str(exc) != "_candidate_vote_replay_done":
                raise
        finally:
            molpeel.DynamicDecoder._detect_new_signal = original_detect
            molpeel.DynamicDecoder._process_detection_candidates = original_process

        labelled_events += 1
        _write_rows(rows_path, rows)
        _log(args.verbose, f"seed={seed} replay labels saved")

    return rows


def _feature_columns(rows: list[dict], label_column: str, explicit: list[str] | None):
    if explicit:
        return explicit
    cols = []
    for key in rows[0].keys():
        if key == label_column or key in EXCLUDE_COLUMNS:
            continue
        if any(key.startswith(prefix) for prefix in EXCLUDE_PREFIXES):
            continue
        values = [_safe_float(row.get(key, "")) for row in rows[: min(200, len(rows))]]
        if any(value is not None for value in values):
            cols.append(key)
    return cols


def _matrix(rows: list[dict], features: list[str]):
    x = np.zeros((len(rows), len(features)), dtype=float)
    for i, row in enumerate(rows):
        for j, name in enumerate(features):
            value = _safe_float(row.get(name, ""))
            x[i, j] = 0.0 if value is None else value
    return x


def _standardize(x):
    mean = np.mean(x, axis=0)
    std = np.std(x, axis=0)
    std[std < 1e-12] = 1.0
    return (x - mean) / std, mean, std


def _pairwise_design(rows, x, labels, max_pairs_per_event):
    grouped = {}
    for idx, row in enumerate(rows):
        grouped.setdefault(row["event_id"], []).append(idx)
    diffs = []
    targets = []
    for indices in grouped.values():
        valid = [idx for idx in indices if np.isfinite(labels[idx])]
        if len(valid) < 2:
            continue
        best_label = max(labels[idx] for idx in valid)
        best = [idx for idx in valid if labels[idx] == best_label]
        others = [idx for idx in valid if labels[idx] < best_label]
        count = 0
        for good in best:
            for bad in sorted(others, key=lambda idx: labels[idx]):
                diffs.append(x[good] - x[bad])
                targets.append(1.0)
                count += 1
                if max_pairs_per_event and count >= max_pairs_per_event:
                    break
            if max_pairs_per_event and count >= max_pairs_per_event:
                break
    if not diffs:
        return np.zeros((0, x.shape[1])), np.zeros((0,))
    return np.asarray(diffs, dtype=float), np.asarray(targets, dtype=float)


def _ridge_fit(design, target, alpha):
    reg = np.eye(design.shape[1]) * float(alpha)
    return np.linalg.solve(design.T @ design + reg, design.T @ target)


def _evaluate(rows, scores, labels):
    grouped = {}
    for idx, row in enumerate(rows):
        if np.isfinite(labels[idx]):
            grouped.setdefault(row["event_id"], []).append(idx)
    top1 = 0
    top3 = 0
    total = 0
    regret = []
    for indices in grouped.values():
        if len(indices) < 2:
            continue
        total += 1
        best_label = max(labels[idx] for idx in indices)
        ranked = sorted(indices, key=lambda idx: scores[idx], reverse=True)
        chosen = ranked[0]
        if labels[chosen] == best_label:
            top1 += 1
        if any(labels[idx] == best_label for idx in ranked[:3]):
            top3 += 1
        regret.append(float(best_label - labels[chosen]))
    return {
        "events": total,
        "top1_best_outcome": 0.0 if total == 0 else top1 / total,
        "top3_contains_best_outcome": 0.0 if total == 0 else top3 / total,
        "mean_regret": float(np.mean(regret)) if regret else float("inf"),
        "median_regret": float(np.median(regret)) if regret else float("inf"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", default=str(DEFAULT_ROWS))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--label-column", default="outcome_score")
    parser.add_argument("--features", default="")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--max-pairs-per-event", type=int, default=256)
    parser.add_argument(
        "--replay-missing-labels",
        action="store_true",
        help="Replay unlabeled candidates to fill outcome_score before training.",
    )
    parser.add_argument(
        "--require-complete-labels",
        action="store_true",
        help="Fail instead of skipping rows with missing labels.",
    )
    parser.add_argument("--replay-target-tx", type=int, default=4)
    parser.add_argument("--tx-count", type=int, default=4)
    parser.add_argument("--bit-length", type=int, default=20)
    parser.add_argument("--replay-max-events", type=int, default=0)
    parser.set_defaults(verbose=True)
    parser.add_argument(
        "--verbose",
        dest="verbose",
        action="store_true",
        help="Print replay/training progress (default).",
    )
    parser.add_argument(
        "--quiet",
        dest="verbose",
        action="store_false",
        help="Suppress progress logs.",
    )
    args = parser.parse_args()

    rows_path = Path(args.rows)
    rows = _read_rows(rows_path)
    if not rows:
        raise SystemExit("No candidate rows found.")
    if args.label_column == "outcome_score" and _rows_need_label(rows, args.label_column):
        if not args.replay_missing_labels:
            missing = sum(
                1
                for row in rows
                if _safe_float(row.get(args.label_column, "")) is None
            )
            if args.require_complete_labels:
                raise SystemExit(
                    f"Missing outcome_score labels for {missing}/{len(rows)} rows. "
                    "Run with --replay-missing-labels to fill them, or omit "
                    "--require-complete-labels to skip unlabeled rows."
                )
            _log(
                args.verbose,
                f"skipping missing outcome_score labels rows={missing}/{len(rows)}",
            )
        else:
            rows = _auto_replay_outcome_labels(rows_path, rows, args)

    if args.label_column not in rows[0]:
        if args.label_column == "geometric_score":
            _add_geometric_score(rows)
        else:
            raise SystemExit(
                f"Missing label column '{args.label_column}'."
            )
    if args.label_column not in rows[0]:
        raise SystemExit(
            f"Missing label column '{args.label_column}'. Add replay outcome "
            "labels to candidate_vote_bank.csv before training."
        )

    labels = np.asarray([
        _safe_float(row.get(args.label_column, "")) if _safe_float(row.get(args.label_column, "")) is not None else float("nan")
        for row in rows
    ], dtype=float)
    if not np.any(np.isfinite(labels)):
        raise SystemExit(f"Label column '{args.label_column}' has no finite values.")

    if np.any(~np.isfinite(labels)):
        before = len(rows)
        filtered = [
            (row, label)
            for row, label in zip(rows, labels)
            if np.isfinite(label)
        ]
        rows = [row for row, _label in filtered]
        labels = np.asarray([label for _row, label in filtered], dtype=float)
        _log(
            args.verbose,
            f"training on labeled rows={len(rows)}/{before}; "
            f"skipped_unlabeled={before - len(rows)}",
        )

    explicit = [item.strip() for item in args.features.split(",") if item.strip()]
    features = _feature_columns(rows, args.label_column, explicit or None)
    x = _matrix(rows, features)
    xz, mean, std = _standardize(x)
    diff, target = _pairwise_design(rows, xz, labels, int(args.max_pairs_per_event))
    if len(diff) == 0:
        raise SystemExit("No pairwise training examples could be built.")
    coef = _ridge_fit(diff, target, args.alpha)
    scores = xz @ coef
    metrics = _evaluate(rows, scores, labels)

    output = {
        "model": "pairwise_ridge",
        "label_column": args.label_column,
        "features": features,
        "intercept": 0.0,
        "weights": {name: float(value) for name, value in zip(features, coef)},
        "feature_mean": {name: float(value) for name, value in zip(features, mean)},
        "feature_std": {name: float(value) for name, value in zip(features, std)},
        "alpha": float(args.alpha),
        "pairwise_examples": int(len(diff)),
        "rows": int(len(rows)),
        "metrics": metrics,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False))


if __name__ == "__main__":
    main()
