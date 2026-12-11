"""Train the pre-extension onset-start scoring formula offline.

Labels are geometric by design for this stage: a start is better when it is
closer to the true effective start.  This tunes the initial onset formula only;
final candidate choice is trained separately from candidate outcomes.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


FEATURES = [
    "log_onset_contrast",
    "log_post_energy",
    "log_pre_energy",
    "distance_intervals",
]


def _rel(path: Path) -> str:
    path = Path(path)
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except Exception:
        return str(path)


def _safe_float(value, default=0.0):
    try:
        value = float(value)
    except Exception:
        return default
    return value if np.isfinite(value) else default


def _load_index(path: Path):
    with path.open(newline="", encoding="utf-8") as csvfile:
        return [row for row in csv.DictReader(csvfile) if row.get("status") == "captured"]


def _scan_npz(npz_path: Path, radius_intervals: float):
    data = np.load(npz_path)
    residual = np.asarray(data["residual"], dtype=float)
    positive = np.maximum(residual, 0.0)
    trigger = int(data["trigger_t"][0])
    true_start = int(data["true_start"][0])
    interval_scale = max(1, int(data["interval_scale"][0]))
    preamble_len = max(1, int(data["preamble_len"][0]))
    scan_low = max(0, trigger - int(round(interval_scale * preamble_len)))
    scan_high = min(
        len(positive) - 1,
        trigger + int(round(interval_scale * float(radius_intervals))),
    )
    onset_window = max(3, interval_scale // 2)
    rows = []
    eps = 1e-12
    for start in range(scan_low, scan_high + 1):
        pre = positive[max(0, start - onset_window):start]
        post = positive[start:min(len(positive), start + onset_window)]
        if len(post) == 0:
            continue
        pre_energy = float(np.sqrt(np.mean(pre * pre))) if len(pre) else 0.0
        post_energy = float(np.sqrt(np.mean(post * post)))
        onset_contrast = post_energy / max(pre_energy, eps)
        distance = abs(float(start) - float(trigger)) / float(interval_scale)
        start_error = abs(int(start) - int(true_start))
        rows.append({
            "start": int(start),
            "true_start": true_start,
            "trigger_t": trigger,
            "interval_scale": interval_scale,
            "start_error": float(start_error),
            "target": -float(start_error) / float(interval_scale),
            "log_onset_contrast": math.log1p(max(onset_contrast, 0.0)),
            "log_post_energy": math.log1p(max(post_energy, 0.0)),
            "log_pre_energy": math.log1p(max(pre_energy, 0.0)),
            "distance_intervals": float(distance),
        })
    return rows


def _standardize(x):
    mean = np.mean(x, axis=0)
    std = np.std(x, axis=0)
    std[std < 1e-12] = 1.0
    return (x - mean) / std, mean, std


def _ridge_fit(rows, alpha):
    x = np.asarray([[row[name] for name in FEATURES] for row in rows], dtype=float)
    y = np.asarray([row["target"] for row in rows], dtype=float)
    xz, mean, std = _standardize(x)
    design = np.column_stack([np.ones(len(xz)), xz])
    reg = np.eye(design.shape[1]) * float(alpha)
    reg[0, 0] = 0.0
    coef = np.linalg.solve(design.T @ design + reg, design.T @ y)
    pred = design @ coef
    return coef, mean, std, pred


def _evaluate(rows, scores):
    grouped = {}
    for row, score in zip(rows, scores):
        grouped.setdefault(row["event_id"], []).append((float(score), row))
    top1 = 0
    total = 0
    abs_errors = []
    for items in grouped.values():
        total += 1
        best = max(items, key=lambda item: item[0])[1]
        abs_errors.append(float(best["start_error"]))
        if best["start_error"] <= max(1.0, best["interval_scale"] / 2.0):
            top1 += 1
    return {
        "events": total,
        "top1_within_half_interval": 0.0 if total == 0 else top1 / total,
        "mean_abs_error": float(np.mean(abs_errors)) if abs_errors else float("inf"),
        "median_abs_error": float(np.median(abs_errors)) if abs_errors else float("inf"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--index",
        default=str(PROJECT_ROOT / "train" / "onset_start" / "bank" / "onset_bank_index.csv"),
    )
    parser.add_argument("--out", default=str(PROJECT_ROOT / "train" / "onset_start" / "onset_score_config.json"))
    parser.add_argument("--rows-out", default=str(PROJECT_ROOT / "train" / "onset_start" / "onset_training_rows.csv"))
    parser.add_argument("--radius-intervals", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=1.0)
    args = parser.parse_args()

    index_path = Path(args.index)
    rows = []
    for event_index, item in enumerate(_load_index(index_path)):
        npz_path = PROJECT_ROOT / item["npz_path"]
        event_rows = _scan_npz(npz_path, args.radius_intervals)
        for row in event_rows:
            row["seed"] = int(item["seed"])
            row["event_id"] = f"{item['seed']}:{item.get('target_tx', 4)}:{event_index}"
        rows.extend(event_rows)

    if not rows:
        raise SystemExit(f"No training rows found from {index_path}")

    rows_out = Path(args.rows_out)
    rows_out.parent.mkdir(parents=True, exist_ok=True)
    with rows_out.open("w", newline="", encoding="utf-8") as csvfile:
        fieldnames = ["seed", "event_id", "start", "true_start", "trigger_t", *FEATURES, "start_error", "target"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in fieldnames} for row in rows)

    coef, mean, std, pred = _ridge_fit(rows, args.alpha)
    metrics = _evaluate(rows, pred)
    output = {
        "model": "ridge_standardized",
        "features": FEATURES,
        "intercept": float(coef[0]),
        "weights": {name: float(value) for name, value in zip(FEATURES, coef[1:])},
        "feature_mean": {name: float(value) for name, value in zip(FEATURES, mean)},
        "feature_std": {name: float(value) for name, value in zip(FEATURES, std)},
        "alpha": float(args.alpha),
        "metrics": metrics,
        "rows": len(rows),
        "rows_out": _rel(rows_out),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False))


if __name__ == "__main__":
    main()
