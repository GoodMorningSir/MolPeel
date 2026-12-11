"""Compare lightweight rankers for extend-bit prefiltering.

The prefilter stage must stay cheap: features come only from already-known
channel extension hypotheses and the residual window.  No interval fitting,
template fitting, or new-channel parameters are used here.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_IN = (
    Path(__file__).resolve().parent / "extend_prefilter_training_rows.csv"
)
DEFAULT_OUT = (
    Path(__file__).resolve().parent / "extend_prefilter_model_zoo.json"
)

DEFAULT_FEATURES = [
    "energy_roughness_score",
    "pre_residual_energy",
    "mean_abs_known_corr",
    "max_abs_known_corr",
    "mean_negative_known_corr",
    "max_negative_known_corr",
    "candidate_rank_sum",
]


def _to_float(value, default=0.0):
    try:
        out = float(value)
    except Exception:
        return default
    return out if math.isfinite(out) else default


def _load_rows(path: Path, features: Sequence[str]):
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["_tail_hamming_total"] = _to_float(
            row.get("tail_hamming_total"),
            math.inf,
        )
        row["_tail_exact"] = int(_to_float(row.get("tail_exact"), 0.0))
        row["_baseline_prefilter_rank"] = int(
            _to_float(row.get("baseline_prefilter_rank"), 10**9)
        )
        row["_combination_id"] = int(_to_float(row.get("combination_id"), 0))
        for feature in features:
            row[f"_{feature}"] = _to_float(row.get(feature), 0.0)
    return rows


def _group_rows(rows):
    groups: Dict[str, List[dict]] = {}
    for row in rows:
        groups.setdefault(row["event_id"], []).append(row)
    return groups


def _rank_percentiles(values: Sequence[float]):
    n = len(values)
    if n <= 1:
        return [0.0] * n
    order = sorted(range(n), key=lambda idx: (values[idx], idx))
    ranks = [0.0] * n
    for rank, idx in enumerate(order):
        ranks[idx] = rank / float(n - 1)
    return ranks


def _prepare_features(groups, features: Sequence[str]):
    matrices = {}
    labels = {}
    for event_id, rows in groups.items():
        columns = []
        for feature in features:
            values = [row[f"_{feature}"] for row in rows]
            columns.append(_rank_percentiles(values))
        matrices[event_id] = np.asarray(columns, dtype=float).T

        min_hamming = min(row["_tail_hamming_total"] for row in rows)
        labels[event_id] = {
            "min_hamming": min_hamming,
            "target": np.asarray(
                [
                    1 if row["_tail_hamming_total"] == min_hamming else 0
                    for row in rows
                ],
                dtype=int,
            ),
            "hamming": np.asarray(
                [row["_tail_hamming_total"] for row in rows],
                dtype=float,
            ),
        }
    return matrices, labels


def _event_rank(rows, scores):
    ranked = sorted(
        range(len(rows)),
        key=lambda idx: (float(scores[idx]), rows[idx]["_combination_id"]),
    )
    rank_by_idx = {idx: rank for rank, idx in enumerate(ranked, start=1)}
    min_hamming = min(row["_tail_hamming_total"] for row in rows)
    min_indices = [
        idx for idx, row in enumerate(rows)
        if row["_tail_hamming_total"] == min_hamming
    ]
    exact_indices = [
        idx for idx, row in enumerate(rows)
        if row["_tail_exact"] == 1
    ]
    return {
        "target_rank": min(rank_by_idx[idx] for idx in min_indices),
        "exact_rank": (
            min(rank_by_idx[idx] for idx in exact_indices)
            if exact_indices
            else len(rows) + 1
        ),
        "has_exact": bool(exact_indices),
        "min_hamming": float(min_hamming),
    }


def _summarize(event_metrics):
    ranks = [metric["target_rank"] for metric in event_metrics.values()]
    exact_ranks = [metric["exact_rank"] for metric in event_metrics.values()]
    count = max(len(ranks), 1)
    return {
        "event_count": len(ranks),
        "top128_recall": sum(rank <= 128 for rank in ranks) / count,
        "top64_recall": sum(rank <= 64 for rank in ranks) / count,
        "top32_recall": sum(rank <= 32 for rank in ranks) / count,
        "top16_recall": sum(rank <= 16 for rank in ranks) / count,
        "top8_recall": sum(rank <= 8 for rank in ranks) / count,
        "top1_recall": sum(rank <= 1 for rank in ranks) / count,
        "mean_rank": float(np.mean(ranks)) if ranks else math.inf,
        "median_rank": float(np.median(ranks)) if ranks else math.inf,
        "max_rank": int(max(ranks)) if ranks else 0,
        "exact_event_coverage": (
            sum(metric["has_exact"] for metric in event_metrics.values()) / count
        ),
        "exact_top128_recall": sum(rank <= 128 for rank in exact_ranks) / count,
        "per_event": event_metrics,
    }


def _metrics_from_scores(groups, scores_by_event):
    event_metrics = {
        event_id: _event_rank(groups[event_id], scores)
        for event_id, scores in scores_by_event.items()
    }
    return _summarize(event_metrics)


def _objective(metrics):
    return (
        metrics["top128_recall"],
        metrics["top64_recall"],
        metrics["top32_recall"],
        metrics["top16_recall"],
        metrics["top8_recall"],
        -metrics["mean_rank"],
        -metrics["max_rank"],
    )


def _baseline_scores(groups):
    scores = {}
    for event_id, rows in groups.items():
        scores[event_id] = np.asarray(
            [row["_baseline_prefilter_rank"] for row in rows],
            dtype=float,
        )
    return scores


def _single_feature_scores(matrices, feature_index):
    return {
        event_id: matrix[:, feature_index]
        for event_id, matrix in matrices.items()
    }


def _grid_scores(matrices, train_events, values, verbose=False):
    feature_count = next(iter(matrices.values())).shape[1]
    best_weights = None
    best_metrics = None
    train_groups = {event_id: GROUPS[event_id] for event_id in train_events}
    total = len(values) ** feature_count - 1
    evaluated = 0
    for weights in itertools.product(values, repeat=feature_count):
        if not any(weight > 0 for weight in weights):
            continue
        evaluated += 1
        weights_arr = np.asarray(weights, dtype=float)
        scores = {
            event_id: matrices[event_id] @ weights_arr
            for event_id in train_events
        }
        metrics = _metrics_from_scores(train_groups, scores)
        if best_metrics is None or _objective(metrics) > _objective(best_metrics):
            best_metrics = metrics
            best_weights = weights_arr
            if verbose:
                print(
                    "[zoo:grid] new best "
                    f"{evaluated}/{total} top128={metrics['top128_recall']:.3f} "
                    f"top32={metrics['top32_recall']:.3f} "
                    f"mean_rank={metrics['mean_rank']:.2f} "
                    f"weights={weights}"
                )
    return best_weights


def _fit_pointwise_logistic(matrices, labels, train_events):
    x_parts = []
    y_parts = []
    weights = []
    for event_id in train_events:
        x = matrices[event_id]
        y = labels[event_id]["target"]
        x_parts.append(x)
        y_parts.append(y)
        pos_count = max(int(np.sum(y)), 1)
        neg_count = max(len(y) - pos_count, 1)
        weights.append(np.where(y == 1, neg_count / pos_count, 1.0))
    x_train = np.vstack(x_parts)
    y_train = np.concatenate(y_parts)
    sample_weight = np.concatenate(weights)
    if len(np.unique(y_train)) < 2:
        return None
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, solver="lbfgs"),
    )
    model.fit(x_train, y_train, logisticregression__sample_weight=sample_weight)
    return model


def _fit_pairwise_logistic(matrices, labels, train_events, max_pairs_per_event):
    pair_x = []
    pair_y = []
    rng = np.random.default_rng(0)
    for event_id in train_events:
        x = matrices[event_id]
        y = labels[event_id]["target"]
        pos_indices = np.flatnonzero(y == 1)
        neg_indices = np.flatnonzero(y == 0)
        if len(pos_indices) == 0 or len(neg_indices) == 0:
            continue
        if len(neg_indices) > max_pairs_per_event:
            neg_indices = rng.choice(neg_indices, size=max_pairs_per_event, replace=False)
        per_event = []
        for pos_idx in pos_indices:
            for neg_idx in neg_indices:
                per_event.append((pos_idx, neg_idx))
        if len(per_event) > max_pairs_per_event:
            chosen = rng.choice(len(per_event), size=max_pairs_per_event, replace=False)
            per_event = [per_event[idx] for idx in chosen]
        for pos_idx, neg_idx in per_event:
            # The negative candidate should have a larger cost than the
            # positive candidate: w dot (x_neg - x_pos) > 0.
            diff = x[neg_idx] - x[pos_idx]
            pair_x.append(diff)
            pair_y.append(1)
            pair_x.append(-diff)
            pair_y.append(0)
    if not pair_x or len(set(pair_y)) < 2:
        return None
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, solver="lbfgs"),
    )
    model.fit(np.asarray(pair_x, dtype=float), np.asarray(pair_y, dtype=int))
    scaler = model.named_steps["standardscaler"]
    clf = model.named_steps["logisticregression"]
    coef = clf.coef_[0] / scaler.scale_
    return coef


def _fit_ridge(matrices, labels, train_events, alpha):
    x = np.vstack([matrices[event_id] for event_id in train_events])
    y = np.concatenate([labels[event_id]["hamming"] for event_id in train_events])
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    model.fit(x, y)
    return model


def _score_model(method, model, matrices, event_ids):
    if method == "linear_weights":
        return {event_id: matrices[event_id] @ model for event_id in event_ids}
    if method == "pointwise_logistic":
        return {
            event_id: -model.decision_function(matrices[event_id])
            for event_id in event_ids
        }
    if method == "pairwise_logistic":
        return {event_id: matrices[event_id] @ model for event_id in event_ids}
    if method == "ridge":
        return {event_id: model.predict(matrices[event_id]) for event_id in event_ids}
    raise ValueError(f"unknown method: {method}")


def _leave_one_out(method, matrices, labels, groups, args):
    scores = {}
    event_ids = list(groups)
    for held_out in event_ids:
        train_events = [event_id for event_id in event_ids if event_id != held_out]
        if method == "grid_linear":
            model = _grid_scores(
                matrices,
                train_events,
                args.grid_values,
                verbose=False,
            )
            scored = _score_model("linear_weights", model, matrices, [held_out])
        elif method == "pointwise_logistic":
            model = _fit_pointwise_logistic(matrices, labels, train_events)
            if model is None:
                scored = {held_out: np.zeros(len(groups[held_out]))}
            else:
                scored = _score_model(method, model, matrices, [held_out])
        elif method == "pairwise_logistic":
            model = _fit_pairwise_logistic(
                matrices,
                labels,
                train_events,
                args.max_pairs_per_event,
            )
            if model is None:
                scored = {held_out: np.zeros(len(groups[held_out]))}
            else:
                scored = _score_model(method, model, matrices, [held_out])
        elif method == "ridge":
            model = _fit_ridge(matrices, labels, train_events, args.ridge_alpha)
            scored = _score_model(method, model, matrices, [held_out])
        else:
            raise ValueError(method)
        scores[held_out] = scored[held_out]
    return _metrics_from_scores(groups, scores)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, default=DEFAULT_IN)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--features", nargs="*", default=DEFAULT_FEATURES)
    parser.add_argument(
        "--methods",
        nargs="*",
        default=["pointwise_logistic", "pairwise_logistic", "ridge"],
        choices=["grid_linear", "pointwise_logistic", "pairwise_logistic", "ridge"],
        help="Learning methods to train. Baseline and single-feature summaries are always reported.",
    )
    parser.add_argument("--grid", default="0,0.5,1,2")
    parser.add_argument("--max-pairs-per-event", type=int, default=512)
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def _jsonable_weights(features, weights):
    return {name: float(value) for name, value in zip(features, weights)}


GROUPS = {}


def main():
    args = parse_args()
    args.grid_values = [float(item) for item in args.grid.split(",") if item]
    rows = _load_rows(args.rows, args.features)
    groups = _group_rows(rows)
    global GROUPS
    GROUPS = groups
    matrices, labels = _prepare_features(groups, args.features)
    event_ids = list(groups)

    if args.verbose:
        print(
            "[zoo] start "
            f"rows={len(rows)} events={len(groups)} features={args.features}"
        )

    results = {}
    baseline = _metrics_from_scores(groups, _baseline_scores(groups))
    results["collector_baseline"] = {
        "kind": "baseline_rank_from_csv",
        "train_all": baseline,
    }
    if args.verbose:
        print(
            "[zoo] baseline "
            f"top128={baseline['top128_recall']:.3f} "
            f"top32={baseline['top32_recall']:.3f} "
            f"top8={baseline['top8_recall']:.3f} "
            f"mean_rank={baseline['mean_rank']:.2f} "
            f"max_rank={baseline['max_rank']}"
        )

    for feature_index, feature in enumerate(args.features):
        metrics = _metrics_from_scores(
            groups,
            _single_feature_scores(matrices, feature_index),
        )
        results[f"single:{feature}"] = {
            "kind": "single_feature_percentile_cost",
            "feature": feature,
            "train_all": metrics,
        }
        if args.verbose:
            print(
                f"[zoo] single:{feature} "
                f"top128={metrics['top128_recall']:.3f} "
                f"top32={metrics['top32_recall']:.3f} "
                f"mean_rank={metrics['mean_rank']:.2f}"
            )

    if "grid_linear" in args.methods:
        grid_weights = _grid_scores(
            matrices,
            event_ids,
            args.grid_values,
            verbose=args.verbose,
        )
        grid_scores = _score_model("linear_weights", grid_weights, matrices, event_ids)
        results["grid_linear"] = {
            "kind": "grid_linear_percentile_cost",
            "weights": _jsonable_weights(args.features, grid_weights),
            "train_all": _metrics_from_scores(groups, grid_scores),
            "leave_one_event_out": _leave_one_out(
                "grid_linear",
                matrices,
                labels,
                groups,
                args,
            ),
        }

    if "pointwise_logistic" in args.methods:
        if args.verbose:
            print("[zoo] train pointwise_logistic")
        pointwise = _fit_pointwise_logistic(matrices, labels, event_ids)
        if pointwise is not None:
            results["pointwise_logistic"] = {
                "kind": "classifier_positive_candidate_probability",
                "train_all": _metrics_from_scores(
                    groups,
                    _score_model("pointwise_logistic", pointwise, matrices, event_ids),
                ),
                "leave_one_event_out": _leave_one_out(
                    "pointwise_logistic",
                    matrices,
                    labels,
                    groups,
                    args,
                ),
            }

    if "pairwise_logistic" in args.methods:
        if args.verbose:
            print("[zoo] train pairwise_logistic")
        pairwise = _fit_pairwise_logistic(
            matrices,
            labels,
            event_ids,
            args.max_pairs_per_event,
        )
        if pairwise is not None:
            results["pairwise_logistic"] = {
                "kind": "pairwise_linear_learning_to_rank",
                "weights": _jsonable_weights(args.features, pairwise),
                "train_all": _metrics_from_scores(
                    groups,
                    _score_model("pairwise_logistic", pairwise, matrices, event_ids),
                ),
                "leave_one_event_out": _leave_one_out(
                    "pairwise_logistic",
                    matrices,
                    labels,
                    groups,
                    args,
                ),
            }

    if "ridge" in args.methods:
        if args.verbose:
            print("[zoo] train ridge")
        ridge = _fit_ridge(matrices, labels, event_ids, args.ridge_alpha)
        results["ridge"] = {
            "kind": "regress_tail_hamming",
            "train_all": _metrics_from_scores(
                groups,
                _score_model("ridge", ridge, matrices, event_ids),
            ),
            "leave_one_event_out": _leave_one_out(
                "ridge",
                matrices,
                labels,
                groups,
                args,
            ),
        }

    comparable = {
        name: payload
        for name, payload in results.items()
        if "leave_one_event_out" in payload
    }
    best_name = max(
        comparable,
        key=lambda name: _objective(comparable[name]["leave_one_event_out"]),
    )
    output = {
        "rows_path": str(args.rows),
        "row_count": len(rows),
        "event_count": len(groups),
        "features": args.features,
        "normalization": "per_event_ascending_percentile_cost",
        "grid_values": args.grid_values,
        "max_pairs_per_event": args.max_pairs_per_event,
        "best_by_leave_one_event_out": best_name,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:
        json.dump(output, handle, indent=2, sort_keys=True)

    print(f"[zoo] wrote {args.out}")
    for name, payload in results.items():
        metrics = payload.get("leave_one_event_out") or payload["train_all"]
        print(
            f"[zoo] {name}: "
            f"top128={metrics['top128_recall']:.3f} "
            f"top32={metrics['top32_recall']:.3f} "
            f"top8={metrics['top8_recall']:.3f} "
            f"mean_rank={metrics['mean_rank']:.2f} "
            f"max_rank={metrics['max_rank']}"
        )
    print(f"[zoo] best_by_loo={best_name}")


if __name__ == "__main__":
    main()
