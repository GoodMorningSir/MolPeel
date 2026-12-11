"""Train interval-level rankers from extend-aware candidate rows."""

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


FULL_FEATURE_NAMES = [
    "support_count",
    "unique_extend_count",
    "top_score",
    "second_score",
    "top2_mean",
    "top4_mean",
    "mean_score",
    "score_gap",
    "score_std",
    "singleton",
    "min_err",
    "mean_err",
    "max_hit_count",
    "mean_hit_count",
    "max_matched_peak_count",
    "mean_matched_peak_count",
    "min_missing_matched_count",
    "mean_missing_matched_count",
    "max_one_support",
    "mean_one_support",
    "min_zero_support",
    "mean_zero_support",
    "max_start_votes",
    "mean_start_votes",
    "max_interval_votes",
    "mean_interval_votes",
    "min_interval_vote_err",
    "mean_interval_vote_err",
    "best_extend_rank",
    "mean_extend_rank",
    "best_extend_percentile",
    "mean_extend_percentile",
    "mean_peak_count",
    "mean_residual_energy",
    "mean_residual_roughness",
    "interval",
]

COMPACT_FEATURE_NAMES = [
    "support_count",
    "unique_extend_count",
    "top4_mean",
    "second_score",
    "score_gap",
    "max_hit_count",
    "mean_hit_count",
    "max_matched_peak_count",
    "min_err",
    "mean_interval_vote_err",
    "best_extend_percentile",
]

COMPACT_V2_FEATURE_NAMES = [
    "support_count_norm",
    "unique_extend_ratio",
    "search_start_support_count",
    "search_start_support_ratio",
    "best_extend_percentile",
    "mean_extend_percentile",
    "max_hit_fraction",
    "mean_hit_fraction",
    "max_matched_fraction",
    "mean_matched_fraction",
    "min_missing_fraction",
    "min_fit_err_norm",
    "mean_interval_vote_err_norm",
    "max_one_minus_zero",
    "mean_one_minus_zero",
    "top1_dominance",
    "score_std",
]

COMPACT_V3_FEATURE_NAMES = [
    "support_log_cap",
    "unique_extend_log_cap",
    "search_start_support_log_cap",
    "top4_mean",
    "second_score",
    "score_gap_cap",
    "score_std_cap",
    "max_hit_count_cap",
    "mean_hit_count_cap",
    "max_matched_peak_count_cap",
    "mean_matched_peak_count_cap",
    "missing_quality",
    "fit_quality_best",
    "fit_quality_mean",
    "vote_quality_best",
    "vote_quality_mean",
    "max_one_minus_zero",
    "mean_one_minus_zero",
    "best_extend_quality",
    "mean_extend_quality",
    "not_singleton",
]

COMPACT_V4_SIGNAL_FEATURE_NAMES = [
    "top4_mean",
    "second_score",
    "max_one_minus_zero",
    "max_matched_peak_count_cap",
    "missing_quality",
    "unique_extend_log_cap",
    "best_extend_quality",
]

FEATURE_SETS = {
    "full": FULL_FEATURE_NAMES,
    "compact": COMPACT_FEATURE_NAMES,
    "compact_v2": COMPACT_V2_FEATURE_NAMES,
    "compact_v3": COMPACT_V3_FEATURE_NAMES,
    "compact_v4_signal": COMPACT_V4_SIGNAL_FEATURE_NAMES,
}


def safe_float(value, default=0.0):
    try:
        out = float(value)
        return out if math.isfinite(out) else default
    except Exception:
        return default


def safe_int(value, default=0):
    try:
        return int(round(float(value)))
    except Exception:
        return default


def read_candidate_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def mean(values):
    values = list(values)
    return float(np.mean(values)) if values else 0.0


def std(values):
    values = list(values)
    return float(np.std(values)) if values else 0.0


def top_mean(values, k):
    values = sorted((float(value) for value in values), reverse=True)
    if not values:
        return 0.0
    return float(np.mean(values[: max(1, int(k))]))


def group_id_for_row(row, group_level):
    if group_level == "search_start":
        return row["event_id"]
    if group_level == "trigger":
        seed = str(row.get("seed", ""))
        trigger_t = str(row.get("trigger_t", ""))
        true_interval = str(row.get("true_interval", ""))
        return f"{seed}:trigger:{trigger_t}:true:{true_interval}"
    raise ValueError(f"unknown group_level={group_level}")


def aggregate_interval_rows(candidate_rows, group_level="search_start"):
    group_search_counts = {}
    group_extend_counts = {}
    group_row_counts = {}
    for row in candidate_rows:
        event_id = group_id_for_row(row, group_level)
        group_search_counts.setdefault(event_id, set()).add(
            safe_int(row.get("search_start"))
        )
        group_extend_counts.setdefault(event_id, set()).add(
            safe_int(row.get("extend_rank"))
        )
        group_row_counts[event_id] = group_row_counts.get(event_id, 0) + 1

    by_group = {}
    for row in candidate_rows:
        event_id = group_id_for_row(row, group_level)
        interval = safe_int(row["interval"])
        by_group.setdefault((event_id, interval), []).append(row)

    interval_rows = []
    for (event_id, interval), rows in sorted(by_group.items()):
        first = rows[0]
        scores = [safe_float(row.get("candidate_score")) for row in rows]
        sorted_scores = sorted(scores, reverse=True)
        second_score = sorted_scores[1] if len(sorted_scores) > 1 else sorted_scores[0]
        extend_ranks = [safe_float(row.get("extend_rank"), 1.0) for row in rows]
        extend_count = max(safe_float(row.get("extend_count"), 1.0) for row in rows)
        extend_percentiles = [
            (rank - 1.0) / max(extend_count - 1.0, 1.0)
            for rank in extend_ranks
        ]
        n_peak = max(
            1.0,
            max(
                safe_float(row.get("hit_count"), 0.0)
                + safe_float(row.get("missing_matched_count"), 0.0)
                for row in rows
            ),
        )
        hit_fractions = [
            safe_float(row.get("hit_count"), 0.0) / n_peak
            for row in rows
        ]
        matched_fractions = [
            safe_float(row.get("matched_peak_count"), 0.0) / n_peak
            for row in rows
        ]
        missing_fractions = [
            safe_float(row.get("missing_matched_count"), 0.0) / n_peak
            for row in rows
        ]
        fit_err_norms = [
            safe_float(row.get("err"), 0.0) / max(float(interval), 1.0)
            for row in rows
        ]
        vote_err_norms = [
            safe_float(row.get("interval_vote_err"), 0.0)
            / max(float(interval), 1.0)
            for row in rows
        ]
        one_minus_zero_values = [
            safe_float(row.get("one_support"), 0.0)
            - safe_float(row.get("zero_support"), 0.0)
            for row in rows
        ]
        missing_counts = [
            safe_float(row.get("missing_matched_count"), 0.0)
            for row in rows
        ]
        group_search_count = max(
            1,
            len(group_search_counts.get(event_id, set())),
        )
        group_extend_count = max(
            1,
            len(group_extend_counts.get(event_id, set())),
        )
        interval_search_count = len(
            {safe_int(row.get("search_start")) for row in rows}
        )
        unique_extend_count = len(
            {safe_int(row.get("extend_rank")) for row in rows}
        )

        features = {
            "support_count": float(len(rows)),
            "unique_extend_count": float(unique_extend_count),
            "top_score": float(sorted_scores[0]),
            "second_score": float(second_score),
            "top2_mean": top_mean(scores, 2),
            "top4_mean": top_mean(scores, 4),
            "mean_score": mean(scores),
            "score_gap": float(sorted_scores[0] - second_score),
            "score_std": std(scores),
            "singleton": 1.0 if len(rows) == 1 else 0.0,
            "min_err": min(safe_float(row.get("err"), 0.0) for row in rows),
            "mean_err": mean(safe_float(row.get("err"), 0.0) for row in rows),
            "max_hit_count": max(safe_float(row.get("hit_count"), 0.0) for row in rows),
            "mean_hit_count": mean(safe_float(row.get("hit_count"), 0.0) for row in rows),
            "max_matched_peak_count": max(
                safe_float(row.get("matched_peak_count"), 0.0) for row in rows
            ),
            "mean_matched_peak_count": mean(
                safe_float(row.get("matched_peak_count"), 0.0) for row in rows
            ),
            "min_missing_matched_count": min(
                safe_float(row.get("missing_matched_count"), 0.0) for row in rows
            ),
            "mean_missing_matched_count": mean(
                safe_float(row.get("missing_matched_count"), 0.0) for row in rows
            ),
            "max_one_support": max(
                safe_float(row.get("one_support"), 0.0) for row in rows
            ),
            "mean_one_support": mean(
                safe_float(row.get("one_support"), 0.0) for row in rows
            ),
            "min_zero_support": min(
                safe_float(row.get("zero_support"), 0.0) for row in rows
            ),
            "mean_zero_support": mean(
                safe_float(row.get("zero_support"), 0.0) for row in rows
            ),
            "max_start_votes": max(
                safe_float(row.get("start_votes"), 0.0) for row in rows
            ),
            "mean_start_votes": mean(
                safe_float(row.get("start_votes"), 0.0) for row in rows
            ),
            "max_interval_votes": max(
                safe_float(row.get("interval_votes"), 0.0) for row in rows
            ),
            "mean_interval_votes": mean(
                safe_float(row.get("interval_votes"), 0.0) for row in rows
            ),
            "min_interval_vote_err": min(
                safe_float(row.get("interval_vote_err"), 0.0) for row in rows
            ),
            "mean_interval_vote_err": mean(
                safe_float(row.get("interval_vote_err"), 0.0) for row in rows
            ),
            "best_extend_rank": min(extend_ranks),
            "mean_extend_rank": mean(extend_ranks),
            "best_extend_percentile": min(extend_percentiles),
            "mean_extend_percentile": mean(extend_percentiles),
            "mean_peak_count": mean(
                safe_float(row.get("peak_count"), 0.0) for row in rows
            ),
            "mean_residual_energy": mean(
                safe_float(row.get("residual_energy"), 0.0) for row in rows
            ),
            "mean_residual_roughness": mean(
                safe_float(row.get("residual_roughness"), 0.0) for row in rows
            ),
            "interval": float(interval),
            "support_count_norm": float(len(rows))
            / max(float(group_row_counts.get(event_id, len(rows))), 1.0),
            "unique_extend_ratio": float(unique_extend_count)
            / max(float(group_extend_count), 1.0),
            "search_start_support_count": float(interval_search_count),
            "search_start_support_ratio": float(interval_search_count)
            / max(float(group_search_count), 1.0),
            "max_hit_fraction": max(hit_fractions),
            "mean_hit_fraction": mean(hit_fractions),
            "max_matched_fraction": max(matched_fractions),
            "mean_matched_fraction": mean(matched_fractions),
            "min_missing_fraction": min(missing_fractions),
            "min_fit_err_norm": min(fit_err_norms),
            "mean_interval_vote_err_norm": mean(vote_err_norms),
            "max_one_minus_zero": max(one_minus_zero_values),
            "mean_one_minus_zero": mean(one_minus_zero_values),
            "top1_dominance": float(sorted_scores[0] - second_score),
            "support_log_cap": min(math.log1p(float(len(rows))), math.log1p(8.0)),
            "unique_extend_log_cap": min(
                math.log1p(float(unique_extend_count)),
                math.log1p(8.0),
            ),
            "search_start_support_log_cap": min(
                math.log1p(float(interval_search_count)),
                math.log1p(4.0),
            ),
            "score_gap_cap": max(
                -8.0,
                min(8.0, float(sorted_scores[0] - second_score)),
            ),
            "score_std_cap": min(std(scores), 8.0),
            "max_hit_count_cap": min(
                max(safe_float(row.get("hit_count"), 0.0) for row in rows),
                8.0,
            ),
            "mean_hit_count_cap": min(
                mean(safe_float(row.get("hit_count"), 0.0) for row in rows),
                8.0,
            ),
            "max_matched_peak_count_cap": min(
                max(safe_float(row.get("matched_peak_count"), 0.0) for row in rows),
                8.0,
            ),
            "mean_matched_peak_count_cap": min(
                mean(safe_float(row.get("matched_peak_count"), 0.0) for row in rows),
                8.0,
            ),
            "missing_quality": 1.0 / (1.0 + min(missing_counts or [0.0])),
            "fit_quality_best": max(
                1.0 / (1.0 + max(value, 0.0)) for value in fit_err_norms
            ),
            "fit_quality_mean": mean(
                1.0 / (1.0 + max(value, 0.0)) for value in fit_err_norms
            ),
            "vote_quality_best": max(
                1.0 / (1.0 + max(value, 0.0)) for value in vote_err_norms
            ),
            "vote_quality_mean": mean(
                1.0 / (1.0 + max(value, 0.0)) for value in vote_err_norms
            ),
            "best_extend_quality": 1.0 - min(extend_percentiles),
            "mean_extend_quality": 1.0 - mean(extend_percentiles),
            "not_singleton": 0.0 if len(rows) == 1 else 1.0,
        }
        interval_rows.append(
            {
                "event_id": event_id,
                "seed": safe_int(first.get("seed")),
                "search_start": safe_int(first.get("search_start")),
                "trigger_t": safe_int(first.get("trigger_t")),
                "true_interval": safe_int(first.get("true_interval")),
                "interval": interval,
                "is_true_interval": int(
                    interval == safe_int(first.get("true_interval"))
                ),
                **features,
            }
        )
    return interval_rows


def write_interval_rows(path, rows, feature_names):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "event_id",
        "seed",
        "search_start",
        "trigger_t",
        "true_interval",
        "interval",
        "is_true_interval",
        *feature_names,
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def matrix(rows, feature_names):
    X = np.asarray(
        [[safe_float(row.get(name), 0.0) for name in feature_names] for row in rows],
        dtype=float,
    )
    if X.size == 0:
        return X
    finite = X[np.isfinite(X)]
    if finite.size:
        lo = float(np.percentile(finite, 1))
        hi = float(np.percentile(finite, 99))
    else:
        lo = hi = 0.0
    span = max(hi - lo, 1.0)
    return np.nan_to_num(X, nan=0.0, posinf=hi + span, neginf=lo - span)


def labels(rows):
    return np.asarray([safe_int(row["is_true_interval"]) for row in rows], dtype=int)


def standardize_train(X):
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std[std < 1e-9] = 1.0
    return mean, std


def apply_standardize(X, mean, std):
    return (X - mean) / std


def group_metrics(rows, scores):
    by_event = {}
    for row, score in zip(rows, scores):
        payload = dict(row)
        payload["_score"] = float(score)
        by_event.setdefault(row["event_id"], []).append(payload)

    ranks = []
    per_event = {}
    for event_id, event_rows in sorted(by_event.items()):
        true_interval = safe_int(event_rows[0]["true_interval"])
        ranked = sorted(
            event_rows,
            key=lambda row: (-float(row["_score"]), safe_int(row["interval"])),
        )
        rank = next(
            (
                index
                for index, row in enumerate(ranked, start=1)
                if safe_int(row["interval"]) == true_interval
            ),
            len(ranked) + 1,
        )
        ranks.append(rank)
        per_event[event_id] = {
            "seed": safe_int(event_rows[0]["seed"]),
            "search_start": safe_int(event_rows[0]["search_start"]),
            "true_interval": true_interval,
            "rank": rank,
            "top_intervals": [
                {
                    "interval": safe_int(row["interval"]),
                    "score": float(row["_score"]),
                    "support_count": safe_float(row.get("support_count")),
                    "top_score": safe_float(row.get("top_score")),
                }
                for row in ranked[:8]
            ],
        }

    ranks_arr = np.asarray(ranks, dtype=float)
    if len(ranks_arr) == 0:
        return {
            "event_count": 0,
            "top1": 0.0,
            "top2": 0.0,
            "top3": 0.0,
            "mean_rank": float("inf"),
            "max_rank": 0,
            "per_event": {},
        }
    return {
        "event_count": int(len(ranks_arr)),
        "top1": float(np.mean(ranks_arr == 1)),
        "top2": float(np.mean(ranks_arr <= 2)),
        "top3": float(np.mean(ranks_arr <= 3)),
        "mean_rank": float(np.mean(ranks_arr)),
        "max_rank": int(np.max(ranks_arr)),
        "per_event": per_event,
    }


def baseline_scores(rows, name):
    if name == "top_score":
        return np.asarray([safe_float(row["top_score"]) for row in rows])
    if name == "top4_mean_count":
        return np.asarray(
            [
                safe_float(row["top4_mean"])
                + 0.35 * math.log1p(safe_float(row["support_count"]))
                + 0.15 * safe_float(row["second_score"])
                - 0.75 * safe_float(row["singleton"])
                for row in rows
            ],
            dtype=float,
        )
    raise ValueError(name)


def fit_pointwise_logistic(X, y):
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(
        class_weight="balanced",
        C=10.0,
        max_iter=10000,
        random_state=12345,
    )
    model.fit(X, y)
    return model


def fit_ridge(X, y):
    from sklearn.linear_model import Ridge

    model = Ridge(alpha=1.0, random_state=12345)
    model.fit(X, y.astype(float))
    return model


def fit_pairwise_logistic(X, y, events, max_pairs_per_event=2000):
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(12345)
    pairs_X = []
    pairs_y = []
    by_event = {}
    for idx, event_id in enumerate(events):
        by_event.setdefault(event_id, []).append(idx)

    for indices in by_event.values():
        pos = [idx for idx in indices if y[idx] == 1]
        neg = [idx for idx in indices if y[idx] == 0]
        if not pos or not neg:
            continue
        all_pairs = [(p, n) for p in pos for n in neg]
        if len(all_pairs) > max_pairs_per_event:
            keep = rng.choice(len(all_pairs), size=max_pairs_per_event, replace=False)
            all_pairs = [all_pairs[int(idx)] for idx in keep]
        for p, n in all_pairs:
            diff = X[p] - X[n]
            pairs_X.append(diff)
            pairs_y.append(1)
            pairs_X.append(-diff)
            pairs_y.append(0)

    if not pairs_X:
        return None
    model = LogisticRegression(
        class_weight="balanced",
        C=10.0,
        max_iter=10000,
        random_state=12345,
    )
    model.fit(np.asarray(pairs_X), np.asarray(pairs_y))
    return model


def model_scores(method, model, X):
    if method == "pointwise_logistic":
        return model.predict_proba(X)[:, 1]
    if method == "ridge":
        return model.predict(X)
    if method == "pairwise_logistic":
        return X @ model.coef_[0]
    raise ValueError(method)


def train_model(method, X, y, events):
    if len(set(y.tolist())) < 2:
        return None
    if method == "pointwise_logistic":
        return fit_pointwise_logistic(X, y)
    if method == "ridge":
        return fit_ridge(X, y)
    if method == "pairwise_logistic":
        return fit_pairwise_logistic(X, y, events)
    raise ValueError(method)


def leave_one_event_out(rows, methods, feature_names):
    events = np.asarray([row["event_id"] for row in rows])
    unique_events = sorted(set(events.tolist()))
    X_all = matrix(rows, feature_names)
    y_all = labels(rows)
    scores_by_method = {
        "baseline_top_score": baseline_scores(rows, "top_score"),
        "baseline_top4_mean_count": baseline_scores(rows, "top4_mean_count"),
    }
    for method in methods:
        scores_by_method[method] = np.full(len(rows), -1e9, dtype=float)

    for event_id in unique_events:
        train_mask = events != event_id
        test_mask = events == event_id
        if not np.any(train_mask) or not np.any(test_mask):
            continue
        mean, std = standardize_train(X_all[train_mask])
        X_train = apply_standardize(X_all[train_mask], mean, std)
        X_test = apply_standardize(X_all[test_mask], mean, std)
        y_train = y_all[train_mask]
        train_events = events[train_mask]
        for method in methods:
            model = train_model(method, X_train, y_train, train_events)
            if model is None:
                continue
            scores_by_method[method][test_mask] = model_scores(method, model, X_test)

    return {
        method: group_metrics(rows, scores)
        for method, scores in scores_by_method.items()
    }


def full_train(rows, methods, feature_names):
    X = matrix(rows, feature_names)
    y = labels(rows)
    events = np.asarray([row["event_id"] for row in rows])
    mean, std = standardize_train(X)
    Xs = apply_standardize(X, mean, std)

    result = {
        "standardization": {
            "feature_mean": {
                name: float(value) for name, value in zip(feature_names, mean)
            },
            "feature_std": {
                name: float(value) for name, value in zip(feature_names, std)
            },
        },
        "models": {},
    }
    for method in methods:
        model = train_model(method, Xs, y, events)
        if model is None:
            continue
        scores = model_scores(method, model, Xs)
        payload = {"same_set_metrics": group_metrics(rows, scores)}
        if method in ("pointwise_logistic", "pairwise_logistic") and hasattr(
            model,
            "coef_",
        ):
            coef = model.coef_[0]
            payload["standardized_weights"] = {
                name: float(value) for name, value in zip(feature_names, coef)
            }
            raw_weights = coef / std
            intercept = float(getattr(model, "intercept_", np.asarray([0.0]))[0])
            raw_intercept = intercept - float(np.sum(mean * raw_weights))
            payload["raw_linear"] = {
                "intercept": raw_intercept,
                "weights": {
                    name: float(value)
                    for name, value in zip(feature_names, raw_weights)
                },
            }
        if method == "ridge":
            coef = model.coef_
            payload["standardized_weights"] = {
                name: float(value) for name, value in zip(feature_names, coef)
            }
            raw_weights = coef / std
            raw_intercept = float(model.intercept_) - float(np.sum(mean * raw_weights))
            payload["raw_linear"] = {
                "intercept": raw_intercept,
                "weights": {
                    name: float(value)
                    for name, value in zip(feature_names, raw_weights)
                },
            }
        result["models"][method] = payload
    return result


def candidate_recall(rows):
    by_event = {}
    for row in rows:
        by_event.setdefault(row["event_id"], []).append(row)
    present = 0
    per_event = {}
    for event_id, event_rows in sorted(by_event.items()):
        true_interval = safe_int(event_rows[0]["true_interval"])
        intervals = sorted({safe_int(row["interval"]) for row in event_rows})
        has_true = true_interval in intervals
        present += int(has_true)
        per_event[event_id] = {
            "true_interval": true_interval,
            "candidate_has_true": has_true,
            "intervals": intervals,
        }
    total = len(by_event)
    return {
        "candidate_recall": 0.0 if total == 0 else present / total,
        "present": present,
        "total": total,
        "per_event": per_event,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-rows",
        default="train/interval_ranker_training/interval_ranker_candidate_rows.csv",
    )
    parser.add_argument(
        "--out-dir",
        default="train/interval_ranker_training",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["pointwise_logistic", "pairwise_logistic", "ridge"],
        choices=["pointwise_logistic", "pairwise_logistic", "ridge"],
    )
    parser.add_argument(
        "--feature-set",
        default="compact",
        choices=sorted(FEATURE_SETS),
    )
    parser.add_argument(
        "--group-level",
        default="trigger",
        choices=["search_start", "trigger"],
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    feature_names = FEATURE_SETS[args.feature_set]
    candidate_rows = read_candidate_rows(args.input_rows)
    rows = aggregate_interval_rows(candidate_rows, group_level=args.group_level)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"{args.group_level}_{args.feature_set}"
    interval_rows_path = out_dir / f"interval_ranker_interval_rows_{suffix}.csv"
    write_interval_rows(interval_rows_path, rows, feature_names)

    loo = leave_one_event_out(rows, args.methods, feature_names)
    trained = full_train(rows, args.methods, feature_names)
    result = {
        "input_rows": args.input_rows,
        "interval_rows": str(interval_rows_path),
        "candidate_row_count": len(candidate_rows),
        "interval_row_count": len(rows),
        "event_count": len({row["event_id"] for row in rows}),
        "group_level": args.group_level,
        "feature_set": args.feature_set,
        "feature_names": feature_names,
        "candidate_recall": candidate_recall(rows),
        "leave_one_event_out": loo,
        "full_train": trained,
    }
    result_path = out_dir / f"interval_ranker_config_{suffix}.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"interval_rows={interval_rows_path}")
    print(f"result={result_path}")
    print(f"interval_row_count={len(rows)}")
    print(f"event_count={result['event_count']}")
    print(f"group_level={args.group_level}")
    print(f"feature_set={args.feature_set}")
    print(f"candidate_recall={json.dumps(result['candidate_recall'], ensure_ascii=False)}")
    for method, metrics in loo.items():
        print(
            f"loo[{method}]: top1={metrics['top1']:.3f}, "
            f"top3={metrics['top3']:.3f}, mean_rank={metrics['mean_rank']:.3f}, "
            f"max_rank={metrics['max_rank']}"
        )


if __name__ == "__main__":
    main()
