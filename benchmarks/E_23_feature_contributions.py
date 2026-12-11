"""E23. Calculate nonnegative relative feature contributions for four deployed learners.

For each training event, the script compares the ground-truth candidate with
the highest-ranked incorrect candidate.  Feature importance is the mean
absolute feature term in that decision margin:

    importance_j = mean_event |w_j (z_true,j - z_hard-negative,j)|

Importances are normalized to 100% independently for each learner.
"""

from __future__ import annotations

if __name__ == "__main__":
    if __package__:
        from .shared.catalog import run_numbered
    else:
        from shared.catalog import run_numbered

    run_numbered("E23")

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from molpeel.config import Settings

ONSET_CONFIG = (
    Path("train")
    / "training_runs"
    / "onset_start"
    / "onset_score_config.json"
)
ONSET_ROWS = (
    Path("train")
    / "training_runs"
    / "onset_start"
    / "onset_training_rows.csv"
)
EXTEND_CONFIG = (
    Path("train")
    / "training_runs"
    / "extend_prefilter_training"
    / "extend_prefilter_model_zoo.json"
)
EXTEND_ROWS = (
    Path("train")
    / "training_runs"
    / "extend_prefilter_training"
    / "extend_prefilter_training_rows.csv"
)
INTERVAL_CONFIG = (
    Path("benchmarks")
    / "diagnostics"
    / "interval_ranker_training"
    / "interval_ranker_config_trigger_compact.json"
)
INTERVAL_ROWS = (
    Path("benchmarks")
    / "diagnostics"
    / "interval_ranker_training"
    / "interval_ranker_interval_rows_trigger_compact.csv"
)
CANDIDATE_ROWS = (
    Path("train")
    / "candidate_vote"
    / "bank"
    / "candidate_vote_bank.csv"
)


DISPLAY_NAMES = {
    # Names exactly match the Feature column in appendix.tex.
    "log_onset_contrast": "onset_contrast",
    "log_post_energy": "post_energy",
    "log_pre_energy": "pre_energy",
    "distance_intervals": "trigger_distance",
    "energy_roughness_score": "residual_activity",
    "pre_residual_energy": "pretrigger_energy",
    "mean_abs_known_corr": "mean_similarity",
    "max_abs_known_corr": "peak_similarity",
    "mean_negative_known_corr": "mean_anticorrelation",
    "max_negative_known_corr": "peak_anticorrelation",
    "candidate_rank_sum": "rank_sum",
    "support_count": "candidate_support",
    "unique_extend_count": "hypothesis_diversity",
    "top4_mean": "top_score_mean",
    "second_score": "runner_up_score",
    "score_gap": "score_margin",
    "max_hit_count": "maximum_hits",
    "mean_hit_count": "average_hits",
    "max_matched_peak_count": "maximum_matches",
    "min_err": "minimum_error",
    "mean_interval_vote_err": "vote_error",
    "best_extend_percentile": "best_percentile",
    "structural": "prefix_structure",
    "template": "waveform_match",
    "ctpt": "counterfactual_fit",
    "adaptive": "channel_consistency",
    "mse": "residual_gain",
    "causal": "onset_consistency",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def safe_float(value, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def group_by(rows: list[dict], key: str) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[str(row[key])].append(row)
    return dict(grouped)


def normalize_importance(
    learner: str,
    features: list[str],
    weights: np.ndarray,
    event_contributions: list[np.ndarray],
    source: str,
) -> list[dict]:
    if not event_contributions:
        raise ValueError(f"{learner}: no valid true-vs-hard-negative events")
    mean_absolute = np.mean(np.asarray(event_contributions, dtype=float), axis=0)
    total = float(np.sum(mean_absolute))
    if total <= 1e-15:
        percentages = np.full(len(features), 100.0 / max(len(features), 1))
    else:
        percentages = 100.0 * mean_absolute / total
    return [
        {
            "learner": learner,
            "feature": feature,
            "display_name": DISPLAY_NAMES.get(feature, feature.replace("_", " ")),
            "weight": float(weight),
            "mean_absolute_margin_term": float(raw),
            "contribution_percent": float(percent),
            "events": len(event_contributions),
            "source": source,
        }
        for feature, weight, raw, percent in zip(
            features,
            weights,
            mean_absolute,
            percentages,
        )
    ]


def onset_contributions(root: Path) -> list[dict]:
    config = read_json(root / ONSET_CONFIG)
    rows = read_csv(root / ONSET_ROWS)
    features = list(config["features"])
    weights = np.asarray([config["weights"][name] for name in features], dtype=float)
    means = np.asarray([config["feature_mean"][name] for name in features], dtype=float)
    stds = np.asarray([config["feature_std"][name] for name in features], dtype=float)
    intercept = float(config.get("intercept", 0.0))

    contributions = []
    for event_rows in group_by(rows, "event_id").values():
        raw = np.asarray(
            [[safe_float(row.get(name)) for name in features] for row in event_rows],
            dtype=float,
        )
        standardized = (raw - means) / np.maximum(stds, 1e-12)
        scores = intercept + standardized @ weights
        errors = np.asarray(
            [abs(safe_float(row.get("start_error"), math.inf)) for row in event_rows],
            dtype=float,
        )
        best_error = float(np.min(errors))
        positive_mask = np.isclose(errors, best_error)
        negative_mask = ~positive_mask
        if not bool(np.any(negative_mask)):
            continue
        positive_indices = np.flatnonzero(positive_mask)
        positive_index = int(positive_indices[np.argmax(scores[positive_indices])])
        negative_indices = np.flatnonzero(negative_mask)
        negative_index = int(negative_indices[np.argmax(scores[negative_indices])])
        contributions.append(
            np.abs(
                weights
                * (standardized[positive_index] - standardized[negative_index])
            )
        )

    return normalize_importance(
        "onset",
        features,
        weights,
        contributions,
        str(ONSET_CONFIG),
    )


def rank_percentiles(values: np.ndarray) -> np.ndarray:
    """Match the event-wise ascending percentile transform used at runtime."""
    n = len(values)
    if n <= 1:
        return np.zeros(n, dtype=float)
    order = sorted(range(n), key=lambda index: (float(values[index]), index))
    result = np.empty(n, dtype=float)
    for rank, index in enumerate(order):
        result[index] = rank / float(n - 1)
    return result


def extend_contributions(root: Path) -> list[dict]:
    config = read_json(root / EXTEND_CONFIG)
    rows = read_csv(root / EXTEND_ROWS)
    features = list(config["features"])
    model_payload = config["results"].get("pairwise_logistic", {})
    if not model_payload.get("weights"):
        raise ValueError("extend model zoo has no installable pairwise weights")
    weights = np.asarray(
        [model_payload["weights"][name] for name in features],
        dtype=float,
    )

    contributions = []
    for event_rows in group_by(rows, "event_id").values():
        columns = []
        for name in features:
            values = np.asarray(
                [safe_float(row.get(name)) for row in event_rows],
                dtype=float,
            )
            columns.append(rank_percentiles(values))
        matrix = np.asarray(columns, dtype=float).T
        scores = matrix @ weights  # lower cost ranks first
        hamming = np.asarray(
            [safe_float(row.get("tail_hamming_total"), math.inf) for row in event_rows],
            dtype=float,
        )
        positive_mask = np.isclose(hamming, np.min(hamming))
        negative_mask = ~positive_mask
        if not bool(np.any(negative_mask)):
            continue
        positive_indices = np.flatnonzero(positive_mask)
        positive_index = int(positive_indices[np.argmin(scores[positive_indices])])
        negative_indices = np.flatnonzero(negative_mask)
        negative_index = int(negative_indices[np.argmin(scores[negative_indices])])
        contributions.append(
            np.abs(weights * (matrix[negative_index] - matrix[positive_index]))
        )

    return normalize_importance(
        "extend",
        features,
        weights,
        contributions,
        str(EXTEND_CONFIG),
    )


def interval_contributions(root: Path) -> list[dict]:
    config = read_json(root / INTERVAL_CONFIG)
    rows = read_csv(root / INTERVAL_ROWS)
    features = list(config["feature_names"])
    standardization = config["full_train"]["standardization"]
    model = config["full_train"]["models"]["ridge"]
    weights = np.asarray(
        [model["standardized_weights"][name] for name in features],
        dtype=float,
    )
    means = np.asarray(
        [standardization["feature_mean"][name] for name in features],
        dtype=float,
    )
    stds = np.asarray(
        [standardization["feature_std"][name] for name in features],
        dtype=float,
    )

    contributions = []
    for event_rows in group_by(rows, "event_id").values():
        raw = np.asarray(
            [[safe_float(row.get(name)) for name in features] for row in event_rows],
            dtype=float,
        )
        standardized = (raw - means) / np.maximum(stds, 1e-12)
        scores = standardized @ weights
        positive_mask = np.asarray(
            [int(safe_float(row.get("is_true_interval"))) == 1 for row in event_rows],
            dtype=bool,
        )
        negative_mask = ~positive_mask
        if not bool(np.any(positive_mask)) or not bool(np.any(negative_mask)):
            continue
        positive_indices = np.flatnonzero(positive_mask)
        positive_index = int(positive_indices[np.argmax(scores[positive_indices])])
        negative_indices = np.flatnonzero(negative_mask)
        negative_index = int(negative_indices[np.argmax(scores[negative_indices])])
        contributions.append(
            np.abs(
                weights
                * (standardized[positive_index] - standardized[negative_index])
            )
        )

    return normalize_importance(
        "interval",
        features,
        weights,
        contributions,
        str(INTERVAL_CONFIG),
    )


def candidate_vote_contributions(root: Path) -> list[dict]:
    rows = read_csv(root / CANDIDATE_ROWS)
    features = [
        "structural",
        "template",
        "ctpt",
        "adaptive",
        "mse",
        "causal",
    ]
    runtime_weights = Settings.RESIDUAL_VOTE_MODEL_WEIGHTS
    weights = np.asarray(
        [float(runtime_weights.get(name, 0.0)) for name in features],
        dtype=float,
    )
    contributions = []
    for event_rows in group_by(rows, "event_id").values():
        labelled = [
            row
            for row in event_rows
            if math.isfinite(safe_float(row.get("outcome_score"), float("nan")))
        ]
        if len(labelled) < 2:
            continue
        matrix = np.asarray(
            [
                [safe_float(row.get(f"vote_{name}")) for name in features]
                for row in labelled
            ],
            dtype=float,
        )
        scores = matrix @ weights
        outcomes = np.asarray(
            [safe_float(row.get("outcome_score")) for row in labelled],
            dtype=float,
        )
        best_outcome = float(np.max(outcomes))
        positive_mask = np.isclose(outcomes, best_outcome)
        negative_mask = outcomes < best_outcome - 1e-9
        if not bool(np.any(negative_mask)):
            continue
        positive_indices = np.flatnonzero(positive_mask)
        positive_index = int(positive_indices[np.argmax(scores[positive_indices])])
        negative_indices = np.flatnonzero(negative_mask)
        negative_index = int(negative_indices[np.argmax(scores[negative_indices])])
        contributions.append(
            np.abs(weights * (matrix[positive_index] - matrix[negative_index]))
        )

    return normalize_importance(
        "candidate_vote",
        features,
        weights,
        contributions,
        (
            "molpeel/config.py:"
            "RESIDUAL_VOTE_MODEL_WEIGHTS + "
            f"{CANDIDATE_ROWS}"
        ),
    )


def feature_contributions(root, learner=None):
    """Calculate the requested scorer(s) from the labeled event banks in root."""
    scorers = dict(onset=onset_contributions, extension=extend_contributions,
                   interval=interval_contributions, vote=candidate_vote_contributions)
    selected = [scorers[learner]] if learner else scorers.values()
    return [calculate(root) for calculate in selected]
