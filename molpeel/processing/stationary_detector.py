"""Stationary-point detection and channel-estimation utilities.

This module extracts peaks and valleys from preprocessed signals and fits the
receiver-side channel template used by downstream decoding logic.
"""

import numpy as np
import matplotlib.pyplot as plt
from itertools import combinations

from ..mcutils import (
    generate_preamble_bits,
    get_preamble_peak_offsets,
    logger,
)
from ..config import Settings
from ..models import ChanneModel_Rx


class EnergyTimingOnlineScorer:
    """Per-run linear ranker for energy-based timing candidates.

    The scorer never persists learned parameters.  A fresh instance is created
    for each pipeline run, trained from early trusted channels, and then used
    only inside that same run.
    """

    def __init__(self):
        self.feature_names = tuple(Settings.ENERGY_LEARNER_INITIAL_WEIGHTS)
        self.weights = {
            name: float(Settings.ENERGY_LEARNER_INITIAL_WEIGHTS[name])
            for name in self.feature_names
        }
        self.training_events = 0
        self.pairwise_updates = 0

    def should_use(self, channel_index):
        """Return whether learned scoring should rank this channel."""
        if Settings.CHANNEL_ESTIMATION_ENERGY_SCORER != "online_linear":
            return False
        if channel_index is None:
            return False
        if int(channel_index) < int(Settings.ENERGY_LEARNER_APPLY_MIN_CHANNEL):
            return False
        return (
            self.training_events
            >= int(Settings.ENERGY_LEARNER_MIN_TRAINING_EVENTS)
        )

    def should_learn(self, channel_index):
        """Return whether an accepted channel should become a warmup label."""
        if Settings.CHANNEL_ESTIMATION_ENERGY_SCORER != "online_linear":
            return False
        if channel_index is None:
            return False
        return int(channel_index) <= int(Settings.ENERGY_LEARNER_WARMUP_CHANNELS)

    @staticmethod
    def _candidate_vector(candidate):
        """Map raw timing metrics into ML features with consistent polarity."""
        eps = 1e-12
        one_mean = float(candidate.get("one_mean", 0.0))
        one_std = float(candidate.get("one_std", 0.0))
        one_cv = one_std / max(one_mean, eps)
        return {
            "hit_fraction": float(candidate.get("hit_fraction", 0.0)),
            "log_energy_ratio": float(
                np.log1p(max(float(candidate.get("energy_ratio", 0.0)), 0.0))
            ),
            "energy_floor": float(candidate.get("energy_floor", 0.0)),
            "neg_zero_ratio": -float(candidate.get("zero_ratio", 0.0)),
            "neg_negative_ratio": -float(candidate.get("negative_ratio", 0.0)),
            "neg_one_cv": -float(one_cv),
            "log_one_mean": float(np.log1p(max(one_mean, 0.0))),
            "neg_start_norm": -float(candidate.get("start_norm", 0.0)),
        }

    def _standardized_vectors(self, candidates):
        """Return per-candidate z-scored feature dictionaries."""
        raw_vectors = [self._candidate_vector(candidate) for candidate in candidates]
        if not raw_vectors:
            return []
        means = {}
        stds = {}
        for name in self.feature_names:
            values = np.asarray([vec.get(name, 0.0) for vec in raw_vectors], dtype=float)
            means[name] = float(np.mean(values))
            std = float(np.std(values))
            stds[name] = std if std > 1e-12 else 1.0
        return [
            {
                name: (vec.get(name, 0.0) - means[name]) / stds[name]
                for name in self.feature_names
            }
            for vec in raw_vectors
        ]

    def _dot(self, vector):
        return float(sum(self.weights[name] * vector.get(name, 0.0)
                         for name in self.feature_names))

    def score_candidates(self, candidates):
        """Return learned scores; larger means more likely true timing."""
        vectors = self._standardized_vectors(candidates)
        return [self._dot(vector) for vector in vectors]

    def select(self, candidates):
        """Pick the highest learned-score candidate, breaking ties by legacy."""
        if not candidates:
            return None
        scores = self.score_candidates(candidates)
        best_index = max(
            range(len(candidates)),
            key=lambda idx: (scores[idx], -candidates[idx]["legacy_rank"]),
        )
        candidate = candidates[best_index]
        candidate["learned_score"] = float(scores[best_index])
        return candidate

    def learn_from_channel(self, channel, channel_index=None):
        """Train from an accepted warmup channel's saved candidate pool."""
        if not self.should_learn(channel_index):
            return False
        candidates = getattr(channel, "energy_candidate_features", None)
        selected_id = getattr(channel, "energy_selected_candidate_id", None)
        if not candidates or selected_id is None:
            return False

        selected_index = None
        for index, candidate in enumerate(candidates):
            if candidate.get("candidate_id") == selected_id:
                selected_index = index
                break
        if selected_index is None:
            return False

        selected = candidates[selected_index]
        vectors = self._standardized_vectors(candidates)
        if not vectors:
            return False
        pos_vec = vectors[selected_index]

        interval = max(1, int(round(float(selected.get("interval", 1)))))
        selected_d = float(selected.get("d", 0.0))

        negative_indices = []
        for index, candidate in enumerate(candidates):
            if index == selected_index:
                continue
            same_interval = int(round(float(candidate.get("interval", 0)))) == interval
            near_start = abs(float(candidate.get("d", 0.0)) - selected_d) <= max(
                1.0,
                interval / 3.0,
            )
            if same_interval and near_start:
                continue
            negative_indices.append(index)

        if not negative_indices:
            return False

        current_scores = [self._dot(vector) for vector in vectors]
        negative_indices.sort(
            key=lambda idx: (
                current_scores[idx],
                -float(candidates[idx].get("legacy_rank", 0)),
            ),
            reverse=True,
        )
        negative_indices = negative_indices[:int(Settings.ENERGY_LEARNER_MAX_NEGATIVES)]

        lr = float(Settings.ENERGY_LEARNER_LEARNING_RATE)
        margin_target = float(Settings.ENERGY_LEARNER_MARGIN)
        updates = 0
        for neg_index in negative_indices:
            neg_vec = vectors[neg_index]
            diff = {
                name: pos_vec.get(name, 0.0) - neg_vec.get(name, 0.0)
                for name in self.feature_names
            }
            margin = self._dot(diff)
            if margin >= margin_target:
                continue
            step = lr * (margin_target - margin) / max(1, len(negative_indices))
            for name in self.feature_names:
                self.weights[name] += step * diff[name]
            updates += 1

        decay = float(Settings.ENERGY_LEARNER_WEIGHT_DECAY)
        if decay > 0:
            for name in self.feature_names:
                self.weights[name] *= (1.0 - decay)

        self.training_events += 1
        self.pairwise_updates += updates
        if Settings.ENERGY_LEARNER_VERBOSE:
            logger.log(
                "EnergyTimingOnlineScorer trained "
                f"channel={channel_index}, events={self.training_events}, "
                f"updates={updates}, weights={self.weights}"
            )
        return True


class StationaryPoints:
    """Store detected peak and valley candidates.

    Attributes:
        points (list[tuple[int, str]]): Stored stationary points, where the
            second element marks each point as `"peak"` or `"valley"`.
    """

    def __init__(self, points=None):
        """Initialize the stationary-point container.

        Args:
            points (list[tuple[int, str]] | None): Optional initial point list.
        """
        self.points = points if points is not None else []

    def extract_peaks(self):
        """Return the positions currently labeled as peaks."""
        return [int(point[0]) for point in self.points if point[1] == 'peak']

    def extract_valleys(self):
        """Return the positions currently labeled as valleys."""
        return [int(point[0]) for point in self.points if point[1] == 'valley']

    def sort_by_position(self):
        """Sort stored stationary points by sample index."""
        self.points.sort(key=lambda x: x[0])

    def append_peak(self, point):
        """Append one peak candidate."""
        self.points.append((point, 'peak'))

    def append_valley(self, point):
        """Append one valley candidate."""
        self.points.append((point, 'valley'))


class StationaryProcessor:
    """Estimate channel timing and template parameters from stationary points.

    Attributes:
        id (int): Instance identifier used in logs.
        d2_threshold (float): Curvature threshold for peak/valley acceptance.
        n_peak (int): Number of preamble peaks required for estimation.
        n_preamble (int): Preamble order.
        preamble (str): Generated preamble bit sequence.
    """

    next_id = 0

    def __init__(self, n_preamble, d2_threshold=0, n_peak= None,
                 keypoint_method=None, energy_scorer=None):
        """Configure stationary-point detection and preamble matching.

        Args:
            n_preamble (int): Preamble order used by the estimator.
            d2_threshold (float): Minimum second-derivative magnitude required
                for accepting a peak or valley.
            n_peak (int | None): Expected number of preamble peaks. If omitted,
                the active preamble pattern determines the count.
            keypoint_method (str | None): Keypoint optimisation method passed
                to ``ChanneModel_Rx.train_keypoint``.  When ``None`` the
                default defined in ``Settings.KEYPOINT_METHOD`` is used.
                Allowed values: ``Settings.EXHAUSTIVE``,
                ``Settings.GOLDEN_SECTION``, ``Settings.ALTERNATING``.
        """
        self.id = StationaryProcessor.next_id
        StationaryProcessor.next_id += 1

        self.d2_threshold = d2_threshold
        self.n_preamble = n_preamble
        self.preamble = generate_preamble_bits(n_preamble)
        self.preamble_peak_offsets = get_preamble_peak_offsets(n_preamble)
        if n_peak is None:
            self.n_peak = len(self.preamble_peak_offsets)
        else:
            self.n_peak = n_peak
            self.preamble_peak_offsets = self.preamble_peak_offsets[:n_peak]
        self.keypoint_method = keypoint_method
        self.energy_scorer = energy_scorer
        self.last_energy_candidate_features = []
        self.last_energy_selected_candidate_id = None
        logger.log(
            f"[StationaryProcessor#{self.id}] Initialized "
            f"(d2_threshold={d2_threshold}, n_peak={self.n_peak}, "
            f"preamble={self.preamble}, "
            f"preamble_peak_offsets={self.preamble_peak_offsets}, "
            f"keypoint_method={keypoint_method})"
        )

    def detect(self, y_smooth):
        """Detect local peaks and valleys from a smoothed signal.

        Args:
            y_smooth (yRxData): Smoothed received signal.

        Returns:
            StationaryPoints: Detected stationary points sorted by position.
        """
        dy = np.gradient(y_smooth.yRxData)
        d2y = np.gradient(dy)

        stationary_points = StationaryPoints()
        sign_changes = np.where(np.diff(np.sign(dy)) != 0)[0]

        for i in sign_changes:
            if dy[i] > 0 and dy[i + 1] < 0:
                candidate_idx = i if y_smooth[i] > y_smooth[i + 1] else i + 1
                if d2y[candidate_idx] < -self.d2_threshold:
                    stationary_points.append_peak(candidate_idx)
            elif dy[i] < 0 and dy[i + 1] > 0:
                candidate_idx = i if y_smooth[i] < y_smooth[i + 1] else i + 1
                if d2y[candidate_idx] > self.d2_threshold:
                    stationary_points.append_valley(candidate_idx)

        stationary_points.sort_by_position()
        return stationary_points

    @staticmethod
    def compute_d_s(sum_1, sum_T, sum_T2, sum_k, sum_kT):
        """Solve the least-squares timing parameters for peak offsets.

        Args:
            sum_1 (float): Sum of constant terms.
            sum_T (float): Sum of preamble peak offsets.
            sum_T2 (float): Sum of squared preamble peak offsets.
            sum_k (float): Sum of observed positions.
            sum_kT (float): Sum of position-index products.

        Returns:
            tuple[float | None, float | None]: Intercept and slope of the fitted
            timing model. Returns `(None, None)` when the system is singular.
        """
        XTX = np.array([[sum_1, sum_T], [sum_T, sum_T2]])
        det = XTX[0, 0] * XTX[1, 1] - XTX[0, 1] ** 2
        if abs(det) < 1e-6:
            return None, None
        inv_XTX = np.array([[XTX[1, 1], -XTX[0, 1]], [-XTX[0, 1], XTX[0, 0]]]) / det
        beta = inv_XTX @ np.array([sum_k, sum_kT])
        return beta[0], beta[1]

    @staticmethod
    def gen_N(d, s, offsets):
        """Generate an ideal timing sequence for preamble peak offsets."""
        return np.array([d + s * offset for offset in offsets])

    @staticmethod
    def compute_sequence(K, offsets):
        """Fit one candidate peak sequence and return its residual error."""
        assert len(K) == len(offsets)

        sum_1 = 0
        sum_T = 0
        sum_T2 = 0
        sum_k = 0
        sum_kT = 0

        for offset, peak_pos in zip(offsets, K):
            sum_1 += 1
            sum_T += offset
            sum_T2 += offset ** 2
            sum_k += peak_pos
            sum_kT += peak_pos * offset

        d, s = StationaryProcessor.compute_d_s(sum_1, sum_T, sum_T2, sum_k, sum_kT)
        if d is None or s is None:
            return None, None, np.inf

        N_tmp = StationaryProcessor.gen_N(d, s, offsets)
        err = np.linalg.norm(np.array(N_tmp) - np.array(K))
        return d, s, err

    @staticmethod
    def compute_sequence_with_fixed_interval(K, offsets, interval):
        """Fit the timing intercept while holding the interval fixed."""
        assert len(K) == len(offsets)
        if interval <= 0:
            return None, None, np.inf
        offsets = np.array(offsets, dtype=float)
        peaks = np.array(K, dtype=float)
        d = float(np.mean(peaks - interval * offsets))
        if d < 0:
            return None, None, np.inf
        predicted = StationaryProcessor.gen_N(d, interval, offsets)
        err = float(np.linalg.norm(predicted - peaks))
        return d, interval, err

    @staticmethod
    def non_continuous_matching(
        K,
        n,
        peak_offsets=None,
        interval_min=None,
        interval_max=None,
        interval_candidates=None,
        interval_ranges=None,
        channel_index=None,
        onset_peak1_x=None,
    ):
        """Search for the best subset matching the preamble timing pattern.

        Args:
            K (list[int]): Candidate peak positions.
            n (int): Number of peaks required by the preamble.

        Returns:
            tuple[float | None, float | None, float]: Best intercept, best
            interval slope, and fitting error.
        """
        K = sorted(K)
        if peak_offsets is None:
            peak_offsets = [i * (i + 1) // 2 for i in range(n)]
        peak_offsets = list(peak_offsets)[:n]

        if Settings.PREAMBLE_PARTIAL_MATCH_ENABLED:
            min_match = min(
                n,
                max(2, int(Settings.PREAMBLE_PARTIAL_MATCH_MIN_PEAKS)),
            )
        else:
            min_match = n
        max_match = min(n, len(K), len(peak_offsets))
        if max_match < min_match:
            return None, None, np.inf

        has_explicit_interval_ranges = interval_ranges is not None
        if interval_ranges is None and (
            interval_min is not None or interval_max is not None
        ):
            low = 0 if interval_min is None else float(interval_min)
            high = float("inf") if interval_max is None else float(interval_max)
            interval_ranges = [(low, high)]

        if interval_ranges is not None:
            interval_ranges = [
                (float(low), float(high))
                for low, high in interval_ranges
            ]

        if interval_candidates is not None:
            interval_candidates = sorted(
                {
                    int(round(candidate))
                    for candidate in interval_candidates
                    if candidate is not None and candidate > 0
                }
            )
            if interval_min is not None:
                interval_candidates = [
                    candidate
                    for candidate in interval_candidates
                    if candidate >= interval_min
                ]
            if interval_max is not None:
                interval_candidates = [
                    candidate
                    for candidate in interval_candidates
                    if candidate <= interval_max
                ]
            if not interval_candidates:
                return None, None, np.inf

        best_d, best_s, min_err = None, None, float('inf')
        best_key = (float('inf'), 0, float('inf'), float('inf'))

        def interval_allowed(interval):
            if interval_ranges is None:
                return True
            return any(
                low <= interval <= high
                for low, high in interval_ranges
            )

        for match_count in range(max_match, min_match - 1, -1):
            if match_count == len(peak_offsets):
                offset_index_sets = [tuple(range(len(peak_offsets)))]
            else:
                offset_index_sets = combinations(
                    range(len(peak_offsets)),
                    match_count,
                )

            for offset_indices in offset_index_sets:
                sub_offsets = [peak_offsets[i] for i in offset_indices]
                for peak_indices in combinations(range(len(K)), match_count):
                    sub_K = [K[i] for i in peak_indices]
                    candidate_results = []
                    if (
                        interval_candidates is None
                        or has_explicit_interval_ranges
                    ):
                        candidate_results = [
                            StationaryProcessor.compute_sequence(
                                sub_K,
                                sub_offsets,
                            )
                        ]
                    if interval_candidates is not None:
                        candidate_results.extend([
                            StationaryProcessor.compute_sequence_with_fixed_interval(
                                sub_K,
                                sub_offsets,
                                interval,
                            )
                            for interval in interval_candidates
                        ])

                    for d, s, err in candidate_results:
                        if d is None or s is None or s < Settings.INTERVAL_MIN_LOWER_BOUND or d < 0:
                            continue
                        if not interval_allowed(s):
                            continue

                        normalized_err = err / max(np.sqrt(match_count), 1.0)
                        key = (
                            -match_count,
                            normalized_err,
                            d,
                            s,
                        )
                        if key < best_key:
                            best_key = key
                            best_d, best_s, min_err = d, s, err
        return best_d, best_s, min_err

    @staticmethod
    def _weighted_median_interval(interval_votes):
        expanded = []
        for interval, stats in interval_votes.items():
            expanded.extend([float(interval)] * int(stats.get("votes", 0)))
        if not expanded:
            return 1.0
        return float(np.median(expanded))

    @staticmethod
    def _pairwise_interval_votes(peaks, peak_offsets, low, high, top_k):
        votes = {}
        peaks = sorted(int(peak) for peak in peaks)
        for left_index, left_peak in enumerate(peaks):
            for right_peak in peaks[left_index + 1:]:
                gap = right_peak - left_peak
                for offset_index, left_offset in enumerate(peak_offsets):
                    for right_offset in peak_offsets[offset_index + 1:]:
                        offset_gap = right_offset - left_offset
                        if offset_gap <= 0:
                            continue
                        interval = int(round(float(gap) / float(offset_gap)))
                        if interval < low or interval > high:
                            continue
                        err = abs(gap - interval * offset_gap)
                        votes.setdefault(interval, {"votes": 0, "err": 0.0})
                        votes[interval]["votes"] += 1
                        votes[interval]["err"] += err

        ranked = sorted(
            votes,
            key=lambda interval: (
                -votes[interval]["votes"],
                votes[interval]["err"] / max(votes[interval]["votes"], 1),
                interval,
            ),
        )
        return ranked[:top_k], votes

    @staticmethod
    def _pairwise_logistic_score(features):
        weights = Settings.CHANNEL_ESTIMATION_EXTREMA_PAIRWISE_WEIGHTS
        return float(
            sum(
                float(weights.get(name, 0.0)) * float(features.get(name, 0.0))
                for name in weights
            )
        )

    def _extrema_pairwise_logistic_timing(
        self,
        yRx,
        peak_points,
        interval_min=None,
        interval_max=None,
        interval_candidates=None,
        interval_ranges=None,
    ):
        """Rank Hough/extrema timing candidates with learned linear weights."""
        signal = self._as_signal_array(yRx)
        positive = np.maximum(signal, 0.0)
        peaks = sorted(int(peak) for peak in peak_points)
        if len(peaks) < 2:
            return None, None, np.inf

        low = (
            int(interval_min)
            if interval_min is not None
            else int(Settings.CHANNEL_INTERVAL_SEARCH_MIN)
        )
        high = (
            int(interval_max)
            if interval_max is not None
            else int(Settings.CHANNEL_INTERVAL_SEARCH_MAX)
        )
        allowed_intervals = None
        if interval_candidates is not None:
            allowed_intervals = {
                int(round(candidate))
                for candidate in interval_candidates
                if candidate is not None and candidate > 0
            }
        allowed_ranges = None
        if interval_ranges is not None:
            allowed_ranges = [
                (float(start), float(end))
                for start, end in interval_ranges
            ]

        one_offsets = list(self.preamble_peak_offsets)[: self.n_peak]
        one_set = set(one_offsets)
        zero_offsets = [
            index for index, bit in enumerate(str(self.preamble))
            if bit == "0" and index not in one_set
        ]
        intervals, interval_votes = self._pairwise_interval_votes(
            peaks,
            one_offsets,
            low,
            high,
            max(1, int(Settings.CHANNEL_ESTIMATION_EXTREMA_INTERVAL_TOP_K)),
        )
        if allowed_intervals is not None:
            intervals = sorted(
                (
                    interval
                    for interval in interval_votes
                    if interval in allowed_intervals
                ),
                key=lambda interval: (
                    -interval_votes[interval]["votes"],
                    interval_votes[interval]["err"]
                    / max(interval_votes[interval]["votes"], 1),
                    interval,
                ),
            )[: max(1, int(Settings.CHANNEL_ESTIMATION_EXTREMA_INTERVAL_TOP_K))]
        if allowed_ranges is not None:
            intervals = sorted(
                (
                    interval
                    for interval in interval_votes
                    if any(start <= interval <= end for start, end in allowed_ranges)
                ),
                key=lambda interval: (
                    -interval_votes[interval]["votes"],
                    interval_votes[interval]["err"]
                    / max(interval_votes[interval]["votes"], 1),
                    interval,
                ),
            )[: max(1, int(Settings.CHANNEL_ESTIMATION_EXTREMA_INTERVAL_TOP_K))]
        if not intervals:
            return None, None, np.inf

        interval_prior = self._weighted_median_interval(interval_votes)
        nonzero = positive[positive > 0]
        hit_floor = 0.05 * float(np.max(positive)) if len(positive) else 0.0
        if len(nonzero):
            median = float(np.median(nonzero))
            mad = float(np.median(np.abs(nonzero - median)))
            hit_floor = max(hit_floor, median + 0.5 * mad)

        best_candidate = None
        candidates = []
        for interval in intervals:
            radius = max(1, int(round(max(2.0, 0.10 * interval))))
            max_start = min(
                len(positive) - 1,
                int(
                    round(
                        float(Settings.CHANNEL_ESTIMATION_EXTREMA_MAX_START_INTERVALS)
                        * interval
                    )
                ),
            )
            start_votes = {}
            for peak in peaks:
                for offset in one_offsets:
                    start = int(round(peak - interval * offset))
                    if 0 <= start <= max_start:
                        start_votes[start] = start_votes.get(start, 0) + 1
            ranked_starts = sorted(
                start_votes,
                key=lambda start: (
                    -start_votes[start],
                    float(Settings.CHANNEL_ESTIMATION_EXTREMA_LATE_START_WEIGHT)
                    * start / max(interval, 1),
                    start,
                ),
            )[: max(1, int(Settings.CHANNEL_ESTIMATION_EXTREMA_START_TOP_K))]

            for start in ranked_starts:
                hit_count = 0
                one_support = 0.0
                matched = []
                matched_offsets = []
                for offset in one_offsets:
                    expected = start + interval * offset
                    support = self._local_max(positive, expected, radius)
                    support = 0.0 if support is None else support
                    one_support += np.log1p(max(support, 0.0))
                    if support >= hit_floor:
                        hit_count += 1
                        nearest = min(peaks, key=lambda peak: abs(peak - expected))
                        if abs(nearest - expected) <= radius:
                            matched.append(nearest)
                            matched_offsets.append(offset)
                if hit_count < int(Settings.CHANNEL_ESTIMATION_EXTREMA_MIN_HITS):
                    continue

                zero_support = sum(
                    np.log1p(
                        max(
                            self._local_max(
                                positive,
                                start + interval * offset,
                                radius,
                            )
                            or 0.0,
                            0.0,
                        )
                    )
                    for offset in zero_offsets
                )
                if len(matched) >= 2:
                    d_ref, s_ref, err = self.compute_sequence_with_fixed_interval(
                        matched,
                        matched_offsets,
                        interval,
                    )
                else:
                    d_ref, s_ref, err = float(start), float(interval), np.inf
                if d_ref is None or s_ref is None:
                    continue

                fit_err = float(err)
                if not np.isfinite(fit_err):
                    fit_err = float(
                        Settings.CHANNEL_ESTIMATION_EXTREMA_PAIRWISE_FIT_ERR_CAP
                    )
                matched_offset_count = len(set(matched_offsets))
                missing_matched_count = max(
                    0,
                    len(one_offsets) - matched_offset_count,
                )
                vote_count = int(interval_votes[interval]["votes"])
                vote_err = (
                    float(interval_votes[interval]["err"]) / max(vote_count, 1)
                )
                interval_value = max(float(s_ref), 1.0)
                prior = max(float(interval_prior), 1.0)
                features = {
                    "matched_peak_count": float(matched_offset_count),
                    "hit_count": float(hit_count),
                    "log_interval_votes": float(np.log1p(vote_count)),
                    "one_support": float(one_support),
                    "zero_support": float(zero_support),
                    "fit_err": fit_err,
                    "late_penalty": (
                        float(Settings.CHANNEL_ESTIMATION_EXTREMA_LATE_START_WEIGHT)
                        * float(start)
                        / max(float(interval), 1.0)
                    ),
                    "interval": interval_value,
                    "missing_matched_count": float(missing_matched_count),
                    "interval_vote_err": float(vote_err),
                    "prior_abs_log_interval": abs(float(np.log(interval_value / prior))),
                    "start_votes": float(start_votes.get(start, 0)),
                }
                learned_score = self._pairwise_logistic_score(features)
                candidate = {
                    "d": float(d_ref),
                    "interval": float(s_ref),
                    "err": fit_err,
                    "learned_score": learned_score,
                    "features": features,
                }
                candidates.append(candidate)
                if (
                    best_candidate is None
                    or learned_score > best_candidate["learned_score"]
                ):
                    best_candidate = candidate

        if best_candidate is None:
            return None, None, np.inf
        self.last_extrema_pairwise_candidates = candidates
        return (
            best_candidate["d"],
            best_candidate["interval"],
            -best_candidate["learned_score"],
        )

    def _attach_extrema_pairwise_filter(
        self,
        channel_signal,
        yRx,
        peak_points,
        interval_min=None,
        interval_max=None,
        interval_candidates=None,
        interval_ranges=None,
        channel_index=None,
        onset_peak1_x=None,
    ):
        """Attach learned interval-filter diagnostics to a fitted candidate."""
        if (
            not Settings.CHANNEL_ESTIMATION_EXTREMA_PAIRWISE_FILTER_ENABLED
            or channel_index is None
            or int(channel_index)
            < int(Settings.CHANNEL_ESTIMATION_EXTREMA_PAIRWISE_APPLY_MIN_CHANNEL)
        ):
            return

        _d, _s, _err = self._extrema_pairwise_logistic_timing(
            yRx,
            peak_points,
            interval_min=interval_min,
            interval_max=interval_max,
            interval_candidates=interval_candidates,
            interval_ranges=interval_ranges,
        )
        candidates = list(getattr(self, "last_extrema_pairwise_candidates", []))
        if not candidates:
            return

        interval_scores = {}
        best_by_interval = {}
        for candidate in candidates:
            interval = int(round(float(candidate.get("interval", 0))))
            score = float(candidate.get("learned_score", float("-inf")))
            if interval <= 0:
                continue
            if interval not in interval_scores or score > interval_scores[interval]:
                interval_scores[interval] = score
                best_by_interval[interval] = dict(candidate)
        if not interval_scores:
            return

        ranked = sorted(
            interval_scores.items(),
            key=lambda item: (-item[1], item[0]),
        )
        selected_interval = int(round(float(channel_signal.interval)))
        selected_score = interval_scores.get(selected_interval, float("-inf"))
        selected_rank = next(
            (
                index
                for index, (interval, _score) in enumerate(ranked, start=1)
                if interval == selected_interval
            ),
            len(ranked) + 1,
        )
        channel_signal.extrema_pairwise_interval_score = float(selected_score)
        channel_signal.extrema_pairwise_interval_rank = int(selected_rank)
        channel_signal.extrema_pairwise_best_interval = int(ranked[0][0])
        channel_signal.extrema_pairwise_best_score = float(ranked[0][1])
        channel_signal.extrema_pairwise_interval_scores = dict(interval_scores)
        channel_signal.extrema_pairwise_candidates = [
            dict(candidate) for candidate in candidates
        ]
        best_candidate = best_by_interval.get(int(ranked[0][0]), {})
        channel_signal.extrema_pairwise_best_peak1_x = float(
            best_candidate.get("d", np.nan)
        )
        channel_signal.extrema_pairwise_best_fit_err = float(
            best_candidate.get("err", np.inf)
        )

    def _maybe_apply_extrema_pairwise_override(
        self,
        channel_signal,
        mse,
        yRx,
        start_pos_dev=0,
        channel_index=None,
        onset_peak1_x=None,
    ):
        """Use the learned interval filter as the timing source when confident."""
        if (
            not Settings.CHANNEL_ESTIMATION_EXTREMA_PAIRWISE_OVERRIDE_ENABLED
            or channel_index is None
            or int(channel_index)
            < int(Settings.CHANNEL_ESTIMATION_EXTREMA_PAIRWISE_APPLY_MIN_CHANNEL)
        ):
            return channel_signal, mse

        rank = int(
            getattr(
                channel_signal,
                "extrema_pairwise_interval_rank",
                10 ** 9,
            )
        )
        best_interval = int(
            round(
                float(
                    getattr(
                        channel_signal,
                        "extrema_pairwise_best_interval",
                        0,
                    )
                )
            )
        )
        best_peak1_x = float(
            getattr(channel_signal, "extrema_pairwise_best_peak1_x", np.nan)
        )
        if (
            rank != 1
            or best_interval <= 0
            or not np.isfinite(best_peak1_x)
            or best_interval == int(round(channel_signal.interval))
        ):
            return channel_signal, mse

        override_signal = ChanneModel_Rx(
            interval=best_interval,
            peak1_x=int(round(best_peak1_x)),
            yRx=yRx,
            n_preamble=self.n_preamble,
            n_peak=self.n_peak,
        )
        override_mse = override_signal.train_keypoint(
            interval_dev=0,
            start_pos_dev=start_pos_dev,
            method=self.keypoint_method,
        )
        if Settings.FINE_TUNE_ENABLE:
            try:
                override_mse = override_signal.fine_tune_params(
                    delta_interval=0
                )
            except Exception as e:
                print(f"[StationaryProcessor#{self.id}] Fine-tuning failed: {e}")
                logger.log(
                    f"[StationaryProcessor#{self.id}] Fine-tuning failed: {e}",
                    level="WARNING",
                )

        override_signal.extrema_pairwise_interval_score = float(
            getattr(
                channel_signal,
                "extrema_pairwise_best_score",
                float("-inf"),
            )
        )
        override_signal.extrema_pairwise_interval_rank = 1
        override_signal.extrema_pairwise_best_interval = best_interval
        override_signal.extrema_pairwise_best_score = float(
            getattr(
                channel_signal,
                "extrema_pairwise_best_score",
                float("-inf"),
            )
        )
        override_signal.extrema_pairwise_interval_scores = dict(
            getattr(channel_signal, "extrema_pairwise_interval_scores", {})
        )
        override_signal.extrema_pairwise_candidates = [
            dict(candidate)
            for candidate in getattr(
                channel_signal,
                "extrema_pairwise_candidates",
                [],
            )
        ]
        override_signal.extrema_pairwise_best_peak1_x = best_peak1_x
        override_signal.extrema_pairwise_best_fit_err = float(
            getattr(channel_signal, "extrema_pairwise_best_fit_err", np.inf)
        )
        logger.log(
            f"[StationaryProcessor#{self.id}] Pairwise interval override: "
            f"{channel_signal.interval} -> {best_interval}, "
            f"peak1_x={best_peak1_x}, mse={override_mse}"
        )
        return override_signal, override_mse

    @staticmethod
    def _as_signal_array(signal):
        """Return a one-dimensional numpy view for yRxData-like inputs."""
        if hasattr(signal, "yRxData"):
            signal = signal.yRxData
        return np.asarray(signal, dtype=float).reshape(-1)

    @staticmethod
    def _local_max(values, center, radius):
        """Maximum positive support in a small window around ``center``."""
        low = max(0, int(center) - int(radius))
        high = min(len(values), int(center) + int(radius) + 1)
        if high <= low:
            return None
        return float(np.max(values[low:high]))

    @staticmethod
    def _intervals_from_ranges(interval_ranges):
        """Enumerate integer intervals from a union of closed ranges."""
        if interval_ranges is None:
            return []
        intervals = set()
        for low, high in interval_ranges:
            start = int(np.ceil(low))
            end = int(np.floor(high))
            intervals.update(range(start, end + 1))
        return sorted(interval for interval in intervals if interval > 0)

    def _energy_interval_candidates(
        self,
        interval_min=None,
        interval_max=None,
        interval_candidates=None,
        interval_ranges=None,
        channel_index=None,
    ):
        """Return finite interval candidates for energy-based matching."""
        candidates = set()

        if interval_candidates is not None:
            candidates.update(
                int(round(candidate))
                for candidate in interval_candidates
                if candidate is not None and candidate > 0
            )

        if interval_ranges is not None:
            candidates.update(self._intervals_from_ranges(interval_ranges))

        if not candidates:
            low = (
                int(interval_min)
                if interval_min is not None
                else int(Settings.CHANNEL_INTERVAL_SEARCH_MIN)
            )
            high = (
                int(interval_max)
                if interval_max is not None
                else int(Settings.CHANNEL_INTERVAL_SEARCH_MAX)
            )
            candidates.update(range(max(1, low), max(1, high) + 1))

        if interval_min is not None:
            candidates = {
                candidate for candidate in candidates
                if candidate >= interval_min
            }
        if interval_max is not None:
            candidates = {
                candidate for candidate in candidates
                if candidate <= interval_max
            }
        if interval_ranges is not None:
            ranges = [(float(low), float(high)) for low, high in interval_ranges]
            candidates = {
                candidate for candidate in candidates
                if any(low <= candidate <= high for low, high in ranges)
            }

        return sorted(candidates)

    def _energy_match_timing(
        self,
        yRx,
        interval_min=None,
        interval_max=None,
        interval_candidates=None,
        interval_ranges=None,
        channel_index=None,
    ):
        """Estimate ``peak1_x`` and interval by preamble energy structure.

        Unlike the extrema path, this does not first collapse the waveform to
        local maxima.  Each candidate interval/peak1 alignment is scored on
        whether positive residual energy appears at expected preamble 1-bit
        peak positions and stays low at 0-bit positions.
        """
        signal = self._as_signal_array(yRx)
        if len(signal) == 0:
            return None, None, np.inf

        intervals = self._energy_interval_candidates(
            interval_min=interval_min,
            interval_max=interval_max,
            interval_candidates=interval_candidates,
            interval_ranges=interval_ranges,
        )
        if not intervals:
            return None, None, np.inf

        positive = np.maximum(signal, 0.0)
        negative = np.maximum(-signal, 0.0)
        positive_samples = positive[positive > 0]
        residual_background = (
            float(np.percentile(positive_samples, 75))
            if len(positive_samples) > 0
            else 0.0
        )

        one_bit_indices = [
            idx for idx, bit in enumerate(self.preamble)
            if bit == "1"
        ]
        zero_bit_indices = [
            idx for idx, bit in enumerate(self.preamble)
            if bit == "0"
        ]
        if not one_bit_indices:
            return None, None, np.inf

        max_bit_index = len(self.preamble) - 1
        max_start_intervals = (
            Settings.CHANNEL_ESTIMATION_ENERGY_MAX_START_INTERVALS
        )
        best_d, best_interval = None, None
        best_key = (float("inf"),) * 8
        candidates = []
        candidate_id = 0

        for interval in intervals:
            radius = Settings.CHANNEL_ESTIMATION_ENERGY_PEAK_RADIUS
            if radius is None:
                radius = max(1, min(4, int(interval) // 6))
            radius = int(radius)

            max_d = len(signal) - max_bit_index * interval - radius - 1
            if max_d < 0:
                continue
            if max_start_intervals is not None:
                max_d = min(max_d, int(max_start_intervals) * interval)

            for d in range(0, max_d + 1):
                one_support = []
                zero_support = []
                neg_support = []

                for bit_index in one_bit_indices:
                    center = d + bit_index * interval
                    value = self._local_max(positive, center, radius)
                    neg_value = self._local_max(negative, center, radius)
                    if value is None:
                        break
                    one_support.append(value)
                    neg_support.append(0.0 if neg_value is None else neg_value)
                else:
                    for bit_index in zero_bit_indices:
                        center = d + bit_index * interval
                        value = self._local_max(positive, center, radius)
                        if value is not None:
                            zero_support.append(value)

                    one_support = np.asarray(one_support, dtype=float)
                    neg_support = np.asarray(neg_support, dtype=float)
                    if len(one_support) == 0:
                        continue

                    one_mean = float(np.mean(one_support))
                    if one_mean <= 0:
                        continue
                    one_floor = float(np.min(one_support))
                    one_peak = float(np.max(one_support))
                    zero_background = (
                        float(np.percentile(zero_support, 75))
                        if zero_support
                        else 0.0
                    )
                    background = max(zero_background, residual_background)
                    eps = 1e-12

                    hit_reference = max(background, 0.25 * one_peak)
                    hit_fraction = float(np.mean(one_support > hit_reference))
                    energy_ratio = one_mean / max(background, eps)
                    energy_floor = one_floor / max(one_mean, eps)
                    zero_ratio = (
                        float(np.mean(zero_support)) / max(one_mean, eps)
                        if zero_support
                        else 0.0
                    )
                    negative_ratio = float(np.mean(neg_support)) / max(
                        one_mean,
                        eps,
                    )

                    key = (
                        -hit_fraction,
                        -energy_ratio,
                        -energy_floor,
                        zero_ratio,
                        negative_ratio,
                        d,
                        interval,
                        -one_mean,
                    )
                    candidate = {
                        "candidate_id": candidate_id,
                        "d": int(d),
                        "interval": int(interval),
                        "radius": int(radius),
                        "hit_fraction": hit_fraction,
                        "energy_ratio": energy_ratio,
                        "energy_floor": energy_floor,
                        "zero_ratio": zero_ratio,
                        "negative_ratio": negative_ratio,
                        "one_mean": one_mean,
                        "one_std": float(np.std(one_support)),
                        "one_floor": one_floor,
                        "one_peak": one_peak,
                        "zero_background": zero_background,
                        "residual_background": residual_background,
                        "background": background,
                        "start_norm": (
                            float(d) / max(float(max_d), 1.0)
                        ),
                        "legacy_key": key,
                        "legacy_rank": 0,
                        "learned_score": None,
                    }
                    candidates.append(candidate)
                    candidate_id += 1
                    if key < best_key:
                        best_key = key
                        best_d = d
                        best_interval = interval

        if not candidates or best_d is None or best_interval is None:
            return None, None, np.inf

        candidates.sort(key=lambda item: item["legacy_key"])
        for rank, candidate in enumerate(candidates, start=1):
            candidate["legacy_rank"] = rank

        selected = candidates[0]
        used_learned = False
        if (
            self.energy_scorer is not None
            and self.energy_scorer.should_use(channel_index)
        ):
            learned_selected = self.energy_scorer.select(candidates)
            if learned_selected is not None:
                selected = learned_selected
                used_learned = True

        best_d = selected["d"]
        best_interval = selected["interval"]
        self.last_energy_candidate_features = [dict(item) for item in candidates]
        self.last_energy_selected_candidate_id = selected["candidate_id"]
        # Convert the lexicographic score into a small diagnostic error-like
        # value; downstream code only requires finite/non-finite here.
        if used_learned:
            diagnostic_err = float(-selected.get("learned_score", 0.0))
        else:
            best_key = selected["legacy_key"]
            diagnostic_err = float(
                -best_key[0] + -best_key[1] + -best_key[2]
            )
        return best_d, best_interval, diagnostic_err

    def estimate_channel(
        self,
        yRx,
        filtered_yRx=None,
        interval_dev=0,
        start_pos_dev=0,
        visualize=False,
        interval_min=None,
        interval_max=None,
        interval_candidates=None,
        interval_ranges=None,
        channel_index=None,
        onset_peak1_x=None,
    ):
        """Estimate a receiver channel template from a received waveform.

        Args:
            yRx (yRxData | numpy.ndarray | list): Original received signal.
            filtered_yRx (yRxData | None): Optional prefiltered signal used for
                stationary-point detection.
            interval_dev (int): Search radius for interval fitting.
            start_pos_dev (int): Search radius for start-position fitting.
            visualize (bool): Whether to display the detected stationary points.

        Returns:
            tuple[ChanneModel_Rx | None, float]: Fitted channel model and its
            fitting error. If estimation fails, returns `(None, np.inf)`.
        """
        method = Settings.CHANNEL_ESTIMATION_METHOD
        if method == "extrema":
            return self._estimate_channel_extrema(
                yRx,
                filtered_yRx,
                interval_dev=interval_dev,
                start_pos_dev=start_pos_dev,
                visualize=visualize,
                interval_min=interval_min,
                interval_max=interval_max,
                interval_candidates=interval_candidates,
                interval_ranges=interval_ranges,
                channel_index=channel_index,
                onset_peak1_x=onset_peak1_x,
            )
        if method in ("energy", "hybrid"):
            channel, mse = self._estimate_channel_energy(
                yRx,
                interval_dev=interval_dev,
                start_pos_dev=start_pos_dev,
                allow_mse_start_refinement=(method == "hybrid"),
                interval_min=interval_min,
                interval_max=interval_max,
                interval_candidates=interval_candidates,
                interval_ranges=interval_ranges,
                channel_index=channel_index,
            )
            if channel is not None and mse < np.inf:
                return channel, mse
            if Settings.CHANNEL_ESTIMATION_ENERGY_FALLBACK_TO_EXTREMA:
                logger.log(
                    f"[StationaryProcessor#{self.id}] Energy timing failed; "
                    "falling back to extrema timing",
                    level="WARNING",
                )
                return self._estimate_channel_extrema(
                    yRx,
                    filtered_yRx,
                    interval_dev=interval_dev,
                    start_pos_dev=start_pos_dev,
                    visualize=visualize,
                    interval_min=interval_min,
                    interval_max=interval_max,
                    interval_candidates=interval_candidates,
                    interval_ranges=interval_ranges,
                    channel_index=channel_index,
                    onset_peak1_x=onset_peak1_x,
                )
            return None, np.inf
        raise ValueError(
            "CHANNEL_ESTIMATION_METHOD must be one of: "
            "'extrema', 'energy', 'hybrid'."
        )

    def _estimate_channel_energy(
        self,
        yRx,
        interval_dev=0,
        start_pos_dev=0,
        allow_mse_start_refinement=True,
        interval_min=None,
        interval_max=None,
        interval_candidates=None,
        interval_ranges=None,
        channel_index=None,
        onset_peak1_x=None,
    ):
        """Estimate channel timing from preamble energy, then fit shape."""
        logger.log(
            f"[StationaryProcessor#{self.id}] Starting energy channel estimation"
        )

        d, interval, energy_score = self._energy_match_timing(
            yRx,
            interval_min=interval_min,
            interval_max=interval_max,
            interval_candidates=interval_candidates,
            interval_ranges=interval_ranges,
            channel_index=channel_index,
        )
        if d is None or interval is None:
            logger.log(
                f"[StationaryProcessor#{self.id}] Energy timing failed",
                level="WARNING",
            )
            return None, np.inf

        logger.log(
            f"[StationaryProcessor#{self.id}] Energy timing result: "
            f"peak1_x={d}, interval={interval}, score={energy_score}"
        )
        channel_signal = ChanneModel_Rx(
            interval=int(round(interval)),
            peak1_x=int(round(d)),
            yRx=yRx,
            n_preamble=self.n_preamble,
            n_peak=self.n_peak,
        )
        channel_signal.energy_candidate_features = [
            dict(item) for item in self.last_energy_candidate_features
        ]
        channel_signal.energy_selected_candidate_id = (
            self.last_energy_selected_candidate_id
        )
        channel_signal.energy_channel_index = channel_index

        # ``energy`` keeps the energy-derived synchronization point fixed and
        # only fits waveform shape.  ``hybrid`` allows the existing keypoint
        # optimiser to make a local start refinement, while interval remains
        # fixed so MSE cannot override the protocol interval constraint.
        keypoint_start_dev = (
            int(channel_signal.interval)
            if allow_mse_start_refinement
            else 0
        )
        mse = channel_signal.train_keypoint(
            interval_dev=0,
            start_pos_dev=keypoint_start_dev,
            method=self.keypoint_method,
        )
        logger.log(
            f"[StationaryProcessor#{self.id}] Energy channel estimation "
            f"finished: start_pos={channel_signal.start_pos}, "
            f"interval={channel_signal.interval}, mse={mse}"
        )
        return channel_signal, mse

    def _estimate_channel_extrema(
        self,
        yRx,
        filtered_yRx=None,
        interval_dev=0,
        start_pos_dev=0,
        visualize=False,
        interval_min=None,
        interval_max=None,
        interval_candidates=None,
        interval_ranges=None,
        channel_index=None,
        onset_peak1_x=None,
    ):
        """Original extrema-based timing estimator."""

        logger.log(f"[StationaryProcessor#{self.id}] Starting channel estimation")

        if filtered_yRx is None:
            filtered_yRx = yRx

        interval_lower_bound = max(
            int(Settings.INTERVAL_MIN_LOWER_BOUND),
            int(interval_min) if interval_min is not None else 1,
        )

        stationary_points = self.detect(filtered_yRx)
        peak_points = stationary_points.extract_peaks()

        ## DEBUG

        # pulse_signal = np.zeros_like(yRx.yRxData)
        # pulse_signal[peak_points] = 1

        # coeffs = pywt.wavedec(pulse_signal, 'db4', level=4)
        # plt.figure(figsize=(12, 8))
        # for i, c in enumerate(coeffs):
        #     plt.subplot(len(coeffs), 1, i + 1)
        #     plt.plot(c)
        #     plt.title(f'Wavelet Coefficients Level {i}')
        #     plt.grid(True)
        # plt.tight_layout()
        # plt.show()

        # exit(0)

        ##
        logger.log(f"[StationaryProcessor#{self.id}] Detected peak points: {peak_points}")

        # Use the original extrema geometry from commit 50a0ae7: require the
        # full preamble peak count and fit interval from detected extrema only.
        if len(peak_points) < self.n_peak:
            logger.log(
                f"[StationaryProcessor#{self.id}] At least {self.n_peak} peak points are required for channel estimation",
                level="WARNING",
            )
            return None ,np.inf
            raise ValueError(f"StationaryProcessor[{self.id}]: At least {self.n_peak} peak points are required for channel estimation")

        use_pairwise_logistic = (
            Settings.CHANNEL_ESTIMATION_EXTREMA_SCORER == "pairwise_logistic"
            and channel_index is not None
            and int(channel_index)
            >= int(Settings.CHANNEL_ESTIMATION_EXTREMA_PAIRWISE_APPLY_MIN_CHANNEL)
        )
        pairwise_interval_constraint = False
        if use_pairwise_logistic:
            pairwise_d, pairwise_s, pairwise_err = self._extrema_pairwise_logistic_timing(
                yRx,
                peak_points,
                interval_min=interval_min,
                interval_max=interval_max,
                interval_candidates=interval_candidates,
                interval_ranges=interval_ranges,
            )
            if pairwise_d is None or pairwise_s is None:
                logger.log(
                    f"[StationaryProcessor#{self.id}] Pairwise-logistic extrema timing failed; falling back to combination",
                    level="WARNING",
                )
                d, s, err = self.non_continuous_matching(
                    peak_points,
                    self.n_peak,
                    self.preamble_peak_offsets,
                    interval_min=interval_min,
                    interval_max=interval_max,
                    interval_candidates=interval_candidates,
                    interval_ranges=interval_ranges,
                )
                use_pairwise_logistic = False
            else:
                interval_scores = {}
                for candidate in list(
                    getattr(self, "last_extrema_pairwise_candidates", [])
                ):
                    interval = int(round(float(candidate.get("interval", 0))))
                    score = float(candidate.get("learned_score", float("-inf")))
                    if interval < interval_lower_bound:
                        continue
                    if (
                        interval not in interval_scores
                        or score > interval_scores[interval]
                    ):
                        interval_scores[interval] = score
                if interval_scores:
                    pairwise_interval = sorted(
                        interval_scores.items(),
                        key=lambda item: (-item[1], item[0]),
                    )[0][0]
                else:
                    pairwise_interval = max(
                        interval_lower_bound,
                        int(round(pairwise_s)),
                    )
                d, s, err = self.non_continuous_matching(
                    peak_points,
                    self.n_peak,
                    self.preamble_peak_offsets,
                    interval_min=pairwise_interval,
                    interval_max=pairwise_interval,
                    interval_candidates=[pairwise_interval],
                    interval_ranges=None,
                )
                if d is None or s is None:
                    d = pairwise_d
                    s = float(pairwise_interval)
                    err = pairwise_err
                # From here on, use the original extrema/template path.  The
                # learned model only supplies a one-interval constraint.
                pairwise_interval_constraint = True
                use_pairwise_logistic = False
        else:
            d, s, err = self.non_continuous_matching(
                peak_points,
                self.n_peak,
                self.preamble_peak_offsets,
                interval_min=interval_min,
                interval_max=interval_max,
                interval_candidates=interval_candidates,
                interval_ranges=interval_ranges,
            )
        if d is None or s is None or float(s) < float(interval_lower_bound):
            logger.log(f"[StationaryProcessor#{self.id}] Failed to find a valid signal interval pattern", level="WARNING")
            return None ,np.inf
            raise ValueError(f"StationaryProcessor[{self.id}]: Failed to find a valid signal interval pattern")

        logger.log(f"[StationaryProcessor#{self.id}] Estimated parameters: d={d}, s={s}, error={err}")

        start_pos = 0
        interval = round(s)
        if interval < interval_lower_bound:
            logger.log(
                f"[StationaryProcessor#{self.id}] Rejecting interval "
                f"{interval}; lower bound is {interval_lower_bound}",
                level="WARNING",
            )
            return None, np.inf
        logger.log(f"[StationaryProcessor#{self.id}] Estimated start position={start_pos}, interval={interval}")

        channel_signal = ChanneModel_Rx(
            interval=interval,
            peak1_x=int(round(d)) if use_pairwise_logistic else peak_points[0],
            yRx=yRx,
            n_preamble=self.n_preamble,
            n_peak = self.n_peak
        )

        logger.log(f"[StationaryProcessor#{self.id}] Training channel key points")
        keypoint_interval_dev = (
            0 if (use_pairwise_logistic or pairwise_interval_constraint)
            else interval_dev
        )
        mse = channel_signal.train_keypoint(
            interval_dev=keypoint_interval_dev,
            start_pos_dev=start_pos_dev,
            method=self.keypoint_method,
        )
        if Settings.FINE_TUNE_ENABLE:
            try:
                mse = channel_signal.fine_tune_params(
                    delta_interval=(
                        0
                        if (use_pairwise_logistic or pairwise_interval_constraint)
                        else 5
                    )
                )
            except Exception as e:
                print(f"[StationaryProcessor#{self.id}] Fine-tuning failed: {e}")
                logger.log(
                    f"[StationaryProcessor#{self.id}] Fine-tuning failed: {e}",
                    level="WARNING",
                )

        if int(round(channel_signal.interval)) < interval_lower_bound:
            logger.log(
                f"[StationaryProcessor#{self.id}] Rejecting optimized "
                f"interval {channel_signal.interval}; lower bound is "
                f"{interval_lower_bound}",
                level="WARNING",
            )
            return None, np.inf

        self._attach_extrema_pairwise_filter(
            channel_signal,
            yRx,
            peak_points,
            interval_min=interval_min,
            interval_max=interval_max,
            interval_candidates=interval_candidates,
            interval_ranges=interval_ranges,
            channel_index=channel_index,
        )
        if not use_pairwise_logistic:
            channel_signal, mse = self._maybe_apply_extrema_pairwise_override(
                channel_signal,
                mse,
                yRx,
                start_pos_dev=start_pos_dev,
                channel_index=channel_index,
            )

        logger.log(f"[StationaryProcessor#{self.id}] Channel key-point training finished")
        start_pos = channel_signal.start_pos
        interval = channel_signal.interval

        logger.log(f"[StationaryProcessor#{self.id}] Optimized parameters: start_pos={start_pos}, interval={interval}")
        logger.log(yRx, point_list=stationary_points.extract_peaks(),
                   description=f"[StationaryProcessor#{self.id}] Received signal with stationary points",
                   img_save_subfolder="stationary_points")
        logger.log("")

        if visualize:
            self._plot_estimation(yRx.yRxData, stationary_points)

        return channel_signal, mse

    def _plot_estimation(self, signal, points):
        """Visualize detected peaks and valleys on the input signal.

        Args:
            signal (numpy.ndarray): Signal to plot.
            points (StationaryPoints): Detected stationary points.
        """
        plt.figure(figsize=(12, 6))
        plt.plot(signal, label='Received Signal')
        # plt.plot(range(start_pos, start_pos + len(signal)),signal, label='Received Signal')

        # plt.plot(composite_signal, label = 'Signal Prediction')

        peak_x = points.extract_peaks()
        valley_x = points.extract_valleys()
        plt.scatter(peak_x, signal[peak_x], color='red', label='peak', zorder=5)
        plt.scatter(valley_x, signal[valley_x], color='blue', label='valley', zorder=5)

        plt.title('Stationary Points Detection and Channel Estimation')
        plt.legend()
        plt.grid(True)
        plt.show()


if __name__ == "__main__":
    t = np.linspace(0, 10, 500)
    yRx = np.sin(t * 3) + np.random.normal(0, 0.2, 500)

    processor = StationaryProcessor(d2_threshold=0.1)
    try:
        model = processor.estimate_channel(yRx, start_pos=50)
        plt.plot(model.generate_bit_waveform(1), label='bit1 wave')
        plt.plot(model.generate_bit_waveform(0), label='bit0 wave')
        plt.title('Optimized signal waveform')
        plt.legend()
        # plt.show()
    except ValueError as e:
        print(f"Processing failed: {str(e)}")
