"""Shared configuration constants for molpeel.

The values in this module define package-wide defaults for signal framing,
anomaly detection, channel estimation, logging, and decoding performance.
"""

class Settings:
    """Central configuration values shared by the package."""

    # Default signal-end index. It is rescaled when the simulation time base
    # changes.
    SIG_END = 31

    # Extra candidate peaks retained beyond the baseline preamble peak count.
    PEAK_POINT_EXCE_CUT = 1

    # Legacy preamble order used by transmitters and processors when
    # ``PREAMBLE_BITS`` is None.  PREAMBLE_NUM=3 generates the historical
    # triangular-spacing sequence "1101001".
    PREAMBLE_NUM = 3

    # Optional exact synchronization preamble.  Set to a binary string such as
    # "1111000", "1010101", or "1111111" to bypass the legacy triangular
    # generator.  Keep None for backward-compatible experiments.
    PREAMBLE_BITS = None

    # Candidate preambles used by sweep/ablation scripts.  They do not affect
    # the runtime unless a script explicitly assigns one to ``PREAMBLE_BITS``.
    PREAMBLE_CANDIDATES = [
        "1111000",
        "1010101",
        "1111111",
    ]

    # Default anomaly probability threshold for probabilistic detection.
    DEFAULT_PROB_THRESHOLD = 1e-4

    # Probability level treated as a confident anomaly during decoding.
    SURE_ERR_PROB_THRESHOLD = 1e-6

    # Default number of extra bits explored when extending a new-signal
    # hypothesis.
    DEFAULT_EXTENDED_BITS_NUM = 3

    # Enables the fine-tuning stage after coarse channel fitting.
    FINE_TUNE_ENABLE = True

    # Channel timing-estimation ablation:
    #   "extrema" -> original path: thresholded local extrema + geometric fit.
    #   "energy"  -> estimate peak1/interval by synchronization-head energy
    #                matching, then fit only waveform shape.
    #   "hybrid"  -> energy timing first, then allow the existing keypoint
    #                optimiser to make a local MSE refinement.
    CHANNEL_ESTIMATION_METHOD = "extrema"
    CHANNEL_ESTIMATION_ENERGY_FALLBACK_TO_EXTREMA = True
    CHANNEL_ESTIMATION_ENERGY_MAX_START_INTERVALS = 12
    CHANNEL_ESTIMATION_ENERGY_PEAK_RADIUS = None
    # Extrema timing can either enumerate peak combinations ("combination") or
    # use a Hough-style analytic shortcut ("hough"): derive a few intervals
    # from peak-pair equations, then vote start positions via d = k - s*T.
    CHANNEL_ESTIMATION_EXTREMA_SCORER = "pairwise_logistic"
    CHANNEL_ESTIMATION_EXTREMA_INTERVAL_TOP_K = 8
    CHANNEL_ESTIMATION_EXTREMA_START_RADIUS = 2
    CHANNEL_ESTIMATION_EXTREMA_MIN_HITS = 2
    CHANNEL_ESTIMATION_EXTREMA_MAX_START_INTERVALS = 10
    CHANNEL_ESTIMATION_EXTREMA_LATE_START_WEIGHT = 0.8
    CHANNEL_ESTIMATION_EXTREMA_START_TOP_K = 32
    CHANNEL_ESTIMATION_EXTREMA_PAIRWISE_APPLY_MIN_CHANNEL = 4
    CHANNEL_ESTIMATION_EXTREMA_PAIRWISE_FILTER_ENABLED = True
    CHANNEL_ESTIMATION_EXTREMA_PAIRWISE_OVERRIDE_ENABLED = True
    CHANNEL_ESTIMATION_EXTREMA_PAIRWISE_FIT_ERR_CAP = 200.0
    CHANNEL_ESTIMATION_EXTREMA_PAIRWISE_WEIGHTS = {
        "matched_peak_count": -0.36803446288699637,
        "hit_count": -1.146047157910976,
        "log_interval_votes": 4.422963019575038,
        "one_support": 0.6127443730562439,
        "zero_support": -0.1089467125567415,
        "fit_err": 0.0032199743449477245,
        "late_penalty": 0.19633796870288375,
        "interval": -0.23955672137552503,
        "missing_matched_count": 0.36803446288699637,
        "interval_vote_err": 2.138426016439664,
        "prior_abs_log_interval": -29.211960323579707,
        "start_votes": -1.0554875401440031,
    }
    # Energy-timing scorer ablation:
    #   "legacy"        -> original lexicographic hand ranking.
    #   "online_linear" -> each run starts from scratch, trusts early
    #                      channels as pseudo-labels, then uses a learned
    #                      linear f(features) for later channels.
    CHANNEL_ESTIMATION_ENERGY_SCORER = "online_linear"
    ENERGY_LEARNER_WARMUP_CHANNELS = 3
    ENERGY_LEARNER_APPLY_MIN_CHANNEL = 3
    ENERGY_LEARNER_MIN_TRAINING_EVENTS = 2
    ENERGY_LEARNER_LEARNING_RATE = 0.12
    ENERGY_LEARNER_MARGIN = 0.75
    ENERGY_LEARNER_WEIGHT_DECAY = 0.01
    ENERGY_LEARNER_MAX_NEGATIVES = 96
    ENERGY_LEARNER_VERBOSE = False
    ENERGY_LEARNER_INITIAL_WEIGHTS = {
        "hit_fraction": 1.0,
        "log_energy_ratio": 0.8,
        "energy_floor": 0.8,
        "neg_zero_ratio": 0.6,
        "neg_negative_ratio": 0.6,
        "neg_one_cv": 0.35,
        "log_one_mean": 0.15,
        "neg_start_norm": 0.05,
    }

    # Ablation switch: when enabled, the decoder receives every transmitter's
    # true interval and transmit offset from ``chan_para``.  Dynamic channel
    # discovery and timing estimation are bypassed, while the receive waveform
    # template is still fitted from the known preamble.
    ORACLE_CHANNEL_PARAMS_ENABLED = False

    # Stronger ablation switch: estimate each channel's complete receive
    # waveform template independently from its clean, isolated transmission,
    # then import those templates into the mixed-signal decoder.  Exact
    # interval and transmit offset are also used, so no discovery, timing
    # estimation, or mixed-preamble template fitting remains.
    FULL_ORACLE_CHANNEL_INFO_ENABLED = False

    # Relative amplitude used to convert the physical transmitter offset into
    # the effective received-waveform onset used by the decoder.
    ORACLE_EFFECTIVE_ONSET_RATIO = 0.01

    # Learn a deterministic per-bit waveform correction from the known
    # preamble + check-code prefix.  This models channel-template bias rather
    # than random observation noise.
    RESIDUAL_CHANNEL_CORRECTION_ENABLED = True
    RESIDUAL_CORRECTION_RIDGE = 1e-2
    RESIDUAL_CORRECTION_SMOOTHNESS = 0.1
    RESIDUAL_INITIAL_CORRECTION_MAX_NORM_RATIO = 0.15
    RESIDUAL_INITIAL_CORRECTION_LEARNING_RATE = 0.15
    RESIDUAL_CANDIDATE_CORRECTION_MAX_NORM_RATIO = 0.75
    RESIDUAL_CANDIDATE_CORRECTION_LEARNING_RATE = 0.75

    # Use corrected known-channel predictions when forming the residual for
    # new-signal discovery.  Candidate scoring refinements are controlled
    # separately so the two effects can be ablated.
    RESIDUAL_NEW_SIGNAL_DETECTION_ENABLED = True
    RESIDUAL_CANDIDATE_MIN_IMPROVEMENT_RATIO = 0.05
    RESIDUAL_LATE_CANDIDATE_MIN_IMPROVEMENT_RATIO = 0.0
    RESIDUAL_CANDIDATE_START_REFINEMENT_ENABLED = True
    RESIDUAL_CANDIDATE_START_RADIUS_INTERVALS = 1
    RESIDUAL_LATE_CANDIDATE_START_RADIUS_INTERVALS = 4
    RESIDUAL_REESTIMATE_AFTER_REFINEMENT_ENABLED = True
    RESIDUAL_REESTIMATE_KNOWN_CHANNELS_MIN = 2
    SEED_DETECTED_CHANNEL_PREFIX_ENABLED = True
    # Late new-signal candidates are ranked by whether positive residual
    # pulses appear at the expected preamble 1-bit positions.  This is a
    # structural synchronization score, not an acceptance threshold: it helps
    # avoid selecting an early background-subtraction artifact whose full
    # prefix waveform happens to correlate with the residual tail.
    RESIDUAL_LATE_PREAMBLE_STRUCTURE_SCORING_ENABLED = True
    RESIDUAL_LATE_STRUCTURAL_ACCEPT_ENABLED = True
    RESIDUAL_LATE_STRUCTURAL_ACCEPT_MIN_HIT_FRACTION = 0.75
    RESIDUAL_LATE_STRUCTURAL_ACCEPT_MIN_ENERGY_RATIO = 2.5
    RESIDUAL_LATE_STRUCTURAL_ACCEPT_MIN_ENERGY_FLOOR = 0.2
    # One-switch final fallback gate.  Keep False to accept the best ranked
    # candidate after global improvement/confirmation checks; set True to
    # restore a conservative final hard gate without exposing extra knobs.
    RESIDUAL_FINAL_ACCEPTANCE_GATE_ENABLED = False
    # Onset consistency: a candidate start is suspicious if the residual just
    # before it already contains a large amount of unexplained positive energy.
    # This catches delayed starts that lock onto payload fragments instead of
    # the real synchronization head.
    RESIDUAL_LATE_ACCEPT_MAX_PRE_START_ENERGY_RATIO = 0.5
    # Discovery-layer confirmation for late new-signal candidates.  These
    # checks operate above the energy/MSE ranker: a candidate should not merely
    # look like a local preamble fragment, it should also look like a causal
    # onset and explain the residual around the original anomaly trigger.
    RESIDUAL_DISCOVERY_CONFIRMATION_ENABLED = False
    RESIDUAL_DISCOVERY_MULTI_HYPOTHESIS_ENABLED = True
    RESIDUAL_DISCOVERY_ONSET_CONTRAST_ENABLED = True
    RESIDUAL_DISCOVERY_MIN_ONSET_CONTRAST = 1.05
    RESIDUAL_DISCOVERY_COUNTERFACTUAL_ENABLED = True
    RESIDUAL_DISCOVERY_MIN_TRIGGER_IMPROVEMENT = 0.02
    RESIDUAL_DISCOVERY_COUNTERFACTUAL_INTERVALS = 10
    RESIDUAL_DISCOVERY_MAX_EARLY_START_INTERVALS = 4.0
    RESIDUAL_DISCOVERY_COUNTERFACTUAL_ACCEPT_ENABLED = True
    RESIDUAL_DISCOVERY_COUNTERFACTUAL_MIN_HIT_FRACTION = 0.5
    RESIDUAL_DISCOVERY_COUNTERFACTUAL_MIN_ENERGY_FLOOR = 0.15
    # Experimental transform-domain synchronization score for late new-signal
    # discovery.  It combines raw-positive preamble coherence with a
    # counterfactual template-projection check over candidate (start,
    # interval).  The score is used for ranking/refinement only; the existing
    # acceptance gates still decide whether a candidate is committed.
    RESIDUAL_TRANSFORM_SYNC_RANKING_ENABLED = True
    RESIDUAL_TRANSFORM_SYNC_MIN_KNOWN_CHANNELS = 3
    # Candidate scorer modes:
    #   "legacy" -> previous hand-ordered tuple.
    #   "vote"   -> six-model weighted voting over structural/template/CTPT/
    #               adaptive/MSE/causal evidence.  Lower returned key wins.
    RESIDUAL_CANDIDATE_SCORER_MODE = "vote"
    RESIDUAL_VOTE_MODEL_WEIGHTS = {
        "structural": 0.07,
        "template": 0.02,
        "ctpt": 0.34,
        "adaptive": 0.0,
        "mse": 0.06,
        "causal": 0.30,
    }
    # Start-position discovery is separated from anomaly triggering.  In late
    # discovery the anomaly detector only defines a suspicious region; before
    # expanding known-channel bits, the decoder scans onset contrast around the
    # trigger and keeps multiple start hypotheses without scoring intervals.
    RESIDUAL_SYNC_START_REGION_ENABLED = True
    RESIDUAL_SYNC_START_MIN_KNOWN_CHANNELS = 2
    RESIDUAL_SYNC_STARTS_PER_INTERVAL = 3
    RESIDUAL_SYNC_START_TOTAL_TOP_K = 4
    RESIDUAL_SYNC_START_INCLUDE_TRIGGER_FALLBACK = True
    RESIDUAL_SYNC_START_MIN_SEPARATION_RATIO = 0.35
    RESIDUAL_SYNC_START_ONSET_SCORE_FEATURES = (
        "log_onset_contrast",
        "log_post_energy",
        "log_pre_energy",
        "distance_intervals",
    )
    RESIDUAL_SYNC_START_ONSET_SCORE_INTERCEPT = -5.9963063656835285
    RESIDUAL_SYNC_START_ONSET_SCORE_WEIGHTS = {
        "log_onset_contrast": -1.2625209883334805,
        "log_post_energy": 0.21290798552511017,
        "log_pre_energy": -0.4845690222637278,
        "distance_intervals": -0.7609919666725982,
    }
    RESIDUAL_SYNC_START_ONSET_SCORE_FEATURE_MEAN = {
        "log_onset_contrast": 3.766390893593496,
        "log_post_energy": 0.6859853416540571,
        "log_pre_energy": 0.5566198737904728,
        "distance_intervals": 3.1307189542483655,
    }
    RESIDUAL_SYNC_START_ONSET_SCORE_FEATURE_STD = {
        "log_onset_contrast": 8.100355266557049,
        "log_post_energy": 0.8458575333609946,
        "log_pre_energy": 0.6702951454262014,
        "distance_intervals": 2.1452535375850204,
    }
    # A synchronization score maximum can land on the first strong diffusion
    # lobe rather than the effective signal onset.  Evaluate a small causal
    # packet before each sync peak so the downstream estimator can choose the
    # actual start instead of being forced to start late.
    RESIDUAL_SYNC_START_ONSET_BACKSHIFT_FRACTIONS = [0.5, 0.25, 0.0]
    # Adaptive candidate scoring learns amplitude/noise scale from already
    # accepted channels and the local residual window.  It keeps the scoring
    # relative to the current signal mixture instead of relying on one fixed
    # energy/MSE scale for every transmitter count.
    RESIDUAL_ADAPTIVE_SCORER_ENABLED = True
    RESIDUAL_ADAPTIVE_SCORER_MIN_KNOWN_CHANNELS = 1
    # Protocol-level interval constraints used by channel timing estimation.
    #
    # Modes for ablation:
    #   "none"        -> no interval constraint, closest to the original code.
    #   "global"      -> every channel uses INTERVAL_GLOBAL_CONSTRAINTS.
    #   "per_channel" -> channel k uses INTERVAL_PER_CHANNEL_CONSTRAINTS[k].
    #
    # Constraint format is a union of closed intervals.  A number is treated as
    # a singleton interval, so [14, 17, 21, 24] is equivalent to
    # [(14, 14), (17, 17), (21, 21), (24, 24)].  Ranges such as
    # [(10, 12), (15, 17)] are also supported.
    INTERVAL_CONSTRAINT_MODE = "none"
    INTERVAL_GLOBAL_CONSTRAINTS = [14, 17, 21, 24]
    INTERVAL_PER_CHANNEL_CONSTRAINTS = {
        1: [14],
        2: [17],
        3: [21],
        4: [24],
    }

    # Hard lower bound on estimated interval, applied in every constraint
    # mode (including "none").  Prevents the extrema estimator from fitting
    # spurious tiny intervals (e.g. 1) to noise peaks in the residual signal.
    INTERVAL_MIN_LOWER_BOUND = 5

    # Backward-compatible aliases for older scripts.  Prefer the
    # INTERVAL_*_CONSTRAINTS fields above for new ablation experiments.
    CHANNEL_INTERVAL_CANDIDATES = [14, 17, 21, 24]
    CHANNEL_INTERVAL_SEARCH_MIN = 5
    CHANNEL_INTERVAL_SEARCH_MAX = 50

    @staticmethod
    def normalize_interval_constraints(constraints):
        """Normalize interval constraints into a list of closed intervals."""
        if constraints is None:
            return None
        if isinstance(constraints, (int, float)):
            constraints = [constraints]

        normalized = []
        for item in constraints:
            if isinstance(item, (int, float)):
                low = high = float(item)
            else:
                try:
                    low, high = item
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        "Interval constraints must be numbers or "
                        "(min, max) pairs."
                    ) from exc
                low = float(low)
                high = float(high)
            if low <= 0 or high <= 0:
                raise ValueError("Interval constraints must be positive.")
            if low > high:
                raise ValueError(
                    f"Invalid interval constraint ({low}, {high})."
                )
            normalized.append((low, high))
        return normalized

    @staticmethod
    def get_interval_constraints(channel_index=None):
        """Return configured interval constraints for a channel index."""
        mode = Settings.INTERVAL_CONSTRAINT_MODE
        if mode == "none":
            return None
        if mode == "global":
            return Settings.normalize_interval_constraints(
                Settings.INTERVAL_GLOBAL_CONSTRAINTS
            )
        if mode == "per_channel":
            return Settings.normalize_interval_constraints(
                Settings.INTERVAL_PER_CHANNEL_CONSTRAINTS.get(channel_index)
            )
        raise ValueError(
            "INTERVAL_CONSTRAINT_MODE must be one of: "
            "'none', 'global', 'per_channel'."
        )

    @staticmethod
    def interval_constraints_to_estimator_args(constraints):
        """Split constraints into fixed candidates and continuous ranges."""
        constraints = Settings.normalize_interval_constraints(constraints)
        if constraints is None:
            return {
                "interval_ranges": None,
                "interval_candidates": None,
            }

        all_singletons = all(low == high for low, high in constraints)
        if all_singletons:
            return {
                "interval_ranges": constraints,
                "interval_candidates": [
                    int(round(low)) for low, _ in constraints
                ],
            }
        return {
            "interval_ranges": constraints,
            "interval_candidates": [
                int(round(low))
                for low, high in constraints
                if low == high
            ],
        }

    @staticmethod
    def get_interval_estimator_args(channel_index=None):
        """Return interval-estimation kwargs for a channel index."""
        constraints = Settings.get_interval_constraints(channel_index)
        return Settings.interval_constraints_to_estimator_args(constraints)
    RESIDUAL_LOOKBACK_SEARCH_ENABLED = False
    RESIDUAL_LOOKBACK_ON_FAILURE_ENABLED = True
    RESIDUAL_FORWARD_SEARCH_ENABLED = True
    RESIDUAL_BACKWARD_SEARCH_ENABLED = True
    RESIDUAL_SEARCH_MAX_STARTS = 3
    RESIDUAL_TRANSFORM_SEARCH_TOP_K = 2
    RESIDUAL_TRANSFORM_SEARCH_BACK_INTERVALS = 2
    RESIDUAL_TRANSFORM_SEARCH_FORWARD_INTERVALS = 6
    NEW_SIGNAL_RETRY_COOLDOWN_INTERVALS = 2

    # Robust preamble matching: when the residual is noisy or part of the
    # preamble is blurred, allow interval/start estimation from a subset of the
    # known preamble peak offsets.  This is especially useful for triangular
    # preambles because their non-uniform spacing remains identifiable even
    # when one peak is weak or missing.
    PREAMBLE_PARTIAL_MATCH_ENABLED = True
    PREAMBLE_PARTIAL_MATCH_MIN_PEAKS = 3

    # For expensive late-stage new-signal discovery, cheaply rank extension
    # combinations on the residual window and run full channel estimation only
    # on the most plausible candidates.
    RESIDUAL_CANDIDATE_PREFILTER_ENABLED = True
    RESIDUAL_CANDIDATE_PREFILTER_INTERVAL_ENABLED = True
    RESIDUAL_CANDIDATE_PREFILTER_MIN_COMBINATIONS = 512
    RESIDUAL_CANDIDATE_PREFILTER_TOP_K = 128
    # Extend-bit prefilter ranking:
    #   "baseline" -> original runtime rank: interval feasibility first, then
    #                 residual energy/roughness.
    #   "learned"  -> lightweight learned ranker over known-channel extension
    #                 features.  It intentionally avoids interval/template
    #                 fitting so the 4096 -> top-K stage stays cheap.
    RESIDUAL_CANDIDATE_PREFILTER_RANKER_MODE = 'learned'
    RESIDUAL_CANDIDATE_PREFILTER_LEARNED_WEIGHTS = {'candidate_rank_sum': 7.935959289515646,
     'energy_roughness_score': 8.68778114946704,
     'max_abs_known_corr': -2.269821343495219,
     'max_negative_known_corr': -0.05840857068609787,
     'mean_abs_known_corr': -6.868884263683113,
     'mean_negative_known_corr': -4.96022575867042,
     'pre_residual_energy': -1.5559019610587514}
    # Late candidate ranking should not let one high interval-estimator score
    # dominate interval choice. Aggregate support from several candidates
    # sharing the same interval, select the best interval(s) as a hard priority,
    # then rank candidates inside the selected interval by CTPT/template/MSE.
    RESIDUAL_INTERVAL_SUPPORT_AGGREGATION_ENABLED = True
    RESIDUAL_INTERVAL_SUPPORT_TOP_K = 4
    RESIDUAL_INTERVAL_SUPPORT_SELECTED_TOP_K = 3
    RESIDUAL_INTERVAL_SUPPORT_WEIGHT = 0.15
    # Interval-level ranker trained from real runtime residual rows.  The
    # pairwise/extrema estimator still generates interval candidates; this
    # ranker only pools their cheap diagnostics across the current trigger and
    # chooses a small interval set for downstream template/CTPT/causal scoring.
    RESIDUAL_INTERVAL_RANKER_MODE = "compact_ridge"
    RESIDUAL_INTERVAL_RANKER_FEATURES = [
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
    RESIDUAL_INTERVAL_RANKER_INTERCEPT = -0.1526902334985078
    RESIDUAL_INTERVAL_RANKER_WEIGHTS = {
        "support_count": 0.0011317833949469214,
        "unique_extend_count": -0.0003037217731156385,
        "top4_mean": -0.0025969559797983143,
        "second_score": 0.004531144988214776,
        "score_gap": 0.0035464513369622085,
        "max_hit_count": -0.031853501583600514,
        "mean_hit_count": 0.052688077792239406,
        "max_matched_peak_count": 0.052410300235983684,
        "min_err": 0.0004128974115073555,
        "mean_interval_vote_err": -0.013137182679198755,
        "best_extend_percentile": 0.015812452315766886,
    }
    # Optional runtime hook for collecting interval-ranker training rows from
    # real decoded residuals.  It is disabled by default and can be enabled by
    # setting INTERVAL_RANKER_TRAINING_DUMP_ENABLED from a benchmark script.
    INTERVAL_RANKER_TRAINING_DUMP_ENABLED = False
    INTERVAL_RANKER_TRAINING_DUMP_PATH = (
        "benchmarks/diagnostics/interval_ranker_training/"
        "interval_ranker_candidate_rows.csv"
    )
    INTERVAL_RANKER_TRAINING_TRUE_INTERVALS = {}
    INTERVAL_RANKER_TRAINING_RUN_ID = ""
    # After full candidate scoring, keep a small retry set for the acceptance
    # gate.  This prevents one high-ranked but physically invalid late
    # candidate from hiding the next plausible start/extension hypothesis.
    # Set to 1 to recover the original "best candidate only" behavior.
    RESIDUAL_CANDIDATE_ACCEPTANCE_RETRY_TOP_K = 8

    # Allowed preamble error rate for each supported detected-signal count.
    ALLOW_BITS_ERRORPEC_IN_DETECT = [0.4, 0.4, 0.4, 0.4]

    # Accumulated score required to trigger new-signal detection.
    NEW_SIGNAL_DETECT_THRESHOLD = 2

    # Recovery amount subtracted from the detection score after normal
    # observations.
    NEW_SIGNAL_DETECT_RECOVERY = 0.5

    # Fixed synchronization/check pattern inserted between preamble and payload.
    CHECK_CODE = "101010"

    # Default switch for runtime logging output.
    LOG_INIT_ENABLED = False

    # Default switch for saving logs to files.
    LOG_FILES_SAVE_ENABLED = False

    # Force decoder progress/status messages to be printed even when stdout is
    # not a TTY.  Keep disabled for parallel benchmarks; enable for one-off
    # 4-transmitter debugging runs.
    DECODER_PROGRESS_FORCE_PRINT = False
    DECODER_PROGRESS_PRINT_STEP = 5
    DECODER_DIAGNOSTIC_PLOTS_ENABLED = False
    DECODER_DIAGNOSTIC_PLOTS_DIR = "benchmarks/four_tx_channel_diagnostics"

    # Maximum worker count used for multiprocessing during hypothesis
    # evaluation.
    PROCESSING_MULTI_PROCESSING_NUM = 8

    # ------------------------------------------------------------------
    # Keypoint optimisation method
    #
    # Controls the algorithm used by ``ChanneModel_Rx.train_keypoint``
    # to search for the optimal key points.  All values are also
    # available as module-level aliases (see the end of this class
    # definition).
    # ------------------------------------------------------------------
    EXHAUSTIVE = "exhaustive"
    GOLDEN_SECTION = "golden_section"
    ALTERNATING = "alternating"

    # Default keypoint optimisation method.
    KEYPOINT_METHOD = ALTERNATING

    # ------------------------------------------------------------------
    # Viterbi generator bank
    #
    # Each G×G matrix defines a rate-1/G convolutional code with
    # constraint length G.  All rows start with 1 (feed-forward tap).
    # Larger G → more encoded bits per input bit → more sample-level
    # extension coverage at the same ``DEFAULT_EXTENDED_BITS_NUM``.
    # ------------------------------------------------------------------
    GENERATOR_BANK = {
        3: [[1, 1, 1],
            [1, 0, 1],
            [1, 1, 0]],
        4: [[1, 1, 1, 1],
            [1, 0, 1, 1],
            [1, 1, 0, 1],
            [1, 0, 0, 1]],
        5: [[1, 0, 1, 1, 1],
            [1, 0, 1, 0, 1],
            [1, 1, 0, 1, 1],
            [1, 1, 1, 0, 1],
            [1, 0, 0, 1, 1]],
        6: [[1, 0, 1, 1, 1, 1],
            [1, 0, 1, 0, 1, 1],
            [1, 1, 0, 1, 1, 1],
            [1, 1, 1, 0, 1, 1],
            [1, 0, 0, 1, 1, 1],
            [1, 1, 0, 0, 1, 1]],
        7: [[1, 0, 1, 1, 1, 1, 1],
            [1, 0, 1, 0, 1, 1, 1],
            [1, 1, 0, 1, 1, 1, 1],
            [1, 1, 1, 0, 1, 1, 1],
            [1, 0, 0, 1, 1, 1, 1],
            [1, 1, 0, 0, 1, 1, 1],
            [1, 1, 0, 1, 0, 0, 1]],
        8: [[1, 0, 1, 1, 1, 1, 1, 1],
            [1, 0, 1, 0, 1, 1, 1, 1],
            [1, 1, 0, 1, 1, 1, 1, 1],
            [1, 1, 1, 0, 1, 1, 1, 1],
            [1, 0, 0, 1, 1, 1, 1, 1],
            [1, 1, 0, 0, 1, 1, 1, 1],
            [1, 1, 0, 1, 0, 0, 1, 1],
            [1, 0, 1, 0, 0, 1, 0, 1]],
        9: [[1, 0, 1, 1, 1, 1, 1, 1, 1],
            [1, 0, 1, 0, 1, 1, 1, 1, 1],
            [1, 1, 0, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 0, 1, 1, 1, 1, 1],
            [1, 0, 0, 1, 1, 1, 1, 1, 1],
            [1, 1, 0, 0, 1, 1, 1, 1, 1],
            [1, 1, 0, 1, 0, 0, 1, 1, 1],
            [1, 0, 1, 0, 0, 1, 0, 1, 1],
            [1, 0, 0, 1, 0, 1, 1, 0, 1]],
        10: [[1, 0, 1, 1, 1, 1, 1, 1, 1, 1],
             [1, 0, 1, 0, 1, 1, 1, 1, 1, 1],
             [1, 1, 0, 1, 1, 1, 1, 1, 1, 1],
             [1, 1, 1, 0, 1, 1, 1, 1, 1, 1],
             [1, 0, 0, 1, 1, 1, 1, 1, 1, 1],
             [1, 1, 0, 0, 1, 1, 1, 1, 1, 1],
             [1, 1, 0, 1, 0, 0, 1, 1, 1, 1],
             [1, 0, 1, 0, 0, 1, 0, 1, 1, 1],
             [1, 0, 0, 1, 0, 1, 1, 0, 1, 1],
             [1, 1, 0, 0, 1, 0, 1, 1, 0, 1]],
    }

    # Active Viterbi generator size.  Use ``GENERATOR_BANK[GENERATOR_SIZE]``
    # to retrieve the corresponding matrix.
    GENERATOR_SIZE = 5
