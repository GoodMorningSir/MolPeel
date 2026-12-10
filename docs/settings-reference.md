# Settings reference

[README home](../README.md) › [Documentation index](../README.md#docs-index) › [Configure a receiver in Python](configuration.md#configure-a-receiver-in-python)

For a worked configuration, start with [Configure a MolPeel run](configuration.md). These are the 144 uppercase entries declared on `molpeel.Settings`. Boolean fields accept `True` or `False`. Counts and indices are integers. Probabilities and fractions are dimensionless. A linked collection in the default column opens its complete published values, including the full-precision fitted coefficients. The last column gives a concrete read site in the released package when one exists. Server-level settings and protocol fields have their own [server](server.md) and [protocol](configuration.md) guides.


## Signal, framing and initial fit

| Setting | Type | Default | Meaning and use | Source and read site |
| --- | --- | --- | --- | --- |
| `SIG_END` | `int` | `31` | Initial modeled response support on the simulation clock, in samples. The simulator rescales this value when its time base changes. | [Definition L12](../molpeel/config.py#L12) · [SimBase.py L51](../molpeel/sim/SimBase.py#L51) |
| `PEAK_POINT_EXCE_CUT` | `int` | `1` | Extra local peaks to retain beyond the number expected from the preamble. Integer count. | [Definition L15](../molpeel/config.py#L15) · [dynamic_decoder.py L1566](../molpeel/processing/dynamic_decoder.py#L1566) |
| `PREAMBLE_NUM` | `int` | `3` | Positive triangular-preamble order. Order 3 gives 1101001. An explicit preamble overrides it. | [Definition L20](../molpeel/config.py#L20) · [signal_utils.py L121](../molpeel/mcutils/signal_utils.py#L121) |
| `PREAMBLE_BITS` | `str or None` | `None` | Optional binary string beginning with 1. Both ends use this exact pattern when supplied. | [Definition L25](../molpeel/config.py#L25) · [signal_utils.py L117](../molpeel/mcutils/signal_utils.py#L117) |
| `PREAMBLE_CANDIDATES` | `list` | `['1111000', '1010101', '1111111']` | Candidate binary strings for preamble ablations. Assign a candidate to PREAMBLE_BITS to activate it. | [Definition L29](../molpeel/config.py#L29) · No runtime reader in the package. |
| `DEFAULT_PROB_THRESHOLD` | `float` | `0.0001` | Two-sided probability cutoff for an anomalous reconstruction error. A smaller cutoff is stricter. | [Definition L36](../molpeel/config.py#L36) · [anomaly_detector.py L30](../molpeel/mcutils/anomaly_detector.py#L30) |
| `SURE_ERR_PROB_THRESHOLD` | `float` | `1e-06` | Very low probability threshold that gives one error enough weight to trigger discovery. | [Definition L39](../molpeel/config.py#L39) · [dynamic_decoder.py L3889](../molpeel/processing/dynamic_decoder.py#L3889) |
| `DEFAULT_EXTENDED_BITS_NUM` | `int` | `3` | Number of extra information-bit choices explored in each coding-compatible extension. Increasing depth expands the joint search. | [Definition L43](../molpeel/config.py#L43) · [dynamic_decoder.py L522](../molpeel/processing/dynamic_decoder.py#L522) |
| `FINE_TUNE_ENABLE` | `bool` | `True` | Apply local timing and shape refinement after coarse fitting. | [Definition L46](../molpeel/config.py#L46) · [stationary_detector.py L937](../molpeel/processing/stationary_detector.py#L937) |

## Timing and peak estimation

| Setting | Type | Default | Meaning and use | Source and read site |
| --- | --- | --- | --- | --- |
| `CHANNEL_ESTIMATION_METHOD` | `str` | `'extrema'` | Select extrema, energy or hybrid timing estimation. Hybrid refines the energy initialization locally. | [Definition L54](../molpeel/config.py#L54) · [stationary_detector.py L1292](../molpeel/processing/stationary_detector.py#L1292) |
| `CHANNEL_ESTIMATION_ENERGY_FALLBACK_TO_EXTREMA` | `bool` | `True` | Retry with peak-based estimation when the energy method cannot fit the channel. | [Definition L55](../molpeel/config.py#L55) · [stationary_detector.py L1321](../molpeel/processing/stationary_detector.py#L1321) |
| `CHANNEL_ESTIMATION_ENERGY_MAX_START_INTERVALS` | `int` | `12` | Maximum start-search distance for the energy estimator, expressed in symbol intervals. | [Definition L56](../molpeel/config.py#L56) · [stationary_detector.py L1119](../molpeel/processing/stationary_detector.py#L1119) |
| `CHANNEL_ESTIMATION_ENERGY_PEAK_RADIUS` | `int or None` | `None` | Radius in samples around each expected energy peak. None selects the interval-dependent default. | [Definition L57](../molpeel/config.py#L57) · [stationary_detector.py L1127](../molpeel/processing/stationary_detector.py#L1127) |
| `CHANNEL_ESTIMATION_EXTREMA_SCORER` | `str` | `'pairwise_logistic'` | Use pairwise_logistic for the learned peak-pair proposal. The combination baseline matches preamble peaks geometrically. | [Definition L61](../molpeel/config.py#L61) · [stationary_detector.py L1479](../molpeel/processing/stationary_detector.py#L1479) |
| `CHANNEL_ESTIMATION_EXTREMA_INTERVAL_TOP_K` | `int` | `8` | Number of best interval proposals retained by peak voting. | [Definition L62](../molpeel/config.py#L62) · [stationary_detector.py L630](../molpeel/processing/stationary_detector.py#L630) |
| `CHANNEL_ESTIMATION_EXTREMA_START_RADIUS` | `int` | `2` | Declared neighborhood radius for extrema-based starts. The released receiver does not read this setting. | [Definition L63](../molpeel/config.py#L63) · No runtime reader in the package. |
| `CHANNEL_ESTIMATION_EXTREMA_MIN_HITS` | `int` | `2` | Minimum matching peaks supporting a timing candidate. | [Definition L64](../molpeel/config.py#L64) · [stationary_detector.py L716](../molpeel/processing/stationary_detector.py#L716) |
| `CHANNEL_ESTIMATION_EXTREMA_MAX_START_INTERVALS` | `int` | `10` | Upper start-search extent, in symbol intervals. | [Definition L65](../molpeel/config.py#L65) · [stationary_detector.py L679](../molpeel/processing/stationary_detector.py#L679) |
| `CHANNEL_ESTIMATION_EXTREMA_LATE_START_WEIGHT` | `float` | `0.8` | Penalty coefficient for proposals with later onsets. | [Definition L66](../molpeel/config.py#L66) · [stationary_detector.py L694](../molpeel/processing/stationary_detector.py#L694) |
| `CHANNEL_ESTIMATION_EXTREMA_START_TOP_K` | `int` | `32` | Maximum number of voted onset samples evaluated per interval. | [Definition L67](../molpeel/config.py#L67) · [stationary_detector.py L698](../molpeel/processing/stationary_detector.py#L698) |
| `CHANNEL_ESTIMATION_EXTREMA_PAIRWISE_APPLY_MIN_CHANNEL` | `int` | `4` | First channel index eligible for the learned late-channel timing decision. Indexing begins at 1. | [Definition L68](../molpeel/config.py#L68) · [dynamic_decoder.py L2683](../molpeel/processing/dynamic_decoder.py#L2683) |
| `CHANNEL_ESTIMATION_EXTREMA_PAIRWISE_FILTER_ENABLED` | `bool` | `True` | Use learned peak-pair evidence when filtering late candidate models. | [Definition L69](../molpeel/config.py#L69) · [dynamic_decoder.py L2681](../molpeel/processing/dynamic_decoder.py#L2681) |
| `CHANNEL_ESTIMATION_EXTREMA_PAIRWISE_OVERRIDE_ENABLED` | `bool` | `True` | Allow the pairwise timing fit to replace the geometric candidate when its checks pass. | [Definition L70](../molpeel/config.py#L70) · [stationary_detector.py L889](../molpeel/processing/stationary_detector.py#L889) |
| `CHANNEL_ESTIMATION_EXTREMA_PAIRWISE_FIT_ERR_CAP` | `float` | `200.0` | Upper clipping value for the fit-error feature of the learned peak-pair score. | [Definition L71](../molpeel/config.py#L71) · [stationary_detector.py L747](../molpeel/processing/stationary_detector.py#L747) |
| `CHANNEL_ESTIMATION_EXTREMA_PAIRWISE_WEIGHTS` | `dict` | [All 12 entries](../molpeel/config.py#L72) | Coefficients keyed by measured timing features. Use the complete feature-to-weight mapping linked in the default column. | [Definition L72](../molpeel/config.py#L72) · [stationary_detector.py L571](../molpeel/processing/stationary_detector.py#L571) |
| `CHANNEL_ESTIMATION_ENERGY_SCORER` | `str` | `'online_linear'` | Select online_linear for the trainable energy timing score or legacy for hand ordering. | [Definition L91](../molpeel/config.py#L91) · [stationary_detector.py L39](../molpeel/processing/stationary_detector.py#L39) |

## Online energy scorer

| Setting | Type | Default | Meaning and use | Source and read site |
| --- | --- | --- | --- | --- |
| `ENERGY_LEARNER_WARMUP_CHANNELS` | `int` | `3` | Early channel indices used as warm-up observations by the energy learner. | [Definition L92](../molpeel/config.py#L92) · [stationary_detector.py L56](../molpeel/processing/stationary_detector.py#L56) |
| `ENERGY_LEARNER_APPLY_MIN_CHANNEL` | `int` | `3` | First channel index eligible to apply the learned energy score. | [Definition L93](../molpeel/config.py#L93) · [stationary_detector.py L43](../molpeel/processing/stationary_detector.py#L43) |
| `ENERGY_LEARNER_MIN_TRAINING_EVENTS` | `int` | `2` | Minimum number of observed updates before applying the energy score. | [Definition L94](../molpeel/config.py#L94) · [stationary_detector.py L47](../molpeel/processing/stationary_detector.py#L47) |
| `ENERGY_LEARNER_LEARNING_RATE` | `float` | `0.12` | Step size per online weight update. | [Definition L95](../molpeel/config.py#L95) · [stationary_detector.py L172](../molpeel/processing/stationary_detector.py#L172) |
| `ENERGY_LEARNER_MARGIN` | `float` | `0.75` | Target positive-versus-negative score margin during the online update. | [Definition L96](../molpeel/config.py#L96) · [stationary_detector.py L173](../molpeel/processing/stationary_detector.py#L173) |
| `ENERGY_LEARNER_WEIGHT_DECAY` | `float` | `0.01` | Coefficient shrinking online weights at each update. | [Definition L97](../molpeel/config.py#L97) · [stationary_detector.py L189](../molpeel/processing/stationary_detector.py#L189) |
| `ENERGY_LEARNER_MAX_NEGATIVES` | `int` | `96` | Maximum number of negative candidates used by an update. | [Definition L98](../molpeel/config.py#L98) · [stationary_detector.py L170](../molpeel/processing/stationary_detector.py#L170) |
| `ENERGY_LEARNER_VERBOSE` | `bool` | `False` | Print the online learner's diagnostic messages. | [Definition L99](../molpeel/config.py#L99) · [dynamic_decoder.py L2431](../molpeel/processing/dynamic_decoder.py#L2431) |
| `ENERGY_LEARNER_INITIAL_WEIGHTS` | `dict` | [All 8 entries](../molpeel/config.py#L100) | Initial linear weights keyed by normalized energy features for a new learner. | [Definition L100](../molpeel/config.py#L100) · [stationary_detector.py L29](../molpeel/processing/stationary_detector.py#L29) |

## Known-channel modes

| Setting | Type | Default | Meaning and use | Source and read site |
| --- | --- | --- | --- | --- |
| `ORACLE_CHANNEL_PARAMS_ENABLED` | `bool` | `False` | Simulation CLI mode using supplied intervals and offsets while fitting a footprint from the mixture. | [Definition L115](../molpeel/config.py#L115) · [cli.py L151](../molpeel/cli.py#L151) |
| `FULL_ORACLE_CHANNEL_INFO_ENABLED` | `bool` | `False` | Simulation CLI mode using known timing and an isolated clean probe for each channel. | [Definition L122](../molpeel/config.py#L122) · [cli.py L152](../molpeel/cli.py#L152) |
| `ORACLE_EFFECTIVE_ONSET_RATIO` | `float` | `0.01` | Fraction of a probe's peak used to locate the effective onset in the clean-template oracle. | [Definition L126](../molpeel/config.py#L126) · [cli.py L289](../molpeel/cli.py#L289) |

## Footprint correction

| Setting | Type | Default | Meaning and use | Source and read site |
| --- | --- | --- | --- | --- |
| `RESIDUAL_CHANNEL_CORRECTION_ENABLED` | `bool` | `True` | Learn a per-release correction from the known validation prefix. | [Definition L131](../molpeel/config.py#L131) · [channel_model.py L404](../molpeel/models/channel_model.py#L404) |
| `RESIDUAL_CORRECTION_RIDGE` | `float` | `0.01` | Nonnegative coefficient penalizing the size of the template correction. | [Definition L132](../molpeel/config.py#L132) · [channel_model.py L444](../molpeel/models/channel_model.py#L444) |
| `RESIDUAL_CORRECTION_SMOOTHNESS` | `float` | `0.1` | Nonnegative coefficient penalizing the correction's second differences. | [Definition L133](../molpeel/config.py#L133) · [channel_model.py L447](../molpeel/models/channel_model.py#L447) |
| `RESIDUAL_INITIAL_CORRECTION_MAX_NORM_RATIO` | `float` | `0.15` | Cap on the correction norm relative to the initial channel's base template norm. | [Definition L134](../molpeel/config.py#L134) · [channel_model.py L470](../molpeel/models/channel_model.py#L470) |
| `RESIDUAL_INITIAL_CORRECTION_LEARNING_RATE` | `float` | `0.15` | Fraction of the estimated correction applied to the first footprint. | [Definition L135](../molpeel/config.py#L135) · [channel_model.py L479](../molpeel/models/channel_model.py#L479) |
| `RESIDUAL_CANDIDATE_CORRECTION_MAX_NORM_RATIO` | `float` | `0.75` | Relative norm cap when correcting a newly proposed footprint. | [Definition L136](../molpeel/config.py#L136) · [dynamic_decoder.py L3779](../molpeel/processing/dynamic_decoder.py#L3779) |
| `RESIDUAL_CANDIDATE_CORRECTION_LEARNING_RATE` | `float` | `0.75` | Fraction of correction applied to a candidate footprint. | [Definition L137](../molpeel/config.py#L137) · [dynamic_decoder.py L3776](../molpeel/processing/dynamic_decoder.py#L3776) |

## Discovery and candidate admission

| Setting | Type | Default | Meaning and use | Source and read site |
| --- | --- | --- | --- | --- |
| `RESIDUAL_NEW_SIGNAL_DETECTION_ENABLED` | `bool` | `True` | Enable residual-aware prediction and scoring during new-channel discovery. | [Definition L142](../molpeel/config.py#L142) · [dynamic_decoder.py L541](../molpeel/processing/dynamic_decoder.py#L541) |
| `RESIDUAL_CANDIDATE_MIN_IMPROVEMENT_RATIO` | `float` | `0.05` | Minimum fractional improvement expected from adding a proposed channel. | [Definition L143](../molpeel/config.py#L143) · [dynamic_decoder.py L2353](../molpeel/processing/dynamic_decoder.py#L2353) |
| `RESIDUAL_LATE_CANDIDATE_MIN_IMPROVEMENT_RATIO` | `float` | `0.0` | Fractional improvement threshold in the late-channel regime. | [Definition L144](../molpeel/config.py#L144) · [dynamic_decoder.py L2359](../molpeel/processing/dynamic_decoder.py#L2359) |
| `RESIDUAL_CANDIDATE_START_REFINEMENT_ENABLED` | `bool` | `True` | Re-evaluate nearby sample positions for a proposed start. | [Definition L145](../molpeel/config.py#L145) · [dynamic_decoder.py L2269](../molpeel/processing/dynamic_decoder.py#L2269) |
| `RESIDUAL_CANDIDATE_START_RADIUS_INTERVALS` | `int` | `1` | Start refinement radius for an early candidate, in symbol intervals. | [Definition L146](../molpeel/config.py#L146) · [dynamic_decoder.py L2567](../molpeel/processing/dynamic_decoder.py#L2567) |
| `RESIDUAL_LATE_CANDIDATE_START_RADIUS_INTERVALS` | `int` | `4` | Wider late-candidate start refinement radius, in symbol intervals. | [Definition L147](../molpeel/config.py#L147) · [dynamic_decoder.py L2574](../molpeel/processing/dynamic_decoder.py#L2574) |
| `RESIDUAL_REESTIMATE_AFTER_REFINEMENT_ENABLED` | `bool` | `True` | Fit channel parameters again after refining the onset. | [Definition L148](../molpeel/config.py#L148) · [dynamic_decoder.py L2300](../molpeel/processing/dynamic_decoder.py#L2300) |
| `RESIDUAL_REESTIMATE_KNOWN_CHANNELS_MIN` | `int` | `2` | Number of already known channels needed for late-candidate re-estimation. | [Definition L149](../molpeel/config.py#L149) · [dynamic_decoder.py L586](../molpeel/processing/dynamic_decoder.py#L586) |
| `SEED_DETECTED_CHANNEL_PREFIX_ENABLED` | `bool` | `True` | Initialize a newly accepted channel with its known prefix. | [Definition L150](../molpeel/config.py#L150) · [dynamic_decoder.py L2398](../molpeel/processing/dynamic_decoder.py#L2398) |
| `RESIDUAL_LATE_PREAMBLE_STRUCTURE_SCORING_ENABLED` | `bool` | `True` | Include energy at expected preamble pulse positions when ranking late candidates. | [Definition L156](../molpeel/config.py#L156) · [dynamic_decoder.py L3639](../molpeel/processing/dynamic_decoder.py#L3639) |
| `RESIDUAL_LATE_STRUCTURAL_ACCEPT_ENABLED` | `bool` | `True` | Permit admission based on strong preamble structure. | [Definition L157](../molpeel/config.py#L157) · [dynamic_decoder.py L3018](../molpeel/processing/dynamic_decoder.py#L3018) |
| `RESIDUAL_LATE_STRUCTURAL_ACCEPT_MIN_HIT_FRACTION` | `float` | `0.75` | Minimum fraction of expected pulses hit for structural admission. | [Definition L158](../molpeel/config.py#L158) · [dynamic_decoder.py L3038](../molpeel/processing/dynamic_decoder.py#L3038) |
| `RESIDUAL_LATE_STRUCTURAL_ACCEPT_MIN_ENERGY_RATIO` | `float` | `2.5` | Minimum relative pulse-energy contrast for structural admission. | [Definition L159](../molpeel/config.py#L159) · [dynamic_decoder.py L3040](../molpeel/processing/dynamic_decoder.py#L3040) |
| `RESIDUAL_LATE_STRUCTURAL_ACCEPT_MIN_ENERGY_FLOOR` | `float` | `0.2` | Floor on the normalized pulse-energy feature for structural admission. | [Definition L160](../molpeel/config.py#L160) · [dynamic_decoder.py L3042](../molpeel/processing/dynamic_decoder.py#L3042) |
| `RESIDUAL_FINAL_ACCEPTANCE_GATE_ENABLED` | `bool` | `False` | Apply the final conservative candidate-quality gate. | [Definition L164](../molpeel/config.py#L164) · [dynamic_decoder.py L2920](../molpeel/processing/dynamic_decoder.py#L2920) |
| `RESIDUAL_LATE_ACCEPT_MAX_PRE_START_ENERGY_RATIO` | `float` | `0.5` | Maximum relative unexplained energy before a late candidate's onset. | [Definition L169](../molpeel/config.py#L169) · [dynamic_decoder.py L3036](../molpeel/processing/dynamic_decoder.py#L3036) |
| `RESIDUAL_DISCOVERY_CONFIRMATION_ENABLED` | `bool` | `False` | Require additional onset and counterfactual checks when confirming discovery. | [Definition L174](../molpeel/config.py#L174) · [dynamic_decoder.py L2636](../molpeel/processing/dynamic_decoder.py#L2636) |
| `RESIDUAL_DISCOVERY_MULTI_HYPOTHESIS_ENABLED` | `bool` | `True` | Collect and compare multiple candidate fits across starts before admission. | [Definition L175](../molpeel/config.py#L175) · [dynamic_decoder.py L584](../molpeel/processing/dynamic_decoder.py#L584) |
| `RESIDUAL_DISCOVERY_ONSET_CONTRAST_ENABLED` | `bool` | `True` | Use pre/post-onset contrast when confirming a newly detected channel. | [Definition L176](../molpeel/config.py#L176) · [dynamic_decoder.py L2972](../molpeel/processing/dynamic_decoder.py#L2972) |
| `RESIDUAL_DISCOVERY_MIN_ONSET_CONTRAST` | `float` | `1.05` | Minimum post-onset to pre-onset contrast accepted by that check. | [Definition L177](../molpeel/config.py#L177) · [dynamic_decoder.py L2975](../molpeel/processing/dynamic_decoder.py#L2975) |
| `RESIDUAL_DISCOVERY_COUNTERFACTUAL_ENABLED` | `bool` | `True` | Score residual improvement around the anomaly trigger after adding the proposed channel. | [Definition L178](../molpeel/config.py#L178) · [dynamic_decoder.py L2979](../molpeel/processing/dynamic_decoder.py#L2979) |
| `RESIDUAL_DISCOVERY_MIN_TRIGGER_IMPROVEMENT` | `float` | `0.02` | Minimum fractional error reduction in the trigger window. | [Definition L179](../molpeel/config.py#L179) · [dynamic_decoder.py L2984](../molpeel/processing/dynamic_decoder.py#L2984) |
| `RESIDUAL_DISCOVERY_COUNTERFACTUAL_INTERVALS` | `int` | `10` | Length of the counterfactual scoring window in symbol intervals. | [Definition L180](../molpeel/config.py#L180) · [dynamic_decoder.py L2501](../molpeel/processing/dynamic_decoder.py#L2501) |
| `RESIDUAL_DISCOVERY_MAX_EARLY_START_INTERVALS` | `float` | `4.0` | Permitted early-onset distance from the trigger, in symbol intervals. | [Definition L181](../molpeel/config.py#L181) · [dynamic_decoder.py L1046](../molpeel/processing/dynamic_decoder.py#L1046) |
| `RESIDUAL_DISCOVERY_COUNTERFACTUAL_ACCEPT_ENABLED` | `bool` | `True` | Permit a late candidate to pass on strong counterfactual evidence. | [Definition L182](../molpeel/config.py#L182) · [dynamic_decoder.py L2993](../molpeel/processing/dynamic_decoder.py#L2993) |
| `RESIDUAL_DISCOVERY_COUNTERFACTUAL_MIN_HIT_FRACTION` | `float` | `0.5` | Minimum fraction of expected pulses hit on that admission path. | [Definition L183](../molpeel/config.py#L183) · [dynamic_decoder.py L3011](../molpeel/processing/dynamic_decoder.py#L3011) |
| `RESIDUAL_DISCOVERY_COUNTERFACTUAL_MIN_ENERGY_FLOOR` | `float` | `0.15` | Minimum normalized pulse-energy floor on that admission path. | [Definition L184](../molpeel/config.py#L184) · [dynamic_decoder.py L3013](../molpeel/processing/dynamic_decoder.py#L3013) |
| `RESIDUAL_TRANSFORM_SYNC_RANKING_ENABLED` | `bool` | `True` | Include transform-domain synchronization evidence in late candidate ranking. | [Definition L190](../molpeel/config.py#L190) · [dynamic_decoder.py L2721](../molpeel/processing/dynamic_decoder.py#L2721) |
| `RESIDUAL_TRANSFORM_SYNC_MIN_KNOWN_CHANNELS` | `int` | `3` | Number of previously known channels required to use transform synchronization ranking. | [Definition L191](../molpeel/config.py#L191) · [dynamic_decoder.py L836](../molpeel/processing/dynamic_decoder.py#L836) |
| `RESIDUAL_CANDIDATE_SCORER_MODE` | `str` | `'vote'` | Choose vote for weighted component scores or legacy for hand-ordered candidate ranking. | [Definition L196](../molpeel/config.py#L196) · [dynamic_decoder.py L2678](../molpeel/processing/dynamic_decoder.py#L2678) |
| `RESIDUAL_VOTE_MODEL_WEIGHTS` | `dict` | [All 6 entries](../molpeel/config.py#L197) | Weights of the six candidate-vote components. Keys identify structural, template, projection, adaptive, error and causal evidence. | [Definition L197](../molpeel/config.py#L197) · [dynamic_decoder.py L2775](../molpeel/processing/dynamic_decoder.py#L2775) |

## Onset proposals and scoring

| Setting | Type | Default | Meaning and use | Source and read site |
| --- | --- | --- | --- | --- |
| `RESIDUAL_SYNC_START_REGION_ENABLED` | `bool` | `True` | Propose several starts in the region around an anomaly trigger. | [Definition L209](../molpeel/config.py#L209) · [dynamic_decoder.py L636](../molpeel/processing/dynamic_decoder.py#L636) |
| `RESIDUAL_SYNC_START_MIN_KNOWN_CHANNELS` | `int` | `2` | Minimum number of known channels at which regional onset search is eligible. | [Definition L210](../molpeel/config.py#L210) · [dynamic_decoder.py L555](../molpeel/processing/dynamic_decoder.py#L555) |
| `RESIDUAL_SYNC_STARTS_PER_INTERVAL` | `int` | `3` | Maximum onset hypotheses retained per candidate interval. | [Definition L211](../molpeel/config.py#L211) · [dynamic_decoder.py L1010](../molpeel/processing/dynamic_decoder.py#L1010) |
| `RESIDUAL_SYNC_START_TOTAL_TOP_K` | `int` | `4` | Overall cap on regional start proposals. | [Definition L212](../molpeel/config.py#L212) · [dynamic_decoder.py L720](../molpeel/processing/dynamic_decoder.py#L720) |
| `RESIDUAL_SYNC_START_INCLUDE_TRIGGER_FALLBACK` | `bool` | `True` | Include the anomaly trigger as a fallback start position. | [Definition L213](../molpeel/config.py#L213) · [dynamic_decoder.py L668](../molpeel/processing/dynamic_decoder.py#L668) |
| `RESIDUAL_SYNC_START_MIN_SEPARATION_RATIO` | `float` | `0.35` | Minimum separation between retained starts as a fraction of a symbol interval. | [Definition L214](../molpeel/config.py#L214) · [dynamic_decoder.py L821](../molpeel/processing/dynamic_decoder.py#L821) |
| `RESIDUAL_SYNC_START_ONSET_SCORE_FEATURES` | `tuple` | [All 4 entries](../molpeel/config.py#L215) | Ordered feature names for the linear onset score. Preserve ordering with weights and normalization tables. | [Definition L215](../molpeel/config.py#L215) · [dynamic_decoder.py L738](../molpeel/processing/dynamic_decoder.py#L738) |
| `RESIDUAL_SYNC_START_ONSET_SCORE_INTERCEPT` | `float` | `-5.9963063656835285` | Constant offset of the fitted onset score. | [Definition L221](../molpeel/config.py#L221) · [dynamic_decoder.py L742](../molpeel/processing/dynamic_decoder.py#L742) |
| `RESIDUAL_SYNC_START_ONSET_SCORE_WEIGHTS` | `dict` | [All 4 entries](../molpeel/config.py#L222) | Fitted coefficient per onset feature. | [Definition L222](../molpeel/config.py#L222) · [dynamic_decoder.py L739](../molpeel/processing/dynamic_decoder.py#L739) |
| `RESIDUAL_SYNC_START_ONSET_SCORE_FEATURE_MEAN` | `dict` | [All 4 entries](../molpeel/config.py#L228) | Training mean for centering each onset feature at inference. | [Definition L228](../molpeel/config.py#L228) · [dynamic_decoder.py L740](../molpeel/processing/dynamic_decoder.py#L740) |
| `RESIDUAL_SYNC_START_ONSET_SCORE_FEATURE_STD` | `dict` | [All 4 entries](../molpeel/config.py#L234) | Training standard deviation for scaling each onset feature at inference. | [Definition L234](../molpeel/config.py#L234) · [dynamic_decoder.py L741](../molpeel/processing/dynamic_decoder.py#L741) |
| `RESIDUAL_SYNC_START_ONSET_BACKSHIFT_FRACTIONS` | `list` | `[0.5, 0.25, 0.0]` | Declared backward shifts as fractions of an interval. The active onset search computes its candidate positions independently of this list. | [Definition L244](../molpeel/config.py#L244) · No runtime reader in the package. |
| `RESIDUAL_ADAPTIVE_SCORER_ENABLED` | `bool` | `True` | Estimate a candidate-scoring profile using the current observation and confirmed channels. | [Definition L249](../molpeel/config.py#L249) · [dynamic_decoder.py L2835](../molpeel/processing/dynamic_decoder.py#L2835) |
| `RESIDUAL_ADAPTIVE_SCORER_MIN_KNOWN_CHANNELS` | `int` | `1` | Number of confirmed channels needed to use adaptive scoring. | [Definition L250](../molpeel/config.py#L250) · [dynamic_decoder.py L2839](../molpeel/processing/dynamic_decoder.py#L2839) |

## Symbol interval constraints

| Setting | Type | Default | Meaning and use | Source and read site |
| --- | --- | --- | --- | --- |
| `INTERVAL_CONSTRAINT_MODE` | `str` | `'none'` | Select none, global or per_channel to control allowed symbol intervals. | [Definition L262](../molpeel/config.py#L262) · [config.py L316](../molpeel/config.py#L316) |
| `INTERVAL_GLOBAL_CONSTRAINTS` | `list` | `[14, 17, 21, 24]` | For global mode, union of positive intervals in samples per symbol. A number represents a singleton and a pair denotes a closed range. | [Definition L263](../molpeel/config.py#L263) · [config.py L321](../molpeel/config.py#L321) |
| `INTERVAL_PER_CHANNEL_CONSTRAINTS` | `dict` | `{1: [14], 2: [17], 3: [21], 4: [24]}` | For per_channel mode, map 1-based channel indices to lists of allowed intervals. | [Definition L264](../molpeel/config.py#L264) · [config.py L325](../molpeel/config.py#L325) |
| `INTERVAL_MIN_LOWER_BOUND` | `int` | `5` | Hard minimum allowed estimated interval in samples per coded symbol. | [Definition L274](../molpeel/config.py#L274) · [stationary_detector.py L513](../molpeel/processing/stationary_detector.py#L513) |
| `CHANNEL_INTERVAL_CANDIDATES` | `list` | `[14, 17, 21, 24]` | Historical list of nominal symbol intervals. Set INTERVAL_CONSTRAINT_MODE and its associated constraints to restrict the active search. | [Definition L278](../molpeel/config.py#L278) · No runtime reader in the package. |
| `CHANNEL_INTERVAL_SEARCH_MIN` | `int` | `5` | Lower bound for the unconstrained timing search, in samples per symbol. | [Definition L279](../molpeel/config.py#L279) · [dynamic_decoder.py L851](../molpeel/processing/dynamic_decoder.py#L851) |
| `CHANNEL_INTERVAL_SEARCH_MAX` | `int` | `50` | Upper bound for the unconstrained timing search, in samples per symbol. | [Definition L280](../molpeel/config.py#L280) · [dynamic_decoder.py L852](../molpeel/processing/dynamic_decoder.py#L852) |

## Search windows and preamble matching

| Setting | Type | Default | Meaning and use | Source and read site |
| --- | --- | --- | --- | --- |
| `RESIDUAL_LOOKBACK_SEARCH_ENABLED` | `bool` | `False` | Explore alternative start positions before committing to the first search. | [Definition L364](../molpeel/config.py#L364) · [dynamic_decoder.py L542](../molpeel/processing/dynamic_decoder.py#L542) |
| `RESIDUAL_LOOKBACK_ON_FAILURE_ENABLED` | `bool` | `True` | Enable the fallback alternative-start search for late discovery. | [Definition L365](../molpeel/config.py#L365) · [dynamic_decoder.py L553](../molpeel/processing/dynamic_decoder.py#L553) |
| `RESIDUAL_FORWARD_SEARCH_ENABLED` | `bool` | `True` | Include positions after the anomaly in the start search. | [Definition L366](../molpeel/config.py#L366) · [dynamic_decoder.py L703](../molpeel/processing/dynamic_decoder.py#L703) |
| `RESIDUAL_BACKWARD_SEARCH_ENABLED` | `bool` | `True` | Include positions before the anomaly in the start search. | [Definition L367](../molpeel/config.py#L367) · [dynamic_decoder.py L677](../molpeel/processing/dynamic_decoder.py#L677) |
| `RESIDUAL_SEARCH_MAX_STARTS` | `int` | `3` | Cap on the number of alternative start samples retained. | [Definition L368](../molpeel/config.py#L368) · [dynamic_decoder.py L722](../molpeel/processing/dynamic_decoder.py#L722) |
| `RESIDUAL_TRANSFORM_SEARCH_TOP_K` | `int` | `2` | Declared count of transform-based start proposals. This field has no direct read in the released search. | [Definition L369](../molpeel/config.py#L369) · No runtime reader in the package. |
| `RESIDUAL_TRANSFORM_SEARCH_BACK_INTERVALS` | `int` | `2` | Search distance before the trigger in symbol intervals. | [Definition L370](../molpeel/config.py#L370) · [dynamic_decoder.py L1044](../molpeel/processing/dynamic_decoder.py#L1044) |
| `RESIDUAL_TRANSFORM_SEARCH_FORWARD_INTERVALS` | `int` | `6` | Search distance after the trigger in symbol intervals. | [Definition L371](../molpeel/config.py#L371) · [dynamic_decoder.py L881](../molpeel/processing/dynamic_decoder.py#L881) |
| `NEW_SIGNAL_RETRY_COOLDOWN_INTERVALS` | `int` | `2` | Delay after a discovery attempt before trying again, in symbol intervals. | [Definition L372](../molpeel/config.py#L372) · [dynamic_decoder.py L3948](../molpeel/processing/dynamic_decoder.py#L3948) |
| `PREAMBLE_PARTIAL_MATCH_ENABLED` | `bool` | `True` | Allow timing proposals supported by a subset of preamble peaks. | [Definition L379](../molpeel/config.py#L379) · [dynamic_decoder.py L1492](../molpeel/processing/dynamic_decoder.py#L1492) |
| `PREAMBLE_PARTIAL_MATCH_MIN_PEAKS` | `int` | `3` | Minimum matched peak count for a partial preamble. | [Definition L380](../molpeel/config.py#L380) · [dynamic_decoder.py L1490](../molpeel/processing/dynamic_decoder.py#L1490) |

## Extension filtering and interval ranking

| Setting | Type | Default | Meaning and use | Source and read site |
| --- | --- | --- | --- | --- |
| `RESIDUAL_CANDIDATE_PREFILTER_ENABLED` | `bool` | `True` | Rank extension combinations cheaply before expensive candidate fits. | [Definition L385](../molpeel/config.py#L385) · [dynamic_decoder.py L1219](../molpeel/processing/dynamic_decoder.py#L1219) |
| `RESIDUAL_CANDIDATE_PREFILTER_INTERVAL_ENABLED` | `bool` | `True` | Include interval-feasibility evidence in prefilter ranking. | [Definition L386](../molpeel/config.py#L386) · [dynamic_decoder.py L1455](../molpeel/processing/dynamic_decoder.py#L1455) |
| `RESIDUAL_CANDIDATE_PREFILTER_MIN_COMBINATIONS` | `int` | `512` | Apply the prefilter only above this number of joint combinations. | [Definition L387](../molpeel/config.py#L387) · [dynamic_decoder.py L1221](../molpeel/processing/dynamic_decoder.py#L1221) |
| `RESIDUAL_CANDIDATE_PREFILTER_TOP_K` | `int` | `128` | Maximum combinations sent on for full fitting when the prefilter is active. | [Definition L388](../molpeel/config.py#L388) · [dynamic_decoder.py L1225](../molpeel/processing/dynamic_decoder.py#L1225) |
| `RESIDUAL_CANDIDATE_PREFILTER_RANKER_MODE` | `str` | `'learned'` | Select learned feature weights or the baseline ordering. | [Definition L395](../molpeel/config.py#L395) · [dynamic_decoder.py L1243](../molpeel/processing/dynamic_decoder.py#L1243) |
| `RESIDUAL_CANDIDATE_PREFILTER_LEARNED_WEIGHTS` | `dict` | [All 7 entries](../molpeel/config.py#L396) | Coefficients keyed by residual and known-channel features used before fitting. | [Definition L396](../molpeel/config.py#L396) · [dynamic_decoder.py L1430](../molpeel/processing/dynamic_decoder.py#L1430) |
| `RESIDUAL_INTERVAL_SUPPORT_AGGREGATION_ENABLED` | `bool` | `True` | Pool evidence across candidates supporting the same interval. | [Definition L407](../molpeel/config.py#L407) · [dynamic_decoder.py L2071](../molpeel/processing/dynamic_decoder.py#L2071) |
| `RESIDUAL_INTERVAL_SUPPORT_TOP_K` | `int` | `4` | Number of high-ranking support rows considered when pooling an interval's evidence. | [Definition L408](../molpeel/config.py#L408) · [dynamic_decoder.py L2089](../molpeel/processing/dynamic_decoder.py#L2089) |
| `RESIDUAL_INTERVAL_SUPPORT_SELECTED_TOP_K` | `int` | `3` | Maximum favored interval groups used to prioritize candidate fits. | [Definition L409](../molpeel/config.py#L409) · [dynamic_decoder.py L2115](../molpeel/processing/dynamic_decoder.py#L2115) |
| `RESIDUAL_INTERVAL_SUPPORT_WEIGHT` | `float` | `0.15` | Historical interval-support weight. The released ranking path has no direct read of this scalar. | [Definition L410](../molpeel/config.py#L410) · No runtime reader in the package. |
| `RESIDUAL_INTERVAL_RANKER_MODE` | `str` | `'compact_ridge'` | compact_ridge enables the released fitted interval score. | [Definition L415](../molpeel/config.py#L415) · [dynamic_decoder.py L2005](../molpeel/processing/dynamic_decoder.py#L2005) |
| `RESIDUAL_INTERVAL_RANKER_FEATURES` | `list` | [All 11 entries](../molpeel/config.py#L416) | Ordered names of the features supplied to the compact ridge score. | [Definition L416](../molpeel/config.py#L416) · [dynamic_decoder.py L2009](../molpeel/processing/dynamic_decoder.py#L2009) |
| `RESIDUAL_INTERVAL_RANKER_INTERCEPT` | `float` | `-0.1526902334985078` | Constant offset of the fitted interval score. | [Definition L429](../molpeel/config.py#L429) · [dynamic_decoder.py L2008](../molpeel/processing/dynamic_decoder.py#L2008) |
| `RESIDUAL_INTERVAL_RANKER_WEIGHTS` | `dict` | [All 11 entries](../molpeel/config.py#L430) | Coefficient for each named pooled interval feature. | [Definition L430](../molpeel/config.py#L430) · [dynamic_decoder.py L2007](../molpeel/processing/dynamic_decoder.py#L2007) |

## Optional diagnostic records

| Setting | Type | Default | Meaning and use | Source and read site |
| --- | --- | --- | --- | --- |
| `INTERVAL_RANKER_TRAINING_DUMP_ENABLED` | `bool` | `False` | Write candidate feature diagnostics while running the decoder. | [Definition L446](../molpeel/config.py#L446) · [dynamic_decoder.py L1815](../molpeel/processing/dynamic_decoder.py#L1815) |
| `INTERVAL_RANKER_TRAINING_DUMP_PATH` | `str` | [All 82 entries](../molpeel/config.py#L447) | Local output path for optional interval-ranking diagnostic rows. | [Definition L447](../molpeel/config.py#L447) · [dynamic_decoder.py L1914](../molpeel/processing/dynamic_decoder.py#L1914) |
| `INTERVAL_RANKER_TRAINING_TRUE_INTERVALS` | `dict` | `{}` | Optional simulation ground-truth labels attached to diagnostic rows. | [Definition L451](../molpeel/config.py#L451) · [dynamic_decoder.py L1824](../molpeel/processing/dynamic_decoder.py#L1824) |
| `INTERVAL_RANKER_TRAINING_RUN_ID` | `str` | `''` | Text identifier attached to diagnostic rows from a run. | [Definition L452](../molpeel/config.py#L452) · [dynamic_decoder.py L1834](../molpeel/processing/dynamic_decoder.py#L1834) |

## Admission and verification

| Setting | Type | Default | Meaning and use | Source and read site |
| --- | --- | --- | --- | --- |
| `RESIDUAL_CANDIDATE_ACCEPTANCE_RETRY_TOP_K` | `int` | `8` | Maximum number of ranked candidates retried for admission. | [Definition L457](../molpeel/config.py#L457) · [dynamic_decoder.py L1175](../molpeel/processing/dynamic_decoder.py#L1175) |
| `ALLOW_BITS_ERRORPEC_IN_DETECT` | `list` | `[0.4, 0.4, 0.4, 0.4]` | Per-channel maximum prefix bit error fractions. Entries correspond to channel counts 1 through 4. | [Definition L460](../molpeel/config.py#L460) · [dynamic_decoder.py L3977](../molpeel/processing/dynamic_decoder.py#L3977) |
| `NEW_SIGNAL_DETECT_THRESHOLD` | `int` | `2` | Accumulated anomaly evidence that triggers a search. | [Definition L463](../molpeel/config.py#L463) · [dynamic_decoder.py L3892](../molpeel/processing/dynamic_decoder.py#L3892) |
| `NEW_SIGNAL_DETECT_RECOVERY` | `float` | `0.5` | Evidence subtracted after a normal observation. | [Definition L467](../molpeel/config.py#L467) · [dynamic_decoder.py L3899](../molpeel/processing/dynamic_decoder.py#L3899) |
| `CHECK_CODE` | `str` | `'101010'` | Binary verification string appended to the preamble before the coded payload. Match at both ends. | [Definition L470](../molpeel/config.py#L470) · [channel_model.py L258](../molpeel/models/channel_model.py#L258) |

## Logging and process limits

| Setting | Type | Default | Meaning and use | Source and read site |
| --- | --- | --- | --- | --- |
| `LOG_INIT_ENABLED` | `bool` | `False` | Initial switch for the shared logger, read when its module is imported. | [Definition L473](../molpeel/config.py#L473) · [log.py L24](../molpeel/mcutils/log.py#L24) |
| `LOG_FILES_SAVE_ENABLED` | `bool` | `False` | Initial switch for writing logs to disk, read on logger import. | [Definition L476](../molpeel/config.py#L476) · [log.py L25](../molpeel/mcutils/log.py#L25) |
| `DECODER_PROGRESS_FORCE_PRINT` | `bool` | `False` | Emit decoder progress even when standard output is redirected. | [Definition L481](../molpeel/config.py#L481) · [dynamic_decoder.py L310](../molpeel/processing/dynamic_decoder.py#L310) |
| `DECODER_PROGRESS_PRINT_STEP` | `int` | `5` | Reporting increment for decoder progress, in percentage points. | [Definition L482](../molpeel/config.py#L482) · [dynamic_decoder.py L335](../molpeel/processing/dynamic_decoder.py#L335) |
| `DECODER_DIAGNOSTIC_PLOTS_ENABLED` | `bool` | `False` | Save candidate diagnostic plots locally. | [Definition L483](../molpeel/config.py#L483) · [dynamic_decoder.py L3054](../molpeel/processing/dynamic_decoder.py#L3054) |
| `DECODER_DIAGNOSTIC_PLOTS_DIR` | `str` | `'benchmarks/four_tx_channel_diagnostics'` | Destination directory when candidate diagnostic plotting is active. | [Definition L484](../molpeel/config.py#L484) · [dynamic_decoder.py L3064](../molpeel/processing/dynamic_decoder.py#L3064) |
| `PROCESSING_MULTI_PROCESSING_NUM` | `int` | `8` | Maximum computational processes per trial during candidate search. One runs the search in the current process. | [Definition L488](../molpeel/config.py#L488) · [dynamic_decoder.py L567](../molpeel/processing/dynamic_decoder.py#L567) |

## Anchor fitting and convolutional coding

| Setting | Type | Default | Meaning and use | Source and read site |
| --- | --- | --- | --- | --- |
| `EXHAUSTIVE` | `str` | `'exhaustive'` | Symbolic string selecting exhaustive anchor-location search. | [Definition L498](../molpeel/config.py#L498) · [channel_model.py L807](../molpeel/models/channel_model.py#L807) |
| `GOLDEN_SECTION` | `str` | `'golden_section'` | Symbolic string selecting golden-section decay-location search. | [Definition L499](../molpeel/config.py#L499) · [channel_model.py L809](../molpeel/models/channel_model.py#L809) |
| `ALTERNATING` | `str` | `'alternating'` | Symbolic string selecting alternating decay-location and initial-offset optimization. | [Definition L500](../molpeel/config.py#L500) · [channel_model.py L811](../molpeel/models/channel_model.py#L811) |
| `KEYPOINT_METHOD` | `str` | `'alternating'` | Default search method selected from the three symbolic strings above. | [Definition L503](../molpeel/config.py#L503) · [channel_model.py L805](../molpeel/models/channel_model.py#L805) |
| `GENERATOR_BANK` | `dict` | [All 8 entries](../molpeel/config.py#L513) | Map from generator size to binary convolutional tap matrices. Use the matrix corresponding to the selected size at both ends. | [Definition L513](../molpeel/config.py#L513) · [cli.py L60](../molpeel/cli.py#L60) |
| `GENERATOR_SIZE` | `int` | `5` | Integer key selecting the active generator matrix for the CLI and examples. | [Definition L570](../molpeel/config.py#L570) · [cli.py L58](../molpeel/cli.py#L58) |

---

[Back to the configuration tutorial](configuration.md#configure-a-receiver-in-python) · [Documentation index](../README.md#docs-index) · [README home](../README.md)
