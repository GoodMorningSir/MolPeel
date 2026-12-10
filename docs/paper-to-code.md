# From the paper to the implementation

[README home](../README.md) › [Documentation index](../README.md#docs-index) › [Configuration and code reference](../README.md#docs-reference)

**Many-to-One Molecular Communication: Moving Beyond X-Division Multiple Access** was accepted at IEEE INFOCOM 2027. The index below follows the paper's terminology. Line numbers refer to the source distributed with this guide. To share an immutable GitHub citation, open the source link, press `y` to pin that file to its commit and copy the resulting URL.

## III. Receiver overview

A mixture enters at [cli.py L486, build_receiver](../molpeel/cli.py#L486). It acquires one channel. The loop at [dynamic_decoder.py L3805, decode](../molpeel/processing/dynamic_decoder.py#L3805) advances the streams, requests discovery and replays decisions as needed. [Follow an actual three-way recording](joint-decoding.md)

## IV-A. Footprint construction

| Design in the paper | Where to read the implementation | What to inspect |
| --- | --- | --- |
| Validation Prefix | [signal_utils.py L110, generate_preamble_bits](../molpeel/mcutils/signal_utils.py#L110) · [channel_model.py L258, frame construction](../molpeel/models/channel_model.py#L258) | The triangular preamble supplies timing evidence. A known verification sequence follows it ahead of the coded payload. |
| First timing estimate | [signal_processor.py L42, process_signal](../molpeel/processing/signal_processor.py#L42) · [stationary_detector.py L1264, estimate_channel](../molpeel/processing/stationary_detector.py#L1264) | Compare the aligned observation used to fit amplitudes with the peaks used to propose timing. |
| Peak–Decay Footprint Model | [channel_model.py L1182, _generate_parametric_bit_waveform](../molpeel/models/channel_model.py#L1182) · [L1383, generate_wave_prediction](../molpeel/models/channel_model.py#L1383) | Two anchors define the piecewise base response. A sequence of releases shifts and sums the footprint. |
| Semi-Analytic Footprint Optimization | [channel_model.py L674, _objective_x2](../molpeel/models/channel_model.py#L674) · [L710, _golden_section_x2](../molpeel/models/channel_model.py#L710) · [L978, _train_keypoint_alternating](../molpeel/models/channel_model.py#L978) | For each decay location solve for the amplitude, score the prefix reconstruction, then refine the sample offset. |
| Prefix-based footprint correction | [channel_model.py L387, learn_waveform_correction](../molpeel/models/channel_model.py#L387) · [cli.py L297, _learn_known_prefix_correction](../molpeel/cli.py#L297) | Fit the shared correction to systematic prefix error, constrain its norm and apply its learning rate. |

Inspect a single fitted impulse using the [footprint tutorial](footprint.md). [E6](experiments/guide.md#e6-known-timing-footprint-diagnostic) quantifies the base and corrected fits when timing is known.

## IV-B. Channel discovery

| Design in the paper | Where to read the implementation | What is ranked or checked |
| --- | --- | --- |
| Discovery triggered by a residual | [dynamic_decoder.py L507, _detect_new_signal](../molpeel/processing/dynamic_decoder.py#L507) | Coding-consistent continuations of known channels produce competing residuals. |
| Extension Prefilter | [dynamic_decoder.py L1215, _prefilter_new_signal_combinations](../molpeel/processing/dynamic_decoder.py#L1215) · [L1426, _learned_prefilter_scores](../molpeel/processing/dynamic_decoder.py#L1426) | Select which continuations warrant a full channel fit. A small search can pass directly through the prefilter. |
| Signal-start Scorer | [dynamic_decoder.py L730, _score_onset_start](../molpeel/processing/dynamic_decoder.py#L730) · [L749, _onset_search_starts](../molpeel/processing/dynamic_decoder.py#L749) | Score candidate starts using local energy and distance from the trigger. |
| Interval Ranker | [dynamic_decoder.py L2004, _interval_ranker_score](../molpeel/processing/dynamic_decoder.py#L2004) · [L2067, _apply_interval_support_to_candidates](../molpeel/processing/dynamic_decoder.py#L2067) | Pool evidence from different candidates for the same proposed symbol interval. |
| Candidate-Vote Scorer | [dynamic_decoder.py L2764, _candidate_vote_score_static](../molpeel/processing/dynamic_decoder.py#L2764) | Combine the structural, template, projection, adaptive, error and causal scores for a fitted footprint. |
| Channel Validation | [dynamic_decoder.py L2911, _candidate_passes_new_signal_acceptance](../molpeel/processing/dynamic_decoder.py#L2911) · [L3972, prefix mismatches](../molpeel/processing/dynamic_decoder.py#L3972) | Inspect admission evidence, then the recovered prefix's disagreement with the known bits. |

Use the [multi-transmitter examples](quickstart.md) with `--verbose`. Different mixtures reach different parts of the conditional search. The feature order and released coefficients are indexed in the [settings reference](settings-reference.md).

## IV-C. Joint decoding

| Design in the paper | Where to read the implementation | Observable result |
| --- | --- | --- |
| Footprint Management | [dynamic_decoder.py L30, ChannelPredictionItem](../molpeel/processing/dynamic_decoder.py#L30) · [L118, update_bit](../molpeel/processing/dynamic_decoder.py#L118) | Each stream's committed coded bits and predicted waveform on the observation clock. |
| Coding-compatible extensions | [viterbi.py L201, hypothesis_extended_viterbi_decode](../molpeel/viterbi/viterbi.py#L201) | The allowed short continuations for the current coded prefix. |
| Joint Bit Inference | [dynamic_decoder.py L439, _estimate_bits](../molpeel/processing/dynamic_decoder.py#L439) · [L498, window error](../molpeel/processing/dynamic_decoder.py#L498) | Compare joint predictions on the same window and commit the target bit. |
| Anomaly Detection and Recovery | [anomaly_detector.py L115, detect](../molpeel/mcutils/anomaly_detector.py#L115) · [dynamic_decoder.py L3886, evidence accumulation](../molpeel/processing/dynamic_decoder.py#L3886) · [L392, restore_state](../molpeel/processing/dynamic_decoder.py#L392) · [L4015, replay](../molpeel/processing/dynamic_decoder.py#L4015) | Look for a run of improbable errors, a saved state and a replay after discovery. This checkpoint is internal to one packet decode. |
| Recover the information payload | [decode_trace.py L42, packet decoding](../examples/decode_trace.py#L42) · [viterbi.py L72, viterbi_decode](../molpeel/viterbi/viterbi.py#L72) | Crop the coded portion to its packet boundary and read the decoded information bits. |

## V–VI. Testbed and experiments

The physical microfluidic acquisition in Section V supplies the context for the fitted simulator. The released channel shape is in [SimBase.py L97, ChannelModel](../molpeel/sim/SimBase.py#L97). The public experiments generate fresh mixtures from that model. The original measurement traces and historical trial records are maintained separately.

To explore the Section VI questions about transmitter count, packet length, shared preambles and sensitivity, follow [E1–E5](experiments/guide.md). [E6](experiments/guide.md#e6-known-timing-footprint-diagnostic) isolates footprint error. The [original benchmark scripts](../benchmarks) supply the experimental grids and scoring. The [experiment guide](experiments/guide.md#command-line-parameters) distinguishes original runs from the smaller tutorial protocol and explains how to select cases and seeds.

## Citation

```bibtex
@inproceedings{shen2027molpeel,
  author    = {Si Shen and Yuyang Yang and Jiaqi Zheng and Jie Wu and Guihai Chen and Li Sheng},
  title     = {Many-to-One Molecular Communication: Moving Beyond {X}-Division Multiple Access},
  booktitle = {IEEE INFOCOM},
  year      = {2027}
}
```

[Machine-readable citation](../CITATION.cff) · [Software license](../LICENSE)

---

[Back to configuration and code reference](../README.md#docs-reference) · [Documentation index](../README.md#docs-index) · [README home](../README.md)
