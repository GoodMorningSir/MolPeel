# Python types and receiver API

[README home](../README.md) › [Documentation index](../README.md#docs-index) › [Configuration and code reference](../README.md#docs-reference)

Read this alongside the [mixture tutorial](build-mixture.md) or [recording tutorial](receiver.md). Import public classes through `import molpeel`. The assembly helper is available as `from molpeel.cli import build_receiver`.

## Data passed between stages

| Value | Python representation | Meaning and units |
| --- | --- | --- |
| Payload, preamble, framed stream | `str` of `0` and `1` | Leading zeroes carry information. A payload is uncoded. A returned stream includes the validation prefix and convolutionally coded symbols. |
| Raw or observed concentration | 1-D numeric `numpy.ndarray`, shape `(N,)` | One value per uniformly spaced sample. CSV carries no timestamps. Keep concentration values on one consistent scale. |
| Generator | Sequence of equal-length binary tap sequences | Outer length is coded bits per input bit. Row width is the convolutional constraint length. Select a published matrix using `Settings.GENERATOR_BANK`. |
| `interval`, `tx_offset`, `start_pos` | `int` | Samples per coded symbol, transmitter offset on the input clock, and estimated channel start on the receiver clock, respectively. |
| `amplitude` | `float` | Simulator gain relative to the fitted single-release response. |
| `MAX_SIGNAL_NUM` | `int` or `None` | Optional maximum number of streams to discover. The estimated stream count can be smaller. |
| `decode()` return | `list[str]` | One framed coded string per discovered stream. Pair with `rx.chnl_pred_list` to read each stream's estimated timing. |

## Classes and their public uses

| Object | What goes in | Call and result |
| --- | --- | --- |
| `ChannelModel_Tx` | Per-transmitter interval, offset, amplitude, preamble order and generator | `tx.transmit("0101")` returns `yRxData`. `tx.encode_data[-1]` retains the sent frame for scoring a simulation. [Transmit](../molpeel/models/channel_model.py#L244) |
| `yRxData` | Empty for a mixture, `data=` for a clean simulated signal, or `process_data=` for an observation | `a + b` overlays raw transmitter signals. `.yRxData` accesses the observation. A directly supplied recording is already processed. [Container](../molpeel/models/channel_model.py#L27) |
| `SignalProcessor` | Sample container | `process_signal` aligns the trace. `kalman_filter`, `adaptive_threshold_filter` and `retain_peak_points_filter` prepare peaks for timing estimation. [Processing](../molpeel/processing/signal_processor.py#L42) |
| `StationaryProcessor` | Preamble configuration, aligned trace and peak series | `estimate_channel(...)` returns a fitted receive channel and fit information. The pipeline uses the fitted channel to seed discovery. [Estimator](../molpeel/processing/stationary_detector.py#L1264) |
| `ChannelModel_Rx` | Symbol interval, first peak position, aligned observation and preamble information | `generate_bit_waveform(1)` returns a single-release footprint. `generate_wave_prediction(bits)` adds shifted footprints for a bit sequence. [Channel model](../molpeel/models/channel_model.py#L294) |
| `DynamicDecoder` | Aligned signal, initial fitted channels and generator | `decode(MAX_SIGNAL_NUM=3)` returns frames. `build_receiver` assembles this object for non-oracle operation. [Decoder](../molpeel/processing/dynamic_decoder.py#L190) |
| `ChannelPredictionItem` | Created by the decoder for each estimated channel | Read `bits`, `start_pos`, `interval`, and `pred` on each entry of `rx.chnl_pred_list`. `pred` shares the observation's sample grid. [Per-channel state](../molpeel/processing/dynamic_decoder.py#L30) |
| `TProbAnomalyDetector` | Reconstruction errors as successive scalar values | Compares a new error with its reference distribution. Its probability feeds the decoder's evidence accumulator. [Detector](../molpeel/mcutils/anomaly_detector.py#L115) |
| `EnergyTimingOnlineScorer` | Features of candidate timings and examples from accepted channels | Maintains the energy-based timing score when that estimator is enabled. [EnergyTimingOnlineScorer](../molpeel/processing/stationary_detector.py#L20) |

## Check the packet boundary

With the released default prefix and generator, a 16-bit payload occupies 100 coded bits after the 13-bit prefix. This expression works for other payload lengths and generators. The input `stream` is one item returned by `decode()`.

```python
import molpeel

def recover_payload(stream, payload_bits):
    settings = molpeel.Settings
    g = settings.GENERATOR_BANK[settings.GENERATOR_SIZE]
    k = len(g[0])
    prefix = len(molpeel.generate_preamble_bits()) + len(settings.CHECK_CODE)
    length = len(g) * (payload_bits + k - 1)
    coded = stream[prefix:prefix + length]
    if len(coded) != length:
        raise ValueError("The recording contains an incomplete coded packet")
    return molpeel.viterbi_decode(coded, g, k)
```

---

[Back to configuration and code reference](../README.md#docs-reference) · [Documentation index](../README.md#docs-index) · [README home](../README.md)
