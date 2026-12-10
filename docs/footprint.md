# Fit the first channel footprint

[README home](../README.md) › [Documentation index](../README.md#docs-index) › [Receiver walkthrough](../README.md#readme-receiver)

A footprint is the concentration response to a single release on one channel. A receiver needs its timing and shape to predict a transmitter's contribution to a mixture. Start with the file made in [Build a mixed signal](build-mixture.md), or use the two-transmitter quick start and substitute `results/two.csv`.

## Acquire the first preamble

```python
import numpy as np
import molpeel
from molpeel.cli import build_receiver

samples = np.loadtxt("results/my-mixture.csv", delimiter=",")
data = molpeel.yRxData(process_data=samples)
settings = molpeel.Settings
generator = settings.GENERATOR_BANK[settings.GENERATOR_SIZE]
receiver = build_receiver(data, generator)
first = receiver.chnl_pred_list[0]
h = first.generate_bit_waveform(1)
print(first.start_pos, first.interval, len(h), int(np.argmax(h)))
```

With the tutorial mixture, the estimated interval should be **14 samples per coded symbol**. Only the first channel has been acquired at this point. The third printed value is the number of samples in one modeled response, and the fourth is the peak's offset within that response.

## Follow the fit

1. `SignalProcessor.process_signal` aligns the initial observation. Kalman smoothing, adaptive thresholding and peak selection provide a second series for locating preamble peaks.
2. `StationaryProcessor.estimate_channel` uses the known pattern of preamble releases to estimate the first symbol interval and peak timing. It receives the aligned observation as well as the filtered peak series.
3. `ChannelModel_Rx` fits a peak and a decay anchor. With the default alternating method it searches the decay location and refines the starting sample. A regularized correction uses the known validation prefix to reduce systematic template error.
4. `build_receiver` returns a `DynamicDecoder` initialized with that channel. Its `yRx` array and the channel's `start_pos` share the aligned receiver clock.

For a controlled check of this fit, [experiment E6](experiments/guide.md#e6-known-timing-footprint-diagnostic) supplies the timing and measures base and corrected template error against a clean one-release response. For the exact functions and source lines, see [Footprint construction](paper-to-code.md#iv-a-footprint-construction).

---

[Back to the receiver walkthrough](../README.md#readme-receiver) · [Documentation index](../README.md#docs-index) · [README home](../README.md)
