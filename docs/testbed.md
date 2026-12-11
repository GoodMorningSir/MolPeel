# Connect a molecular communication testbed to MolPeel

[README home](../README.md) › [Documentation index](../README.md#docs-index)

If you’re building a molecular communication testbed, these two platforms are useful references.

**MoMA.** Wang, Öğüt, Al Hassanieh and Krishnaswamy used four transmitters and one conductivity receiver. The straight and forked layouts illustrate two ways to bring releases to the same sensor. [*Towards Practical and Scalable Molecular Networks*, ACM SIGCOMM 2023](https://doi.org/10.1145/3603269.3604881)

<img src="assets/testbeds/moma-line.jpg" width="425" alt="Four transmitters feeding one straight channel"> <img src="assets/testbeds/moma-fork.jpg" width="425" alt="Two branches join upstream of a single receiver">

**MIMIC.** Walter, Bi, Salehi-Reyhani and Deng used syringe pumps, microfluidic circuits and an optical detector to shape and detect chemical signals. The photograph shows the assembled platform. [*Real-time signal processing via chemical reactions for a microfluidic molecular communication system*, Nature Communications 2023](https://doi.org/10.1038/s41467-023-42885-0)

<img src="assets/testbeds/mimic-platform.jpg" width="400" alt="The MIMIC syringe pumps, tubing and detection hardware assembled on an optical breadboard">

## Decode a mixed recording

Export the downstream concentration as a headerless CSV with one finite number per line, in acquisition order. Use uniformly spaced samples, include a quiet baseline before the first preamble, and record through the end of the packets. If your sensor reports pH, convert to a concentration signal appropriate for the released species before combining or comparing pulse amplitudes. Match the preamble, check bits and coding settings to the transmitters. The example below expects two senders at most and 16 information bits per sender.

```bash
python examples/decode_trace.py mixture.csv --payload-bits 16 --max-transmitters 2
```

The decoder estimates each footprint from the mixture. You can use this path without calibrating the simulator. [Trace format, expected output and diagnostics](receiver.md) · [Packet settings](configuration.md)

## Fit a channel for simulation

Record an isolated release on one link. In the example below, `pulse.csv` has two headerless columns, time in seconds relative to release and concentration. Include samples before release to estimate the baseline. The fit adjusts the amplitude scale and diffusion coefficient. Supply the link's independently measured distance and axial flow speed to anchor the fit. The example assumes negligible transverse flow and zero additional delay. Check the predicted peak time and tail on a second pulse from the same link.

| Position in `chanParam` | Meaning |
| --- | --- |
| 0 · `A` | Response scale, including release amount and sensor gain. |
| 1 · `D` | Positive effective diffusion coefficient, in length²/time. |
| 2 · `x` | Distance along the flow path, in the same length unit. |
| 3 · `v_parallel` | Drift speed along the path, in length/time. |
| 4 · `v_perp` | Transverse drift speed, in length/time. |
| 5 · `t0` | Pulse delay on the model time axis. The response is zero up to this time. |

```python
import numpy as np
from scipy.optimize import curve_fit
from molpeel import ChannelModel_Tx
from molpeel.sim.SimBase import ChannelModel

t, concentration = np.loadtxt("pulse.csv", delimiter=",", unpack=True)
pulse = concentration - np.median(concentration[t < 0])
x, v_parallel = 1.5, 1.0  # Illustrative values. Replace with your link geometry and flow.

def response(t, A, D):
    return ChannelModel.channelmodel([A, D, x, v_parallel, 0.0, 0.0], t)

(A, D), _ = curve_fit(response, t, pulse, p0=[1.0, 0.1], bounds=(1e-12, np.inf))
chanParam = [float(A), float(D), x, v_parallel, 0.0, 0.0]
tx = ChannelModel_Tx(interval=14, tx_offset=50, ChannelParam=chanParam)
probe = tx.generate_clean_probe()
```

`chanParam` is the six-number list in this example. The constructor keyword is spelled **`ChannelParam`**. It sets the simulator's default for subsequently constructed transmitters, so pass each link's own fitted list explicitly. The separate `interval` and `tx_offset` arguments are in simulator samples. Convert your packet timing to that grid before building a mixture. [Channel formula](../molpeel/sim/SimBase.py#L147) · [Transmitter constructor](../molpeel/models/channel_model.py#L196) · [Build and decode a mixture](build-mixture.md)

## Image credits

The two MoMA photographs are unchanged originals from the authors’ SIGCOMM artifact, distributed with its GNU GPL v3 license. [MoMA artifact](https://github.com/JMWinding/MoMA/tree/ef2619f0e7aa7fe46724f8343dc749752e47e7a1) · [License text](assets/testbeds/COPYING-MoMA.txt)

The MIMIC photograph is panel 1b by Vivien Walter, Dadi Bi, Ali Salehi-Reyhani and Yansha Deng (2023). It was cropped from the composite and converted to JPEG. [Original illustration](https://doi.org/10.1038/s41467-023-42885-0) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

[Documentation index](../README.md#docs-index) · [README home](../README.md)
