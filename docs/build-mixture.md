# Build a mixed molecular signal

[README home](../README.md) › [Documentation index](../README.md#docs-index) › [Receiver walkthrough](../README.md#readme-receiver)

This tutorial generates two packets independently and overlays their concentration traces on one sample grid. The [three- and four-transmitter examples](quickstart.md) use the same operation for each additional packet.

## Specify the transmitter clock

`interval` is the number of samples per **coded** symbol. `tx_offset` is the start on the simulator's input clock, in samples. `amplitude` multiplies the channel response. All three belong to a transmitter instance. Packet framing comes from the shared receiver settings.

```python
import random
from pathlib import Path

import numpy as np
import molpeel

random.seed(7)
np.random.seed(7)
settings = molpeel.Settings
generator = settings.GENERATOR_BANK[settings.GENERATOR_SIZE]
packets = [(14, 56, "0101001101011010"), (17, 859, "1001001101100101")]
mixture = molpeel.yRxData()
for interval, offset, payload in packets:
    tx = molpeel.ChannelModel_Tx(interval, offset, amplitude=1.0,
                                 n_preamble=settings.PREAMBLE_NUM, viterbi_gen=generator)
    mixture += tx.transmit(payload)
    print(len(payload), len(tx.encode_data[0]))
samples = mixture.yRxData
Path("results").mkdir(exist_ok=True)
np.savetxt("results/my-mixture.csv", samples, delimiter=",")
```

Each row printed is `16 113`. The default frame has 7 preamble bits and 6 verification bits. Its convolutional code emits 5 bits for each of the 16 payload bits and for each of 4 termination bits. The 113 transmitted symbols take different amounts of time on the two clocks.

## Change the overlap

Move the second offset from 859 to 1050 and regenerate the CSV. The first packet occupies input samples `[56, 1638)`, so both offsets place the second start inside that packet. To measure the effect across multiple random payloads, use the tutorial driver’s baseline and later-start conditions in [experiment E5](experiments/guide.md#e5-second-transmitter-sensitivity).

`mixture.raw_data` holds the noiseless superposition. The first access to `mixture.yRxData` applies the configured simulation noise and caches the observation. Mix the raw transmitter outputs before reading the observed signal. To bring a sensor recording into the same pipeline, wrap that array using `yRxData(process_data=samples)`. [Trace tutorial](receiver.md)

---

[Back to the receiver walkthrough](../README.md#readme-receiver) · [Documentation index](../README.md#docs-index) · [README home](../README.md)
