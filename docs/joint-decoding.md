# Follow discovery and joint decoding

[README home](../README.md) › [Documentation index](../README.md#docs-index) › [Receiver walkthrough](implementation.md#iii-receiver-overview)

Generate the three-transmitter CSV from the [quick start](quickstart.md). The three streams start at different times and share a preamble. After the first acquisition the receiver holds one footprint. A later channel becomes visible when the already known channels leave a persistent discrepancy.

## Inspect the third arrival

```python
import numpy as np
import molpeel
from molpeel.cli import build_receiver

samples = np.loadtxt("results/three.csv", delimiter=",")
generator = molpeel.Settings.GENERATOR_BANK[molpeel.Settings.GENERATOR_SIZE]
rx = build_receiver(molpeel.yRxData(process_data=samples), generator)
streams = rx.decode(MAX_SIGNAL_NUM=3)
for channel, bits in zip(rx.chnl_pred_list, streams):
    print(channel.start_pos, channel.interval, bits[:13])
target = rx.chnl_pred_list[2]
remaining = rx.yRx - sum(c.pred for c in rx.chnl_pred_list[:2])
begin = target.start_pos
end = begin + len(target.preamble_bits) * target.interval
print(begin, end, remaining[begin:end].shape)
```

For the supplied three-way trace the last line is `1078 1225 (147,)`. Read that slice as seven coded symbols at 21 samples each. The residual is the mixed observation with the two earlier reconstructed contributions subtracted. The reconstruction here is the final fitted state. Add `--verbose` to the generating example to see the order of decisions during discovery.

## Read one decision

At each decision the receiver forms coding-compatible continuations of the overlapping channels, synthesizes their summed responses, and compares the resulting error on the same window. It commits the target channel's chosen bit. Persistently unlikely errors trigger a search for another preamble. The search filters bit extensions, scores starts, ranks intervals, votes on footprints, and checks the validation prefix. A saved receiver state allows affected decisions to be replayed.

`streams` contains **framed, coded strings in discovery order**. `channel.pred` is an amplitude array on the receiver clock. To obtain the information bits, remove the prefix, crop to the expected coded length and run Viterbi. [Payload extraction](receiver.md) · [Discovery scorers and rollback source](implementation.md#iv-b-channel-discovery)

---

[Back to the receiver walkthrough](implementation.md#iii-receiver-overview) · [Documentation index](../README.md#docs-index) · [README home](../README.md)
