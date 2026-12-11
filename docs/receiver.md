# Use MolPeel with a sampled trace

[README home](../README.md) › [Documentation index](../README.md#docs-index) › [Receiver walkthrough](implementation.md#iii-receiver-overview)

The receiver accepts one uniformly sampled concentration series. It discovers channels in the mixture and estimates each channel’s timing and reconstructed signal. If you know the packet framing and payload lengths, you can also recover the information bits.

## Check the input with a known packet

Install MolPeel using the [quick start](quickstart.md). These two commands generate an example recording and decode the exported samples in a separate process. The second command reads the CSV and receives neither the simulator’s transmitter settings nor its payload labels.

```bash
python examples/basic_pipeline.py --output results/two-transmitters.png --save-trace results/mixture.csv
python examples/decode_trace.py results/mixture.csv --payload-bits 16 --max-transmitters 2
```

The output table should contain two rows. The estimated symbol intervals are 14 and 17 samples. The recovered payloads are `0101001101011010` and `1001001101100101`. The three- and four-transmitter examples use the same CSV format and payload length. Their commands, transmitter settings and expected bit strings are in the [multi-transmitter examples](quickstart.md). [CSV reader](../examples/decode_trace.py)

| What to supply | How to prepare it |
| --- | --- |
| Concentration samples | One finite number per line, no header. If your recorder also exports timestamps, select the concentration column and check the sampling interval before decoding. |
| Beginning and end of the trace | Include a baseline before the first release and the full packets. The first transmitter needs a distinguishable preamble. Subsequent payloads can overlap. |
| Packet framing | Match the preamble, verification bits and convolutional generator to the transmitter. The default validation prefix is `1101001` followed by `101010`. |
| Payload length | Give the number of **uncoded** information bits. The command-line example assumes the same length for every transmitter. In Python you can crop each stream separately if you know its packet length. |
| Transmitter limit | `--max-transmitters` sets a ceiling on discovery. Omit the option in the CSV reader to let the decoder search without a supplied count limit. |

## Call the receiver from Python

Run the following from the checkout after generating the example trace. Replace the `np.loadtxt` line with your own one-dimensional array when working in a notebook. Passing the samples as `process_data` keeps their observed noise and bypasses simulated noise injection.

```python
import numpy as np
import molpeel
from molpeel.cli import build_receiver

samples = np.loadtxt("results/mixture.csv", delimiter=",")
generator = molpeel.Settings.GENERATOR_BANK[molpeel.Settings.GENERATOR_SIZE]
receiver = build_receiver(molpeel.yRxData(process_data=samples), generator)
streams = receiver.decode(MAX_SIGNAL_NUM=2)

payload_bits = 16
prefix_length = len(molpeel.generate_preamble_bits()) + len(molpeel.Settings.CHECK_CODE)
constraint_length = len(generator[0])
coded_length = len(generator) * (payload_bits + constraint_length - 1)

for index, stream in enumerate(streams, start=1):
    coded = stream[prefix_length:prefix_length + coded_length]
    if len(coded) < coded_length:
        print(f"Stream {index} is shorter than the expected packet")
        continue
    payload = molpeel.viterbi_decode(coded, generator, constraint_length)
    print(f"Stream {index}  {payload}")
```

`decode()` returns framed coded bit strings in discovery order. In the default example, the 13-bit validation prefix precedes 100 coded bits. The generator emits five coded bits per input bit and terminates with four zero input bits. Cropping to the packet length prevents decisions made in the trailing concentration tail from entering the Viterbi decoder.

## Inspect timing and reconstruction

Use the same `receiver` after decoding. `receiver.yRx` contains the aligned observation. Each entry in `receiver.chnl_pred_list` holds an aligned `start_pos`, an `interval` in samples per coded symbol, and a `pred` waveform on the same sample grid. For the last detected stream, subtract the fits of the preceding streams to inspect the residual over its preamble.

```python
channels = receiver.chnl_pred_list
target = channels[-1]
remaining = np.array(receiver.yRx, dtype=float, copy=True)
for earlier in channels[:-1]:
    remaining -= earlier.pred
begin = target.start_pos
end = begin + len(target.preamble_bits) * target.interval
preamble_residual = remaining[begin:end]
print(f"Stream {len(channels)} preamble occupies aligned samples [{begin}, {end})")
```

For the two-transmitter CSV, the window is `[798, 917)`. To inspect the larger cases in Python, load `results/three-transmitters.csv` or `results/four-transmitters.csv` above and set `MAX_SIGNAL_NUM` to 3 or 4 respectively. The last detected preamble occupies `[1078, 1225)` in the three-transmitter example and `[1411, 1579)` in the four-transmitter example. All these bounds are relative to the receiver’s aligned origin. The top panels of the three- and four-transmitter plots mark the simultaneous transmission interval on the original simulation clock. [Plotting code](../examples/basic_pipeline.py)

## Interpret unexpected output

| Observation | What to check |
| --- | --- |
| Fewer rows than expected | Compare the discovered count with the search limit. Inspect whether the first preamble is visible and whether subtraction leaves an identifiable later preamble. The simulation example’s `--verbose` option shows candidate discovery and validation. |
| An incomplete packet | Verify that `--payload-bits` excludes the prefix, coding overhead and termination bits. Check whether recording stopped before the last symbols arrived. |
| Timing looks plausible but payload bits differ | Check the transmitter’s preamble, verification code, generator, and payload length. A decoder can find a channel before it has enough correct coded bits to recover the payload. |

The [design and source guide](implementation.md) points to the peak estimator, footprint model, discovery scorers, rollback logic and Viterbi implementation.

---

[Back to the receiver walkthrough](implementation.md#iii-receiver-overview) · [Documentation index](../README.md#docs-index) · [README home](../README.md)
