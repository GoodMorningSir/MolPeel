# Quick Use with your own transmitters

[README home](../README.md) › [Quick Use](../README.md#readme-quick-use) · [Documentation index](../README.md#docs-index)

Use this workflow when you know what each sender should transmit and want to see what MolPeel recovers from their combined concentration signal. If you already have a sensor recording, follow the [sampled-trace tutorial](receiver.md).

## Choose the mode

After [installation](quickstart.md#install), run `python main.py` from the checkout root. With `cli.DEBUG = True`, the preset supplies four senders, 20 random information bits per sender, unit gains and a default seed of 42. Their intervals are 14, 17, 21 and 24 samples. Their offsets are 56, 859, 1406 and 2051 samples. You can vary the payload draw with `python main.py --seed 7`. The preset supplies its own transmitter triples, payloads and generator.

For your own packets, set `cli.DEBUG = False` in [main.py](../main.py) and leave `run()` in the main guard. You can also use `python -m molpeel` with the same arguments to run a custom simulation while keeping the checkout's preset available.

## Start with one sender, then add overlap

Use the first command to check a single link. The offset leaves quiet samples before the first release. Compare the input bits with the recovered payload in `result.csv`.

```bash
python main.py --seed 7 --chan_para1 '[14,56,1.0]' --tran_data1 0101001101011010
```

Keep Tx1 and the seed fixed, then add the second link.

```bash
python main.py --seed 7 \
  --chan_para1 '[14,56,1.0]' --tran_data1 0101001101011010 \
  --chan_para2 '[17,859,1.0]' --tran_data2 1001001101100101
```

| Input | Value or range | Why this example uses it |
| --- | --- | --- |
| Sender number `N` | `1` through `10` in `--chan_paraN` and `--tran_dataN` | A link is active when both values are present. Number senders in arrival order so it is easier to compare transmit and receive streams. The worked examples cover two, three and four transmitters. |
| `interval`, first triple entry | Positive integer, samples per coded symbol | Tx1 releases on a 14-sample clock and Tx2 on a 17-sample clock. A smaller interval packs more release opportunities into the same time and leaves more of the preceding pulse tail at the next symbol. |
| `offset`, second entry | Nonnegative integer, input samples before the sender starts | Tx1 starts at 56. Its seven-symbol preamble occupies 98 samples, ending at 154. Tx2 starts at 859, after that acquisition window but within Tx1’s packet. |
| `amplitude`, third entry | Positive numeric relative gain | `1.0` for both links gives an equal-gain baseline. Change just Tx2 to `0.75` to test whether a weaker arrival can still be discovered. |
| `--tran_dataN` | Nonempty binary string of uncoded information bits | These two 16-bit strings are different, so you can tell which payload was recovered. MolPeel adds the preamble, verification bits and convolutional coding. Keep leading zeroes. |
| `--seed` | Optional integer, 0–4294967295 | An explicit seed initializes the random generators. Keep it fixed for a paired comparison. In custom mode, omitting this option leaves the random state as initialized by the process. |
| `--generator` | Optional JSON array of equal-length binary rows | Each row is one convolutional output. Omit the flag to use the matrix selected by `Settings.GENERATOR_SIZE`, which defaults to 5. A custom matrix overrides that choice for this run. More rows produce more coded symbols per information bit. |
| `--help` | Flag | Prints the accepted syntax. The numbered pairs use the same spelling for additional senders, e.g. `--chan_para3` and `--tran_data3`. |

With the default generator, a 16-bit payload becomes 100 coded symbols including encoder termination. Adding the seven preamble and six verification symbols gives 113 symbol intervals. Tx1’s scheduled packet spans samples 56 to 1638 (end exclusive). To vary overlap alone, move Tx2's offset from 859 to 1000 and keep the two intervals, gains, payloads and seed fixed. Both starts preserve the first acquisition window.

For another sender, append a third numbered pair to the same command. Use the timing and payloads in the [three- and four-sender examples](quickstart.md#generate-the-observations).

## Read the output

For the two-sender example, the count markers are

```text
TX_COUNT_START:2:TX_COUNT_END
CHNL_PRED_COUNT_START:2:CHNL_PRED_COUNT_END
```

The first number counts simulated transmitters. The second counts detected streams. In `ACC_RATES_START`, the first group scores the framed coded streams and the second scores the recovered information payloads. Scores are percentages for the available comparisons. Check discovery counts before reading accuracy.

By default, each completed evaluation appends two rows to `result.csv` in the working directory. The first compares coded streams and the second compares payloads. When both senders are found, read the last row’s `SendBits1` against `RecvBits1` and `SendBits2` against `RecvBits2`. Keep runs with different sender counts in separate working directories if you want a consistent CSV column layout. For terminal output only, call `run(write_accuracy_csv=False)` in your wrapper.

## Tune the receiver in config.py

Edit the defaults in [molpeel/config.py](../molpeel/config.py) to apply them to subsequent runs from this checkout. For a single script, assign settings before calling `run()`. For example, this version of the main guard uses one decoder worker on a laptop. It accepts the same transmitter arguments shown above.

```python
from molpeel import Settings, cli

if __name__ == "__main__":
    cli.DEBUG = False
    Settings.PROCESSING_MULTI_PROCESSING_NUM = 1
    cli.run()
```

| Setting | Default | When to change it |
| --- | --- | --- |
| `GENERATOR_SIZE` | `5` | Select a different matrix from `GENERATOR_BANK` to compare coding rates. Omit `--generator` so the selected bank entry takes effect. |
| `DEFAULT_EXTENDED_BITS_NUM` | `3` | This is the number of information bits explored ahead. Increasing it covers a longer interval when looking for a new preamble and also increases the joint search cost. |
| `PROCESSING_MULTI_PROCESSING_NUM` | `8` | Set to `1` to keep candidate search in the current process. Larger limits can use additional CPU cores when many candidates are tested. |

For the two-sender example, the CLI’s coverage check gives `3 × 5 × 14 = 210` samples of lookahead against `7 × 17 = 119` samples for Tx2’s preamble. If you change the generator or symbol intervals and see a coverage warning, these are the quantities to compare. The [configuration tutorial](configuration.md#configure-a-receiver-in-python) shows how to apply settings together. The [full settings reference](settings-reference.md) lists the type, default, meaning and implementation of each option. For physical pulse-shape parameters such as diffusion or distance, see the [chanParam guide](testbed.md#fit-a-channel-for-simulation).

[Back to Quick Use](../README.md#readme-quick-use) · [Documentation index](../README.md#docs-index) · [README home](../README.md)
