# Configure a MolPeel run

[README home](../README.md) › [Documentation index](../README.md#docs-index)

For a command-line simulation with your own senders, start with the [Quick Use parameter table](quick-use.md#start-with-one-sender-then-add-overlap). Three independent choices determine a run. The transmitters define the physical timing and frame. Receiver settings control the algorithm. The server profile controls how the job uses CPUs. Begin with one of the working examples and vary one choice at a time.

## Change a transmitter or experimental condition

For an original benchmark, choose cases, seeds and repetitions with the [experiment command-line reference](experiments/guide.md#command-line-parameters). Its physical settings come from the linked Python benchmark.

To change the **tutorial** protocol, copy [tutorial_cases.json](../benchmarks/config/tutorial_cases.json) to a local file. The `experiments` object uses the same IDs as the command line. For example, edit `experiments.E13` to change the second-sender timing tutorial. The top-level `transmitters` list supplies the baseline inputs, in arrival order. An experiment takes the first `count` entries. An optional case-level `overrides` object changes one or more fields on a numbered transmitter. JSON uses string keys such as `"2"`.

| Field | Type and unit | Example and effect |
| --- | --- | --- |
| `interval` | Positive integer, samples per coded symbol | 17 spaces two consecutive symbol opportunities 17 samples apart. |
| `offset` | Nonnegative integer, input samples | 859 schedules the first release opportunity at input sample 859. |
| `amplitude` | Positive number, relative gain | 0.75 scales a transmitter's entire response. |
| `payload_bits` | Positive integer, information bits per packet | 16 uses a separately generated 16-bit payload for each transmitter. |
| `preamble` | Binary string beginning with 1, or JSON null | `"1101001"` supplies the default triangular pattern explicitly. An explicit sequence is shared by all transmitters and the receiver. |
| `generator_size` | Integer key into the released generator bank | 5 uses five generator polynomials. Their common width sets the constraint length. |
| `lookahead` | Positive integer, extension depth | 3 explores three more input bits when discovery constructs coding-compatible continuations. More depth increases the joint search cost. |
| `snr_db` | Finite number, dB, optional | In tutorial E12, 30 requests additive Gaussian noise with a signal/noise power ratio of 1000 over the complete clean trace. |
| `count` | Integer from 1 to 4 | 3 activates the first three entries in the public transmitter list. |
| `name` | Unique string within an experiment | Select the case with `--case earlier-start`. |

For example, E13's `earlier-start` case changes only the second offset to 660. The following command prints the fully resolved condition without starting any trial.

```bash
python benchmarks/E_13_second_sender_timing_and_gain.py tutorial --case earlier-start --list
```

Save an edited protocol outside the checkout or under `results/`, then select it with `--protocol path/to/protocol.json`. Keep the original seed when comparing two conditions. Use a fresh output directory when the scientific settings change.

## Configure a receiver in Python

```python
import molpeel

s = molpeel.Settings
s.PREAMBLE_BITS = "1101001"
s.GENERATOR_SIZE = 5
s.DEFAULT_EXTENDED_BITS_NUM = 3
s.CHANNEL_ESTIMATION_METHOD = "extrema"
generator = s.GENERATOR_BANK[s.GENERATOR_SIZE]
print(molpeel.generate_preamble_bits(), len(generator), len(generator[0]))
```

The expected line is `1101001 5 5`. Apply these settings before constructing the transmitters or receiver, in the same process. In batch jobs the driver applies its protocol inside each worker. Some legacy constructor defaults, such as the default probability in `TProbAnomalyDetector`, are bound when Python imports their module. For a detector created directly, pass its `prob_threshold` argument explicitly. A new interpreter starts with the distributed defaults.

| If you change… | Also check… |
| --- | --- |
| `PREAMBLE_BITS`, `CHECK_CODE`, `GENERATOR_SIZE` | The transmitter and receiver must use the same framing. Count the information bits before convolutional coding. |
| `DEFAULT_EXTENDED_BITS_NUM` | For the CLI's coverage check, compare lookahead × generator count × shortest known interval with preamble length × the new interval. Increasing depth can add many joint candidates. |
| `CHANNEL_ESTIMATION_METHOD` | `extrema` uses peak evidence, `energy` aligns the synchronization energy, and `hybrid` refines an energy-based timing estimate. Compare on the same observation. |
| `INTERVAL_CONSTRAINT_MODE` | `none` applies the estimator's normal search limits. `global` shares a list of allowed intervals across channels. `per_channel` uses a dictionary keyed by channel index. |
| Server CPU allocation | Set `trial_workers`, `decoder_workers` and `blas_threads` in the server profile. The frame format and the number of active transmitters are scientific settings. [Server guide](server.md) |

The [full settings reference](settings-reference.md) indexes all 144 declared constants by processing stage and links to their definitions and uses, including scorer weights and diagnostic settings.

---

[Documentation index](../README.md#docs-index) · [README home](../README.md)
