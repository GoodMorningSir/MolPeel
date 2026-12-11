# Benchmark protocols and outputs

[README home](../../README.md) › [Documentation index](../../README.md#docs-index) › [Run an experiment](../../benchmarks/README.md)

This guide covers E4 (footprint fitting), E6 (sender discovery), E11 (long packets), E12 (noise), E13 (timing and gain) and E17 (shared preambles). Use the default operation to run each benchmark with its native conditions and scoring. Add `tutorial` after the ID for the smaller, checkpointed protocol. [All experiments](protocols.md) · [Installation](../../README.md#readme-quick-start)

## Start with one seed

For a first run of the original payload-length benchmark, select just the 50-bit condition and give it one seed. Open `results/e11-first/bit_length_analysis.csv` and find the row with `Bit_Length=50` and `Total_Tests=1`.

```bash
python benchmarks/E_11_long_packets.py --case 50-bits --seed 7 --trials 1 --out results/e11-first
```

To inspect the full E11 plan, omit the overrides and add `--list`. It prints **18 cases × 500 trials = 9,000** without starting the decoder. To launch that plan, drop `--list`. For an example of the tutorial output, run the second command and inspect `completed_trials`, `decoded` and `missed` in `results/e6-first/summary.csv`.

```bash
python benchmarks/E_11_long_packets.py --list
python benchmarks/E_06_discovery_and_runtime.py tutorial --case two --seed 7 --trials 1 --out results/e6-first
```

On a laptop, start at **1/1/1** for outer workers, decoder workers and BLAS threads, as in the shipped profile. Local runs with one or two conditions check that the code starts and produces the expected files. A full sweep at that concurrency can take much longer. Use the server examples for the complete workload. [Local check with expected output](../server.md#check-a-run-locally) · [Server JSON and launch commands](../server.md#run-the-original-configuration-on-a-server)

## Command-line parameters

A **case** fixes the experimental conditions, such as the number of transmitters or a payload length. A **trial** generates one realization of that case. Its **seed** controls the random draws. For example, the following command performs **six trials**. Both payload lengths use seeds 7, 8 and 9. Increasing the worker count changes how many jobs run at once.

```bash
python benchmarks/E_11_long_packets.py --case 50-bits --case 62-bits --seed 7 --trials 3 --out results/e11-paired
```

| Argument | Type and default | Effect |
| --- | --- | --- |
| `E4`, `E6`, `E11`, `E12`, `E13`, `E17` | Required positional ID | Selects the scientific question. The headings below link to its Python implementation. |
| `--case NAME` | Repeatable string. Omit for the default cases of that experiment and launcher. | Selects a named condition. Repeat the flag once per name. Use `--list` on the same launcher to find names. The two grids differ. |
| `--seed N` | Integer from 0 to 4,294,967,295. Original defaults are given below. Tutorial default is 7. | With `--trials K`, each selected case uses N through N+K−1. The final seed must fit the same range. A shared seed makes a comparison repeatable even when different frame lengths consume different random draws. |
| `--trials K` | Positive integer, **per selected case**. Original defaults vary by experiment. Tutorial default is 1. | Sets the number of repetitions and leaves the scientific conditions intact. Original E4 accepts one realization per output directory. |
| `--list` | Flag, off by default | Prints the original case names and workload, or the tutorial's resolved transmitter settings, then exits before creating a run. |
| `--out PATH` | Directory. With the numbered launcher, defaults to `results/<id>/benchmark` or `results/<id>/tutorial` (lowercase ID). | Stores one run. Give the original launcher a new directory. The tutorial driver can reopen its own checkpoint with `--resume`. |
| `--server FILE` | JSON path. Default is the shipped `worker_settings.json` with limits 1/1/1. | Loads `trial_workers`, `decoder_workers` and `blas_threads`. Use a separate file for your server allocation. |
| `--workers N` | Positive integer. Defaults to the server profile. | Limits concurrent outer jobs. The original E6 and E13 distribute trials, E12 distributes symbol intervals at each SNR, and E11, E17 and E4 run their outer loop serially. The tutorial distributes case/seed pairs for every experiment. |
| `--decoder-workers N` | Positive integer. Defaults to the server profile. | Limits processes for candidate searches inside one decode. |
| `--blas-threads N` | Positive integer. Defaults to the server profile. | Limits numerical-library threads per worker. Budget for outer workers × decoder workers × BLAS threads. |
| `--protocol FILE` | Tutorial only. JSON path, default `tutorial_cases.json`. | Supplies the tutorial's timing, payloads, preambles and named cases. The original launcher reads the settings in each benchmark script. |
| `--resume` | Tutorial only. Flag, off by default. | Reopens the same output directory, skips completed case/seed pairs and retries errors. Keep the source, cases and seed range the same. |

For unattended original jobs, divide a sweep into separate groups of cases with their own output directories. The original scripts write native CSVs as the run progresses. The server guide includes CPU budgeting, Slurm and an example of resuming a tutorial checkpoint. [Server guide](../server.md) · [Tutorial JSON fields](../configuration.md)

Each block below has two independent commands. Use the first command for a small run. The second launches the full original experiment and can occupy a server for a long time.

<a name="e4"></a>

## E4. Known-timing footprint diagnostic

Give the estimator the true timings of **four transmitters** with E6's 20-bit payloads, intervals, offsets and gains. The original diagnostic uses seed **20260623**. It compares each fitted footprint with an isolated clean probe and plots the first channel's effective receive start on the same sample clock as the regular estimator. [E4 source](../../benchmarks/E_04_footprint_estimation.py)

```bash
# Smaller two-transmitter tutorial diagnostic, one seed
python benchmarks/E_04_footprint_estimation.py tutorial --case two-known --seed 7 --trials 1 --out results/e4-two

# Full original four-transmitter diagnostic, one seed
python benchmarks/E_04_footprint_estimation.py --out results/full/e4
```

Open `timing_oracle_channel_metrics.csv` and compare each channel's `base_nrmse` and `nrmse` before and after correction. `peak_position_error` is signed and measured in samples. The run also writes `timing_oracle_vs_exact_channels.png` and `normal_vs_timing_oracle_alignment.png`. Use another output directory to inspect a different seed.

<a name="e6"></a>

## E6. Simultaneous transmitters

Measure how many channels the receiver discovers as more senders overlap. The saved benchmark defaults to **four transmitters, 20 payload bits each, 50 random seeds**. In transmitter order the symbol intervals are `14, 17, 21, 24` samples, the start offsets are `50, 853, 1400, 2051` samples and all gains are 1. To compare sender counts on that same timing plan, select `two`, `three` and `four` together. If a local `seed.txt` or `BENCHMARK_SEED_FILE` is supplied, E6 uses that list and its length by default. `--seed` selects a fresh consecutive range. [E6 source](../../benchmarks/E_06_discovery_and_runtime.py)

```bash
# Small run
python benchmarks/E_06_discovery_and_runtime.py --case two --case three --case four --seed 7 --trials 1 --out results/e6-counts

# Full original run
python benchmarks/E_06_discovery_and_runtime.py --out results/full/e6-default
```

Read `transmitter_count_details.csv` for each seed's actual and predicted channel counts, then `transmitter_count_analysis.csv` for per-transmitter accuracy and execution time. A run can finish successfully and still miss a sender. The original summary assigns missing channels 50% accuracy.

<a name="e11"></a>

## E11. Payload length

Hold two transmitters at `(interval, offset, gain) = (11, 50, 1)` and `(15, 253, 1)`. Both send an independently generated payload of the selected length. The original lengths in bits are **50, 62, 75, 100, 126, 200, 254, 300, 400, 500, 600, 700, 800, 900, 1000, 1200, 1500 and 2000**. Each gets 500 trials with randomly drawn seeds by default. E11, E12 and E13 use the explicit convolutional generator with rows `111`, `101` and `100`. [E11 source](../../benchmarks/E_11_long_packets.py)

```bash
# Small run
python benchmarks/E_11_long_packets.py --case 50-bits --case 62-bits --seed 7 --trials 2 --out results/e11-four-trials

# Full original run
python benchmarks/E_11_long_packets.py --out results/full/e11-full
```

In `bit_length_analysis.csv`, compare `Success_Rate(%)` across lengths first. A trial counts as successful when the reported detected and transmitted channel counts agree. The four accuracy columns average over successful trials that returned accuracy values.

<a name="e12"></a>

## E12. SNR and symbol interval

One transmitter sends 100 payload bits at offset 50 and unit gain. Cross **30 SNR labels** (1 through 59 dB in steps of 2) with **75 intervals** (1 through 297 samples in steps of 4), with 50 trials per pair. That is 112,500 trials. The original experiment sets the simulator clock parameter `T=10`, measures the noiseless peak of an uncoded one-release probe and sets the additive noise standard deviation to `peak × 10^(−SNR/10)`. Omit `--seed` to use the original unseeded noise and payload draws. [E12 source](../../benchmarks/E_12_noise_and_symbol_spacing.py)

```bash
# Small run
python benchmarks/E_12_noise_and_symbol_spacing.py --case 21-at-29dB --seed 7 --trials 1 --out results/e12-one

# Full original run
python benchmarks/E_12_noise_and_symbol_spacing.py --out results/full/e12-full
```

In `simulation_results_SNR_1-60,itv_1-300.csv` the historical column `noise` contains the input SNR label in dB. Read `packet_loss` alongside `error_rate`, the mean BER over successfully decoded trials. The script records BER 0.5 when every attempt fails. The tutorial E12 uses a different noise calibration based on mean signal power over the entire trace.

<a name="e13"></a>

## E13. Second-transmitter sensitivity

Fix Tx 1 at `(17, 50, 1)` and start Tx 2 at `(22, 864, 1)`, with 50 payload bits per sender. The original script varies interval, offset and amplitude separately, then sweeps the three pairs of parameters. Each axis has 13 multiplicative factors from 0.5 to 2, including 1. It rounds intervals and offsets to integer samples. The three one-parameter sweeps and three two-parameter grids give **546 cases × 200 trials = 109,200**. The default draws fresh seeds for each case. [E13 source and factor list](../../benchmarks/E_13_second_sender_timing_and_gain.py)

```bash
# Small run
python benchmarks/E_13_second_sender_timing_and_gain.py --case amplitude_only-1 --case amplitude_only-0.5 --seed 7 --trials 1 --out results/e13-gain

# Full original run
python benchmarks/E_13_second_sender_timing_and_gain.py --out results/full/e13-full
```

Use `parameter_variation_analysis.csv` to see the final transmitter parameters after rounding and any spacing adjustment. Use `parameter_variation_detail.csv` for per-seed success and accuracy. A subprocess timeout (120 seconds) is recorded as a failure. To inspect grid case names before launching, run `python benchmarks/E_13_second_sender_timing_and_gain.py --list`.

<a name="e17"></a>

## E17. Shared preamble

Test whether the receiver can acquire one or two transmitters using the same seven-bit preamble. Cross `1111000`, `1010101` and `1111111` with the two transmitter counts, using E6 timing and 20-bit payloads. Each of the six cases gets five trials. The original first seeds are 42000, 42100, …, 42500 in pattern-then-count order. Selecting a single case preserves its original starting seed. [E17 source](../../benchmarks/E_17_shared_preambles.py)

```bash
# Small run
python benchmarks/E_17_shared_preambles.py --case 1010101-2tx --trials 1 --out results/e17-one

# Full original run
python benchmarks/E_17_shared_preambles.py --out results/full/e17-full
```

Read `preamble_sequence_analysis.csv` for the preamble, transmitter count, seed, runtime and per-transmitter accuracy. The original script pads missing channels with 50% accuracy.

## Tutorial cases

Use the `tutorial` operation for short protocol demonstrations or checkpointed custom sweeps. Its shipped `tutorial_cases.json` uses a 16-bit default payload. All six IDs use the same command-line syntax. Use `--list` to inspect all fields on every active transmitter before launching.

| ID | Shipped tutorial cases |
| --- | --- |
| E6 | `two`, `three`, `four` senders |
| E11 | Two senders with `16-bits`, `64-bits`, `128-bits` or `256-bits` |
| E17 | Two senders with `triangular`, `grouped`, `alternating` or `all-ones` preambles |
| E12 | One sender at interval 14 or 21 samples and SNR 20 or 30 dB, e.g. `14-at-30dB` |
| E13 | `baseline`, `shorter-interval`, `longer-interval`, `earlier-start`, `later-start`, `weaker`, `stronger` |
| E4 | `two-known`, `four-known` timing-oracle diagnostics |

For example, use identical seeds with three and four senders, or inspect one change to Tx 2's offset without simulating a packet.

```bash
python benchmarks/E_06_discovery_and_runtime.py tutorial --case three --case four --seed 7 --trials 1 --workers 1 --out results/tutorial-overlap
python benchmarks/E_13_second_sender_timing_and_gain.py tutorial --case later-start --list
```

## Read the results

The remainder of this section describes the **tutorial driver** (`tutorial`). The six original scripts and their output columns are documented above.

Each trial is keyed by condition name and seed. The driver records the resolved conditions, code fingerprint, software versions and worker configuration in `run.json`, commits trial results into `trials.sqlite` as they finish, and exports a condition-level `summary.csv` after the batch.

| Field | Meaning |
| --- | --- |
| `completed_trials`, `error_trials` | A completed trial includes any scientific outcome, including initial acquisition failure. A runtime error has a separate record with a traceback and can be retried. |
| `active_channels`, `missed`, `incomplete`, `decoded` | Counts summed over completed seeds. A matched stream with too few coded bits is incomplete. |
| `mean_coded_ber_decoded` | Mean fraction of differing coded bits after removing the validation prefix, across complete matched packets. |
| `mean_payload_ber_decoded` | Mean fraction of differing information bits after Viterbi, across those same packets. |
| `mean_payload_ber_all_active` | Each active transmitter has equal weight. An unmatched transmitter contributes 0.5, the missing-link convention used here. If any matched frame is incomplete, this metric is left blank because its full payload BER is unknown. |
| `mean_base_nrmse`, `mean_nrmse` | E4 only. Euclidean norm of base or corrected template error divided by the clean probe's norm, averaged over channels and seeds. Zero is an exact fit. |
| `mean_elapsed_s` | Average elapsed simulation/receiver time per completed trial on this machine. Driver startup is outside this interval. |

For E6, E11, E12, E13 and E17 the decoder sees the observation and a maximum stream count. Ground truth enters scoring after decoding. The scorer assigns detected streams one-to-one using timing on the original sample clock. Eligibility requires start error within two true symbol intervals and interval error within the larger of two samples or 15% of the true interval. It minimizes the sum of the two normalized errors and leaves unmatched transmitters as misses. Payload values do not participate in matching. These public protocols generate new simulations from the released channel model. The original measurement batch is required to recover the original individual trial values.

To read the sent and recovered payloads or E4's per-channel errors for one trial:

```python
import json
import sqlite3

with sqlite3.connect("results/e6-first/trials.sqlite") as db:
    row = db.execute("SELECT status, result FROM trials WHERE name=? AND seed=?", ("two", 7)).fetchone()
    print(row[0])
    print(json.dumps(json.loads(row[1]), indent=2))
```

[Trial and scoring implementation](../../benchmarks/shared/packet_trials.py) · [Configure the scientific inputs](../configuration.md) · [Run and resume on a server](../server.md)

---

[Back to the experiment walkthrough](../../benchmarks/README.md) · [Documentation index](../../README.md#docs-index) · [README home](../../README.md)
