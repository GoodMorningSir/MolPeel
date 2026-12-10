# Run the six experiments

[README home](../../README.md) › [Documentation index](../../README.md#docs-index) › [Run an experiment](../../README.md#readme-experiments)

Use **original.py** to run the original E1–E6 benchmark scripts with their experiment-specific conditions, repetition counts, scoring and output files. Use **run.py** for the smaller tutorial protocol with a common BER summary and SQLite checkpoints. Both simulate new observations from the released channel model. Run the commands below from the repository root after installing MolPeel. [Original launcher](original.py) · [Original scripts](../../benchmarks) · [Tutorial driver](run.py) · [Installation](../../README.md#readme-quick-start)

## Start with one seed

For a first run of the original payload-length benchmark, select just the 50-bit condition and give it one seed. Open `results/e2-first/bit_length_analysis.csv` and find the row with `Bit_Length=50` and `Total_Tests=1`.

```bash
python docs/experiments/original.py E2 --case 50-bits --seed 7 --trials 1 --out results/e2-first
```

To inspect the full E2 plan, omit the overrides and add `--list`. It prints **18 cases × 500 trials = 9,000** without starting the decoder. To launch that plan, drop `--list`. For an example of the tutorial output, run the second command and inspect `completed_trials`, `decoded` and `missed` in `results/e1-first/summary.csv`.

```bash
python docs/experiments/original.py E2 --list
python docs/experiments/run.py E1 --case two --seed 7 --trials 1 --out results/e1-first
```

On a laptop, start at **1/1/1** for outer workers, decoder workers and BLAS threads, as in the shipped profile. Local runs with one or two conditions check that the code starts and produces the expected files. A full sweep at that concurrency can take much longer. Use the server examples for the complete workload. [Local check with expected output](../server.md#check-a-run-locally) · [Server JSON and launch commands](../server.md#run-the-original-configuration-on-a-server)

## Command-line parameters

A **case** fixes the experimental conditions, such as the number of transmitters or a payload length. A **trial** generates one realization of that case. Its **seed** controls the random draws. For example, the following command performs **six trials**. Both payload lengths use seeds 7, 8 and 9. Increasing the worker count changes how many jobs run at once.

```bash
python docs/experiments/original.py E2 --case 50-bits --case 62-bits --seed 7 --trials 3 --out results/e2-paired
```

| Argument | Type and default | Effect |
| --- | --- | --- |
| `E1` … `E6` | Required positional ID | Selects the scientific question. The headings below link to its Python implementation. |
| `--case NAME` | Repeatable string. Omit for the default cases of that experiment and launcher. | Selects a named condition. Repeat the flag once per name. Use `--list` on the same launcher to find names. The two grids differ. |
| `--seed N` | Integer from 0 to 4,294,967,295. Original defaults are given below. Tutorial default is 7. | With `--trials K`, each selected case uses N through N+K−1. The final seed must fit the same range. A shared seed makes a comparison repeatable even when different frame lengths consume different random draws. |
| `--trials K` | Positive integer, **per selected case**. Original defaults vary by experiment. Tutorial default is 1. | Sets the number of repetitions and leaves the scientific conditions intact. Original E6 accepts one realization per output directory. |
| `--list` | Flag, off by default | Prints the original case names and workload, or the tutorial's resolved transmitter settings, then exits before creating a run. |
| `--out PATH` | Directory. Defaults to `results/original/E1` or `results/E1` for E1, analogously for E2–E6. | Stores one run. Give the original launcher a new directory. The tutorial driver can reopen its own checkpoint with `--resume`. |
| `--server FILE` | JSON path. Default is the shipped `server.json` with limits 1/1/1. | Loads `trial_workers`, `decoder_workers` and `blas_threads`. Use a separate file for your server allocation. |
| `--workers N` | Positive integer. Defaults to the server profile. | Limits concurrent outer jobs. The original E1 and E5 distribute trials, E4 distributes symbol intervals at each SNR, and E2, E3 and E6 run their outer loop serially. The tutorial distributes case/seed pairs for every experiment. |
| `--decoder-workers N` | Positive integer. Defaults to the server profile. | Limits processes for candidate searches inside one decode. |
| `--blas-threads N` | Positive integer. Defaults to the server profile. | Limits numerical-library threads per worker. Budget for outer workers × decoder workers × BLAS threads. |
| `--protocol FILE` | Tutorial only. JSON path, default `protocol.json`. | Supplies the tutorial's timing, payloads, preambles and named cases. The original launcher reads the settings in each benchmark script. |
| `--resume` | Tutorial only. Flag, off by default. | Reopens the same output directory, skips completed case/seed pairs and retries errors. Keep the source, cases and seed range the same. |

For unattended original jobs, divide a sweep into separate groups of cases with their own output directories. The original scripts write native CSVs as the run progresses. The server guide includes CPU budgeting, Slurm and an example of resuming a tutorial checkpoint. [Server guide](../server.md) · [Tutorial JSON fields](../configuration.md)

Each block below has two independent commands. Use the first command for a small run. The second launches the full original experiment and can occupy a server for a long time.

## E1. Simultaneous transmitters

Measure how many channels the receiver discovers as more senders overlap. The saved benchmark defaults to **four transmitters, 20 payload bits each, 50 random seeds**. In transmitter order the symbol intervals are `14, 17, 21, 24` samples, the start offsets are `50, 853, 1400, 2051` samples and all gains are 1. To compare sender counts on that same timing plan, select `two`, `three` and `four` together. If a local `seed.txt` or `BENCHMARK_SEED_FILE` is supplied, E1 uses that list and its length by default. `--seed` selects a fresh consecutive range. [E1 source](../../benchmarks/multi_transmitter_scaling_benchmark.py)

```bash
# Small run
python docs/experiments/original.py E1 --case two --case three --case four --seed 7 --trials 1 --out results/e1-counts

# Full original run
python docs/experiments/original.py E1 --out results/original/e1-default
```

Read `transmitter_count_details.csv` for each seed's actual and predicted channel counts, then `transmitter_count_analysis.csv` for per-transmitter accuracy and execution time. A run can finish successfully and still miss a sender. The original summary assigns missing channels 50% accuracy.

## E2. Payload length

Hold two transmitters at `(interval, offset, gain) = (11, 50, 1)` and `(15, 253, 1)`. Both send an independently generated payload of the selected length. The original lengths in bits are **50, 62, 75, 100, 126, 200, 254, 300, 400, 500, 600, 700, 800, 900, 1000, 1200, 1500 and 2000**. Each gets 500 trials with randomly drawn seeds by default. E2, E4 and E5 use the explicit convolutional generator with rows `111`, `101` and `100`. [E2 source](../../benchmarks/payload_length_robustness_benchmark.py)

```bash
# Small run
python docs/experiments/original.py E2 --case 50-bits --case 62-bits --seed 7 --trials 2 --out results/e2-four-trials

# Full original run
python docs/experiments/original.py E2 --out results/original/e2-full
```

In `bit_length_analysis.csv`, compare `Success_Rate(%)` across lengths first. A trial counts as successful when the reported detected and transmitted channel counts agree. The four accuracy columns average over successful trials that returned accuracy values.

## E3. Shared preamble

Test whether the receiver can acquire one or two transmitters using the same seven-bit preamble. Cross `1111000`, `1010101` and `1111111` with the two transmitter counts, using E1 timing and 20-bit payloads. Each of the six cases gets five trials. The original first seeds are 42000, 42100, …, 42500 in pattern-then-count order. Selecting a single case preserves its original starting seed. [E3 source](../../benchmarks/preamble_sequence_benchmark.py)

```bash
# Small run
python docs/experiments/original.py E3 --case 1010101-2tx --trials 1 --out results/e3-one

# Full original run
python docs/experiments/original.py E3 --out results/original/e3-full
```

Read `preamble_sequence_analysis.csv` for the preamble, transmitter count, seed, runtime and per-transmitter accuracy. The original script pads missing channels with 50% accuracy.

## E4. SNR and symbol interval

One transmitter sends 100 payload bits at offset 50 and unit gain. Cross **30 SNR labels** (1 through 59 dB in steps of 2) with **75 intervals** (1 through 297 samples in steps of 4), with 50 trials per pair. That is 112,500 trials. The original experiment sets the simulator clock parameter `T=10`, measures the noiseless peak of an uncoded one-release probe and sets the additive noise standard deviation to `peak × 10^(−SNR/10)`. Omit `--seed` to use the original unseeded noise and payload draws. [E4 source](../../benchmarks/snr_interval_tradeoff_benchmark.py)

```bash
# Small run
python docs/experiments/original.py E4 --case 21-at-29dB --seed 7 --trials 1 --out results/e4-one

# Full original run
python docs/experiments/original.py E4 --out results/original/e4-full
```

In `simulation_results_SNR_1-60,itv_1-300.csv` the historical column `noise` contains the input SNR label in dB. Read `packet_loss` alongside `error_rate`, the mean BER over successfully decoded trials. The script records BER 0.5 when every attempt fails. The tutorial E4 uses a different noise calibration based on mean signal power over the entire trace.

## E5. Second-transmitter sensitivity

Fix Tx 1 at `(17, 50, 1)` and start Tx 2 at `(22, 864, 1)`, with 50 payload bits per sender. The original script varies interval, offset and amplitude separately, then sweeps the three pairs of parameters. Each axis has 13 multiplicative factors from 0.5 to 2, including 1. It rounds intervals and offsets to integer samples. The three one-parameter sweeps and three two-parameter grids give **546 cases × 200 trials = 109,200**. The default draws fresh seeds for each case. [E5 source and factor list](../../benchmarks/tx2_parameter_sensitivity_benchmark.py)

```bash
# Small run
python docs/experiments/original.py E5 --case amplitude_only-1 --case amplitude_only-0.5 --seed 7 --trials 1 --out results/e5-gain

# Full original run
python docs/experiments/original.py E5 --out results/original/e5-full
```

Use `parameter_variation_analysis.csv` to see the final transmitter parameters after rounding and any spacing adjustment. Use `parameter_variation_detail.csv` for per-seed success and accuracy. A subprocess timeout (120 seconds) is recorded as a failure. To inspect grid case names before launching, run `python docs/experiments/original.py E5 --list`.

## E6. Known-timing footprint diagnostic

Give the estimator the true timings of **four transmitters** with E1's 20-bit payloads, intervals, offsets and gains. The original diagnostic uses seed **20260623**. It compares each fitted footprint with an isolated clean probe and plots the first channel's effective receive start on the same sample clock as the regular estimator. [E6 source](../../benchmarks/oracle_channel_estimation_diagnostic.py)

```bash
# Smaller two-transmitter tutorial diagnostic, one seed
python docs/experiments/run.py E6 --case two-known --seed 7 --trials 1 --out results/e6-two

# Full original four-transmitter diagnostic, one seed
python docs/experiments/original.py E6 --out results/original/e6
```

Open `timing_oracle_channel_metrics.csv` and compare each channel's `base_nrmse` and `nrmse` before and after correction. `peak_position_error` is signed and measured in samples. The run also writes `timing_oracle_vs_exact_channels.png` and `normal_vs_timing_oracle_alignment.png`. Use another output directory to inspect a different seed.

## Tutorial cases

Use `run.py` for short protocol demonstrations or checkpointed custom sweeps. Its shipped `protocol.json` uses a 16-bit default payload. All six IDs use the same command-line syntax. Use `--list` to inspect all fields on every active transmitter before launching.

| ID | Shipped tutorial cases |
| --- | --- |
| E1 | `two`, `three`, `four` senders |
| E2 | Two senders with `16-bits`, `64-bits`, `128-bits` or `256-bits` |
| E3 | Two senders with `triangular`, `grouped`, `alternating` or `all-ones` preambles |
| E4 | One sender at interval 14 or 21 samples and SNR 20 or 30 dB, e.g. `14-at-30dB` |
| E5 | `baseline`, `shorter-interval`, `longer-interval`, `earlier-start`, `later-start`, `weaker`, `stronger` |
| E6 | `two-known`, `four-known` timing-oracle diagnostics |

For example, use identical seeds with three and four senders, or inspect one change to Tx 2's offset without simulating a packet.

```bash
python docs/experiments/run.py E1 --case three --case four --seed 7 --trials 1 --workers 1 --out results/tutorial-overlap
python docs/experiments/run.py E5 --case later-start --list
```

## Read the results

The remainder of this section describes the **tutorial driver** (`run.py`). The six original scripts and their output columns are documented above.

Each trial is keyed by condition name and seed. The driver records the resolved conditions, code fingerprint, software versions and worker configuration in `run.json`, commits trial results into `trials.sqlite` as they finish, and exports a condition-level `summary.csv` after the batch.

| Field | Meaning |
| --- | --- |
| `completed_trials`, `error_trials` | A completed trial includes any scientific outcome, including initial acquisition failure. A runtime error has a separate record with a traceback and can be retried. |
| `active_channels`, `missed`, `incomplete`, `decoded` | Counts summed over completed seeds. A matched stream with too few coded bits is incomplete. |
| `mean_coded_ber_decoded` | Mean fraction of differing coded bits after removing the validation prefix, across complete matched packets. |
| `mean_payload_ber_decoded` | Mean fraction of differing information bits after Viterbi, across those same packets. |
| `mean_payload_ber_all_active` | Each active transmitter has equal weight. An unmatched transmitter contributes 0.5, the paper's missing-link convention. If any matched frame is incomplete, this metric is left blank because its full payload BER is unknown. |
| `mean_base_nrmse`, `mean_nrmse` | E6 only. Euclidean norm of base or corrected template error divided by the clean probe's norm, averaged over channels and seeds. Zero is an exact fit. |
| `mean_elapsed_s` | Average elapsed simulation/receiver time per completed trial on this machine. Driver startup is outside this interval. |

For E1–E5 the decoder sees the observation and a maximum stream count. Ground truth enters scoring after decoding. The scorer assigns detected streams one-to-one using timing on the original sample clock. Eligibility requires start error within two true symbol intervals and interval error within the larger of two samples or 15% of the true interval. It minimizes the sum of the two normalized errors and leaves unmatched transmitters as misses. Payload values do not participate in matching. These public protocols generate new simulations from the released channel model. The original measurement batch is required to recover the paper's individual trial values.

To read the sent and recovered payloads or E6's per-channel errors for one trial:

```python
import json
import sqlite3

with sqlite3.connect("results/e1-first/trials.sqlite") as db:
    row = db.execute("SELECT status, result FROM trials WHERE name=? AND seed=?", ("two", 7)).fetchone()
    print(row[0])
    print(json.dumps(json.loads(row[1]), indent=2))
```

[Trial and scoring implementation](trials.py) · [Configure the scientific inputs](../configuration.md) · [Run and resume on a server](../server.md)

---

[Back to the experiment walkthrough](../../README.md#readme-experiments) · [Documentation index](../../README.md#docs-index) · [README home](../../README.md)
