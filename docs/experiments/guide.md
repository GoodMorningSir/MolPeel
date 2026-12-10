# Run the six experiments

[README home](../../README.md) › [Documentation index](../../README.md#docs-index) › [Run an experiment](../../README.md#readme-experiments)

All six experiments run on a CPU from a source checkout with MolPeel installed. The [driver](run.py) resolves one [protocol](protocol.json), runs the real simulator and receiver, and writes new trial records. Run commands from the **repository root**. Use `--list` to inspect the configuration without computing any results.

## Start with one seed

```bash
python docs/experiments/run.py E1 --case two --seed 7 --trials 1 --out results/e1-first
```

Open `results/e1-first/summary.csv`. Check that `completed_trials` is 1 and `error_trials` is 0. A missed transmitter is a valid scientific outcome, so check the `missed`, `incomplete` and `decoded` columns as well. The [server tutorial](../server.md) covers CPU budgets, long jobs, per-trial progress and resuming. The quick commands below use one case each. Full commands cover the released conditions using the same 50 consecutive seeds in every case. Adjust repetitions to your study.

## E1. Simultaneous transmitters

Vary the number of active transmitters from two to three to four. The earlier transmitters keep their timing, amplitude and payload generator. Inspect `missed` and `mean_payload_ber_all_active` together with conditional BER. A clean result after successful access can coexist with a substantial access failure rate.

```bash
python docs/experiments/run.py E1 --case two --out results/e1-quick
python docs/experiments/run.py E1 --seed 7 --trials 50 --out results/e1-full
```

## E2. Payload length

Keep two transmitters at intervals 14 and 17 and vary the uncoded length across 16, 64, 128 and 256 bits. Every run generates the matching frame length and crops each received coded stream before Viterbi decoding. Compare BER, incomplete packets and elapsed time. A longer packet also changes how long the two signals overlap.

```bash
python docs/experiments/run.py E2 --case 16-bits --out results/e2-quick
python docs/experiments/run.py E2 --seed 7 --trials 50 --out results/e2-full
```

## E3. Shared preamble

Compare `1101001`, `1111000`, `1010101`, and `1111111` on the same two-transmitter timing plan. Each case uses one shared seven-bit sequence at both ends. The verification bits, generator and payload length stay fixed. Inspect how often the receiver acquires the channels before interpreting the payload BER.

```bash
python docs/experiments/run.py E3 --case triangular --out results/e3-quick
python docs/experiments/run.py E3 --seed 7 --trials 50 --out results/e3-full
```

## E4. SNR and symbol interval

Use one transmitter and cross two symbol intervals (14, 21 samples) with two target SNRs (20, 30 dB). This public sweep uses additive, zero-mean Gaussian noise. For the complete clean trace `x`, its noise standard deviation is `sqrt(mean(x**2) / 10**(snr_db/10))`. The decoder receives the resulting observation. This defines SNR on the full trace, including baseline and tail. Inspect BER and acquisition failures at each fixed interval.

```bash
python docs/experiments/run.py E4 --case 14-at-30dB --out results/e4-quick
python docs/experiments/run.py E4 --seed 7 --trials 50 --out results/e4-full
```

## E5. Second-transmitter sensitivity

Hold Tx 1 fixed. Compare the Tx 2 baseline (17 samples per coded symbol, offset 859, unit gain) with shorter/longer intervals, earlier/later starts and weaker/stronger amplitudes. Every supplied case changes one parameter. Use a pair of `--case` flags to compare the baseline with a perturbation on identical seeds. Inspect Tx 2 directly in the per-trial records.

```bash
python docs/experiments/run.py E5 --case baseline --case weaker --out results/e5-quick
python docs/experiments/run.py E5 --seed 7 --trials 50 --out results/e5-full
```

## E6. Known-timing footprint diagnostic

Supply the true starts and symbol intervals to the timing-oracle estimator for two or four channels. It fits a reference template from the mixed preamble and transfers it using each channel's timing and amplitude. For each channel the driver separately synthesizes a clean, single-release probe and aligns it with the estimated receive start. Compare `base_nrmse` with corrected `nrmse`, then inspect `peak_error_samples`. This diagnostic measures shape and alignment. Packet BER belongs to E1–E5.

```bash
python docs/experiments/run.py E6 --case two-known --out results/e6-quick
python docs/experiments/run.py E6 --seed 7 --trials 50 --out results/e6-full
```

## Read the results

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
