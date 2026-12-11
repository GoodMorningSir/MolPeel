# Experiment protocols

[README home](../../README.md) › [Experiment directory](../../benchmarks/README.md) · [Documentation index](../../README.md#docs-index)

Choose a question, run from the repository root, then open the output file named in its section. BER is the fraction of bits that differ from the transmitted bits. The following protocols identify whether a result uses coded bits, decoded payloads or detection counts.

| Topic | Experiments |
| --- | --- |
| Waveforms and model fitting | [E1 Wrong bits](#e1) · [E2 Unexplained pulses](#e2) · [E3 Preamble spacing](#e3) · [E4 Footprint error](guide.md#e4) |
| Concurrent packets | [E5 Per-sender BER](#e5) · [E6 Discovery and runtime](guide.md#e6) · [E7 Overall BER](#e7) · [E8 Misses](#e8) · [E9 BER after access](#e9) |
| Packet and channel conditions | [E10 Short packets](#e10) · [E11 Long packets](guide.md#e11) · [E12 Noise](guide.md#e12) · [E13 Timing and gain](guide.md#e13) · [E14 Absolute errors](#e14) · [E15 Relative errors](#e15) · [E16 Pulse shape](#e16) |
| Timing, coding and discovery | [E17 Shared prefixes](guide.md#e17) · [E18 Crowded prefixes](#e18) · [E19 Known timing](#e19) · [E20 Generator size](#e20) · [E21 Extension length](#e21) · [E22 Estimator choice](#e22) · [E23 Feature contributions](#e23) · [E24 Scorer comparisons](#e24) |

## Start locally

Install MolPeel using the [Quick Start](../../README.md#readme-quick-start). List the experiments, preview E5, then run one seed on one CPU worker. The E5 command writes the resolved plan, a SQLite checkpoint, a summary and the per-sender statistics in `panel.csv`.

```bash
python -m benchmarks --list
python benchmarks/E_05_per_sender_ber.py --list
python benchmarks/E_05_per_sender_ber.py --case 1tx --seed 7 --trials 1 --workers 1 --out results/e5-local
```

| Option | Meaning |
| --- | --- |
| `--case NAME` | One experimental condition, such as `3tx`. Where available, use `--list` to preview cases and repeat `--case` to select several. |
| `--seed N`, `--trials K` | In E5 and E7–E10, run K consecutive seeds per selected case starting at N. Defaults are 7 and 1. The sensitivity and design protocols select their own seeds and accept `--trials` to take the first K per condition. |
| `--workers N` | Maximum simultaneous trial processes for drivers with an outer worker pool. Start with one locally. |
| `--server FILE`, `--resume` | E5 and E7–E10 accept a JSON CPU profile and can resume an identical run. Their CLI overrides are `--workers`, `--decoder-workers`, and `--blas-threads`. |
| `--out DIR`, `--input PATH` | Write to a separate directory for each batch. For `reuse`, supply a completed checkpoint directory. For `replay`, supply a trial CSV or the labeled inputs named below. |

The longer E5 and E7–E10 examples use an illustrative `server-16.json` containing `{"trial_workers": 8, "decoder_workers": 1, "blas_threads": 1}`. Use fewer workers if memory or CPU limits require it. E14–E16 and E18–E22 run the [current MolPeel decoder](../../molpeel) with their specified parameter grids and seeds. Set concurrent trials with `--workers`. Start those locally with one trial per condition or the documented smoke run. Use separate directories for short and full batches. Timing, coding and sensitivity runners reuse their partial CSV when an identical batch is restarted. They record source checksums and seeds so a changed decoder or seed grid gets a fresh output directory. The preamble runner starts afresh. [CPU budgeting and Slurm examples](../server.md)

<a name="e1"></a>

## E1. What a wrong bit leaves in the signal

Generate a deterministic trace and subtract two reconstructions from the same observation. Compare `correct_residual` with `wrong_residual` over `time_s` in `waveforms.csv`. A single underestimated release leaves a tail across later symbols. The command produces the entire example.

```bash
python benchmarks/E_01_wrong_bit_residual.py --out results/e1
```

<a name="e2"></a>

## E2. A new sender or an inaccurate footprint?

The residual is the signal left after subtracting the senders already modeled. The example tests two explanations for that signal. Compare `after_ch3` (subtract a third sender) and `after_correction` (adjust the known waveform) against `residual` in the generated CSV.

```bash
python benchmarks/E_02_new_sender_or_poor_fit.py --out results/e2
```

<a name="e3"></a>

## E3. Preamble spacing

Send the shared prefix `1101001` at 75, 50 and 25 samples per symbol. Plot `interval_75`, `interval_50` and `interval_25` against `time_s` to see where peaks merge. These three cases use their specified transmitter and channel settings. The deterministic command writes all 895 samples.

```bash
python benchmarks/E_03_preamble_spacing.py --out results/e3
```

<a name="e5"></a>

## E5. Recovery by sender

Send 20 information bits per link. Active transmitters take the first one to four entries from the timing plan: intervals of 14, 17, 21 and 24 samples and release offsets of 50, 853, 1400 and 2051. All use unit gain, the shared prefix `1101001`, generator size 5 and three extension bits. Compare `pre_ber` and `post_ber` per sender in `panel.csv`. Values are percentages. A missed sender contributes 50% error. A matched but incomplete payload has unknown BER, and the eligible and scored counts show when a mean cannot be calculated.

```bash
python benchmarks/E_05_per_sender_ber.py --case 3tx --case 4tx --seed 7 --trials 1 --out results/e5-pair
python benchmarks/E_05_per_sender_ber.py --trials 50 --server server-16.json --out results/e5-full
```

<a name="e7"></a>

## E7. Error across all active senders

Compare two, three and four transmitters. Each active sender contributes to the overall payload BER. The `post_ber` row in `panel.csv` weights transmitters equally. Run one case directly or reuse the full E5 batch.

```bash
python benchmarks/E_07_concurrent_payload_ber.py --case 2tx --trials 1 --out results/e7-small
python benchmarks/E_07_concurrent_payload_ber.py reuse --input results/e5-full --out results/e7
```

<a name="e8"></a>

## E8. Which transmitters go undetected?

For each true transmitter, count how often the receiver fails to match a discovered stream to it. A matched but incomplete stream counts as accessed. Read `access_failure` per sender in `panel.csv`.

```bash
python benchmarks/E_08_missed_transmitters.py --case 2tx --trials 1 --out results/e8-small
python benchmarks/E_08_missed_transmitters.py reuse --input results/e5-full --out results/e8
```

<a name="e9"></a>

## E9. Payload error after discovery

The two rows in `panel.csv` answer different questions. `post_ber_accessed_links` scores each matched stream even when a peer was missed. `post_ber_full_access_trials` scores streams only in trials where all senders were matched. Inspect the denominators alongside BER. E7–E9 can reuse any completed matching E5 cases.

```bash
python benchmarks/E_09_ber_after_discovery.py --case 2tx --trials 1 --out results/e9-small
python benchmarks/E_09_ber_after_discovery.py reuse --input results/e5-full --out results/e9
```

<a name="e10"></a>

## E10. Short packets

Compare payload BER at 16, 64, 128 and 256 information bits. This release uses two transmitters on the first two E5 links. The archived table specifies 100 repetitions per length and leaves the sender count unspecified. Choose [E11](guide.md#e11) to explore longer frames with the other timing and coding configuration.

```bash
python benchmarks/E_10_short_packets.py --case 16-bits --seed 7 --trials 1 --out results/e10-small
python benchmarks/E_10_short_packets.py --trials 100 --server server-16.json --out results/e10-full
```

<a name="e14"></a>

## E14. Absolute errors on the second link

Keep the first sender fixed. On the second link, change one parameter by an additive Gaussian draw: interval, offset, amplitude, diffusion coefficient or distance. Two noise scales per parameter and one baseline give 11 conditions. The original batch uses 50 seeds (60000–60049). Compare per-condition accuracy in `summary.csv` and see the requested and applied parameter in `raw_results.csv`. [Parameter values and bounds](../../benchmarks/shared/absolute_sensitivity_batch.py#L41)

```bash
python benchmarks/E_14_absolute_parameter_errors.py --smoke --out results/e14-smoke
python benchmarks/E_14_absolute_parameter_errors.py --trials 50 --workers 4 --out results/e14-full
```

<a name="e15"></a>

## E15. Relative errors on three links

Change one parameter of the generated transmission or channel. For each seed the payloads stay fixed. Each transmitter draws an independent Gaussian value for each parameter and reuses it at strengths from 10% to 50%. For nominal value `p`, the requested value is `p × (1 + σz)`. Interval and offset are rounded to samples with lower bounds of 5 and 0. Amplitude, diffusion and distance have positive lower bounds. The smoke run tests baseline, 10% interval and 50% diffusion. The full grid has 26 conditions × 200 seeds (61000–61199). [Parameter generation](../../benchmarks/shared/relative_sensitivity_batch.py#L89) · [Decoding](../../benchmarks/shared/relative_sensitivity_batch.py#L186)

```bash
python benchmarks/E_15_relative_parameter_errors.py --smoke --out results/e15-smoke
python benchmarks/E_15_relative_parameter_errors.py --trials 200 --workers 4 --out results/e15-full
python benchmarks/E_15_relative_parameter_errors.py replay --input results/e15-full/raw_results.csv --out results/e15-stats
```

The smoke run writes `smoke_results.csv`. In the full batch, `raw_results.csv` records the seed, parameter, sigma, applied values and per-sender accuracies. Replay computes each sender’s mean of `100 − encoded accuracy` over its available scores. It preserves the archived eight-significant-digit precision when computing the 10% quartiles and 1.5-IQR whiskers. Read `means.csv` and `boxes.csv`. The archive retains eight exception rows with missing scores.

<a name="e16"></a>

## E16. Pulse shape and discovery

Switch the channel response between the native long-tailed pulse and a half-sine pulse. Compare three-sender discovery, exact payload recovery and timing error in `summary.csv`. The full pair uses 200 shared seeds per shape.

```bash
python benchmarks/E_16_pulse_shape.py --trials 1 --workers 1 --out results/e16-small
python benchmarks/E_16_pulse_shape.py --trials 200 --workers 4 --out results/e16-full
```

<a name="e18"></a>

## E18. Shared preambles with three or four senders

All senders use the same prefix within a trial. Test `1101001`, `1111111` and `1010101` separately. Select `three` or `four`. The default is four. Each full batch assigns 200 seeds per prefix, 42000–42599 across the three conditions. Smaller runs use shorter consecutive seed blocks. Both sender counts use the same driver and discovery criterion. [Preamble batch](../../benchmarks/shared/preamble_concurrency_batch.py)

```bash
python benchmarks/E_18_crowded_preambles.py three --trials 1 --workers 1 --out results/e18-three-small
python benchmarks/E_18_crowded_preambles.py four --trials 1 --workers 1 --out results/e18-four-small
python benchmarks/E_18_crowded_preambles.py three --trials 200 --workers 4 --out results/e18-three
python benchmarks/E_18_crowded_preambles.py four --trials 200 --workers 4 --out results/e18-four
python benchmarks/E_18_crowded_preambles.py replay --input results/e18-four/preamble_sequence_analysis.csv --out results/e18-stats
```

Read the per-sender receive accuracy in either batch’s `preamble_sequence_analysis.csv`. Replay either sender count to convert its recorded accuracies to mean BER by prefix and transmitter in `preambles.csv`.

<a name="e19"></a>

## E19. Known interval and start time

Three transmitters send packets with neither timing value supplied, only the true interval, only the true start, or both. The interval restricts the estimator search. The known start replaces the discovery trigger position after alignment to the cropped trace. Anomaly detection stays active in all four conditions. Compare post-decoding BER across available transmitter scores. The full batch uses seeds 50000–50199 for every condition. [Interval search](../../benchmarks/shared/design_ablations.py#L355) · [Start position](../../benchmarks/shared/design_ablations.py#L371)

```bash
python benchmarks/E_19_known_timing.py --trials 1 --workers 1 --out results/e19-small
python benchmarks/E_19_known_timing.py --trials 200 --workers 4 --out results/e19-full
python benchmarks/E_19_known_timing.py replay --input results/e19-full/raw_results.csv --out results/e19-stats
```

<a name="e20"></a>

## E20. Convolutional generator size

Vary the generator size from 3 through 10 with three bit extensions. The native batch runs the E20 and E21 grids together, including their shared setting. With three senders and 200 seeds in each of 13 conditions, the full batch contains 2,600 trials. Inspect `raw_results.csv` for per-trial conditions, seeds and payload accuracy. Replay writes `ablation.csv`. [Coding conditions](../../benchmarks/shared/design_ablations.py#L419)

```bash
python benchmarks/E_20_generator_size.py --trials 1 --workers 1 --out results/coding-small
python benchmarks/E_20_generator_size.py --trials 200 --workers 4 --out results/coding-full
python benchmarks/E_20_generator_size.py replay --input results/coding-full/raw_results.csv --out results/e20-stats
```

<a name="e21"></a>

## E21. Bit-extension length

Fix generator size at 5 and vary the bit-extension length from 1 through 5. Read the mean post-decoding BER for each condition in `ablation.csv`. If you already ran E20, the first command below uses its local batch and the second uses its full batch. From a fresh checkout, `E21 --trials 1 --workers 1 --out results/coding-small` generates the same joint grid as E20.

```bash
python benchmarks/E_21_bit_extension_length.py replay --input results/coding-small/raw_results.csv --out results/e21-small
python benchmarks/E_21_bit_extension_length.py replay --input results/coding-full/raw_results.csv --out results/e21-stats
```

<a name="e22"></a>

## E22. Peak spacing and frequency-based timing

Run the extrema-based timing estimator and the FFT-based alternative on the same three-sender setup. The first channel uses the extrema method in both cases. Compare `interval_mae`, `start_mae` and `discovery_success_rate_pct` in `summary.csv` for the two conditions. Each full condition uses 200 seeds.

```bash
python benchmarks/E_22_timing_estimators.py --trials 1 --workers 1 --out results/e22-small
python benchmarks/E_22_timing_estimators.py --trials 200 --workers 4 --out results/e22-full
```

<a name="e23"></a>

## E23. Which features change a candidate’s score?

First [generate labeled candidates and fit a scorer](scorers.md). For each learner, compare a correct candidate with its strongest incorrect competitor in the same event. The average absolute feature contributions are normalized within the learner. Read their shares in `features.csv`. The input directory mirrors the four bank paths created by the tutorial. A single fitted bank is enough for a local check.

```bash
python benchmarks/E_23_feature_contributions.py --learner extension --input results/scorer-banks --out results/e23-extension
python benchmarks/E_23_feature_contributions.py --input results/scorer-banks --out results/e23-all
```

<a name="e24"></a>

## E24. Learned and heuristic discovery decisions

Use the [scorer tutorial](scorers.md) to generate the four native inputs. It includes an individual command for each comparison and explains which candidate selection policies are known. To score your own paired observations, supply a CSV with one row per unique `learner,event`, recording `baseline,learned,interval`. Each learner uses different units.

| Learner | What to record for both methods | Output metric |
| --- | --- | --- |
| `extension` | One-based rank of the target bit extension | Mean and maximum rank |
| `onset` | Signed start error in samples, plus the event’s true interval | Median absolute error in symbol intervals |
| `interval` | One-based rank of the true interval, blank if absent | Top-1 and Top-3 hit rates |
| `vote` | Payload BER from 0 to 1 for the chosen candidate | Mean BER in percent |

```bash
python benchmarks/E_24_discovery_scorers.py --input paired-events.csv --out results/e24-paired
```

A CSV with one learner checks that comparison. A full CSV with all four produces six metrics. Read the baseline, learned value and event count in `scorers.csv`.

[Experiment directory](../../benchmarks/README.md) · [Worker configuration](../server.md) · [README home](../../README.md)
