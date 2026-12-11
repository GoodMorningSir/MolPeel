# MolPeel experiments

[README home](../README.md) › [Documentation index](../README.md#docs-index)

Choose an ID to open its instructions, including the inputs, commands and expected outputs. The last column links to the runnable file and, where applicable, the shared implementation. Experiments that compare different readouts of one batch share a script. All new decoding runs use the [MolPeel package](../molpeel) in this checkout.

Run from the repository root. Each experiment has one file named `E_NN_topic.py`. The two-digit number matches the experiment ID, so E5 is `E_05_per_sender_ber.py`. To list all experiments or generate E1’s two residual waveforms, run

```bash
python -m benchmarks --list
python benchmarks/E_01_wrong_bit_residual.py --out results/e1
```

Open `results/e1/waveforms.csv` and compare `correct_residual` with `wrong_residual` against `time_s`. For a first packet decode, run E5 on one seed and inspect the per-sender coded and payload error rates in `panel.csv`.

```bash
python benchmarks/E_05_per_sender_ber.py --case 1tx --seed 7 --trials 1 --workers 1 --out results/e5
```

| Experiment and instructions | What you can compare | Entry point and source |
| --- | --- | --- |
| [E1 · A wrong bit](../docs/experiments/protocols.md#e1) | Compare the residual after a correct bit decision with the tail left by a wrong one. | [E_01_wrong_bit_residual.py](E_01_wrong_bit_residual.py) · [implementation](shared/waveform_examples.py) |
| [E2 · A new sender or a poor fit?](../docs/experiments/protocols.md#e2) | Subtract two explanations from the same mixture and inspect which one accounts for the remaining pulses. | [E_02_new_sender_or_poor_fit.py](E_02_new_sender_or_poor_fit.py) · [implementation](shared/waveform_examples.py) |
| [E3 · Preamble spacing](../docs/experiments/protocols.md#e3) | Send the same seven bits at three symbol intervals and see where adjacent peaks merge. | [E_03_preamble_spacing.py](E_03_preamble_spacing.py) · [implementation](shared/waveform_examples.py) |
| [E4 · Footprint estimation](../docs/experiments/guide.md#e4) | Give the estimator the true timing and compare its fitted pulse with a clean single-release probe. | [E_04_footprint_estimation.py](E_04_footprint_estimation.py) |
| [E5 · Recovery by sender](../docs/experiments/protocols.md#e5) | Mix one to four senders and measure coded-bit and recovered-payload BER separately for each one. | [E_05_per_sender_ber.py](E_05_per_sender_ber.py) · [implementation](shared/protocol_runner.py) |
| [E6 · Discovery and runtime](../docs/experiments/guide.md#e6) | Count how often the receiver finds the correct number of senders and how long each decode takes. | [E_06_discovery_and_runtime.py](E_06_discovery_and_runtime.py) |
| [E7 · Error across all active senders](../docs/experiments/protocols.md#e7) | Compare average payload BER as concurrency rises from two to four, including missed senders. | [E_07_concurrent_payload_ber.py](E_07_concurrent_payload_ber.py) · [implementation](shared/protocol_runner.py) |
| [E8 · Missed senders](../docs/experiments/protocols.md#e8) | Count how often each transmitted packet goes undetected. | [E_08_missed_transmitters.py](E_08_missed_transmitters.py) · [implementation](shared/protocol_runner.py) |
| [E9 · Recovery after discovery](../docs/experiments/protocols.md#e9) | Compare payload BER for detected senders with BER in trials where every sender was found. E7–E9 can all reuse one E5 batch. | [E_09_ber_after_discovery.py](E_09_ber_after_discovery.py) · [implementation](shared/protocol_runner.py) |
| [E10 · Short packets](../docs/experiments/protocols.md#e10) | Compare two senders carrying 16, 64, 128 or 256 information bits each. | [E_10_short_packets.py](E_10_short_packets.py) · [implementation](shared/protocol_runner.py) |
| [E11 · Long packets](../docs/experiments/guide.md#e11) | Sweep 18 lengths from 50 to 2,000 bits and track discovery success and payload accuracy. | [E_11_long_packets.py](E_11_long_packets.py) |
| [E12 · Noise and symbol spacing](../docs/experiments/guide.md#e12) | Change noise and symbol interval together. Read packet loss alongside BER among successful decodes. | [E_12_noise_and_symbol_spacing.py](E_12_noise_and_symbol_spacing.py) |
| [E13 · Second-sender timing and gain](../docs/experiments/guide.md#e13) | Hold the first sender fixed and vary the second sender’s interval, offset and amplitude, individually and in pairs. | [E_13_second_sender_timing_and_gain.py](E_13_second_sender_timing_and_gain.py) |
| [E14 · Absolute parameter errors](../docs/experiments/protocols.md#e14) | Add Gaussian errors of two sizes to one of five parameters on the second link. | [E_14_absolute_parameter_errors.py](E_14_absolute_parameter_errors.py) · [implementation](shared/absolute_sensitivity_batch.py) |
| [E15 · Relative parameter errors](../docs/experiments/protocols.md#e15) | Perturb one parameter by 10–50% on three links and compare their coded-bit errors. | [E_15_relative_parameter_errors.py](E_15_relative_parameter_errors.py) · [implementation](shared/relative_sensitivity_batch.py) |
| [E16 · Pulse shape](../docs/experiments/protocols.md#e16) | Compare discovery and decoding when each release follows a long-tailed or half-sine response. | [E_16_pulse_shape.py](E_16_pulse_shape.py) · [implementation](shared/design_ablations.py) |
| [E17 · Shared preambles with one or two senders](../docs/experiments/guide.md#e17) | Compare three seven-bit patterns and check whether the receiver discovers both streams. | [E_17_shared_preambles.py](E_17_shared_preambles.py) |
| [E18 · Shared preambles in a crowded mixture](../docs/experiments/protocols.md#e18) | Run three or four senders with the same prefix and compare accuracy by sender. | [E_18_crowded_preambles.py](E_18_crowded_preambles.py) · [implementation](shared/preamble_concurrency_batch.py) |
| [E19 · Known symbol interval and start](../docs/experiments/protocols.md#e19) | Supply either timing value, both or neither to measure how much each contributes to decoding. | [E_19_known_timing.py](E_19_known_timing.py) · [implementation](shared/design_ablations.py) |
| [E20 · Convolutional generator size](../docs/experiments/protocols.md#e20) | Vary generator size from 3 to 10 with three extension bits. Compare payload BER. | [E_20_generator_size.py](E_20_generator_size.py) · [implementation](shared/design_ablations.py) |
| [E21 · Bit-extension length](../docs/experiments/protocols.md#e21) | Vary how many bits the decoder extends at each step. E20 and E21 share one batch. | [E_21_bit_extension_length.py](E_21_bit_extension_length.py) · [implementation](shared/design_ablations.py) |
| [E22 · Timing estimation](../docs/experiments/protocols.md#e22) | Compare timing estimates from peak spacing and a frequency-domain search on the same three-sender setup. | [E_22_timing_estimators.py](E_22_timing_estimators.py) · [implementation](shared/design_ablations.py) |
| [E23 · Feature contributions](../docs/experiments/protocols.md#e23) | Find which measurements most change the score gap between a correct candidate and its strongest competitor. | [E_23_feature_contributions.py](E_23_feature_contributions.py) |
| [E24 · Learned versus heuristic decisions](../docs/experiments/protocols.md#e24) | Compare candidate rank, start-time error, interval hits and downstream payload BER on paired events. | [E_24_discovery_scorers.py](E_24_discovery_scorers.py) · [implementation](shared/result_metrics.py) |

The [shared scripts](shared/) implement the batch runner, checkpointing, trial generation and scoring. In [config](config/), [tutorial_cases.json](config/tutorial_cases.json) defines simulated conditions and [worker_settings.json](config/worker_settings.json) controls trial workers, decoder workers and numerical-library threads.

Full sweeps can take a day or longer. The [server guide](../docs/server.md) explains how to choose trial workers and decoder workers for your CPU allocation. The [protocol guide](../docs/experiments/protocols.md#start-locally) explains which runs accept a seed, case selection or a partial checkpoint.

[Documentation index](../README.md#docs-index) · [README home](../README.md)
