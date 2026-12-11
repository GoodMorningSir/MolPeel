"""Command-line entry point for MolPeel experiments.

This script builds one or more transmitters from CLI arguments, runs the full
processing and decoding pipeline, and prints markers consumed by the benchmark
scripts that collect batch experiment results.
"""

import random
import numpy as np
import argparse
import json
import time
import os
import sys

import molpeel
from molpeel import logger

DEBUG = False
MAX_TRANSMITTERS = 10
logger.disable()


def get_run_params(argv=None):
    """Parse command-line arguments and build a normalized run configuration.

    Returns:
        dict: Parsed generator, channel parameters, payloads, and seed value.
    """
    parser = argparse.ArgumentParser(description="Decode overlapping simulated molecular transmissions.")
    parser.add_argument('--seed', type=int, default=None, help='Random seed for reproducible simulation.')
    parser.add_argument('--generator', type=str, default=None)
    for i in range(1, MAX_TRANSMITTERS + 1):
        parser.add_argument(f'--chan_para{i}', metavar='[INTERVAL,OFFSET,AMPLITUDE]', help=argparse.SUPPRESS if i > 2 else 'Transmitter parameters as a JSON list.')
    for i in range(1, MAX_TRANSMITTERS + 1):
        parser.add_argument(f'--tran_data{i}', metavar='BITS', help=argparse.SUPPRESS if i > 2 else 'Binary payload for this transmitter.')
    args, _ = parser.parse_known_args(argv)
    def parse_json_or_default(val, default):
        if val is not None:
            return json.loads(val)
        return default
    params = {
        'seed': args.seed,
        'generator': parse_json_or_default(args.generator, None),
    }
    for i in range(1, MAX_TRANSMITTERS + 1):
        param_name = f'chan_para{i}'
        params[param_name] = parse_json_or_default(getattr(args, param_name), [])
    for i in range(1, MAX_TRANSMITTERS + 1):
        param_name = f'tran_data{i}'
        params[param_name] = getattr(args, param_name) if getattr(args, param_name) is not None else ''

    return params


def _get_default_generator():
    """Return the configured Viterbi generator matrix."""
    generator_size = molpeel.Settings.GENERATOR_SIZE
    try:
        generator = molpeel.Settings.GENERATOR_BANK[generator_size]
    except KeyError as exc:
        available = ", ".join(
            str(size) for size in sorted(molpeel.Settings.GENERATOR_BANK)
        )
        raise ValueError(
            f"Settings.GENERATOR_SIZE={generator_size} is not available in "
            f"Settings.GENERATOR_BANK. Available sizes: {available}."
        ) from exc
    return [row[:] for row in generator]


def _resolve_generator(generator=None):
    """Use an explicit generator if provided, otherwise use Settings."""
    if generator:
        return generator
    return _get_default_generator()


def random_bitstr(length):
    """Generate a random binary string.

    Args:
        length (int): Requested bit-string length.

    Returns:
        str: Randomly generated binary payload.
    """
    return ''.join(random.choice('01') for _ in range(length))


def print_stage(stage_name):
    """Print a standardized stage header.

    Args:
        stage_name (str): Human-readable stage name.
    """
    print(f"[Main] {stage_name}")


def log_stage(stage_name):
    """Log a standardized stage header.

    Args:
        stage_name (str): Human-readable stage name.
    """
    logger.log(f"[Main] {stage_name}")


def _validate_pipeline_params(chan_para, generator):
    """Warn about parameter configurations that are known to cause failures.

    Checks performed:

    1. The earliest transmitter's preamble region must end before any later
       transmitter starts, so the first-pass channel estimation is not
       corrupted by overlapping signals.

    2. The Viterbi hypothesis extension must produce enough sample-level
       coverage to span the full preamble of any subsequently-detected
       channel.  Coverage can be increased either by raising
       ``DEFAULT_EXTENDED_BITS_NUM`` or by using a larger
       ``GENERATOR_SIZE``.

    Warnings are printed to stdout so benchmark scripts can capture them.
    """
    if len(chan_para) < 2:
        return

    preamble_bits = molpeel.generate_preamble_bits(
        molpeel.Settings.PREAMBLE_NUM
    )
    preamble_len = len(preamble_bits)

    sorted_items = sorted(chan_para.items(), key=lambda kv: kv[1][1])

    # -- preamble overlap --------------------------------------------------
    first_idx, (first_interval, first_offset, _) = sorted_items[0]
    first_preamble_end = first_offset + preamble_len * first_interval
    for idx, (interval, offset, _) in sorted_items[1:]:
        if offset < first_preamble_end:
            print(
                f"[WARN] Transmitter {idx} starts at offset {offset}, "
                f"which overlaps with transmitter {first_idx}'s preamble "
                f"(ends at {first_preamble_end}). "
                f"First-pass channel estimation may be unreliable."
            )

    # Oracle mode already knows every channel's timing and never extends
    # hypotheses to discover later transmitters.
    if (
        molpeel.Settings.ORACLE_CHANNEL_PARAMS_ENABLED
        or molpeel.Settings.FULL_ORACLE_CHANNEL_INFO_ENABLED
    ):
        return

    # -- extension coverage ------------------------------------------------
    G = len(generator)
    extend_bits = molpeel.Settings.DEFAULT_EXTENDED_BITS_NUM
    existing_intervals = [params[0] for _, params in sorted_items[:-1]]
    if existing_intervals:
        limiting_existing_interval = min(existing_intervals)
        extension_coverage = (
            extend_bits
            * G
            * limiting_existing_interval
        )
    else:
        limiting_existing_interval = 0
        extension_coverage = 0

    # The worst-case new channel is the one with the largest interval.
    new_intervals = [params[0] for _, params in sorted_items[1:]]
    if new_intervals:
        need_samples = preamble_len * max(new_intervals)

        if extension_coverage < need_samples:
            recommended_extend = _ceil_div(
                need_samples,
                G * limiting_existing_interval,
            )
            required_generator_size = _ceil_div(
                need_samples,
                extend_bits * limiting_existing_interval,
            )
            recommended_generator_size = _find_available_generator_size(
                required_generator_size
            )
            if recommended_generator_size is None:
                generator_fix = (
                    f"no configured generator bank entry reaches "
                    f"the required size {required_generator_size}."
                )
            else:
                generator_fix = (
                    f"set Settings.GENERATOR_SIZE to at least "
                    f"{recommended_generator_size} "
                    f"(required theoretical G={required_generator_size})."
                )
            print(
                f"[WARN] Extension coverage ({extension_coverage} samples) "
                f"is less than the preamble duration "
                f"({need_samples} samples).  The hypothesis extension may "
                f"not reach far enough into the future to fully expose the "
                f"new channel's preamble peaks for channel estimation.\n"
                f"  Current: DEFAULT_EXTENDED_BITS_NUM={extend_bits}, "
                f"GENERATOR_SIZE/G={G}, limiting existing interval="
                f"{limiting_existing_interval}.\n"
                f"  Preferred fix: {generator_fix}\n"
                f"  Alternative fix: raise DEFAULT_EXTENDED_BITS_NUM "
                f"to at least {recommended_extend}."
            )


def _ceil_div(numerator, denominator):
    """Return ceil(numerator / denominator) for positive integers."""
    if denominator <= 0:
        return 0
    return int((int(numerator) + int(denominator) - 1) // int(denominator))


def _find_available_generator_size(required_size):
    """Return the smallest configured generator size satisfying a requirement."""
    for size in sorted(molpeel.Settings.GENERATOR_BANK):
        if size >= required_size:
            return size
    return None


def _prepare_oracle_received_signal(yRx0, chan_para):
    """Keep the global time axis and remove the pre-transmission baseline."""
    raw_signal = np.asarray(yRx0.yRxData)
    first_offset = min(int(params[1]) for params in chan_para.values())
    baseline_end = min(max(first_offset, 0), len(raw_signal))
    baseline = (
        float(np.mean(raw_signal[:baseline_end]))
        if baseline_end > 0
        else 0.0
    )
    corrected = raw_signal - baseline
    return molpeel.yRxData(
        process_data=corrected,
        send_bits=yRx0.send_bits,
        ifLogger=False,
    )


def _find_oracle_preamble_peak(signal, interval, n_peak, peak_offsets=None):
    """Find the pulse peak phase using exact preamble timing."""
    interval = int(interval)
    if peak_offsets is None:
        peak_offsets = molpeel.get_preamble_peak_offsets(
            molpeel.Settings.PREAMBLE_NUM
        )
    sample_offsets = [
        int(offset) * interval
        for offset in list(peak_offsets)[:n_peak]
    ]
    max_phase = min(interval, len(signal))
    valid_phases = [
        phase
        for phase in range(max_phase)
        if phase + sample_offsets[-1] < len(signal)
    ]
    if not valid_phases:
        raise ValueError("Known preamble region is too short to fit a channel")

    return max(
        valid_phases,
        key=lambda phase: float(np.mean([
            signal[phase + offset] for offset in sample_offsets
        ])),
    )


def _find_effective_channel_delay(signal, peak_pos=None):
    """Locate receive onset relative to the physical transmitter offset."""
    signal = np.asarray(signal, dtype=float)
    if signal.ndim != 1 or signal.size == 0:
        raise ValueError("Channel waveform must be a non-empty 1-D array")

    if peak_pos is None:
        peak_pos = int(np.argmax(signal))
    peak_pos = min(max(int(peak_pos), 0), len(signal) - 1)
    peak_value = float(np.max(np.abs(signal[:peak_pos + 1])))
    if peak_value <= 0:
        return 0

    threshold = (
        peak_value * molpeel.Settings.ORACLE_EFFECTIVE_ONSET_RATIO
    )
    onset_candidates = np.flatnonzero(
        np.abs(signal[:peak_pos + 1]) >= threshold
    )
    return int(onset_candidates[0]) if onset_candidates.size else 0


def _learn_known_prefix_correction(channel):
    """Fit deterministic template bias from the known synchronization prefix."""
    if not molpeel.Settings.RESIDUAL_CHANNEL_CORRECTION_ENABLED:
        return None
    prefix = channel.preamble_bits + molpeel.Settings.CHECK_CODE
    diagnostics = channel.learn_waveform_correction(
        prefix,
        channel.yRx,
    )
    if diagnostics is not None:
        logger.log(
            f"[Main] Channel correction learned: {diagnostics}"
        )
    return diagnostics


def _build_oracle_channels(yRx, chan_para, stationary_processor):
    """Build all receive templates from exact interval/offset parameters."""
    ordered_items = list(chan_para.items())
    if not ordered_items:
        return [], []

    reference_idx, reference_params = min(
        ordered_items,
        key=lambda item: int(item[1][1]),
    )
    reference_interval = int(reference_params[0])
    reference_offset = int(reference_params[1])
    reference_amplitude = float(reference_params[2])
    if reference_interval <= 0:
        raise ValueError("Oracle channel intervals must be positive")
    if reference_offset < 0:
        raise ValueError("Oracle channel offsets must be non-negative")
    if reference_amplitude <= 0:
        raise ValueError("Oracle reference amplitude must be positive")

    full_signal = yRx.yRxData
    reference_signal = full_signal[reference_offset:]
    peak1_x = _find_oracle_preamble_peak(
        reference_signal,
        reference_interval,
        stationary_processor.n_peak,
        stationary_processor.preamble_peak_offsets,
    )
    reference_channel = None
    channel_delay = 0
    best_mse = float("inf")
    max_delay = min(reference_interval - 1, peak1_x)
    for delay in range(max_delay + 1):
        candidate = molpeel.ChanneModel_Rx(
            interval=reference_interval,
            peak1_x=peak1_x - delay,
            yRx=reference_signal[delay:],
            n_preamble=stationary_processor.n_preamble,
            n_peak=stationary_processor.n_peak,
        )
        candidate_mse = candidate.train_keypoint(
            interval_dev=0,
            start_pos_dev=0,
            method=stationary_processor.keypoint_method,
        )
        if candidate.key_point2 is not None and candidate_mse < best_mse:
            best_mse = candidate_mse
            channel_delay = delay
            reference_channel = candidate

    if reference_channel is None:
        raise ValueError("Unable to fit the oracle reference channel template")
    _learn_known_prefix_correction(reference_channel)

    channels = []
    start_positions = []
    for idx, params in ordered_items:
        interval = int(params[0])
        offset = int(params[1])
        amplitude = float(params[2])
        if interval <= 0:
            raise ValueError(f"Oracle channel {idx} interval must be positive")
        if offset < 0:
            raise ValueError(f"Oracle channel {idx} offset must be non-negative")
        if amplitude < 0:
            raise ValueError(f"Oracle channel {idx} amplitude cannot be negative")

        effective_offset = offset + channel_delay
        local_signal = full_signal[effective_offset:]
        channel = reference_channel.clone_with_known_timing(
            interval=interval,
            amplitude_scale=amplitude / reference_amplitude,
            yRx=local_signal,
        )
        channels.append(channel)
        start_positions.append(effective_offset)

    logger.log(
        f"[Main] Oracle channels initialized from reference transmitter "
        f"{reference_idx}: channel_delay={channel_delay}, "
        f"starts={start_positions}"
    )
    return channels, start_positions


def _build_full_oracle_channels(
    mixed_yRx,
    isolated_signals,
    clean_probes,
    chan_para,
    stationary_processor,
):
    """Fit every channel independently from its clean isolated waveform."""
    channels = []
    start_positions = []

    for idx, params in chan_para.items():
        interval = int(params[0])
        offset = int(params[1])
        amplitude = float(params[2])
        if interval <= 0:
            raise ValueError(f"Full-oracle channel {idx} interval must be positive")
        if offset < 0:
            raise ValueError(f"Full-oracle channel {idx} offset must be non-negative")
        if amplitude < 0:
            raise ValueError(
                f"Full-oracle channel {idx} amplitude cannot be negative"
            )
        if idx not in isolated_signals:
            raise ValueError(
                f"Missing isolated waveform for full-oracle channel {idx}"
            )
        if idx not in clean_probes:
            raise ValueError(
                f"Missing clean probe for full-oracle channel {idx}"
            )

        isolated_signal = isolated_signals[idx]
        clean_signal = np.asarray(isolated_signal.raw_data)
        if offset >= len(clean_signal):
            raise ValueError(
                f"Full-oracle channel {idx} offset lies outside its waveform"
            )

        local_clean_signal = clean_signal[offset:]
        peak1_x = _find_oracle_preamble_peak(
            local_clean_signal,
            interval,
            stationary_processor.n_peak,
            stationary_processor.preamble_peak_offsets,
        )
        channel_delay = _find_effective_channel_delay(
            local_clean_signal[:interval],
            peak_pos=peak1_x,
        )
        effective_clean_signal = local_clean_signal[channel_delay:]
        channel = molpeel.ChanneModel_Rx(
            interval=interval,
            peak1_x=peak1_x - channel_delay,
            yRx=effective_clean_signal,
            n_preamble=stationary_processor.n_preamble,
            n_peak=stationary_processor.n_peak,
        )

        probe_signal = np.asarray(clean_probes[idx].raw_data)
        if offset >= len(probe_signal):
            raise ValueError(
                f"Full-oracle probe {idx} offset lies outside its waveform"
            )
        effective_offset = offset + channel_delay
        channel.set_exact_bit_waveform(probe_signal[effective_offset:])

        # Retain the corresponding mixed-signal view only for diagnostics.
        channel.yRx = mixed_yRx.yRxData[effective_offset:]
        channels.append(channel)
        start_positions.append(effective_offset)

    logger.log(
        f"[Main] Full-oracle channels fitted independently: "
        f"starts={start_positions}"
    )
    return channels, start_positions


def make_stationary_processor():
    scorer = None
    if molpeel.Settings.CHANNEL_ESTIMATION_ENERGY_SCORER == "online_linear":
        scorer = molpeel.EnergyTimingOnlineScorer()
    return molpeel.StationaryProcessor(
        n_preamble=molpeel.Settings.PREAMBLE_NUM, energy_scorer=scorer
    )


def build_receiver(mixture, generator, stationary_processor=None):
    """Estimate the first footprint and prepare the receiver for channel discovery."""
    if stationary_processor is None:
        stationary_processor = make_stationary_processor()
    processor = molpeel.SignalProcessor()
    observed = processor.process_signal(mixture, x_offset=1)
    peaks = processor.kalman_filter(observed)
    peaks = processor.adaptive_threshold_filter(peaks)
    peaks = processor.retain_peak_points_filter(
        peak_points_num=stationary_processor.n_peak + molpeel.Settings.PEAK_POINT_EXCE_CUT,
        yrx_data=peaks,
    )
    first, _ = stationary_processor.estimate_channel(
        observed, peaks, interval_dev=0, start_pos_dev=1, channel_index=1,
        **molpeel.Settings.get_interval_estimator_args(1),
    )
    first.reset_start_pos()
    scorer = stationary_processor.energy_scorer
    if scorer is not None:
        scorer.learn_from_channel(first, channel_index=1)
    _learn_known_prefix_correction(first)
    return molpeel.DynamicDecoder(first.yRx, [first], generator, energy_scorer=scorer)


def run(runtime_params=None, write_accuracy_csv=True):
    """Execute the full simulation, estimation, and decoding pipeline.

    Args:
        runtime_params (dict | None): Pre-parsed runtime parameters. When
            omitted, parameters are read from the command line.
        write_accuracy_csv (bool): Whether detailed accuracy rows are written.

    Returns:
        tuple[list[str], list[str], list[float], int]: Transmitted payloads,
        decoded channel strings, accuracy values, and transmitter count.
    """
    # In debug mode, use built-in sample data for quick local validation.
    if DEBUG:
        params = runtime_params if runtime_params is not None else get_run_params()
        seed = params['seed'] if params.get('seed') is not None else 42
        random.seed(seed)
        np.random.seed(seed)
        logger.log(f"[Main] Random seed set to {seed}")
        generator = _get_default_generator()
        debug_transmitter_count = 4
        debug_bit_length = 20
        debug_intervals = [14, 17, 21, 24]
        debug_offsets = [56, 859, 1406, 2051]
        debug_amplitudes = [1.0, 1.0, 1.0, 1.0]
        tran_data = {
            idx: random_bitstr(debug_bit_length)
            for idx in range(1, debug_transmitter_count + 1)
        }
        chan_para = {
            idx: [
                debug_intervals[idx - 1],
                debug_offsets[idx - 1],
                debug_amplitudes[idx - 1],
            ]
            for idx in range(1, debug_transmitter_count + 1)
        }
    else:
        print_stage("Loading runtime parameters")
        # Apply the same CLI validation and seeding from both command-line entry points.
        params = runtime_params if runtime_params is not None else _read_cli_params()
        seed = params['seed'] if params.get('seed') is not None else 0
        generator = _resolve_generator(params.get('generator'))
        chan_para = {}
        tran_data = {}
        for i in range(1, MAX_TRANSMITTERS + 1):

            chan_key = f'chan_para{i}'
            data_key = f'tran_data{i}'
            if params.get(chan_key) and params.get(data_key):
                chan_para[i] = params[chan_key]
                tran_data[i] = params[data_key]

    _validate_pipeline_params(chan_para, generator)
    molpeel.Settings.INTERVAL_RANKER_TRAINING_TRUE_INTERVALS = {
        int(idx): int(params[0])
        for idx, params in chan_para.items()
        if len(params) >= 1
    }
    molpeel.Settings.INTERVAL_RANKER_TRAINING_RUN_ID = str(seed)
    if os.environ.get("MOLPEEL_INTERVAL_RANKER_DUMP", "").strip() in {
        "1",
        "true",
        "TRUE",
        "yes",
        "YES",
    }:
        molpeel.Settings.INTERVAL_RANKER_TRAINING_DUMP_ENABLED = True
        dump_path = os.environ.get("MOLPEEL_INTERVAL_RANKER_DUMP_PATH")
        if dump_path:
            molpeel.Settings.INTERVAL_RANKER_TRAINING_DUMP_PATH = dump_path

    start_time = time.time()
    logger.log(f"[Main] Start time: {start_time}")

    # Build all transmitters from the configured channel parameters.
    print_stage("Initializing transmitters")
    log_stage("Initializing transmitters")

    transmitters = {}
    for idx, params in chan_para.items():
        if len(params) >= 3:  # Ensure the parameter triplet is complete.
            transmitters[idx] = molpeel.ChannelModel_Tx(
                params[0],
                params[1],
                params[2],
                n_preamble=molpeel.Settings.PREAMBLE_NUM,
                viterbi_gen=generator
            )

    # Transmit all bit streams and superimpose their received waveforms.
    print_stage("Transmitting signals")
    log_stage("Transmitting signals")
    all_signals = []
    isolated_signals = {}
    clean_probes = {}
    yRx0 = molpeel.yRxData()
    for idx, tx in transmitters.items():
        if idx in tran_data:
            signal = tx.transmit(tran_data[idx])
            all_signals.append(signal)
            isolated_signals[idx] = signal
            if molpeel.Settings.FULL_ORACLE_CHANNEL_INFO_ENABLED:
                clean_probes[idx] = tx.generate_clean_probe()
            yRx0 += signal

    # Apply baseline correction, smoothing, thresholding, and peak retention.
    print_stage("Processing received signal")
    log_stage("Processing received signal")
    stationary_processor = make_stationary_processor()
    energy_scorer = stationary_processor.energy_scorer

    # Decode the overlapping received signals into per-channel bit sequences.
    print_stage("Decoding channels")
    log_stage("Decoding channels")
    if molpeel.Settings.FULL_ORACLE_CHANNEL_INFO_ENABLED:
        print_stage("Using full oracle channel information")
        yRx = _prepare_oracle_received_signal(yRx0, chan_para)
        channel_info_list, start_pos_list = _build_full_oracle_channels(
            yRx,
            isolated_signals,
            clean_probes,
            chan_para,
            stationary_processor,
        )
        decoder = molpeel.DynamicDecoder(
            yRx,
            channel_info_list,
            generator,
            start_pos_list=start_pos_list,
            detect_new_signals=False,
            energy_scorer=energy_scorer,
        )
    elif molpeel.Settings.ORACLE_CHANNEL_PARAMS_ENABLED:
        print_stage("Using oracle channel intervals and positions")
        yRx = _prepare_oracle_received_signal(yRx0, chan_para)
        channel_info_list, start_pos_list = _build_oracle_channels(
            yRx,
            chan_para,
            stationary_processor,
        )
        decoder = molpeel.DynamicDecoder(
            yRx,
            channel_info_list,
            generator,
            start_pos_list=start_pos_list,
            detect_new_signals=False,
            energy_scorer=energy_scorer,
        )
    else:
        decoder = build_receiver(yRx0, generator, stationary_processor)
    chnl_pred_list = decoder.decode(MAX_SIGNAL_NUM =len(all_signals))
    channel_meta = []
    for index, item in enumerate(getattr(decoder, "chnl_pred_list", [])):
        channel_meta.append({
            "index": int(index),
            "interval": int(getattr(item, "interval", -1)),
            "start_pos": int(getattr(item, "start_pos", -1)),
            "pred_end": int(getattr(item, "pred_end", -1)),
            "bits_len": int(len(getattr(item, "bits", ""))),
        })


    end_time = time.time()
    elapsed_time = end_time - start_time
    logger.log(f"[Main] End time: {end_time}")
    logger.log(f"[Main] Elapsed time: {elapsed_time:.4f} seconds")
    print(f"[Main] Elapsed time: {elapsed_time:.4f} seconds")


    # Report accuracy using the encoded bit streams first.
    print_stage("Evaluating encoded-bit accuracy")
    log_stage("Evaluating encoded-bit accuracy")

    if chnl_pred_list is None:
        print("[Main] Channel prediction list is empty.")
        return list(tran_data.values()), [], [], len(transmitters)
    for i, bits in enumerate(chnl_pred_list):
        print(f"[Main] Channel {i}: {bits}")

    # Prepare encoded transmit and receive bit streams for comparison.
    send_bits_list = []
    recv_bits_list = []

    for i, (idx, tx) in enumerate(transmitters.items()):
        if idx in tran_data:
            send_bits_list.append(tx.encode_data[0])  # Encoded bit stream sent by the transmitter.
            # Pull the corresponding decoded stream in the same channel order.
            if i < len(chnl_pred_list):
                recv_bits_list.append(chnl_pred_list[i])

    # Collect accuracy metrics for encoded and payload-level comparisons.
    acc_rates = []
    # Compare the encoded bit streams directly.
    acc_rates.append(
        molpeel.ErrorDetect(
            seed,
            *[item for pair in zip(send_bits_list, recv_bits_list) for item in pair],
        ).compare_accuracy(write_csv=write_accuracy_csv)
    )

    # Remove the preamble/check code, then run Viterbi decoding on the payload bits.
    print_stage("Evaluating payload accuracy")
    log_stage("Evaluating payload accuracy")

    dec_send_bits_list = []
    dec_recv_bits_list = []

    for i, (idx, tx) in enumerate(transmitters.items()):
        if idx in tran_data:
            dec_send_bits_list.append(tran_data[idx])
            if i < len(chnl_pred_list):
                preamble_len = len(stationary_processor.preamble)
                preamble_len += len(molpeel.Settings.CHECK_CODE)
                recv_dec_bits = chnl_pred_list[i][preamble_len:len(tx.encode_data[0])]
                dec_recv_bits_list.append(molpeel.viterbi_decode(recv_dec_bits, generator, len(generator[0])))
    acc_rates.append(
        molpeel.ErrorDetect(
            seed,
            *[item for pair in zip(dec_send_bits_list, dec_recv_bits_list) for item in pair],
        ).compare_accuracy(write_csv=write_accuracy_csv)
    )

    acc_rates = [x for sub in acc_rates for x in sub]
    # Emit machine-readable metrics for batch scripts.
    print(f"ACC_RATES_START:{json.dumps(acc_rates)}:ACC_RATES_END")
    # Emit decoded channel counts so batch scripts can detect success/failure.
    tx_count = len(transmitters)
    chnl_pred_count = len(chnl_pred_list) if chnl_pred_list is not None else 0
    print(f"TX_COUNT_START:{tx_count}:TX_COUNT_END")
    print(f"CHNL_PRED_COUNT_START:{chnl_pred_count}:CHNL_PRED_COUNT_END")
    print(f"CHNL_META_START:{json.dumps(channel_meta)}:CHNL_META_END")
    return list(tran_data.values()), chnl_pred_list, acc_rates, tx_count


def _read_cli_params():
    """Load the command-line simulation and seed its random generators."""
    if len(sys.argv) == 1:
        get_run_params(["--help"])
    params = get_run_params()
    if not any(params[f"chan_para{i}"] and params[f"tran_data{i}"]
               for i in range(1, MAX_TRANSMITTERS + 1)):
        raise SystemExit("Supply --chan_para1 and --tran_data1. See --help for usage.")
    if params["seed"] is not None:
        random.seed(params["seed"])
        np.random.seed(params["seed"])
    return params


def main():
    """Console entry point. Programmatic callers use run() for its result tuple."""
    run(_read_cli_params())


if __name__ == "__main__":
    main()
