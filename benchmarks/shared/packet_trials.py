"""One seeded simulation for the six public MolPeel experiments."""

from contextlib import redirect_stdout
import math
import os
import random
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

import molpeel
from molpeel.cli import _build_oracle_channels, _prepare_oracle_received_signal, build_receiver


def simulate(case, seed, decoder_workers):
    """Return a JSON-serializable record. Unexpected software errors reach the driver."""
    random.seed(seed)
    np.random.seed(seed)
    settings = molpeel.Settings
    settings.PROCESSING_MULTI_PROCESSING_NUM = decoder_workers
    settings.PREAMBLE_BITS = case["preamble"]
    settings.GENERATOR_SIZE = case["generator_size"]
    settings.DEFAULT_EXTENDED_BITS_NUM = case["lookahead"]
    generator = settings.GENERATOR_BANK[settings.GENERATOR_SIZE]
    started = time.monotonic()
    with open(os.devnull, "w") as quiet, redirect_stdout(quiet):
        mixture = molpeel.yRxData()
        transmitters = []
        for spec in case["transmitters"]:
            tx = molpeel.ChannelModel_Tx(spec["interval"], spec["offset"], spec["amplitude"],
                                         n_preamble=settings.PREAMBLE_NUM, viterbi_gen=generator)
            payload = "".join(random.choice("01") for _ in range(case["payload_bits"]))
            mixture += tx.transmit(payload)
            transmitters.append(tx)
        if case["experiment"] == "E4":
            result = measure_templates(case, mixture, transmitters)
        elif case["experiment"] == "E15":
            from benchmarks.shared.channel_model_trials import perturbation_trial
            result = perturbation_trial(case, mixture, transmitters, generator, seed)
        elif case["experiment"] == "E19" and case["name"] == "known_interval_and_start":
            from benchmarks.shared.channel_model_trials import joint_timing_oracle
            streams, channels = joint_timing_oracle(case, mixture, generator)
            result = score_packets(transmitters, generator, streams, channels,
                                   {i: i for i in range(len(channels))}, 0, "known_timing")
        else:
            if case["snr_db"] is not None:
                clean = mixture.raw_data
                sigma = np.sqrt(np.mean(np.square(clean)) / (10 ** (case["snr_db"] / 10)))
                noisy = clean + np.random.default_rng(seed).normal(0, sigma, size=clean.shape)
                mixture = molpeel.yRxData(process_data=noisy)
            result = measure_packets(case, mixture, transmitters, generator)
    return dict(result, elapsed_s=time.monotonic() - started)


def measure_templates(case, mixture, transmitters):
    """Compare the timing-oracle fit with an isolated noiseless one-bit response."""
    params = {i: (tx["interval"], tx["offset"], tx["amplitude"])
              for i, tx in enumerate(case["transmitters"], 1)}
    observed = _prepare_oracle_received_signal(mixture, params)
    stationary = molpeel.StationaryProcessor(n_preamble=molpeel.Settings.PREAMBLE_NUM)
    channels, starts = _build_oracle_channels(observed, params, stationary)
    rows = []
    for i, (channel, start, tx) in enumerate(zip(channels, starts, transmitters), 1):
        fit = channel.generate_bit_waveform(1)
        base = channel._generate_parametric_bit_waveform()
        reference = tx.generate_clean_probe().raw_data[start:start + len(fit)]
        reference = np.pad(reference, (0, len(fit) - len(reference)))
        scale = np.linalg.norm(reference)
        if scale == 0:
            raise ValueError("The clean reference has zero energy in the selected window")
        rows.append({"tx": i, "start_sample": int(start),
                     "base_nrmse": float(np.linalg.norm(base - reference) / scale),
                     "nrmse": float(np.linalg.norm(fit - reference) / scale),
                     "peak_error_samples": int(np.argmax(fit) - np.argmax(reference))})
    return {"channels": rows}


def match_streams(specs, channels, origin):
    """One-to-one timing assignment. Unmatched routes may use a dummy column."""
    costs = np.full((len(specs), len(channels) + len(specs)), 10.0)
    for row, tx in enumerate(specs):
        for col, channel in enumerate(channels):
            start_error = abs(origin + channel.start_pos - tx["offset"])
            interval_error = abs(channel.interval - tx["interval"])
            start_gate = 2 * tx["interval"]
            interval_gate = max(2, 0.15 * tx["interval"])
            if start_error <= start_gate and interval_error <= interval_gate:
                costs[row, col] = start_error / start_gate + interval_error / interval_gate
            else:
                costs[row, col] = 100.0
    rows, cols = linear_sum_assignment(costs)
    return {row: col for row, col in zip(rows, cols) if col < len(channels) and costs[row, col] < 10}


def measure_packets(case, mixture, transmitters, generator):
    """Give the receiver only the observed trace, framing, and the search ceiling."""
    observation = np.asarray(mixture.yRxData)
    channels, streams = [], []
    origin = 0
    acquisition = "ok"
    try:
        receiver = build_receiver(molpeel.yRxData(process_data=observation), generator)
    except ValueError as exc:
        if not any(message in str(exc) for message in ("peak points are required", "Failed to find a valid signal interval pattern")):
            raise
        acquisition = "no_initial_channel"
    else:
        streams = receiver.decode(MAX_SIGNAL_NUM=len(transmitters))
        channels = receiver.chnl_pred_list
        origin = len(observation) - len(receiver.yRx)
    matches = match_streams(case["transmitters"], channels, origin)
    if channels and case["experiment"] == "E19" and case["name"] in ("known_interval", "known_start"):
        from benchmarks.shared.channel_model_trials import single_timing_oracle
        streams, channels = single_timing_oracle(case, observation, receiver, matches, transmitters, generator)
        origin = 0
    return score_packets(transmitters, generator, streams, channels, matches, origin, acquisition)


def score_packets(transmitters, generator, streams, channels, matches, origin, acquisition):
    prefix_len = len(molpeel.generate_preamble_bits()) + len(molpeel.Settings.CHECK_CODE)
    rows = []
    for idx, tx in enumerate(transmitters):
        sent = tx.transmit_data[0]
        reference = tx.encode_data[0][prefix_len:]
        row = {"tx": idx + 1, "sent": sent, "state": "missed", "coded_ber": None,
               "payload_ber": None, "active_ber": 0.5, "recovered": None}
        if idx in matches:
            col = matches[idx]
            coded = streams[col][prefix_len:prefix_len + len(reference)]
            row.update(start_sample=int(origin + channels[col].start_pos),
                       interval=int(channels[col].interval), coded_bits_observed=len(coded))
            if len(coded) == len(reference):
                payload = molpeel.viterbi_decode(coded, generator, len(generator[0]))
                if len(payload) != len(sent):
                    raise ValueError("Viterbi returned an unexpected payload length")
                ber = sum(a != b for a, b in zip(sent, payload)) / len(sent)
                row.update(state="decoded", recovered=payload, payload_ber=ber, active_ber=ber,
                           coded_ber=sum(a != b for a, b in zip(reference, coded)) / len(coded))
            else:
                row.update(state="incomplete", active_ber=None)
        rows.append(row)
    return {"channels": rows, "receiver_streams": len(streams), "matched": len(matches),
            "acquisition": acquisition}


def resolve_cases(protocol, experiment):
    """Expand the compact JSON protocol and validate all selected conditions."""
    selected = []
    group = experiment
    if protocol.get("schema_version", 1) == 1:
        # Earlier tutorial profiles used six local IDs.
        group = {"E6": "E1", "E11": "E2", "E17": "E3", "E12": "E4",
                 "E13": "E5", "E4": "E6"}[experiment]
    for item in protocol["experiments"][group]:
        if not isinstance(item["name"], str) or not item["name"].strip():
            raise ValueError("each condition needs a nonempty name")
        count = item["count"]
        if type(count) is not int or not 1 <= count <= min(4, len(protocol["transmitters"])):
            raise ValueError("count must select one to four available transmitters")
        overrides = item.get("overrides", {})
        if not set(overrides) <= {str(i) for i in range(1, count + 1)}:
            raise ValueError("overrides must name an active transmitter")
        specs = [dict(tx, **overrides.get(str(i), {}))
                 for i, tx in enumerate(protocol["transmitters"][:count], 1)]
        for tx in specs:
            if set(tx) != {"interval", "offset", "amplitude"}:
                raise ValueError("each transmitter needs interval, offset and amplitude")
            if (type(tx["interval"]) is not int or tx["interval"] <= 0
                    or type(tx["offset"]) is not int or tx["offset"] < 0
                    or not math.isfinite(tx["amplitude"]) or tx["amplitude"] <= 0):
                raise ValueError("invalid transmitter interval, offset or amplitude")
        if [tx["offset"] for tx in specs] != sorted({tx["offset"] for tx in specs}):
            raise ValueError("transmitters must have distinct offsets and be in arrival order")
        options = {"name", "count", "payload_bits", "preamble", "snr_db", "overrides"}
        if set(item) - options:
            raise ValueError(f"unknown case fields: {sorted(set(item) - options)}")
        case = {"experiment": experiment, "name": item["name"], "transmitters": specs,
                "payload_bits": item.get("payload_bits", protocol["payload_bits"]),
                "lookahead": protocol["lookahead"], "generator_size": protocol["generator_size"],
                "preamble": item.get("preamble"), "snr_db": item.get("snr_db")}
        if any(type(case[key]) is not int or case[key] < 1
               for key in ("payload_bits", "lookahead", "generator_size")):
            raise ValueError("payload_bits, lookahead and generator_size must be positive integers")
        if case["generator_size"] not in molpeel.Settings.GENERATOR_BANK:
            raise ValueError("generator_size must select a released generator")
        molpeel.validate_preamble_bits(case["preamble"])
        if (experiment == "E12") != (case["snr_db"] is not None):
            raise ValueError("E12 conditions require snr_db. The other experiments use simulator noise")
        if case["snr_db"] is not None and not math.isfinite(case["snr_db"]):
            raise ValueError("snr_db must be finite")
        selected.append(case)
    if not selected or len({c["name"] for c in selected}) != len(selected):
        raise ValueError("each experiment needs at least one case, with unique names")
    return selected
