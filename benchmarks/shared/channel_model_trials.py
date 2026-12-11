"""Receiver-side interventions used by the paper replication experiments."""

import numpy as np

import molpeel
from molpeel.cli import _build_oracle_channels, _find_effective_channel_delay, _prepare_oracle_received_signal
from molpeel.sim import ChannelModel, simParams


def template(wave, interval, observation):
    # Preserve the sampled one-release pulse even when changing its repetition interval.
    shape = molpeel.ChanneModel_Rx(interval, int(np.argmax(wave)), observation,
                                   molpeel.Settings.PREAMBLE_NUM, 1, sig_end=len(wave))
    shape.set_exact_bit_waveform(wave)
    return shape


def decode_fixed(observation, shapes, starts, generator):
    decoder = molpeel.DynamicDecoder(observation, shapes, generator,
                                     start_pos_list=starts, detect_new_signals=False)
    return decoder.decode(MAX_SIGNAL_NUM=len(shapes)), decoder.chnl_pred_list


def joint_timing_oracle(case, mixture, generator):
    """Use the original receiver implementation with both timing parameters given."""
    params = {i: (s["interval"], s["offset"], s["amplitude"])
              for i, s in enumerate(case["transmitters"], 1)}
    observed = _prepare_oracle_received_signal(mixture, params)
    processor = molpeel.StationaryProcessor(n_preamble=molpeel.Settings.PREAMBLE_NUM)
    shapes, starts = _build_oracle_channels(observed, params, processor)
    return decode_fixed(observed, shapes, starts, generator)


def single_timing_oracle(case, observation, receiver, matches, transmitters, generator):
    """Re-decode the discovered set with exactly one timing coordinate supplied."""
    origin = len(observation) - len(receiver.yRx)
    by_stream = {col: row for row, col in matches.items()}
    # Keep the receiver's processed samples on its original acquisition clock.
    prefix = observation[:origin] - (observation[origin] - receiver.yRx[0])
    signal = np.concatenate((prefix, receiver.yRx))
    shapes, starts = [], []
    for col, item in enumerate(receiver.chnl_pred_list):
        start = origin + item.start_pos
        interval = item.interval
        if col in by_stream:
            row = by_stream[col]
            spec = case["transmitters"][row]
            if case["name"] == "known_interval":
                interval = spec["interval"]
            else:
                offset = spec["offset"]
                probe = transmitters[row].generate_clean_probe().raw_data[offset:]
                start = offset + _find_effective_channel_delay(probe)
        wave = item.generate_bit_waveform(1)
        shapes.append(template(wave, interval, signal[start:]))
        starts.append(start)
    return decode_fixed(signal, shapes, starts, generator)


def receiver_parameters(specs, parameter, sigma, seed):
    """Draw one relative error per link; reuse its standard normal across strengths."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 12]))
    result = []
    for spec, z in zip(specs, rng.standard_normal(len(specs))):
        values = dict(interval=spec["interval"], start=spec["offset"], amplitude=spec["amplitude"],
                      D=ChannelModel.default_betas[1], x=ChannelModel.default_betas[2])
        if parameter != "baseline":
            value = values[parameter] * (1 + sigma * float(z))
            # Quantize times on the receiver clock. Clamp nonphysical draws.
            if parameter in ("interval", "start"):
                value = max(1 if parameter == "interval" else 0, round(value))
            else:
                value = max(np.finfo(float).eps, value)
            values[parameter] = value
        result.append(values)
    return result


def calibrated_pulse(values):
    """Evaluate on the nominal simulator clock, preserving propagation-delay errors."""
    beta = list(ChannelModel.default_betas)
    time = np.arange(0, ChannelModel.Tmax, simParams.T * 1e-3)
    nominal = ChannelModel.channelmodel(beta, time)
    support = np.flatnonzero(nominal > 1e-3)
    beta[1], beta[2] = values["D"], values["x"]
    response = ChannelModel.channelmodel(beta, time)
    wave = response[support[0]:support[-1] + 1]
    return values["amplitude"] * np.pad(wave, (1, 1))


def perturbation_trial(case, mixture, transmitters, generator, seed):
    """Keep observations nominal; apply parameter error only in the joint receiver."""
    from benchmarks.shared.packet_trials import score_packets
    specs = case["transmitters"]
    params = {i: (s["interval"], s["offset"], s["amplitude"]) for i, s in enumerate(specs, 1)}
    observation = _prepare_oracle_received_signal(mixture, params).yRxData
    values = receiver_parameters(specs, case["parameter"], case["sigma"], seed)
    starts = [v["start"] for v in values]
    shapes = [template(calibrated_pulse(v), v["interval"], observation[v["start"]:]) for v in values]
    streams, channels = decode_fixed(observation, shapes, starts, generator)
    matches = {i: i for i in range(len(specs))}
    result = score_packets(transmitters, generator, streams, channels, matches, 0, "known_links")
    # Use the original CLI scoring on the whole transmitted frame (including synchronization).
    for ch, tx, stream in zip(result["channels"], transmitters, streams):
        ch["frame_accuracy_pct"] = molpeel.ErrorDetect(seed, tx.encode_data[0], stream).compare_accuracy(write_csv=False)[0]
    result["receiver_parameters"] = values
    return result
