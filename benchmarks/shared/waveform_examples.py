"""E1–E3. Generate deterministic residuals and preamble waveforms."""

import numpy as np
import pandas as pd

import molpeel

SAMPLE_PERIOD_S = 0.05
WINDOW_SAMPLES = 895
PREAMBLE_BITS = "1101001"

# The four molecular releases follow the legacy ``1101001`` preamble. The
# added zeros retain the complete channel tail in the common plotting window
# without introducing additional molecular releases.
TX_CONFIGS = (
    {
        "column": "interval_75",
        "interval": 75,
        "bits": PREAMBLE_BITS + "0" * 12,
        "channel_param": [3, 0.02, 1.5, 1, 0, 0.1],
    },
    {
        "column": "interval_50",
        "interval": 50,
        "bits": PREAMBLE_BITS + "0" * 22,
        "channel_param": None,
    },
    {
        "column": "interval_25",
        "interval": 25,
        "bits": PREAMBLE_BITS + "0" * 52,
        "channel_param": None,
    },
)


def preamble_waveforms() -> pd.DataFrame:
    """Return the three deterministic, noiseless receiver waveforms."""
    molpeel.logger.disable()
    molpeel.ChannelModel_Tx.next_id = 0
    molpeel.simParams.set_params(T=10)
    molpeel.ChannelModel_Tx.set_noise_param(noiseb=0.0, noisen=0.0, noisep=0.0)

    time_index = np.arange(WINDOW_SAMPLES, dtype=int)
    data: dict[str, np.ndarray] = {
        "time_index": time_index,
        "time_s": time_index * SAMPLE_PERIOD_S,
    }

    for config in TX_CONFIGS:
        transmitter = molpeel.ChannelModel_Tx(
            interval=config["interval"],
            tx_offset=0,
            amplitude=1.0,
            n_preamble=None,
            viterbi_gen=None,
            ChannelParam=config["channel_param"],
        )
        waveform = transmitter.transmit(config["bits"]).raw_data
        if waveform.size < WINDOW_SAMPLES:
            raise ValueError(
                f"Generated {config['column']} waveform is shorter than "
                f"the {WINDOW_SAMPLES}-sample Figure 5 window."
            )
        data[config["column"]] = waveform[:WINDOW_SAMPLES]

    return pd.DataFrame(data)


def pulse(t: np.ndarray, onset: float, amp: float, rise: float, decay: float) -> np.ndarray:
    """Delayed molecular pulse with a sharp rise and long transport tail."""
    x = np.maximum(t - onset, 0.0)
    return amp * (1.0 - np.exp(-x / rise)) * np.exp(-x / decay)


def stream(t: np.ndarray, starts: list[float], amp: float, rise: float, decay: float) -> np.ndarray:
    y = np.zeros_like(t, dtype=float)
    for start in starts:
        y += pulse(t, start, amp, rise, decay)
    return y


def build_waveforms() -> dict[str, np.ndarray]:
    """Create an independent three-channel example for the footprint mismatch example."""
    t = np.arange(0.0, 15.0, SAMPLE_PERIOD_S)

    ch1 = stream(t, [1.00, 4.40, 8.40, 11.80], amp=0.88, rise=0.18, decay=1.05)
    ch2 = stream(t, [2.20, 5.55, 7.30, 10.30, 13.00], amp=0.66, rise=0.13, decay=0.72)
    ch3 = stream(t, [5.05, 6.30, 9.05, 12.25], amp=0.54, rise=0.23, decay=1.22)

    # A small deterministic mismatch in the two admitted footprints makes the
    # residual ambiguous: part of it is footprint error, part is the third link.
    ch1_est = stream(t, [1.03, 4.47, 8.47, 11.87], amp=0.82, rise=0.20, decay=1.15)
    ch2_est = stream(t, [2.17, 5.50, 7.27, 10.25, 12.96], amp=0.70, rise=0.14, decay=0.68)

    drift = 0.05 * np.sin(0.52 * t + 0.6)
    noise = 0.014 * np.sin(8.3 * t) + 0.010 * np.cos(13.1 * t + 0.4)
    observed = ch1 + ch2 + ch3 + drift + noise
    known_prediction = ch1_est + ch2_est + drift
    residual = observed - known_prediction

    candidate_ch3 = stream(t, [5.05, 6.30, 9.05, 12.25], amp=0.52, rise=0.24, decay=1.15)
    correction_only = 0.36 * stream(t, [4.20, 7.27, 10.25], amp=1.0, rise=0.16, decay=0.82)
    norm = float(np.max(observed))

    return {
        "t": t,
        "ch1": ch1 / norm,
        "ch2": ch2 / norm,
        "ch3": ch3 / norm,
        "observed": observed / norm,
        "known_prediction": known_prediction / norm,
        "residual": residual / norm,
        "candidate_ch3": candidate_ch3 / norm,
        "correction_only": correction_only / norm,
        "after_ch3": (residual - candidate_ch3) / norm,
        "after_correction": (residual - correction_only) / norm,
    }


def build_dynamic_update_waveforms() -> dict[str, np.ndarray]:
    """Create a local bit-decision example for Challenge 3."""
    t = np.arange(0.0, 15.0, SAMPLE_PERIOD_S)
    symbol_edges = [4.55, 5.80, 7.05, 8.30, 9.55, 10.80, 12.05, 13.30]
    rise = 0.24
    decay = 1.15

    overlap = (
        pulse(t, 4.35, amp=0.30, rise=rise, decay=decay)
        + pulse(t, 6.95, amp=0.28, rise=rise, decay=decay)
        + pulse(t, 10.70, amp=0.31, rise=rise, decay=decay)
    )
    correct_bit_wave = pulse(t, 5.80, amp=0.56, rise=rise, decay=decay)
    future_known = (
        pulse(t, 8.30, amp=0.45, rise=rise, decay=decay)
        + pulse(t, 12.05, amp=0.36, rise=rise, decay=decay)
    )
    deterministic_noise = 0.012 * np.sin(9.0 * t) + 0.008 * np.cos(17.0 * t)

    observed = overlap + correct_bit_wave + future_known + deterministic_noise
    correct_reconstruction = overlap + correct_bit_wave + future_known

    # The wrong decision writes a too-small bit waveform into the reconstruction.
    # Its missing long tail remains in the residual and creates fake structures
    # inside later symbol windows.
    wrong_bit_wave = pulse(t, 5.80, amp=0.22, rise=rise, decay=decay)
    wrong_reconstruction = overlap + wrong_bit_wave + future_known
    wrong_residual = observed - wrong_reconstruction
    norm = float(np.max(observed))

    return {
        "t": t,
        "symbol_edges": symbol_edges,
        "observed": observed / norm,
        "correct_reconstruction": correct_reconstruction / norm,
        "wrong_reconstruction": wrong_reconstruction / norm,
        "correct_residual": (observed - correct_reconstruction) / norm,
        "wrong_residual": wrong_residual / norm,
    }


def panel_waveforms(panel):
    """Return time-aligned columns on the paper's 0.05-second sample clock."""
    if panel == "5":
        return preamble_waveforms()
    if panel == "4a":
        data = build_dynamic_update_waveforms()
        del data["symbol_edges"]  # Annotation positions, not sampled traces.
    elif panel == "4b":
        data = build_waveforms()
    else:
        raise ValueError(f"Unknown waveform panel {panel}")
    return pd.DataFrame(data).rename(columns={"t": "time_s"})
