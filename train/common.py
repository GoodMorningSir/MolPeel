"""Shared helpers for offline training data collection.

The training collectors intentionally live outside ``benchmarks/`` so they can
cache expensive decoder states once and let ranker experiments replay cheap
CSV/NPZ banks.
"""

from __future__ import annotations

import random
import re
import sys
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import molpeel
from molpeel import cli
from benchmarks.shared.interval_diagnostics import (
    AMPLITUDES,
    INTERVALS,
    OFFSETS,
    build_case,
    reset_runtime_ids,
)


DEFAULT_SEED_FILE = PROJECT_ROOT / "seed.txt"


def parse_seed_file(path: str | Path | None = None) -> list[int]:
    """Parse seeds from either raw numbers or benchmark progress text."""
    path = Path(path) if path else DEFAULT_SEED_FILE
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    seeds = [int(item) for item in re.findall(r"\bseed\s+(\d+)\b", text)]
    if seeds:
        return seeds
    return [
        int(line.strip())
        for line in text.splitlines()
        if re.fullmatch(r"\d+", line.strip())
    ]


def random_bitstr(length: int) -> str:
    return "".join(random.choice("01") for _ in range(int(length)))


def reset_runtime() -> None:
    reset_runtime_ids()


def build_repro_case(seed: int, tx_count: int, bit_length: int, generator):
    """Build the same deterministic case family used by current benchmarks."""
    random.seed(int(seed))
    np.random.seed(int(seed))
    return build_case(int(seed), int(tx_count), int(bit_length), generator)


def init_decoder_for_case(y_rx0, generator):
    """Process a mixed waveform and initialize the dynamic decoder at tx1."""
    signal_processor = molpeel.SignalProcessor()
    energy_scorer = None
    if molpeel.Settings.CHANNEL_ESTIMATION_ENERGY_SCORER == "online_linear":
        energy_scorer = molpeel.EnergyTimingOnlineScorer()
    stationary = molpeel.StationaryProcessor(
        n_preamble=molpeel.Settings.PREAMBLE_NUM,
        energy_scorer=energy_scorer,
    )

    y_rx = signal_processor.process_signal(y_rx0, x_offset=1)
    filtered = signal_processor.kalman_filter(y_rx)
    filtered = signal_processor.adaptive_threshold_filter(filtered)
    filtered = signal_processor.retain_peak_points_filter(
        peak_points_num=stationary.n_peak + molpeel.Settings.PEAK_POINT_EXCE_CUT,
        yrx_data=filtered,
    )

    chnl_info1, _ = stationary.estimate_channel(
        y_rx,
        filtered,
        interval_dev=0,
        start_pos_dev=1,
        channel_index=1,
        **molpeel.Settings.get_interval_estimator_args(1),
    )
    chnl_info1.reset_start_pos()
    if energy_scorer is not None:
        energy_scorer.learn_from_channel(chnl_info1, channel_index=1)
    cli._learn_known_prefix_correction(chnl_info1)

    decoder = molpeel.DynamicDecoder(
        chnl_info1.yRx,
        [chnl_info1],
        generator,
        energy_scorer=energy_scorer,
    )
    raw_crop = len(y_rx0.yRxData) - len(y_rx.yRxData)
    return decoder, y_rx, raw_crop


def quiet_decode(decoder, max_signal_num: int):
    """Run decoder without flooding collection logs."""
    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        return decoder.decode(MAX_SIGNAL_NUM=int(max_signal_num))


def known_background(decoder) -> np.ndarray:
    """Return the waveform sum of currently tracked known channels."""
    background = np.zeros_like(decoder.yRx, dtype=np.float64)
    for item in decoder.chnl_pred_list:
        background += item.pred
    return background


def generator_from_settings():
    return molpeel.Settings.GENERATOR_BANK[
        molpeel.Settings.GENERATOR_SIZE
    ]


def default_channel_params(tx_count: int):
    return {
        idx: [INTERVALS[idx - 1], OFFSETS[idx - 1], AMPLITUDES[idx - 1]]
        for idx in range(1, int(tx_count) + 1)
    }
