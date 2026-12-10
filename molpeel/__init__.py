"""MolPeel public package interface."""

from .config import Settings
from .err import ErrorDetect
from .mcutils import (
    BinaryUtils,
    CodebookGenerator,
    Logger,
    Plotter,
    generate_preamble_bits,
    get_preamble_peak_count,
    get_preamble_peak_offsets,
    logger,
    validate_preamble_bits,
)
from .models import ChanneModel_Rx, ChannelModel_Rx, ChannelModel_Tx, yRxData
from .processing import (
    DynamicDecoder,
    EnergyTimingOnlineScorer,
    SignalProcessor,
    StationaryProcessor,
)
from .sim import simParams
from .viterbi import convolutional_encode, hypothesis_extended_viterbi_decode, viterbi_decode

__version__ = "0.1.0"

__all__ = [
    "BinaryUtils",
    "ChanneModel_Rx",
    "ChannelModel_Rx",
    "ChannelModel_Tx",
    "CodebookGenerator",
    "DynamicDecoder",
    "EnergyTimingOnlineScorer",
    "ErrorDetect",
    "Logger",
    "Plotter",
    "Settings",
    "SignalProcessor",
    "StationaryProcessor",
    "convolutional_encode",
    "generate_preamble_bits",
    "get_preamble_peak_count",
    "get_preamble_peak_offsets",
    "hypothesis_extended_viterbi_decode",
    "logger",
    "simParams",
    "validate_preamble_bits",
    "viterbi_decode",
    "yRxData",
]
