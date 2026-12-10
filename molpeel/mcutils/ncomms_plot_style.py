from __future__ import annotations

from pathlib import Path
from typing import Literal

import matplotlib as mpl

NCOMMS_RAW_BER_LABEL = "Raw BER"
NCOMMS_DECODED_BER_LABEL = "Decoded BER"

NCOMMS_COLORS = {
    "decoded": "#0072B2",
    "raw": "#E69F00",
    "tx1": "#0072B2",
    "tx2": "#009E73",
    "tx3": "#D55E00",
    "tx4": "#CC79A7",
    "baseline": "#595959",
}


def mm_to_inch(mm: float) -> float:
    return float(mm) / 25.4


def figure_size(
    column: Literal["single", "double"] = "single",
    aspect: float = 0.72,
) -> tuple[float, float]:
    width_mm = 89.0 if column == "single" else 183.0
    return mm_to_inch(width_mm), mm_to_inch(width_mm * aspect)


def apply_ncomms_style(
    *,
    column: Literal["single", "double"] = "single",
    aspect: float = 0.72,
    base_font_size: float = 7.0,
) -> None:
    w, h = figure_size(column=column, aspect=aspect)
    mpl.rcParams.update(
        {
            "figure.figsize": (w, h),
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.family": "Arial",
            "font.sans-serif": ["Arial"],
            "font.weight": "normal",
            "axes.labelweight": "normal",
            "axes.titleweight": "normal",
            "figure.titleweight": "normal",
            "font.size": base_font_size,
            "axes.titlesize": base_font_size + 0.5,
            "axes.labelsize": base_font_size + 0.5,
            "xtick.labelsize": max(base_font_size - 0.5, 5.0),
            "ytick.labelsize": max(base_font_size - 0.5, 5.0),
            "legend.fontsize": max(base_font_size - 0.5, 5.0),
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial",
            "mathtext.sf": "Arial",
            "mathtext.default": "regular",
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.2,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )


def ensure_parent_dir(path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out
