"""One look for every figure: the poster's colours, font sizes and file formats.

Call ``apply_style()`` once before drawing. Sizes are in pixels at 96 px per inch,
the poster's own scale: one poster column is 897 px wide, so text at 23 px prints
at about 17 pt on the A0 poster.

Palette
-------
A space palette with no orange, chosen for the poster and checked for colour-vision
deficiency with a palette validator (every pair of data colours passes). Okabe and
Ito (2008) is not used because its orange clashes with the poster. Magenta marks
limits, claims and radiator temperature.

Formats
-------
``save_figure`` writes SVG, the vector format the HTML poster embeds, and
``save_figure_pair`` adds a PNG at twice the poster scale for review and the README.
Figures keep their exact poster size, so no tight bounding box is used. The font is
Inter, the poster's sans serif, falling back to matplotlib's own DejaVu Sans.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
from matplotlib import font_manager

from megawatts.constants import FIGURES_DIR

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402 - backend must be set first

PALETTE = {
    "ink": "#141a2e",
    "ink_light": "#4a5168",
    "grid": "#dde2ee",
    "tint": "#e7eefc",
    "blue": "#3b6fe0",
    "magenta": "#b5179e",
    "teal": "#0f9d8a",
    "teal_dark": "#0b7a6b",
    "teal_tint": "#e3f5f2",
    "navy": "#0b1437",
    "indigo": "#1e2a78",
    "grey": "#8a94a3",
    "white": "white",
    # Night-sky sketch of Earth's shadow.
    "shadow": "#050a1c",
    "earth_day": "#4f86f7",
    "earth_night": "#22325f",
    "earth_rim": "#9fb4d9",
    "starlight": "#e6ecff",
    "sunlight": "#a5f3fc",
    "satellite_body": "#e9eef6",
}

COLUMN_WIDTH_PX = 897
DEFAULT_HEIGHT_PX = 470
PX_PER_INCH = 96
FONT_SIZE = 23
DASH = (0, (6, 4))
PNG_DPI = 192  # twice the poster scale, so the PNGs stay sharp in the README


def _font_family() -> list[str]:
    # Without Inter, the text looks slightly different and the numbers are the same.
    installed = {font.name for font in font_manager.fontManager.ttflist}
    return ["Inter", "DejaVu Sans"] if "Inter" in installed else ["DejaVu Sans"]


def apply_style() -> None:
    """Set matplotlib's fonts, colours, grid and SVG options for every figure."""
    plt.rcParams.update(
        {
            "font.family": _font_family(),
            "font.size": FONT_SIZE,
            "axes.labelsize": 24,
            "xtick.labelsize": FONT_SIZE,
            "ytick.labelsize": FONT_SIZE,
            "text.color": PALETTE["ink"],
            "axes.labelcolor": PALETTE["ink"],
            "xtick.color": PALETTE["ink_light"],
            "ytick.color": PALETTE["ink_light"],
            "axes.edgecolor": PALETTE["grid"],
            "axes.linewidth": 1.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 1.2,
            "axes.axisbelow": True,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.minor.size": 0,
            "ytick.minor.size": 0,
            "xtick.major.pad": 7,
            "ytick.major.pad": 7,
            "lines.linewidth": 3.5,
            "svg.fonttype": "path",
            "figure.dpi": PX_PER_INCH,
            "savefig.dpi": PX_PER_INCH,
            # Fixed SVG ids, so every run writes identical files.
            "svg.hashsalt": "megawatts-and-magnitudes",
        }
    )


def new_figure(
    *,
    width_px: float = COLUMN_WIDTH_PX,
    height_px: float = DEFAULT_HEIGHT_PX,
    columns: int = 1,
    **options: Any,
) -> tuple[plt.Figure, Any]:
    """A figure of an exact size on the poster, with its axes.

    Args:
        width_px: Width on the poster, in px at 96 px per inch.
        height_px: Height on the poster, in px.
        columns: Number of side-by-side axes.
        **options: Passed on to ``plt.subplots``, such as ``sharey``.

    Returns:
        The figure and its axes (an array of axes when ``columns`` > 1).
    """
    figsize = (width_px / PX_PER_INCH, height_px / PX_PER_INCH)
    return plt.subplots(1, columns, figsize=figsize, **options)


def save_figure(fig: plt.Figure, path: Path, *, background: str = "white") -> None:
    """Write the vector figure: transparent, unless a background colour is given."""
    svg_background = (
        {"transparent": True} if background == "white" else {"facecolor": background}
    )
    fig.savefig(path, metadata={"Date": None}, **svg_background)


def save_figure_pair(fig: plt.Figure, stem: str, *, background: str = "white") -> None:
    """Write ``figures/<stem>.svg`` for the poster and a review PNG, then close."""
    FIGURES_DIR.mkdir(exist_ok=True)
    save_figure(fig, FIGURES_DIR / f"{stem}.svg", background=background)
    fig.savefig(
        FIGURES_DIR / f"{stem}.png",
        dpi=PNG_DPI,
        facecolor=background,
        metadata={"Software": None},
    )
    plt.close(fig)
