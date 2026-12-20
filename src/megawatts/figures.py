"""Draw every poster figure from the saved results.

Run from the repository root, after ``megawatts.run``:

    uv run python -m megawatts.figures

Reads ``results/results.json`` and ``data/mc_mass.npy`` and writes, per figure, an
SVG for the poster and a review PNG to ``figures/``. The same results always give
the same files. Each ``plot_*`` function draws and returns its figure; ``main``
saves it.

Figure ownership
----------------
Prefix ``m_`` mass and sizing, ``s_`` sensitivity, ``c_`` cost, ``b_`` brightness,
``o_`` observatories. One generator per stem.

======================  =========================  ===========================
Stem                    Generator                  Shows (poster section)
======================  =========================  ===========================
m_mass_histogram        plot_mass_histogram        mass per kW, 200,000 designs (2)
m_ai1_check             plot_ai1_check             AI1 claim vs lightest designs (2)
s_sobol_mass            plot_sobol                 what drives mass (3)
s_sobol_area            plot_sobol                 what drives sunlit area (3)
c_price_ladder          plot_price_ladder          price that breaks even (4)
b_brightness_ladder     plot_brightness_ladder     satellites on the magnitude scale (5)
o_shadow_sketch         plot_shadow_sketch         sunlit satellite over a dark sky (6)
o_observatory_hours     plot_observatory_hours     dark hours with a satellite lit (6)
o_observatory_monthly   plot_observatory_monthly   the same per night (README only)
======================  =========================  ===========================
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle, Wedge

from megawatts import economics
from megawatts.constants import (
    BLUEBIRD_BLOCK1_APPARENT_MAG,
    STARSHIP_HOPE_PER_KG,
    SobolOutput,
)
from megawatts.errors import MissingResultsError
from megawatts.results import load_mass_samples, load_results
from megawatts.style import (
    COLUMN_WIDTH_PX,
    DASH,
    DEFAULT_HEIGHT_PX,
    FONT_SIZE,
    PALETTE,
    PX_PER_INCH,
    apply_style,
    new_figure,
    save_figure_pair,
)

# (label, apparent V magnitude, label row, alignment). Stars and Venus: standard
# catalogue values. BlueBird Block 1: measured mean, Mallama and Cole (2026).
REFERENCE_MAGS = (
    ("Venus at its\nbrightest", -4.92, 1, "center"),
    ("Sirius, the\nbrightest star", -1.46, 2, "center"),
    ("Vega", 0.03, 1, "center"),
    ("Polaris", 1.98, 1, "center"),
    ("BlueBird satellite\nmeasured:", BLUEBIRD_BLOCK1_APPARENT_MAG, 2, "center"),
    ("Faintest stars\nby eye:", 6.5, 1, "right"),
)

# Seed for the star field of the shadow sketch.
STAR_SEED = 7

SOBOL_NAMES = {
    "log10_pv_w_per_kg": "Solar array W/kg",
    "rad_kg_per_m2": "Radiator kg/m²",
    "fixed_kg_per_kw": "Rest of craft kg/kW",
    "rad_temp_k": "Radiator temperature",
    "env_fraction": "Absorbed heat",
    "pv_w_per_m2": "Solar array W/m²",
    "pv_eol": "Solar ageing",
    "overhead": "Power overhead",
    "sunlit": "Sunlit fraction",
}

# (key in results.json, name, latitude)
SITE_LABELS = (
    ("Hanle (IAO)", "Hanle", "32.8° N"),
    ("Devasthal", "Devasthal", "29.4° N"),
    ("Kavalur (VBO)", "Kavalur", "12.6° N"),
)


def _format_magnitude(value: float) -> str:
    text = f"{value:+.1f}".replace("-", "−")
    return "0.0" if text in ("+0.0", "−0.0") else text


def plot_mass_histogram(
    *, results: dict[str, Any], mass_samples: np.ndarray
) -> plt.Figure:
    """Spread of mass per kW across the Monte Carlo designs (poster section 2)."""
    _require(results, "monte_carlo", "ai1")
    if mass_samples.size == 0:
        raise ValueError("mass_samples is empty")
    mass = mass_samples
    spread = results["monte_carlo"]["mass_kg_per_kw"]
    claim_if_average = results["ai1"]["claimed_kg_per_kw"]
    claim_if_peak = results["ai1"]["claimed_kg_per_kw_if_peak"]

    fig, ax = new_figure(width_px=COLUMN_WIDTH_PX, height_px=390)
    ax.axvspan(34, 59, color=PALETTE["tint"], zorder=0)
    ax.text(
        46.5, 0.0405, "JPL\n34–59", ha="center", va="top", color=PALETTE["ink_light"]
    )
    ax.hist(
        mass,
        bins=np.arange(0, 131, 2.5),
        density=True,
        color=PALETTE["blue"],
        edgecolor=PALETTE["white"],
        linewidth=1.2,
        zorder=2,
    )
    ax.axvline(spread["p50"], color=PALETTE["ink"], lw=3, zorder=3)
    ax.text(
        spread["p50"] + 2,
        0.0405,
        f"median {spread['p50']:.0f}\n90%: {spread['p5']:.0f}–{spread['p95']:.0f}",
        va="top",
    )
    ax.axvspan(
        claim_if_average,
        claim_if_peak,
        color=PALETTE["magenta"],
        alpha=0.16,
        lw=0,
        zorder=1,
    )
    for claim in (claim_if_average, claim_if_peak):
        ax.axvline(claim, color=PALETTE["magenta"], lw=3, ls=DASH, zorder=3)
    ax.text(
        claim_if_peak + 1.5,
        0.0405,
        f"SpaceX\nAI1\n{claim_if_average:.0f}–{claim_if_peak:.0f}",
        va="top",
        ha="left",
    )
    ax.set_xlim(0, 130)
    ax.set_ylim(0, 0.042)
    ax.set_yticks([])
    ax.set_xlabel("Mass per kW of computing (kg/kW)")
    ax.set_ylabel("Share of designs")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(pad=0.5)
    return fig


def plot_sobol(
    *, results: dict[str, Any], output: SobolOutput, title: str
) -> plt.Figure:
    """Total Sobol indices of the top five inputs of one output (poster section 3)."""
    _require(results, "sobol")
    indices = results["sobol"][SobolOutput(output).value]["indices"]
    if not indices:
        raise ValueError(f"no Sobol indices for {output}")
    fig, ax = new_figure(width_px=426, height_px=440)
    top_five = sorted(indices.items(), key=lambda item: -item[1]["ST"])[:5][::-1]
    names = [name for name, _ in top_five]
    totals = [index["ST"] for _, index in top_five]
    colours = [
        PALETTE["magenta"] if name == "rad_temp_k" else PALETTE["blue"]
        for name in names
    ]
    ax.barh(range(len(top_five)), totals, color=colours, height=0.34, zorder=2)
    for row, (name, total) in enumerate(zip(names, totals)):
        ax.text(0, row + 0.24, SOBOL_NAMES[name], va="bottom")
        ax.text(
            0.85,
            row + 0.24,
            f"{total:.2f}",
            ha="right",
            va="bottom",
            fontweight="bold",
        )
    ax.set_yticks([])
    ax.set_ylim(-0.3, len(top_five) - 0.05)
    ax.set_xlim(0, 0.85)
    ax.set_xticks([0, 0.25, 0.5, 0.75], ["0", "0.25", "0.5", "0.75"])
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Share of the spread")
    ax.set_title(title, fontsize=24, loc="left", fontweight="bold", pad=10)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.9, bottom=0.2)
    return fig


def plot_price_ladder(*, results: dict[str, Any]) -> plt.Figure:
    """Break-even launch-plus-build price against today's and hoped-for prices.

    One row per ground cost (poster section 4).
    """
    _require(results, "economics")
    money = results["economics"]
    falcon9 = economics.FALCON9_PER_KG
    starship = STARSHIP_HOPE_PER_KG
    rows = [(10_000, "$10k", 0.0), (20_000, "$20k", 1.35), (40_000, "$40k", 2.7)]

    fig, ax = new_figure(width_px=COLUMN_WIDTH_PX, height_px=450)
    for ground_cost, _, row_y in rows:
        allowed = money[f"allowed_per_kg_at_{ground_cost}"]
        ax.plot(
            [allowed["p5"], allowed["p95"]],
            [row_y, row_y],
            color=PALETTE["blue"],
            lw=14,
            solid_capstyle="round",
            alpha=0.35,
            zorder=2,
        )
        ax.plot(
            [allowed["p50"]],
            [row_y],
            "o",
            ms=16,
            color=PALETTE["blue"],
            mec=PALETTE["white"],
            mew=3,
            zorder=4,
        )
        ax.text(
            allowed["p95"] * 1.08,
            row_y,
            f"${allowed['p50']:,.0f}",
            ha="left",
            va="center",
            fontweight="bold",
        )
    for price, label in (
        (starship, "Starship\nhope $200"),
        (falcon9, "Falcon 9\ntoday $3,360"),
    ):
        ax.plot(
            [price, price],
            [-0.55, 3.25],
            color=PALETTE["magenta"],
            lw=3.5,
            ls=DASH,
            zorder=3,
        )
        ax.text(price, 3.4, label, ha="center", va="bottom")

    median_at_20k = money["allowed_per_kg_at_20000"]["p50"]
    ax.plot(
        [median_at_20k, median_at_20k],
        [1.45, 1.76],
        color=PALETTE["ink"],
        lw=1.5,
        ls=(0, (2, 2)),
        zorder=3,
    )
    ax.add_patch(
        FancyArrowPatch(
            (median_at_20k, 1.76),
            (falcon9 / 1.04, 1.76),
            arrowstyle="<->",
            mutation_scale=24,
            color=PALETTE["ink"],
            lw=2.2,
            zorder=3,
        )
    )
    arrow_middle = np.sqrt(
        median_at_20k * falcon9 / 1.04
    )  # middle of the arrow on a log axis
    ax.text(
        arrow_middle,
        1.86,
        f"{falcon9 / median_at_20k:.0f}× gap",
        ha="center",
        va="bottom",
        fontweight="bold",
    )

    ax.set_xscale("log")
    ax.set_xlim(40, 10_000)
    ax.set_xticks(
        [50, 100, 200, 500, 1000, 2000, 5000, 10000],
        ["50", "100", "200", "500", "1k", "2k", "5k", "10k"],
    )
    ax.set_ylim(-0.6, 4.25)
    ax.set_yticks(
        [row_y for _, _, row_y in rows], [f"{label}/kW" for _, label, _ in rows]
    )
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Launch + build price that breaks even ($ per kg)")
    ax.set_ylabel("Ground cost to beat")
    fig.tight_layout(pad=0.5)
    return fig


def plot_ai1_check(*, results: dict[str, Any]) -> plt.Figure:
    """SpaceX's AI1 claim against the lightest designs the model allows (section 2)."""
    _require(results, "ai1", "monte_carlo")
    claim_if_average = results["ai1"]["claimed_kg_per_kw"]
    claim_if_peak = results["ai1"]["claimed_kg_per_kw_if_peak"]
    lightest_possible = results["ai1"]["lightest_possible_kg_per_kw"]
    lightest_drawn = results["monte_carlo"]["mass_min_kg_per_kw"]

    fig, ax = new_figure(width_px=COLUMN_WIDTH_PX, height_px=235)
    for claim in (claim_if_average, claim_if_peak):
        ax.axvline(claim, color=PALETTE["magenta"], lw=2, ls=DASH, alpha=0.6, zorder=1)
    ax.plot(
        [claim_if_average, claim_if_peak],
        [2, 2],
        color=PALETTE["magenta"],
        lw=12,
        solid_capstyle="butt",
        zorder=2,
    )
    ax.text(
        claim_if_peak + 0.25,
        2,
        f"{claim_if_average:.1f}–{claim_if_peak:.1f}",
        va="center",
        ha="left",
    )
    ax.plot(
        [lightest_possible],
        [1],
        "D",
        ms=17,
        color=PALETTE["ink"],
        mec=PALETTE["white"],
        mew=2.5,
        zorder=3,
    )
    ax.text(
        lightest_possible + 0.4, 1, f"{lightest_possible:.1f}", va="center", ha="left"
    )
    ax.plot(
        [lightest_drawn],
        [0],
        "o",
        ms=17,
        color=PALETTE["blue"],
        mec=PALETTE["white"],
        mew=2.5,
        zorder=3,
    )
    ax.text(lightest_drawn + 0.4, 0, f"{lightest_drawn:.1f}", va="center", ha="left")
    ax.set_yticks(
        [2, 1, 0],
        [
            "SpaceX AI1 claim",
            "All 14 inputs at their best",
            "Lightest of 200,000 designs",
        ],
    )
    ax.tick_params(axis="y", labelsize=FONT_SIZE, labelcolor=PALETTE["ink"])
    ax.set_xlim(12, 23)
    ax.set_ylim(-0.6, 2.6)
    ax.set_xticks([12, 14, 16, 18, 20, 22])
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("kg per kW of computing")
    fig.tight_layout(pad=0.4)
    return fig


def plot_brightness_ladder(*, results: dict[str, Any]) -> plt.Figure:
    """Satellites on the magnitude scale, by familiar objects and the IAU limit.

    Poster section 5.
    """
    _require(results, "brightness")
    mags = results["brightness"]["mag_by_power_kw"]
    limit = results["brightness"]["iau_limit"]
    ai1_model = results["brightness"]["mag_ai1"]
    ai1_array = results["brightness"]["mag_ai1_spacex_array"]
    ours = [
        ("10 MW", mags["10000"], 1),
        ("1 MW", mags["1000"], 2),
        ("10 kW", mags["10"], 2),
    ]

    fig, ax = new_figure(width_px=COLUMN_WIDTH_PX, height_px=500)
    ax.axvspan(limit, 8.7, color=PALETTE["teal_tint"], zorder=0)
    ax.plot(
        [limit, limit], [-3.7, 3.3], color=PALETTE["magenta"], lw=3.5, ls=DASH, zorder=2
    )
    ax.text(
        limit - 0.15,
        3.3,
        f"IAU limit\nV = {limit:.1f}",
        ha="right",
        va="top",
        fontweight="bold",
    )
    ax.annotate(
        "",
        xy=(-6.3, 0),
        xytext=(8.7, 0),
        arrowprops={
            "arrowstyle": "-|>",
            "color": PALETTE["ink_light"],
            "lw": 2,
            "mutation_scale": 22,
        },
    )
    ax.text(
        -6.3,
        -3.7,
        "← brighter",
        ha="left",
        va="bottom",
        color=PALETTE["ink_light"],
        fontsize=21,
    )
    ax.text(
        6.85,
        -3.7,
        "fainter →",
        ha="right",
        va="bottom",
        color=PALETTE["ink_light"],
        fontsize=21,
    )
    ax.text(
        7.9,
        -1.0,
        "meets\nthe\nlimit",
        ha="center",
        va="center",
        color=PALETTE["teal_dark"],
        fontsize=21,
        fontweight="bold",
    )

    for name, mag, row in ours:
        label_y = 0.75 if row == 1 else 2.05
        ax.plot([mag, mag], [0, label_y - 0.1], color=PALETTE["blue"], lw=2, zorder=2)
        ax.plot(
            [mag],
            [0],
            "o",
            ms=17,
            color=PALETTE["blue"],
            mec=PALETTE["white"],
            mew=3,
            zorder=4,
        )
        ax.text(
            mag,
            label_y,
            f"{name}\n{_format_magnitude(mag)}",
            ha="center",
            va="bottom",
            fontweight="bold",
            color=PALETTE["ink"],
        )

    # AI1 at 175 kW: our model's area (brighter end) and SpaceX's own array area.
    ai1_middle = (ai1_model + ai1_array) / 2
    ax.plot(
        [ai1_model, ai1_array],
        [0, 0],
        color=PALETTE["magenta"],
        lw=12,
        solid_capstyle="round",
        zorder=3,
    )
    ax.plot(
        [ai1_middle, ai1_middle], [0, 0.65], color=PALETTE["magenta"], lw=2, zorder=2
    )
    ax.text(
        ai1_middle,
        0.75,
        f"AI1, 175 kW\n{_format_magnitude(ai1_model)} "
        f"to {_format_magnitude(ai1_array)}",
        ha="center",
        va="bottom",
        fontweight="bold",
        color=PALETTE["ink"],
    )

    for name, mag, row, alignment in REFERENCE_MAGS:
        label_y = -0.55 if row == 1 else -2.15
        ax.plot([mag, mag], [0, label_y + 0.1], color=PALETTE["grey"], lw=2, zorder=2)
        ax.plot(
            [mag],
            [0],
            "o",
            ms=12,
            color=PALETTE["white"],
            mec=PALETTE["ink_light"],
            mew=2.5,
            zorder=4,
        )
        separator = " " if name.endswith(":") else "\n"
        label_x = mag + 0.35 if alignment == "right" else mag
        ax.text(
            label_x,
            label_y,
            f"{name}{separator}{_format_magnitude(mag)}",
            ha=alignment,
            va="top",
            color=PALETTE["ink"],
        )

    ax.set_xlim(-6.4, 8.7)
    ax.set_ylim(-3.75, 3.35)
    ax.axis("off")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    return fig


def plot_observatory_hours(*, results: dict[str, Any]) -> plt.Figure:
    """Hours per year of dark sky with a sunlit satellite overhead (section 6)."""
    _require(results, "observatories")
    sites = results["observatories"]["sites"]
    fig, ax = new_figure(width_px=COLUMN_WIDTH_PX, height_px=400)
    for i, (key, _, _) in enumerate(SITE_LABELS):
        site_y = 2 - i
        for offset, altitude, colour in (
            (0.19, 600, PALETTE["blue"]),
            (-0.19, 1000, PALETTE["indigo"]),
        ):
            hours = sites[key][f"sunlit_dark_hours_year_{altitude}"]
            share = sites[key][f"share_of_dark_{altitude}"]
            ax.barh(site_y + offset, hours, height=0.34, color=colour, zorder=2)
            ax.text(
                hours + 12,
                site_y + offset,
                f"{hours:.0f} h  ({share:.0%})",
                va="center",
            )
        if i == 0:
            ax.text(
                10,
                site_y + 0.19,
                "600 km",
                va="center",
                color=PALETTE["white"],
                fontweight="bold",
            )
            ax.text(
                10,
                site_y - 0.19,
                "1,000 km",
                va="center",
                color=PALETTE["white"],
                fontweight="bold",
            )
    ax.set_yticks(
        [2, 1, 0], [f"{name}\n{latitude}" for _, name, latitude in SITE_LABELS]
    )
    ax.set_xlim(0, 1100)
    ax.set_xticks([0, 250, 500, 750, 1000])
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Hours per year: dark sky, sunlit satellite overhead")
    fig.tight_layout(pad=0.4)
    return fig


def plot_shadow_sketch() -> plt.Figure:
    """Sketch, not to scale: a satellite overhead is sunlit above a dark telescope.

    Poster section 6. Each label is checked to sit wholly inside the shadow band, or
    wholly clear of it and of Earth.
    """
    px_per_unit = 132.0
    left = -3.4
    right = 3.4
    bottom = -1.32
    top = 1.9
    fig = plt.figure(
        figsize=(
            COLUMN_WIDTH_PX / PX_PER_INCH,
            (top - bottom) * px_per_unit / PX_PER_INCH,
        ),
        facecolor=PALETTE["navy"],
    )
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    ax.set_aspect("equal")
    ax.axis("off")

    earth_x = 0.7
    earth_y = -0.25
    earth_radius = 1.0
    light = PALETTE["starlight"]
    sunlight = PALETTE["sunlight"]
    shadow = (
        left,
        earth_x,
        earth_y - earth_radius,
        earth_y + earth_radius,
    )  # Sun to the right
    earth = (
        earth_x - earth_radius,
        earth_x + earth_radius,
        earth_y - earth_radius,
        earth_y + earth_radius,
    )
    ax.add_patch(
        Rectangle(
            (shadow[0], shadow[2]),
            shadow[1] - shadow[0],
            shadow[3] - shadow[2],
            color=PALETTE["shadow"],
            zorder=1,
        )
    )
    ax.add_patch(
        Wedge(
            (earth_x, earth_y),
            earth_radius,
            -90,
            90,
            color=PALETTE["earth_day"],
            zorder=2,
        )
    )
    ax.add_patch(
        Wedge(
            (earth_x, earth_y),
            earth_radius,
            90,
            270,
            color=PALETTE["earth_night"],
            zorder=2,
        )
    )
    ax.add_patch(
        Circle(
            (earth_x, earth_y),
            earth_radius,
            fill=False,
            ec=PALETTE["earth_rim"],
            lw=1.5,
            alpha=0.6,
            zorder=3,
        )
    )
    ax.text(
        earth_x + 0.5,
        earth_y - 0.05,
        "day",
        ha="center",
        va="center",
        color=PALETTE["navy"],
        fontweight="bold",
    )
    ax.text(
        earth_x - 0.5,
        earth_y - 0.05,
        "night",
        ha="center",
        va="center",
        color=light,
        fontweight="bold",
    )

    angle = np.radians(112)
    telescope_x = earth_x + earth_radius * np.cos(angle)
    telescope_y = earth_y + earth_radius * np.sin(angle)
    satellite_x = earth_x + 1.42 * earth_radius * np.cos(angle)
    satellite_y = earth_y + 1.42 * earth_radius * np.sin(angle)
    for arrow_y, arrow_end in (
        (satellite_y, satellite_x + 0.42),
        (satellite_y + 0.42, satellite_x + 0.1),
    ):
        ax.annotate(
            "",
            xy=(arrow_end, arrow_y),
            xytext=(right - 0.1, arrow_y),
            arrowprops={
                "arrowstyle": "-|>",
                "color": sunlight,
                "lw": 2.5,
                "mutation_scale": 20,
            },
            zorder=3,
        )
    ax.plot(
        [telescope_x, satellite_x],
        [telescope_y, satellite_y],
        color=light,
        lw=2,
        ls=(0, (4, 3)),
        zorder=4,
    )
    ax.plot(
        [telescope_x],
        [telescope_y],
        "o",
        ms=12,
        color=PALETTE["white"],
        mec=sunlight,
        mew=2.5,
        zorder=5,
    )
    ax.add_patch(
        Rectangle(
            (satellite_x - 0.07, satellite_y - 0.05),
            0.14,
            0.1,
            color=PALETTE["satellite_body"],
            zorder=5,
        )
    )
    ax.add_patch(
        Rectangle(
            (satellite_x - 0.36, satellite_y - 0.035),
            0.26,
            0.07,
            color=PALETTE["blue"],
            zorder=5,
        )
    )
    ax.add_patch(
        Rectangle(
            (satellite_x + 0.10, satellite_y - 0.035),
            0.26,
            0.07,
            color=PALETTE["blue"],
            zorder=5,
        )
    )

    labels = {
        "shadow": ax.text(
            left + 0.15,
            shadow[2] + 0.12,
            "Earth's shadow",
            ha="left",
            va="bottom",
            color=PALETTE["earth_rim"],
        ),
        "telescope": ax.text(
            left + 0.15,
            shadow[3] - 0.22,
            "Telescope here: the Sun is\nmore than 18° below the\n"
            "horizon, so the sky is dark",
            ha="left",
            va="top",
            color=light,
        ),
        "satellite": ax.text(
            satellite_x - 0.5,
            satellite_y + 0.08,
            "Satellite overhead:\nstill in sunlight",
            ha="right",
            va="center",
            color=PALETTE["white"],
            fontweight="bold",
        ),
        "sun": ax.text(
            right - 0.1,
            satellite_y + 0.52,
            "sunlight",
            ha="right",
            va="bottom",
            color=sunlight,
        ),
        "scale": ax.text(
            right - 0.1,
            bottom + 0.08,
            "not to scale",
            ha="right",
            va="bottom",
            color=PALETTE["earth_rim"],
            fontsize=20,
        ),
    }
    fig.canvas.draw()
    to_data = ax.transData.inverted()

    def extent(label: plt.Text) -> tuple[float, float, float, float]:
        (x_min, y_min), (x_max, y_max) = to_data.transform(label.get_window_extent())
        return x_min, x_max, y_min, y_max

    def is_inside(
        box: tuple[float, ...], region: tuple[float, ...], margin: float = 0.1
    ) -> bool:
        return (
            box[0] >= region[0] + margin
            and box[1] <= region[1] - margin
            and box[2] >= region[2] + margin
            and box[3] <= region[3] - margin
        )

    def is_clear(box: tuple[float, ...], region: tuple[float, ...]) -> bool:
        return (
            box[1] <= region[0]
            or box[0] >= region[1]
            or box[3] <= region[2]
            or box[2] >= region[3]
        )

    telescope_box = extent(labels["telescope"])
    ax.plot(
        [telescope_box[1] + 0.05, telescope_x - 0.07],
        [telescope_box[3] - 0.18, telescope_y - 0.03],
        color=light,
        lw=1.5,
        zorder=4,
    )
    for name in ("shadow", "telescope"):
        assert is_inside(extent(labels[name]), shadow), (
            f"{name} label is not wholly inside the shadow band"
        )
    for name in ("satellite", "sun", "scale"):
        box = extent(labels[name])
        assert is_clear(box, shadow) and is_clear(box, earth), (
            f"{name} label overlaps the shadow band or Earth"
        )

    rng = np.random.default_rng(STAR_SEED)
    keep_out = [extent(label) for label in labels.values()]
    keep_out += [
        shadow,
        earth,
        (satellite_x - 0.5, right, satellite_y - 0.2, satellite_y + 0.6),
    ]
    for _ in range(60):
        star_x = rng.uniform(left, right)
        star_y = rng.uniform(bottom, top)
        if all(
            not (
                box[0] - 0.08 < star_x < box[1] + 0.08
                and box[2] - 0.08 < star_y < box[3] + 0.08
            )
            for box in keep_out
        ):
            ax.plot(
                [star_x],
                [star_y],
                "o",
                ms=rng.uniform(1.5, 3.5),
                color=PALETTE["white"],
                alpha=rng.uniform(0.35, 0.8),
                mew=0,
                zorder=1,
            )
    return fig


def plot_observatory_monthly(*, results: dict[str, Any]) -> plt.Figure:
    """Hours per dark night, month by month (README only)."""
    _require(results, "observatories")
    sites = results["observatories"]["sites"]
    fig, axes = new_figure(
        width_px=COLUMN_WIDTH_PX,
        height_px=DEFAULT_HEIGHT_PX,
        columns=2,
        sharey=True,
        gridspec_kw={"wspace": 0.08},
    )
    for ax, altitude in zip(axes, (600, 1000)):
        for (key, name, _), colour in zip(
            SITE_LABELS, (PALETTE["blue"], PALETTE["magenta"], PALETTE["teal"])
        ):
            ax.plot(
                range(12),
                sites[key][f"per_night_by_month_{altitude}"],
                color=colour,
                zorder=3,
                label=name,
            )
        ax.set_xticks([0, 3, 6, 9], ["Jan", "Apr", "Jul", "Oct"])
        ax.set_title(f"satellite at {altitude:,} km", fontsize=24, loc="left", pad=8)
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper left", frameon=False, handlelength=1.4)
    axes[0].set_ylim(0, 3.6)
    axes[0].set_ylabel("Hours per dark night")
    fig.subplots_adjust(left=0.1, right=0.985, top=0.9, bottom=0.12)
    return fig


def _require(results: dict[str, Any], *sections: str) -> None:
    missing = [section for section in sections if not results.get(section)]
    if missing:
        raise ValueError(f"results have no {', '.join(missing)}")


def build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        description="Draw every poster figure from the saved results."
    )


def main(argv: list[str] | None = None) -> int:
    build_parser().parse_args(argv)
    try:
        results = load_results()
        mass_samples = load_mass_samples()
    except MissingResultsError as error:
        print(error)
        return 1
    apply_style()
    figures: tuple[tuple[str, Callable[[], plt.Figure], str], ...] = (
        (
            "m_mass_histogram",
            lambda: plot_mass_histogram(results=results, mass_samples=mass_samples),
            "white",
        ),
        ("m_ai1_check", lambda: plot_ai1_check(results=results), "white"),
        (
            "s_sobol_mass",
            lambda: plot_sobol(
                results=results, output=SobolOutput.MASS, title="Mass (money)"
            ),
            "white",
        ),
        (
            "s_sobol_area",
            lambda: plot_sobol(
                results=results,
                output=SobolOutput.REFLECTIVE_AREA,
                title="Sunlit area (sky)",
            ),
            "white",
        ),
        ("c_price_ladder", lambda: plot_price_ladder(results=results), "white"),
        (
            "b_brightness_ladder",
            lambda: plot_brightness_ladder(results=results),
            "white",
        ),
        ("o_shadow_sketch", plot_shadow_sketch, PALETTE["navy"]),
        (
            "o_observatory_hours",
            lambda: plot_observatory_hours(results=results),
            "white",
        ),
        (
            "o_observatory_monthly",
            lambda: plot_observatory_monthly(results=results),
            "white",
        ),
    )
    for stem, plot, background in figures:
        save_figure_pair(plot(), stem, background=background)
        print("made", stem)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
