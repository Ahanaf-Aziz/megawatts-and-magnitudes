"""Tests for the sizing, money, brightness and sky geometry, and the saved results.

Run from the repository root:

    uv run pytest

Tolerances follow the style guide: ``rtol=1e-9`` where the code must agree with
itself or an exact formula, ``rtol=1e-2`` against numbers printed in a paper, which
are rounded to two or three figures. Each module's set ends with a case that feeds
bad input and expects an error. The 48 checks of the poster numbers are in
``python -m megawatts.verify``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from megawatts import brightness, economics, observatories, sizing, uncertainty
from megawatts.constants import (
    AI1_AVERAGE_KW,
    AI1_KW_PER_TON,
    AI1_PEAK_KW,
    ALBEDO,
    BATTERY_EFF,
    BATTERY_EOL,
    ORBIT_PERIOD_H,
)
from megawatts.errors import MissingResultsError, UnphysicalResultError
from megawatts.results import load_results

ROOT = Path(__file__).resolve().parents[1]


def midpoint_design() -> tuple[np.ndarray, sizing.Design]:
    """The middle of every input range, as a sample row and as a ``Design``."""
    row = (uncertainty.LOWS + uncertainty.HIGHS) / 2
    inputs = dict(zip(uncertainty.INPUT_RANGES, row))
    design = sizing.Design(
        overhead=inputs["overhead"],
        pmad_eff=inputs["pmad_eff"],
        pv_w_per_kg=10 ** inputs["log10_pv_w_per_kg"],
        pv_w_per_m2=inputs["pv_w_per_m2"],
        sunlit=inputs["sunlit"],
        battery_eff=BATTERY_EFF,
        pv_eol=inputs["pv_eol"],
        eclipse_h=(1 - inputs["sunlit"]) * ORBIT_PERIOD_H,
        battery_wh_per_kg=inputs["battery_wh_per_kg"],
        depth_of_discharge=inputs["depth_of_discharge"],
        battery_eol=BATTERY_EOL,
        rad_kg_per_m2=inputs["rad_kg_per_m2"],
        rad_emissivity=inputs["rad_emissivity"],
        rad_view=inputs["rad_view"],
        rad_temp_k=inputs["rad_temp_k"],
        env_flux_w_per_m2=0.0,
        fixed_kg_per_kw=inputs["fixed_kg_per_kw"],
    )
    # Absorbed heat is a share of the emitted heat (Turyshev 2026, Eq. 34).
    emitted = sizing.radiator_net_flux(design)
    design = sizing.with_changes(
        design, env_flux_w_per_m2=inputs["env_fraction"] * emitted
    )
    return row, design


# ---------------------------------------------------------------- sizing


def test_base_case_matches_jpl_table_x():
    design = sizing.Design()
    mass = sizing.mass_per_kw(design)
    areas = sizing.areas_m2(1e6, design)
    assert np.isclose(mass["solar"], 16.9, rtol=1e-2)
    assert np.isclose(mass["radiator"], 12.5, rtol=1e-2)
    assert mass["battery"] == 0
    assert np.isclose(areas["solar"], 5640, rtol=1e-2)
    assert np.isclose(areas["radiator"], 2500, rtol=1e-2)


def test_physics_floor_matches_jpl_table_x():
    """Table X, second column: perfect electronics, batteries and ageing, no heat in."""
    floor = sizing.Design(
        pmad_eff=1.0, battery_eff=1.0, pv_eol=1.0, env_flux_w_per_m2=0.0
    )
    mass = sizing.mass_per_kw(floor)
    areas = sizing.areas_m2(1e6, floor)
    assert np.isclose(mass["solar"], 13.2, rtol=1e-2)
    assert np.isclose(mass["radiator"], 9.6, rtol=1e-2)
    assert np.isclose(areas["solar"], 4400, rtol=1e-2)
    assert np.isclose(areas["radiator"], 1920, rtol=1e-2)


def test_hotter_radiator_shrinks_as_t_to_the_fourth():
    """Turyshev (2026), Eq. 43: with no absorbed heat, area scales as T^-4."""
    cool = sizing.Design(env_flux_w_per_m2=0.0)
    hot = sizing.Design(env_flux_w_per_m2=0.0, rad_temp_k=385.0)
    ratio = (
        sizing.areas_m2(1e6, cool)["radiator"] / sizing.areas_m2(1e6, hot)["radiator"]
    )
    assert np.isclose(ratio, 1.1**4, rtol=1e-9)


def test_design_rejects_out_of_range_inputs():
    with pytest.raises(ValueError, match="sunlit"):
        sizing.Design(sunlit=0.0)
    with pytest.raises(ValueError, match="pv_w_per_kg"):
        sizing.Design(pv_w_per_kg=-100.0)


def test_radiator_that_absorbs_more_than_it_emits_raises():
    with pytest.raises(UnphysicalResultError):
        sizing.mass_per_kw(sizing.Design(env_flux_w_per_m2=1e4))


# ---------------------------------------------------------------- uncertainty


def test_vectorised_model_matches_one_design():
    """The Monte Carlo model and the one-design model agree on the same inputs."""
    row, design = midpoint_design()
    vectorised = uncertainty.evaluate(row[None, :])
    assert np.isclose(
        vectorised["mass"][0], sizing.mass_per_kw(design)["total"], rtol=1e-9
    )
    assert np.isclose(
        vectorised["reflective_m2_per_mw"][0],
        sizing.reflective_area_m2(1e6, design),
        rtol=1e-9,
    )


def test_monte_carlo_is_reproducible():
    _, first = uncertainty.monte_carlo(n_designs=1000, seed=3)
    _, second = uncertainty.monte_carlo(n_designs=1000, seed=3)
    assert np.array_equal(first["mass"], second["mass"])


def test_every_input_range_names_its_source():
    assert len(uncertainty.INPUT_RANGES) == 14
    for low, high, source in uncertainty.INPUT_RANGES.values():
        assert low < high
        assert source.startswith(("Table", "ours"))


def test_evaluate_rejects_wrong_shapes():
    with pytest.raises(ValueError):
        uncertainty.evaluate(np.ones((3, 13)))
    with pytest.raises(ValueError):
        uncertainty.evaluate(np.ones((0, 14)))


# ---------------------------------------------------------------- money


def test_turyshev_break_even_example():
    """Turyshev (2026): at 40 kg/kW, $10k to $40k per kW allows $250 to $1,000/kg."""
    assert np.isclose(economics.allowed_price_per_kg(40, 10_000), 250, rtol=1e-9)
    assert np.isclose(economics.allowed_price_per_kg(40, 40_000), 1000, rtol=1e-9)


def test_falcon9_price_matches_turyshev():
    """$74M for 22,000 kg is 3.36e3 $/kg: 3.4 to 13.5 times the $250-1,000 allowed."""
    assert np.isclose(economics.FALCON9_PER_KG, 3.36e3, rtol=1e-2)
    # The paper rounds the two ratios to one decimal.
    assert round(economics.FALCON9_PER_KG / 1000, 1) == 3.4
    assert round(economics.FALCON9_PER_KG / 250, 1) == 13.5


def test_chance_of_break_even_counts_designs():
    mass = np.array([10.0, 20.0, 40.0, 80.0])
    # At $10,000 per kW and $250 per kg, designs up to 40 kg/kW break even.
    share = economics.chance_of_break_even(
        mass, price_per_kg=250, ground_cost_per_kw=10_000
    )
    assert np.isclose(share[0], 0.75, rtol=1e-9)


def test_break_even_rejects_empty_and_zero_mass():
    with pytest.raises(ValueError):
        economics.chance_of_break_even(
            np.array([]), price_per_kg=200, ground_cost_per_kw=10_000
        )
    with pytest.raises(ValueError):
        economics.allowed_price_per_kg(0.0, 10_000)


# ---------------------------------------------------------------- brightness


def test_iau_limit():
    assert brightness.iau_limit(500) == 7.0
    assert brightness.iau_limit(550) == 7.0
    assert np.isclose(brightness.iau_limit(1100), 7 + 2.5 * np.log10(2), rtol=1e-9)


def test_magnitude_matches_boley_equation_by_hand():
    """Boley et al. (2026), Eq. 2: 0.2 x 800 m², overhead at 1,000 km, phase 90°."""
    expected = (
        -26.77 - 2.5 * np.log10(2 * 160 / (3 * np.pi**2)) + 5 * np.log10(1e6) + 0.15
    )
    assert np.isclose(
        brightness.magnitude(800, albedo=0.2, range_km=1000), expected, rtol=1e-9
    )


def test_four_times_the_area_is_one_and_a_half_magnitudes_brighter():
    difference = brightness.magnitude(400, range_km=600) - brightness.magnitude(
        100, range_km=600
    )
    assert np.isclose(difference, -2.5 * np.log10(4), rtol=1e-9)


def test_bluebird_block1_is_close_to_its_measured_brightness():
    """Mallama and Cole (2026): mean 3.77 at 1,000 km for the 64 m² Block 1."""
    # A model against a measurement, not a printed number: 0.3 magnitudes is the
    # agreement claimed on the poster.
    model = brightness.magnitude(64, albedo=ALBEDO, range_km=1000)
    assert abs(model - 3.77) < 0.3


def test_magnitude_rejects_bad_geometry():
    with pytest.raises(ValueError):
        brightness.magnitude(0.0, range_km=600)
    with pytest.raises(ValueError):
        brightness.magnitude(800, range_km=600, zenith_deg=90.0)


# ---------------------------------------------------------------- sky geometry


def test_shadow_depression_angles():
    """arccos(6371 / (6371 + h)): 23.95° at 600 km and 30.19° at 1,000 km."""
    assert round(float(observatories.shadow_depression_deg(600)), 2) == 23.95
    assert round(float(observatories.shadow_depression_deg(1000)), 2) == 30.19


def test_sunlit_dark_window_at_600_km():
    """Dark from 18 degrees; a satellite 600 km overhead is sunlit until 23.95."""
    sun_altitudes = np.array([-10.0, -18.0, -20.0, -23.9, -24.0, -40.0])
    is_sunlit_dark, hours = observatories.sunlit_dark_hours(sun_altitudes, 600)
    assert is_sunlit_dark.tolist() == [False, True, True, True, False, False]
    assert np.isclose(hours, 3 * 4 / 60, rtol=1e-9)


def test_unknown_site_and_bad_altitude_raise():
    with pytest.raises(ValueError, match="unknown site"):
        observatories.sun_altitudes("Mauna Kea")
    with pytest.raises(ValueError):
        observatories.shadow_depression_deg(0.0)


# ---------------------------------------------------------------- AI1 and saved results


def test_ai1_readings():
    """75 kW per ton: 13.33 kg/kW counting the average, 19.05 counting the peak."""
    assert round(1000 / AI1_KW_PER_TON, 2) == 13.33
    assert round(1000 / AI1_KW_PER_TON * AI1_PEAK_KW / AI1_AVERAGE_KW, 2) == 19.05


def test_saved_results_match_the_poster():
    """The committed results file gives the numbers printed on the poster."""
    results = json.loads((ROOT / "results" / "results.json").read_text())
    mass = results["monte_carlo"]["mass_kg_per_kw"]
    assert (round(mass["p50"]), round(mass["p5"]), round(mass["p95"])) == (65, 38, 100)
    money = results["economics"]
    assert round(money["falcon9_over_allowed_median_10000"]) == 22
    assert round(money["falcon9_over_allowed_median_40000"]) == 5
    assert round(results["ai1"]["lightest_possible_kg_per_kw"], 1) == 15.2
    assert round(results["monte_carlo"]["mass_min_kg_per_kw"], 1) == 19.5
    sky = results["brightness"]
    assert (round(sky["mag_ai1"], 1), round(sky["mag_ai1_spacex_array"], 1)) == (
        -0.8,
        -0.4,
    )
    shares = [
        site["share_of_dark_600"] for site in results["observatories"]["sites"].values()
    ]
    assert (round(min(shares) * 100), round(max(shares) * 100)) == (9, 12)


def test_missing_results_give_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(MissingResultsError, match="python -m megawatts.run"):
        load_results()
