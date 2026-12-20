"""Independent checks of the numbers on the poster.

Run from the repository root, after ``megawatts.run``:

    uv run python -m megawatts.verify

Each check recomputes a result a second way (hand formulas, other random seeds, a
numerical search with SciPy, or another solar-position method) and compares it with
``results/results.json``. Prints one line per check; the exit status is 1 if any
check fails.

Independence
------------
The hand formulas below write the physical constants, the JPL base case and the
SpaceX and Falcon 9 figures out again instead of importing them, so a wrong number
in ``constants.py`` or a slip in the model code shows up as a failed check rather
than being reused. Only the 14 input ranges and the site coordinates are shared
with the model, because the checks must test the same inputs.
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
from scipy.optimize import minimize

from megawatts import uncertainty
from megawatts.constants import SITES, SobolOutput
from megawatts.errors import MissingResultsError
from megawatts.results import load_mass_samples, load_results

# Written out again, not imported (see "Independence").
STEFAN_BOLTZMANN_W_M2_K4 = 5.670374419e-8
FALCON9_PER_KG = 74e6 / 22_000
CLAIM_IF_AVERAGE = 1000 / 75  # AI1: 75 kW per ton, counting the 175 kW average
CLAIM_IF_PEAK = 1000 / 75 * 250 / 175  # counting the 250 kW peak
AI1_SPACEX_ARRAY_M2 = 210_000 / 250  # 210 kW array at 250 W/m²

# Seeds for the checks, all different from the model's RNG_SEED (2026).
REIMPLEMENTATION_SEED = 1
OTHER_MONTE_CARLO_SEEDS = (1, 2, 3, 4, 5)
SOBOL_CHECK_SEED = 7
SOBOL_CHECK_BASE = 2**13
SEARCH_START_SEED = 8


def check(name: str, *, got: float, expected: float, tolerance: float) -> bool:
    """Print one PASS or FAIL line and return whether the check passed."""
    passed = abs(got - expected) <= tolerance
    print(
        f"{'PASS' if passed else 'FAIL'}  {name}: got {got:.6g}, "
        f"expected {expected:.6g} (tolerance {tolerance:g})"
    )
    return passed


def _mass_by_hand(samples: np.ndarray) -> np.ndarray:
    """Mass per kW for rows of the 14 inputs, written out without the model code."""
    inputs = dict(zip(uncertainty.INPUT_RANGES, np.atleast_2d(samples).T))
    overhead = inputs["overhead"]
    sunlit = inputs["sunlit"]
    solar_w_per_kg = 10 ** inputs["log10_pv_w_per_kg"]
    penalty = 1 + (1 - sunlit) / (sunlit * 0.90)
    emitted = (
        inputs["rad_emissivity"]
        * inputs["rad_view"]
        * STEFAN_BOLTZMANN_W_M2_K4
        * inputs["rad_temp_k"] ** 4
    )
    net_flux = emitted * (1 - inputs["env_fraction"])
    eclipse_hours = (1 - sunlit) * 1.6

    solar = (
        1000
        * overhead
        / (inputs["pmad_eff"] * solar_w_per_kg)
        * penalty
        / inputs["pv_eol"]
    )
    battery = (
        1000
        * overhead
        * eclipse_hours
        / (inputs["battery_wh_per_kg"] * inputs["depth_of_discharge"] * 0.80)
    )
    radiator = 1000 * overhead * inputs["rad_kg_per_m2"] / net_flux
    return solar + battery + radiator + inputs["fixed_kg_per_kw"]


def _base_case_by_hand() -> dict[str, float]:
    """JPL's base case for 1 MW of computing (Turyshev 2026, Eqs. 91-93, Table X)."""
    overhead = 1.25
    pmad_efficiency = 0.92
    solar_w_per_kg = 100.0
    solar_w_per_m2 = 300.0
    sunlit = 0.95
    battery_efficiency = 0.90
    solar_end_of_life = 0.85
    emissivity = 0.90
    view_factor = 0.85
    radiator_temp = 350.0
    absorbed_flux = 150.0
    radiator_kg_per_m2 = 5.0

    penalty = 1 + (1 - sunlit) / (sunlit * battery_efficiency)
    solar_area = (
        1e6
        * overhead
        / (pmad_efficiency * solar_w_per_m2)
        * penalty
        / solar_end_of_life
    )
    radiator_area = (
        1e6
        * overhead
        / (
            emissivity * view_factor * STEFAN_BOLTZMANN_W_M2_K4 * radiator_temp**4
            - absorbed_flux
        )
    )
    return {
        "solar_kg": 1000
        * overhead
        / (pmad_efficiency * solar_w_per_kg)
        * penalty
        / solar_end_of_life,
        "radiator_kg": radiator_area * radiator_kg_per_m2 / 1000,
        "solar_area": solar_area,
        "radiator_area": radiator_area,
    }


def check_jpl_base_case(results: dict[str, Any]) -> list[bool]:
    passed = []
    print("1. JPL base case by hand (Turyshev 2026, Eqs. 91-93, Table X inputs)")
    base = _base_case_by_hand()
    passed.append(
        check(
            "solar array, kg/kW (JPL 16.9)",
            got=base["solar_kg"],
            expected=16.9,
            tolerance=0.05,
        )
    )
    passed.append(
        check(
            "radiator, kg/kW (JPL 12.5)",
            got=base["radiator_kg"],
            expected=12.5,
            tolerance=0.05,
        )
    )
    passed.append(
        check(
            "subtotal, kg/kW (JPL 29.4)",
            got=base["solar_kg"] + base["radiator_kg"],
            expected=29.4,
            tolerance=0.05,
        )
    )
    passed.append(
        check(
            "solar array area per MW, m2 (JPL 5.64e3)",
            got=base["solar_area"],
            expected=5640,
            tolerance=10,
        )
    )
    passed.append(
        check(
            "radiator area per MW, m2 (JPL 2.50e3)",
            got=base["radiator_area"],
            expected=2500,
            tolerance=10,
        )
    )
    passed.append(
        check(
            "model code agrees with hand formula",
            got=results["validation"]["ours"]["subtotal"],
            expected=base["solar_kg"] + base["radiator_kg"],
            tolerance=1e-9,
        )
    )
    return passed


def check_vectorised_model() -> list[bool]:
    passed = []
    print("\n2. Vectorised model against an independent re-implementation")
    rng = np.random.default_rng(REIMPLEMENTATION_SEED)
    samples = uncertainty.LOWS + (uncertainty.HIGHS - uncertainty.LOWS) * rng.random(
        (10_000, uncertainty.LOWS.size)
    )
    largest_difference = float(
        np.max(np.abs(_mass_by_hand(samples) - uncertainty.evaluate(samples)["mass"]))
    )
    passed.append(
        check(
            "largest difference in mass per kW",
            got=largest_difference,
            expected=0.0,
            tolerance=1e-9,
        )
    )
    return passed


def check_monte_carlo(results: dict[str, Any], mass: np.ndarray) -> list[bool]:
    passed = []
    print("\n3. Monte Carlo: same answer with other random seeds")
    medians = [
        float(np.median(uncertainty.monte_carlo(seed=seed)[1]["mass"]))
        for seed in OTHER_MONTE_CARLO_SEEDS
    ]
    print("   medians with seeds 1-5:", [round(median, 2) for median in medians])
    passed.append(
        check(
            "spread of medians, kg/kW",
            got=max(medians) - min(medians),
            expected=0.0,
            tolerance=0.3,
        )
    )
    passed.append(
        check(
            "median close to poster value",
            got=float(np.mean(medians)),
            expected=results["monte_carlo"]["mass_kg_per_kw"]["p50"],
            tolerance=0.3,
        )
    )
    passed.append(
        check(
            "no design reaches SpaceX's 13.3 kg/kW "
            "(75 kW/t counting the 175 kW average)",
            got=float(np.mean(mass <= CLAIM_IF_AVERAGE)),
            expected=0.0,
            tolerance=0.0,
        )
    )
    passed.append(
        check(
            "no design reaches 19.0 kg/kW (75 kW/t counting the 250 kW peak)",
            got=float(np.mean(mass <= CLAIM_IF_PEAK)),
            expected=0.0,
            tolerance=0.0,
        )
    )
    return passed


def check_sobol(results: dict[str, Any]) -> list[bool]:
    passed = []
    print("\n4. Sobol indices: re-run with another seed and a smaller sample")
    inputs_to_check = {
        "mass": ("log10_pv_w_per_kg", "rad_kg_per_m2", "fixed_kg_per_kw", "rad_temp_k"),
        "reflective_m2_per_mw": ("pv_w_per_m2", "rad_temp_k", "pv_eol"),
    }
    for output, names in inputs_to_check.items():
        saved = results["sobol"][output]["indices"]
        again, _ = uncertainty.sobol_indices(
            SobolOutput(output), n_base=SOBOL_CHECK_BASE, seed=SOBOL_CHECK_SEED
        )
        for name in names:
            passed.append(
                check(
                    f"{output}: total index of {name}",
                    got=again[name]["ST"],
                    expected=saved[name]["ST"],
                    tolerance=0.03,
                )
            )
        widest = max(index["ST_conf"] for index in saved.values())
        passed.append(
            check(
                f"{output}: widest 95% interval of a total index",
                got=widest,
                expected=0.0,
                tolerance=0.03,
            )
        )
    return passed


def check_break_even(results: dict[str, Any], mass: np.ndarray) -> list[bool]:
    passed = []
    print("\n5. Money: break-even straight from the saved Monte Carlo masses")
    economics = results["economics"]
    for ground_cost in (10_000, 20_000, 40_000):
        passed.append(
            check(
                f"median allowed $/kg at ${ground_cost:,}/kW",
                got=ground_cost / float(np.median(mass)),
                expected=economics[f"allowed_per_kg_at_{ground_cost}"]["p50"],
                tolerance=0.5,
            )
        )
        passed.append(
            check(
                f"share breaking even at Falcon 9 price, ${ground_cost:,}/kW",
                got=float(np.mean(mass * FALCON9_PER_KG <= ground_cost)),
                expected=0.0,
                tolerance=0.0,
            )
        )
        passed.append(
            check(
                f"share breaking even at $200/kg, ${ground_cost:,}/kW",
                got=float(np.mean(mass * 200 <= ground_cost)),
                expected=economics[f"chance_at_starship_{ground_cost}"],
                tolerance=1e-6,
            )
        )
    return passed


def _magnitude_by_hand(
    area_m2: float,
    *,
    albedo: float,
    range_km: float,
    phase_deg: float = 90.0,
    extinction: float = 0.15,
    airmass: float = 1.0,
) -> float:
    """Boley, Lawler and Rein (2026), Eq. 2, written out again."""
    phase_rad = np.radians(phase_deg)
    zeta = area_m2 * albedo
    phase_term = (
        2
        * zeta
        / (3 * np.pi**2)
        * ((np.pi - phase_rad) * np.cos(phase_rad) + np.sin(phase_rad))
    )
    return float(
        -26.77
        - 2.5 * np.log10(phase_term)
        + 5 * np.log10(range_km * 1000)
        + extinction * airmass
    )


def check_brightness(results: dict[str, Any]) -> list[bool]:
    passed = []
    print(
        "\n6. SpaceX AI1 and brightness: Lambertian sphere written out again "
        "(Boley, Lawler & Rein 2026, Eq. 2)"
    )
    ai1 = results["ai1"]
    saved = results["brightness"]
    passed.append(
        check(
            "AI1 claim if 75 kW/t counts the average, kg/kW",
            got=ai1["claimed_kg_per_kw"],
            expected=CLAIM_IF_AVERAGE,
            tolerance=1e-9,
        )
    )
    passed.append(
        check(
            "AI1 claim if 75 kW/t counts the peak, kg/kW",
            got=ai1["claimed_kg_per_kw_if_peak"],
            expected=CLAIM_IF_PEAK,
            tolerance=1e-9,
        )
    )
    base = _base_case_by_hand()
    model_array = 0.175 * base["solar_area"]
    passed.append(
        check(
            "AI1 array area: model within 20% of SpaceX's 840 m2",
            got=model_array,
            expected=AI1_SPACEX_ARRAY_M2,
            tolerance=0.2 * AI1_SPACEX_ARRAY_M2,
        )
    )

    area_ai1 = 0.175 * (base["solar_area"] + base["radiator_area"] / 2)
    limit = 7 + 2.5 * np.log10(600 / 550)
    mag_ai1 = _magnitude_by_hand(area_ai1, albedo=0.2, range_km=600)
    passed.append(
        check(
            "IAU limit at 600 km",
            got=limit,
            expected=saved["iau_limit"],
            tolerance=1e-9,
        )
    )
    passed.append(
        check(
            "AI1 (175 kW, model area), V",
            got=mag_ai1,
            expected=saved["mag_ai1"],
            tolerance=1e-9,
        )
    )
    passed.append(
        check(
            "dimming needed for AI1, model area",
            got=10 ** (0.4 * (limit - mag_ai1)),
            expected=saved["dimming_ai1"],
            tolerance=0.5,
        )
    )
    passed.append(
        check(
            "AI1 with SpaceX's 840 m2 array, V",
            got=_magnitude_by_hand(AI1_SPACEX_ARRAY_M2, albedo=0.2, range_km=600),
            expected=saved["mag_ai1_spacex_array"],
            tolerance=1e-9,
        )
    )
    passed.append(
        check(
            "Boley et al. reference (800 m2, 550 km), V",
            got=_magnitude_by_hand(800, albedo=0.2, range_km=550),
            expected=saved["boley_reference_800m2_550km"],
            tolerance=1e-9,
        )
    )
    passed.append(
        check(
            "BlueBird Block 1 at 1,000 km: model vs measured 3.77",
            got=_magnitude_by_hand(64, albedo=0.2, range_km=1000),
            expected=3.77,
            tolerance=0.3,
        )
    )
    return passed


def _sun_altitude_noaa(
    latitude: float, longitude: float, minutes_utc: np.ndarray
) -> np.ndarray:
    """Solar altitude in 2027 (deg, no refraction) from the NOAA solar equations."""
    julian_day = 2461406.5 + minutes_utc / 1440.0  # 2027-01-01 00:00 UTC
    century = (julian_day - 2451545.0) / 36525.0
    mean_longitude = np.radians(
        (280.46646 + century * (36000.76983 + 0.0003032 * century)) % 360
    )
    mean_anomaly = np.radians(357.52911 + century * (35999.05029 - 0.0001537 * century))
    eccentricity = 0.016708634 - century * (0.000042037 + 0.0000001267 * century)
    centre = np.radians(
        np.sin(mean_anomaly) * (1.914602 - century * (0.004817 + 0.000014 * century))
        + np.sin(2 * mean_anomaly) * (0.019993 - 0.000101 * century)
        + np.sin(3 * mean_anomaly) * 0.000289
    )
    node = np.radians(125.04 - 1934.136 * century)
    apparent_longitude = (
        mean_longitude + centre - np.radians(0.00569 + 0.00478 * np.sin(node))
    )
    mean_obliquity = np.radians(
        23
        + (
            26
            + (21.448 - century * (46.815 + century * (0.00059 - century * 0.001813)))
            / 60
        )
        / 60
    )
    obliquity = mean_obliquity + np.radians(0.00256 * np.cos(node))
    declination = np.arcsin(np.sin(obliquity) * np.sin(apparent_longitude))
    var_y = np.tan(obliquity / 2) ** 2
    equation_of_time = 4 * np.degrees(
        var_y * np.sin(2 * mean_longitude)
        - 2 * eccentricity * np.sin(mean_anomaly)
        + 4 * eccentricity * var_y * np.sin(mean_anomaly) * np.cos(2 * mean_longitude)
        - 0.5 * var_y * var_y * np.sin(4 * mean_longitude)
        - 1.25 * eccentricity * eccentricity * np.sin(2 * mean_anomaly)
    )
    true_solar_minutes = (minutes_utc % 1440) + equation_of_time + 4 * longitude
    hour_angle = np.radians(true_solar_minutes / 4 - 180)
    lat = np.radians(latitude)
    cos_zenith = np.sin(lat) * np.sin(declination) + np.cos(lat) * np.cos(
        declination
    ) * np.cos(hour_angle)
    return 90 - np.degrees(np.arccos(np.clip(cos_zenith, -1, 1)))


def check_observatories(results: dict[str, Any]) -> list[bool]:
    passed = []
    print(
        "\n7. Observatories: second solar-position method (NOAA equations, no Skyfield)"
    )
    minutes = np.arange(0, 365 * 1440, 4.0)
    worst_percent = 0.0
    for site, (latitude, longitude, _) in SITES.items():
        depression = -_sun_altitude_noaa(latitude, longitude, minutes)
        for altitude in (600, 1000):
            shadow = np.degrees(np.arccos(6371.0 / (6371.0 + altitude)))
            hours = float(((depression >= 18) & (depression < shadow)).sum() * 4 / 60)
            expected = results["observatories"]["sites"][site][
                f"sunlit_dark_hours_year_{altitude}"
            ]
            passed.append(
                check(
                    f"{site}, sunlit dark hours per year at {altitude} km",
                    got=hours,
                    expected=expected,
                    tolerance=0.015 * expected,
                )
            )
            worst_percent = max(worst_percent, abs(hours - expected) / expected * 100)
    passed.append(
        check(
            "largest NOAA vs Skyfield difference, % (poster: within 0.2%)",
            got=worst_percent,
            expected=0.0,
            tolerance=0.2,
        )
    )
    return passed


def check_lightest_design(results: dict[str, Any]) -> list[bool]:
    passed = []
    print(
        "\n8. Lightest design the 14 input ranges allow: numerical search with "
        "SciPy (L-BFGS-B), hand formula"
    )
    lows = uncertainty.LOWS
    highs = uncertainty.HIGHS

    def mass_at(scaled_inputs: np.ndarray) -> float:
        return float(_mass_by_hand(lows + (highs - lows) * scaled_inputs)[0])

    starts = [np.full(lows.size, 0.5)] + list(
        np.random.default_rng(SEARCH_START_SEED).random((5, lows.size))
    )
    best = None
    for start in starts:
        found = minimize(
            mass_at, start, method="L-BFGS-B", bounds=[(0.0, 1.0)] * lows.size
        )
        if best is None or found.fun < best.fun:
            best = found
    passed.append(
        check(
            "lightest possible design, kg/kW",
            got=best.fun,
            expected=results["ai1"]["lightest_possible_kg_per_kw"],
            tolerance=0.01,
        )
    )
    passed.append(
        check(
            "SpaceX's 13.3 kg/kW is below even the lightest possible design (1 = yes)",
            got=float(best.fun > CLAIM_IF_AVERAGE),
            expected=1.0,
            tolerance=0.0,
        )
    )
    passed.append(
        check(
            "19.0 kg/kW is reachable at that corner (1 = yes)",
            got=float(best.fun < CLAIM_IF_PEAK),
            expected=1.0,
            tolerance=0.0,
        )
    )
    return passed


def build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        description="Check every number on the poster a second way."
    )


def main(argv: list[str] | None = None) -> int:
    build_parser().parse_args(argv)
    try:
        results = load_results()
        mass = load_mass_samples()
    except MissingResultsError as error:
        print(error)
        return 1
    passed = [
        *check_jpl_base_case(results),
        *check_vectorised_model(),
        *check_monte_carlo(results, mass),
        *check_sobol(results),
        *check_break_even(results, mass),
        *check_brightness(results),
        *check_observatories(results),
        *check_lightest_design(results),
    ]
    failed = passed.count(False)
    print(
        f"\n{failed} of the {len(passed)} checks above failed."
        if failed
        else f"\nALL CHECKS PASSED ({len(passed)} of {len(passed)})"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
