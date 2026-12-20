"""Run every analysis on the poster and save the numbers.

Run from the repository root:

    uv run python -m megawatts.run

Writes ``results/results.json`` (every number on the poster),
``results/run_config.json`` (seed, sample sizes, input ranges and package versions)
and the Monte Carlo masses and areas to ``data/*.npy``, which the checks and
figures read. Takes under a minute
on a laptop. The seed is fixed, so every run writes the same results.

Reading SpaceX's 75 kW per ton
------------------------------
SpaceX lists AI1 at "75 kW / ton" without saying whether the 75 kW counts the 175 kW
average or the 250 kW peak of computing. Both readings are kept, per kW of average
computing: 1,000 / 75 = 13.3 kg/kW, or 13.3 x 250 / 175 = 19.0 kg/kW. A ton is taken
as 1,000 kg.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from importlib.metadata import version
from typing import Any

import numpy as np

from megawatts import brightness, economics, observatories, sizing, uncertainty
from megawatts.constants import (
    AI1_AVERAGE_KW,
    AI1_KW_PER_TON,
    AI1_PEAK_KW,
    AI1_RADIATOR_M2,
    AI1_SOLAR_KW,
    AI1_SOLAR_W_PER_M2,
    ALBEDO,
    BLUEBIRD,
    DARK_SKY_DEPRESSION_DEG,
    DATA_DIR,
    GROUND_COST_PER_KW,
    HIGH_ALTITUDE_KM,
    JPL_TABLE_X,
    MASS_FILE,
    N_DESIGNS,
    PHASE_DEG,
    REFERENCE_ALTITUDE_KM,
    REFLECTIVE_FILE,
    RESULTS_DIR,
    RESULTS_FILE,
    RNG_SEED,
    RUN_CONFIG_FILE,
    SITES,
    SOBOL_BASE,
    STARSHIP_HOPE_PER_KG,
    STEP_MIN,
    YEAR,
    SobolOutput,
)

# Satellite powers drawn on the brightness scale, in kW; 175 kW is AI1's average.
POWERS_KW = (10, 30, 100, 175, 300, 1000, 3000, 10000)
PACKAGES = ("numpy", "scipy", "SALib", "skyfield", "skyfield-data", "matplotlib")


def _percentiles(values: np.ndarray) -> dict[str, float]:
    return {f"p{q}": float(np.percentile(values, q)) for q in (5, 25, 50, 75, 95)}


def validate_against_jpl(base: sizing.Design) -> dict[str, dict[str, float]]:
    """Our sizing of JPL's base case, next to the values in Table X."""
    mass = sizing.mass_per_kw(base)
    areas = sizing.areas_m2(1e6, base)
    ours = {
        "solar": mass["solar"],
        "radiator": mass["radiator"],
        "subtotal": mass["solar"] + mass["radiator"] + mass["battery"],
        "solar_area": areas["solar"],
        "radiator_area": areas["radiator"],
    }
    return {"ours": ours, "jpl": JPL_TABLE_X}


def build_monte_carlo_summary(
    samples: np.ndarray, outputs: dict[str, np.ndarray]
) -> dict[str, Any]:
    """Percentiles of mass and sunlit area across the Monte Carlo designs."""
    return {
        "n": len(samples),
        "mass_kg_per_kw": _percentiles(outputs["mass"]),
        "mass_parts_median": {
            part: float(np.median(outputs[part]))
            for part in ("solar", "battery", "radiator")
        },
        "reflective_m2_per_mw": _percentiles(outputs["reflective_m2_per_mw"]),
        "mass_min_kg_per_kw": float(outputs["mass"].min()),
    }


def run_sobol(seed: int) -> dict[str, Any]:
    """Sobol indices of mass and of sunlit area, with the number of model runs."""
    results = {}
    for output in SobolOutput:
        indices, model_runs = uncertainty.sobol_indices(output, seed=seed)
        results[output.value] = {"indices": indices, "model_runs": model_runs}
    return results


def build_break_even(mass: np.ndarray) -> dict[str, Any]:
    """Price each design can afford, and the share of designs that break even.

    Prices are launch plus build, in $ per kg, at each ground cost per kW.
    """
    falcon9 = economics.FALCON9_PER_KG
    starship = STARSHIP_HOPE_PER_KG
    results = {"falcon9_per_kg": falcon9, "starship_hope_per_kg": starship}
    for ground_cost in GROUND_COST_PER_KW:
        allowed = economics.allowed_price_per_kg(mass, ground_cost)
        results[f"allowed_per_kg_at_{ground_cost}"] = _percentiles(allowed)
        results[f"chance_at_falcon9_{ground_cost}"] = float(
            economics.chance_of_break_even(
                mass, price_per_kg=falcon9, ground_cost_per_kw=ground_cost
            )[0]
        )
        results[f"chance_at_starship_{ground_cost}"] = float(
            economics.chance_of_break_even(
                mass, price_per_kg=starship, ground_cost_per_kw=ground_cost
            )[0]
        )
        results[f"falcon9_over_allowed_median_{ground_cost}"] = float(
            falcon9 / np.median(allowed)
        )
    return results


def build_lightest_design() -> tuple[float, dict[str, float]]:
    """Mass and inputs of the lightest design the 14 input ranges allow.

    Mass moves one way with each input, so the lightest design has every input at
    one of its bounds; each input is set to whichever bound gives less mass.
    """
    corner = (uncertainty.LOWS + uncertainty.HIGHS) / 2
    for i in range(len(corner)):
        at_low = corner.copy()
        at_high = corner.copy()
        at_low[i] = uncertainty.LOWS[i]
        at_high[i] = uncertainty.HIGHS[i]
        masses = uncertainty.evaluate(np.vstack([at_low, at_high]))["mass"]
        corner[i] = (
            uncertainty.LOWS[i] if masses[0] < masses[1] else uncertainty.HIGHS[i]
        )
    mass = float(uncertainty.evaluate(corner[None, :])["mass"][0])

    inputs = {}
    for name, value in zip(uncertainty.INPUT_RANGES, corner):
        if name.startswith("log10_"):
            inputs[name.replace("log10_", "")] = float(10**value)
        else:
            inputs[name] = float(value)
    return mass, inputs


def build_ai1_check(base: sizing.Design, mass: np.ndarray) -> dict[str, Any]:
    """SpaceX's AI1 figures against the model, under both readings of 75 kW/ton."""
    claim_if_average = 1000 / AI1_KW_PER_TON
    claim_if_peak = 1000 / AI1_KW_PER_TON * AI1_PEAK_KW / AI1_AVERAGE_KW

    light_build = sizing.with_changes(base, rad_kg_per_m2=2.0, fixed_kg_per_kw=5.0)
    needed_if_average = {}
    needed_if_peak = {}
    for radiator_temp_k in (350, 400):
        design = sizing.with_changes(light_build, rad_temp_k=radiator_temp_k)
        # Solar array mass scales as 1 / (W/kg), so the W/kg that meets a claim
        # has a closed form: mass of the array at 1 W/kg over the mass left for it.
        rest = sizing.mass_per_kw(sizing.with_changes(design, pv_w_per_kg=1e12))[
            "total"
        ]
        solar_at_1_w_per_kg = sizing.mass_per_kw(
            sizing.with_changes(design, pv_w_per_kg=1.0)
        )["solar"]
        for claim, needed in (
            (claim_if_average, needed_if_average),
            (claim_if_peak, needed_if_peak),
        ):
            needed[str(radiator_temp_k)] = (
                float(solar_at_1_w_per_kg / (claim - rest)) if claim > rest else None
            )

    lightest_mass, lightest_inputs = build_lightest_design()
    average_w = AI1_AVERAGE_KW * 1e3
    return {
        "peak_kw": AI1_PEAK_KW,
        "average_kw": AI1_AVERAGE_KW,
        "kw_per_ton": AI1_KW_PER_TON,
        "solar_kw": AI1_SOLAR_KW,
        "solar_w_per_m2": AI1_SOLAR_W_PER_M2,
        "radiator_m2": AI1_RADIATOR_M2,
        "altitude_km": REFERENCE_ALTITUDE_KM,
        "claimed_kg_per_kw": claim_if_average,
        "claimed_kg_per_kw_if_peak": claim_if_peak,
        "jpl_base_plus_5_fixed": sizing.mass_per_kw(
            sizing.with_changes(base, fixed_kg_per_kw=5.0)
        )["total"],
        "mc_share_at_or_below_claim": float(np.mean(mass <= claim_if_average)),
        "mc_share_at_or_below_claim_if_peak": float(np.mean(mass <= claim_if_peak)),
        "lightest_possible_kg_per_kw": lightest_mass,
        "lightest_possible_inputs": lightest_inputs,
        "needed_pv_w_per_kg_with_2kg_m2_radiator_and_5_fixed": needed_if_average,
        "needed_pv_w_per_kg_with_2kg_m2_radiator_and_5_fixed_if_peak": needed_if_peak,
        "model_solar_area_m2_base": sizing.areas_m2(average_w, base)["solar"],
        "spacex_solar_area_m2": AI1_SOLAR_KW * 1e3 / AI1_SOLAR_W_PER_M2,
        "reflective_area_m2_base": sizing.reflective_area_m2(average_w, base),
        "boley_area_m2": 800,
    }


def build_brightness_results(
    base: sizing.Design, ai1: dict[str, Any]
) -> dict[str, Any]:
    """Magnitudes overhead at 600 km for several powers and for AI1, and the limit."""
    altitude_km = REFERENCE_ALTITUDE_KM
    limit = float(brightness.iau_limit(altitude_km))
    area_per_mw = sizing.reflective_area_m2(1e6, base)
    powers_kw = np.array(POWERS_KW)
    magnitudes = brightness.magnitude(
        area_per_mw * powers_kw / 1000, range_km=altitude_km
    )
    mag_ai1 = float(
        brightness.magnitude(ai1["reflective_area_m2_base"], range_km=altitude_km)
    )
    mag_ai1_array = float(
        brightness.magnitude(ai1["spacex_solar_area_m2"], range_km=altitude_km)
    )
    mag_1mw = float(brightness.magnitude(area_per_mw, range_km=altitude_km))
    max_area_m2 = float(area_per_mw * 10 ** (0.4 * (mag_1mw - limit)))

    results = {
        "altitude_km": altitude_km,
        "albedo": ALBEDO,
        "phase_deg": PHASE_DEG,
        "iau_limit": limit,
        "reflective_m2_per_mw_base": area_per_mw,
        "mag_by_power_kw": {
            str(int(power)): float(mag) for power, mag in zip(powers_kw, magnitudes)
        },
        "mag_ai1": mag_ai1,
        "dimming_ai1": float(brightness.dimming_factor(mag_ai1, limit)),
        "mag_ai1_spacex_array": mag_ai1_array,
        "dimming_ai1_spacex_array": float(
            brightness.dimming_factor(mag_ai1_array, limit)
        ),
        "mag_1mw": mag_1mw,
        "dimming_1mw": float(brightness.dimming_factor(mag_1mw, limit)),
        "max_area_meeting_limit_m2": max_area_m2,
        "mag_per_doubling": 2.5 * np.log10(2),
    }
    results["max_kw_meeting_limit"] = max_area_m2 / area_per_mw * 1000
    results["boley_reference_800m2_550km"] = float(
        brightness.magnitude(800, range_km=550)
    )

    results["bluebird_check"] = {}
    for name, (area_m2, measured) in BLUEBIRD.items():
        results["bluebird_check"][name] = {
            "area_m2": area_m2,
            "model_at_1000km": float(brightness.magnitude(area_m2, range_km=1000)),
            "measured_at_1000km": measured,
        }
    return results


def build_observatory_results() -> dict[str, Any]:
    """Dark hours with a sunlit satellite overhead, per year and per night, by site."""
    samples_per_day = 24 * 60 // STEP_MIN
    sites = {}
    for site in SITES:
        day, sun_altitude = observatories.sun_altitudes(site)
        dates = np.datetime64(f"{YEAR}-01-01") + day.astype("timedelta64[D]")
        month = dates.astype("datetime64[M]").astype(int) % 12 + 1
        days_in_month = np.bincount(month[::samples_per_day], minlength=13)[1:]
        is_dark = -sun_altitude >= DARK_SKY_DEPRESSION_DEG

        site_results = {"dark_hours_year": float(is_dark.sum() * STEP_MIN / 60)}
        for altitude_km in (REFERENCE_ALTITUDE_KM, HIGH_ALTITUDE_KM):
            is_sunlit_dark, hours = observatories.sunlit_dark_hours(
                sun_altitude, altitude_km
            )
            site_results[f"sunlit_dark_hours_year_{altitude_km}"] = float(hours)
            site_results[f"share_of_dark_{altitude_km}"] = float(
                hours / site_results["dark_hours_year"]
            )
            per_night = []
            for month_number in range(1, 13):
                hours_in_month = (
                    is_sunlit_dark[month == month_number].sum() * STEP_MIN / 60
                )
                per_night.append(
                    float(hours_in_month / days_in_month[month_number - 1])
                )
            site_results[f"per_night_by_month_{altitude_km}"] = per_night
        sites[site] = site_results

    shadow = {
        str(altitude_km): float(observatories.shadow_depression_deg(altitude_km))
        for altitude_km in (REFERENCE_ALTITUDE_KM, HIGH_ALTITUDE_KM)
    }
    return {"year": YEAR, "shadow_depression_deg": shadow, "sites": sites}


def write_run_config(*, seed: int, n_designs: int) -> None:
    """Save the settings and package versions of this run next to its results."""
    config = {
        "seed": seed,
        "n_designs": n_designs,
        "sobol_base": SOBOL_BASE,
        "input_ranges": {
            name: {"low": float(low), "high": float(high), "source": source}
            for name, (low, high, source) in uncertainty.INPUT_RANGES.items()
        },
        "python": platform.python_version(),
        "packages": {package: version(package) for package in PACKAGES},
    }
    with RUN_CONFIG_FILE.open("w") as file:
        json.dump(config, file, indent=2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run every analysis on the poster and save the numbers."
    )
    parser.add_argument("--seed", type=int, default=RNG_SEED, help="random seed")
    parser.add_argument(
        "--designs", type=int, default=N_DESIGNS, help="Monte Carlo designs"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    start = time.time()
    RESULTS_DIR.mkdir(exist_ok=True)
    DATA_DIR.mkdir(exist_ok=True)
    base = sizing.Design()
    results = {"validation": validate_against_jpl(base)}
    print("validation done", flush=True)

    samples, outputs = uncertainty.monte_carlo(n_designs=args.designs, seed=args.seed)
    results["monte_carlo"] = build_monte_carlo_summary(samples, outputs)
    np.save(MASS_FILE, outputs["mass"])
    np.save(REFLECTIVE_FILE, outputs["reflective_m2_per_mw"])
    print("monte carlo done", flush=True)

    results["sobol"] = run_sobol(args.seed)
    print("sobol done", flush=True)

    results["economics"] = build_break_even(outputs["mass"])
    results["ai1"] = build_ai1_check(base, outputs["mass"])
    results["brightness"] = build_brightness_results(base, results["ai1"])
    print("money, AI1, brightness done", flush=True)

    results["observatories"] = build_observatory_results()
    with RESULTS_FILE.open("w") as file:
        json.dump(results, file, indent=2)
    write_run_config(seed=args.seed, n_designs=args.designs)
    print(f"saved {RESULTS_FILE} and {RUN_CONFIG_FILE} in {time.time() - start:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
