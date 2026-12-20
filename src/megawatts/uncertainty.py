"""Monte Carlo sampling and Sobol sensitivity analysis of the sizing model.

The model is the one in ``sizing.py`` (Turyshev 2026, Eqs. 41 and 91-93), written
for many designs at once. Absorbed heat is a share ``xi`` of the emitted heat
(Turyshev 2026, Sec. V, Eq. 34)::

    q_env = xi eps eta_view sigma T^4

Input ranges
------------
Each of the 14 inputs is drawn uniformly between its low and high value. The ranges
come from Turyshev (2026), Tables V and X, where the paper gives one, and are ours
otherwise; the third field of each ``INPUT_RANGES`` entry says which. The sunlit
fraction uses only the high-sunlight end of Table V (0.85-0.98), because proposed
orbital data centres fly dawn-dusk orbits.

Sampling
--------
Solar array W/kg spans more than a factor of five (30-165), so it is drawn
uniformly in log10. Every other input is drawn uniformly as it is.

Held fixed
----------
Battery efficiency and end of life stay at JPL's base case: in high-sunlight orbits
they hardly change the mass. The eclipse length follows the sunlit fraction, as
``(1 - sunlit)`` of a 1.6 h orbit.
"""

from __future__ import annotations

import numpy as np
from SALib.analyze import sobol as sobol_analyze
from SALib.sample import sobol as sobol_sample

from megawatts.constants import (
    BATTERY_EFF,
    BATTERY_EOL,
    N_DESIGNS,
    ORBIT_PERIOD_H,
    RNG_SEED,
    SOBOL_BASE,
    STEFAN_BOLTZMANN_W_M2_K4,
    SobolOutput,
)
from megawatts.errors import UnphysicalResultError

# name: (low, high, source)
INPUT_RANGES = {
    "log10_pv_w_per_kg": (np.log10(30), np.log10(165), "Table V: 30-165 W/kg"),
    "pv_w_per_m2": (200.0, 400.0, "ours: around JPL base 300 W/m2"),
    "overhead": (1.15, 1.35, "ours: around JPL base 1.25"),
    "pmad_eff": (0.88, 0.95, "Table V"),
    "sunlit": (0.85, 0.98, "ours: high-sunlight part of Table V range 0.6-0.98"),
    "pv_eol": (0.75, 0.95, "Table V"),
    "battery_wh_per_kg": (150.0, 265.0, "Table V"),
    "depth_of_discharge": (0.3, 0.8, "Table V"),
    "rad_kg_per_m2": (2.0, 10.0, "Table V"),
    "rad_emissivity": (0.80, 0.95, "Table V"),
    "rad_view": (0.70, 0.90, "Table V"),
    "rad_temp_k": (300.0, 400.0, "Table V"),
    "env_fraction": (
        0.10,
        0.40,
        "ours: Turyshev Eq. 34 uses xi = 0.2 and 0.4 as examples",
    ),
    "fixed_kg_per_kw": (5.0, 30.0, "Table X: illustrative 5-30 kg/kW"),
}
LOWS = np.array([low for low, _, _ in INPUT_RANGES.values()])
HIGHS = np.array([high for _, high, _ in INPUT_RANGES.values()])


def evaluate(samples: np.ndarray) -> dict[str, np.ndarray]:
    """The sizing model for many designs at once.

    Args:
        samples: Float array shaped (n_designs, 14), columns in ``INPUT_RANGES``
            order, with solar array W/kg as its log10.

    Returns:
        Arrays shaped (n_designs,): kg per kW for ``mass`` (the total), ``solar``,
        ``battery`` and ``radiator``, and sunlit m² per MW of computing for
        ``reflective_m2_per_mw``.

    Raises:
        ValueError: If ``samples`` is empty or has the wrong number of columns.
        UnphysicalResultError: If any radiator would absorb all it emits.
    """
    if samples.ndim != 2 or samples.shape[0] == 0:
        raise ValueError(f"samples must be (n_designs, 14), got {samples.shape}")
    if samples.shape[1] != len(INPUT_RANGES):
        raise ValueError(f"samples need {len(INPUT_RANGES)} columns")
    inputs = dict(zip(INPUT_RANGES, samples.T))
    overhead = inputs["overhead"]
    sunlit = inputs["sunlit"]
    pv_w_per_kg = 10 ** inputs["log10_pv_w_per_kg"]
    eclipse_h = (1 - sunlit) * ORBIT_PERIOD_H
    penalty = 1 + (1 - sunlit) / (sunlit * BATTERY_EFF)
    emitted = (
        inputs["rad_emissivity"]
        * inputs["rad_view"]
        * STEFAN_BOLTZMANN_W_M2_K4
        * inputs["rad_temp_k"] ** 4
    )
    net_flux = emitted * (1 - inputs["env_fraction"])
    if np.any(net_flux <= 0):
        raise UnphysicalResultError("a radiator absorbs all the heat it emits")
    usable_wh_per_kg = (
        inputs["battery_wh_per_kg"] * inputs["depth_of_discharge"] * BATTERY_EOL
    )

    solar = (
        1000
        * overhead
        / (inputs["pmad_eff"] * pv_w_per_kg)
        * penalty
        / inputs["pv_eol"]
    )
    battery = 1000 * overhead * eclipse_h / usable_wh_per_kg
    radiator = 1000 * overhead * inputs["rad_kg_per_m2"] / net_flux
    mass = solar + battery + radiator + inputs["fixed_kg_per_kw"]

    total_power_per_mw = overhead * 1e6
    solar_area = (
        total_power_per_mw
        / (inputs["pmad_eff"] * inputs["pv_w_per_m2"])
        * penalty
        / inputs["pv_eol"]
    )
    radiator_area = total_power_per_mw / net_flux
    reflective = solar_area + radiator_area / 2
    return {
        "mass": mass,
        "solar": solar,
        "battery": battery,
        "radiator": radiator,
        "reflective_m2_per_mw": reflective,
    }


def monte_carlo(
    *, n_designs: int = N_DESIGNS, seed: int = RNG_SEED
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Draw designs uniformly inside every input range and run the model.

    Args:
        n_designs: Number of designs to draw.
        seed: Seed for NumPy's default random generator.

    Returns:
        The samples, shaped (n_designs, 14), and the outputs of ``evaluate``.

    Raises:
        ValueError: If ``n_designs`` is not positive.
    """
    if n_designs <= 0:
        raise ValueError(f"n_designs must be positive, got {n_designs}")
    rng = np.random.default_rng(seed)
    samples = LOWS + (HIGHS - LOWS) * rng.random((n_designs, len(INPUT_RANGES)))
    return samples, evaluate(samples)


def sobol_indices(
    output: SobolOutput, *, n_base: int = SOBOL_BASE, seed: int = RNG_SEED
) -> tuple[dict[str, dict[str, float]], int]:
    """First-order and total Sobol indices of one model output, with SALib.

    Args:
        output: The model output to analyse.
        n_base: Base sample size; SALib runs the model ``n_base * 16`` times here.
        seed: Seed for SALib's sampler and bootstrap.

    Returns:
        Per input, ``S1``, ``ST`` and ``ST_conf`` (half-width of the 95% interval
        of ``ST``), and the number of model runs.
    """
    problem = {
        "num_vars": len(INPUT_RANGES),
        "names": list(INPUT_RANGES),
        "bounds": [[low, high] for low, high, _ in INPUT_RANGES.values()],
    }
    samples = sobol_sample.sample(problem, n_base, calc_second_order=False, seed=seed)
    values = evaluate(samples)[SobolOutput(output).value]
    analysis = sobol_analyze.analyze(
        problem, values, calc_second_order=False, seed=seed
    )
    indices = {}
    for i, name in enumerate(problem["names"]):
        indices[name] = {
            "S1": float(analysis["S1"][i]),
            "ST": float(analysis["ST"][i]),
            "ST_conf": float(analysis["ST_conf"][i]),
        }
    return indices, len(samples)
