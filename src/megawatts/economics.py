"""Break-even launch-plus-build price against a data centre on the ground.

Formula (Turyshev 2026, Eq. 1; also Fig. 2)::

    C_orbit = (L + B) m_kW + C_link + C_ops <= C_terr

``L + B`` is the launch plus build price in $ per kg, ``m_kW`` the mass per kW of
computing and ``C_terr`` the ground cost per kW.

Costs left out
--------------
``C_link`` (communication links) and ``C_ops`` (operations and replacements) are set
to zero. Both would make orbit costlier, so every break-even price here is an upper
bound on what orbit can afford.
"""

from __future__ import annotations

import numpy as np

from megawatts.constants import FALCON9_LEO_KG, FALCON9_PRICE_USD

FALCON9_PER_KG = FALCON9_PRICE_USD / FALCON9_LEO_KG


def allowed_price_per_kg(
    mass_per_kw: np.ndarray | float, ground_cost_per_kw: float
) -> np.ndarray:
    """Highest launch-plus-build price per kg at which orbit still breaks even.

    Args:
        mass_per_kw: Mass per kW of computing, in kg/kW.
        ground_cost_per_kw: Cost of the same computing on the ground, in $/kW.

    Returns:
        Price in $ per kg, shaped like ``mass_per_kw``.

    Raises:
        ValueError: If a mass is not positive.
    """
    mass = np.asarray(mass_per_kw)
    if np.any(mass <= 0):
        raise ValueError("mass per kW must be positive")
    return ground_cost_per_kw / mass


def chance_of_break_even(
    mass_samples: np.ndarray, *, price_per_kg: float, ground_cost_per_kw: float
) -> np.ndarray:
    """Share of designs that break even at a launch-plus-build price.

    Args:
        mass_samples: Mass per kW of many designs, in kg/kW.
        price_per_kg: Launch plus build price, in $ per kg; may be an array.
        ground_cost_per_kw: Cost of the same computing on the ground, in $/kW.

    Returns:
        Share between 0 and 1, one per price.

    Raises:
        ValueError: If ``mass_samples`` is empty or holds a non-positive mass.
    """
    if mass_samples.size == 0:
        raise ValueError("mass_samples is empty")
    prices = np.atleast_1d(price_per_kg)
    allowed = np.sort(allowed_price_per_kg(mass_samples, ground_cost_per_kw))
    return 1 - np.searchsorted(allowed, prices, side="left") / allowed.size
